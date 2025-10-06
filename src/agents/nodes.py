"""
Node implementations for LangGraph workflow
Each function represents a node in the graph
"""

import logging
import re
from typing import Dict
from src.agents.state import GraphState, update_state_metadata
from src.utils.weather_api import WeatherAPI, WeatherAPIError
from src.utils.vector_store import QdrantVectorStore, VectorStoreError
from src.utils.llm_handler import LLMHandler, LLMError

logger = logging.getLogger(__name__)


# Initialize handlers (reused across nodes)
llm_handler = LLMHandler()
weather_api = WeatherAPI()
vector_store = QdrantVectorStore()


def classify_intent_node(state: GraphState) -> GraphState:
    """
    Node: Classify user's intent (weather vs document query)

    Args:
        state: Current graph state

    Returns:
        Updated state with intent classification
    """
    logger.info("Node: Classifying intent")

    try:
        intent = llm_handler.classify_intent(state["query"])
        state["intent"] = intent
        logger.info(f"Intent classified as: {intent}")

    except Exception as e:
        logger.error(f"Intent classification failed: {e}")
        state["error"] = f"Failed to classify intent: {str(e)}"
        state["intent"] = "document"  # Default fallback

    return update_state_metadata(state, "classify_intent")


def extract_city_node(state: GraphState) -> GraphState:
    """
    Node: Extract city name from weather query

    Args:
        state: Current graph state

    Returns:
        Updated state with extracted city
    """
    logger.info("Node: Extracting city name")

    try:
        # Use LLM to extract city name
        prompt = (
            f"Extract the city name from this weather query. "
            f"Respond with ONLY the city name, nothing else.\n\n"
            f"Query: {state['query']}"
        )

        city = llm_handler.generate_response(prompt).strip()

        # Clean up the response
        city = re.sub(r'[^\w\s-]', '', city)

        if not city:
            state["error"] = "Could not extract city name from query"
            logger.warning("No city name extracted")
        else:
            state["city"] = city
            logger.info(f"Extracted city: {city}")

    except Exception as e:
        logger.error(f"City extraction failed: {e}")
        state["error"] = f"Failed to extract city: {str(e)}"

    return update_state_metadata(state, "extract_city")


def fetch_weather_node(state: GraphState) -> GraphState:
    """
    Node: Fetch weather data from API

    Args:
        state: Current graph state

    Returns:
        Updated state with weather data
    """
    logger.info("Node: Fetching weather data")

    if not state.get("city"):
        state["error"] = "No city specified for weather query"
        return update_state_metadata(state, "fetch_weather")

    try:
        weather_data = weather_api.get_weather(state["city"])
        state["weather_data"] = weather_data
        logger.info(f"Successfully fetched weather for {state['city']}")

    except WeatherAPIError as e:
        logger.error(f"Weather API error: {e}")
        state["error"] = str(e)
    except Exception as e:
        logger.error(f"Unexpected error fetching weather: {e}")
        state["error"] = f"Failed to fetch weather: {str(e)}"

    return update_state_metadata(state, "fetch_weather")


def retrieve_documents_node(state: GraphState) -> GraphState:
    """
    Node: Retrieve relevant documents from vector store

    Args:
        state: Current graph state

    Returns:
        Updated state with retrieved documents
    """
    logger.info("Node: Retrieving documents")

    try:
        # Search for similar documents
        results = vector_store.similarity_search(
            query=state["query"],
            k=4,
            score_threshold=0.7
        )

        if results:
            documents = [doc for doc, score in results]
            state["documents"] = documents
            logger.info(f"Retrieved {len(documents)} documents")
        else:
            logger.info("No relevant documents found")
            state["documents"] = []

    except VectorStoreError as e:
        logger.error(f"Vector store error: {e}")
        state["error"] = f"Failed to retrieve documents: {str(e)}"
        state["documents"] = []
    except Exception as e:
        logger.error(f"Unexpected error retrieving documents: {e}")
        state["error"] = f"Failed to retrieve documents: {str(e)}"
        state["documents"] = []

    return update_state_metadata(state, "retrieve_documents")


def generate_response_node(state: GraphState) -> GraphState:
    """
    Node: Generate final response using LLM

    Args:
        state: Current graph state

    Returns:
        Updated state with generated response
    """
    logger.info("Node: Generating response")

    try:
        if state.get("error"):
            # If there's an error, generate an error response
            state["response"] = (
                f"I apologize, but I encountered an error: {state['error']}\n"
                "Please try rephrasing your question or try again later."
            )

        elif state["intent"] == "weather" and state.get("weather_data"):
            # Generate weather response
            response = llm_handler.process_weather_data(
                weather_data=state["weather_data"],
                user_query=state["query"]
            )
            state["response"] = response
            logger.info("Generated weather response")

        elif state["intent"] == "document" and state.get("documents"):
            # Generate document-based response
            document_texts = [doc.page_content for doc in state["documents"]]

            if document_texts:
                response = llm_handler.answer_from_documents(
                    query=state["query"],
                    documents=document_texts
                )
                state["response"] = response
                logger.info("Generated document-based response")
            else:
                state["response"] = (
                    "I couldn't find relevant information in the documents "
                    "to answer your question. Please try rephrasing or asking about a different topic."
                )

        else:
            # Fallback response
            state["response"] = (
                "I'm not sure how to answer that question. "
                "I can help with weather information or answer questions based on uploaded documents."
            )

    except LLMError as e:
        logger.error(f"LLM error: {e}")
        state["response"] = f"Failed to generate response: {str(e)}"
    except Exception as e:
        logger.error(f"Unexpected error generating response: {e}")
        state["response"] = f"An unexpected error occurred: {str(e)}"

    return update_state_metadata(state, "generate_response")


def route_by_intent(state: GraphState) -> str:
    """
    Conditional edge: Route to weather or document path based on intent

    Args:
        state: Current graph state

    Returns:
        Next node name
    """
    intent = state.get("intent", "document")

    if intent == "weather":
        logger.info("Routing to weather path")
        return "extract_city"
    else:
        logger.info("Routing to document path")
        return "retrieve_documents"


def should_continue_to_response(state: GraphState) -> str:
    """
    Conditional edge: Determine if ready to generate response

    Args:
        state: Current graph state

    Returns:
        Next node name
    """
    if state["intent"] == "weather":
        return "generate_response"
    elif state["intent"] == "document":
        return "generate_response"
    else:
        return "generate_response"