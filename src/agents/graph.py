"""
LangGraph workflow definition
Defines the agent graph structure and execution flow
"""

import logging
from langgraph.graph import StateGraph, END
from src.agents.state import GraphState, create_initial_state
from src.agents.nodes import (
    classify_intent_node,
    extract_city_node,
    fetch_weather_node,
    retrieve_documents_node,
    generate_response_node,
    route_by_intent
)

logger = logging.getLogger(__name__)


def create_agent_graph() -> StateGraph:
    """
    Create the LangGraph workflow

    Returns:
        Compiled StateGraph
    """
    # Initialize graph
    workflow = StateGraph(GraphState)

    # Add nodes
    workflow.add_node("classify_intent", classify_intent_node)
    workflow.add_node("extract_city", extract_city_node)
    workflow.add_node("fetch_weather", fetch_weather_node)
    workflow.add_node("retrieve_documents", retrieve_documents_node)
    workflow.add_node("generate_response", generate_response_node)

    # Set entry point
    workflow.set_entry_point("classify_intent")

    # Add conditional routing after intent classification
    workflow.add_conditional_edges(
        "classify_intent",
        route_by_intent,
        {
            "extract_city": "extract_city",
            "retrieve_documents": "retrieve_documents"
        }
    )

    # Weather path: extract_city -> fetch_weather -> generate_response
    workflow.add_edge("extract_city", "fetch_weather")
    workflow.add_edge("fetch_weather", "generate_response")

    # Document path: retrieve_documents -> generate_response
    workflow.add_edge("retrieve_documents", "generate_response")

    # End after response generation
    workflow.add_edge("generate_response", END)

    # Compile graph
    app = workflow.compile()

    logger.info("Agent graph compiled successfully")
    return app


class AIAgent:
    """
    Main AI Agent class that uses the LangGraph workflow
    """

    def __init__(self):
        """Initialize the AI agent with compiled graph"""
        self.graph = create_agent_graph()
        logger.info("AI Agent initialized")

    def run(self, query: str) -> dict:
        """
        Run the agent on a user query

        Args:
            query: User's input query

        Returns:
            Dictionary with response and metadata
        """
        logger.info(f"Processing query: {query}")

        # Create initial state
        initial_state = create_initial_state(query)

        try:
            # Execute graph
            final_state = self.graph.invoke(initial_state)

            # Extract response
            response = final_state.get("response", "No response generated")

            # Compile metadata
            documents = final_state.get("documents")
            doc_count = len(documents) if documents is not None else 0

            metadata = {
                "intent": final_state.get("intent"),
                "steps_completed": final_state.get("metadata", {}).get("steps_completed", []),
                "city": final_state.get("city"),
                "documents_retrieved": doc_count,
                "error": final_state.get("error"),
                "has_weather_data": final_state.get("weather_data") is not None
            }

            logger.info("Query processed successfully")

            return {
                "response": response,
                "metadata": metadata,
                "state": final_state
            }

        except Exception as e:
            logger.error(f"Error processing query: {e}")
            return {
                "response": f"An error occurred: {str(e)}",
                "metadata": {"error": str(e)},
                "state": None
            }

    def visualize_graph(self, output_path: str = "graph.png"):
        """
        Visualize the graph structure (requires graphviz)

        Args:
            output_path: Path to save visualization
        """
        try:
            from IPython.display import Image, display

            # Get graph visualization
            img_data = self.graph.get_graph().draw_mermaid_png()

            # Save to file
            with open(output_path, "wb") as f:
                f.write(img_data)

            logger.info(f"Graph visualization saved to {output_path}")

            # Display in notebook
            try:
                display(Image(img_data))
            except:
                pass

        except ImportError:
            logger.warning("Graph visualization requires graphviz and IPython")
        except Exception as e:
            logger.error(f"Failed to visualize graph: {e}")


# Convenience function
def process_query(query: str) -> dict:
    """
    Convenience function to process a query

    Args:
        query: User's input query

    Returns:
        Response dictionary
    """
    agent = AIAgent()
    return agent.run(query)