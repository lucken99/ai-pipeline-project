"""
LLM Handler module
Manages interactions with Large Language Models via LangChain
"""

import logging
from typing import List, Dict, Optional
from langchain_openai.chat_models import ChatOpenAI
from langchain.schema import HumanMessage, SystemMessage, AIMessage
from langchain.callbacks import LangChainTracer
from src.config import Config

logger = logging.getLogger(__name__)


class LLMError(Exception):
    """Custom exception for LLM errors"""
    pass


class LLMHandler:
    """Handler for LLM interactions using LangChain"""

    def __init__(
        self,
        model: str = None,
        temperature: float = None,
        max_tokens: int = None,
        api_key: str = None
    ):
        """
        Initialize LLM handler

        Args:
            model: Model name
            temperature: Sampling temperature
            max_tokens: Maximum tokens in response
            api_key: OpenAI API key
        """
        self.model = model or Config.LLM_MODEL
        self.temperature = temperature or Config.LLM_TEMPERATURE
        self.max_tokens = max_tokens or Config.LLM_MAX_TOKENS
        self.api_key = api_key or Config.OPENAI_API_KEY

        if not self.api_key:
            raise ValueError("OpenAI API key is required")

        try:
            # Initialize LLM with LangSmith tracing
            callbacks = []
            if Config.LANGSMITH_TRACING:
                tracer = LangChainTracer(project_name=Config.LANGSMITH_PROJECT)
                callbacks.append(tracer)

            self.llm = ChatOpenAI(
                model=self.model,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                openai_api_key=self.api_key,
                callbacks=callbacks
            )
            logger.info(f"Initialized LLM: {self.model}")

        except Exception as e:
            raise LLMError(f"Failed to initialize LLM: {e}")

    def generate_response(
        self,
        prompt: str,
        system_message: Optional[str] = None,
        context: Optional[str] = None
    ) -> str:
        """
        Generate a response from the LLM

        Args:
            prompt: User prompt
            system_message: System instruction
            context: Additional context to include

        Returns:
            Generated response text
        """
        try:
            messages = []

            # Add system message
            if system_message:
                messages.append(SystemMessage(content=system_message))

            # Add context if provided
            if context:
                user_content = f"Context:\n{context}\n\nQuestion: {prompt}"
            else:
                user_content = prompt

            messages.append(HumanMessage(content=user_content))

            logger.info(f"Generating response for prompt: {prompt[:100]}...")
            response = self.llm(messages)

            return response.content

        except Exception as e:
            raise LLMError(f"Failed to generate response: {e}")

    def process_weather_data(self, weather_data: Dict, user_query: str) -> str:
        """
        Process weather data and generate a natural language response

        Args:
            weather_data: Weather information dictionary
            user_query: User's original query

        Returns:
            Natural language response
        """
        system_message = (
            "You are a helpful weather assistant. Provide clear, concise, "
            "and conversational weather information based on the data provided."
        )

        context = (
            f"Weather data for {weather_data['city']}:\n"
            f"Temperature: {weather_data['temperature']}°C\n"
            f"Feels like: {weather_data['feels_like']}°C\n"
            f"Conditions: {weather_data['description']}\n"
            f"Humidity: {weather_data['humidity']}%\n"
            f"Wind speed: {weather_data['wind_speed']} m/s"
        )

        return self.generate_response(
            prompt=user_query,
            system_message=system_message,
            context=context
        )

    def answer_from_documents(
        self,
        query: str,
        documents: List[str],
        max_context_length: int = 3000
    ) -> str:
        """
        Answer a question using retrieved documents (RAG)

        Args:
            query: User's question
            documents: List of relevant document texts
            max_context_length: Maximum characters for context

        Returns:
            Generated answer
        """
        system_message = (
            "You are a helpful assistant that answers questions based on the provided documents. "
            "If the answer cannot be found in the documents, say so clearly. "
            "Always cite information from the documents when answering."
        )

        # Combine documents into context (with length limit)
        context = "\n\n---\n\n".join(documents)
        if len(context) > max_context_length:
            context = context[:max_context_length] + "...[truncated]"

        return self.generate_response(
            prompt=query,
            system_message=system_message,
            context=context
        )

    def summarize_text(self, text: str, max_length: int = 200) -> str:
        """
        Generate a summary of the given text

        Args:
            text: Text to summarize
            max_length: Maximum length of summary in words

        Returns:
            Summary text
        """
        prompt = (
            f"Summarize the following text in approximately {max_length} words:\n\n"
            f"{text}"
        )

        return self.generate_response(prompt=prompt)

    def classify_intent(self, user_query: str) -> str:
        """
        Classify user's intent (weather query vs document query)

        Args:
            user_query: User's input query

        Returns:
            Intent classification: "weather" or "document"
        """
        system_message = (
            "You are an intent classifier. Classify the user's query as either:\n"
            "- 'weather': if asking about weather conditions, temperature, or forecast\n"
            "- 'document': if asking about any other topic or requesting information\n\n"
            "Respond with ONLY the word 'weather' or 'document', nothing else."
        )

        try:
            response = self.generate_response(
                prompt=user_query,
                system_message=system_message
            )

            # Clean and validate response
            intent = response.strip().lower()
            if intent not in ["weather", "document"]:
                logger.warning(f"Unexpected intent classification: {intent}")
                return "document"  # Default to document

            return intent

        except Exception as e:
            logger.error(f"Intent classification failed: {e}")
            return "document"  # Default to document on error


# Convenience function
def generate_llm_response(prompt: str, context: Optional[str] = None) -> str:
    """
    Convenience function to generate an LLM response

    Args:
        prompt: User prompt
        context: Optional context

    Returns:
        Generated response
    """
    handler = LLMHandler()
    return handler.generate_response(prompt, context=context)