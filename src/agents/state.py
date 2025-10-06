"""
State management for LangGraph workflow
Defines the state structure that flows through the graph
"""

from typing import TypedDict, Optional, List, Dict, Any
from langchain.schema import Document

class GraphState(TypedDict):
    """
    State object that flows through the LangGraph workflow

    Attributes:
        query: User's input query
        intent: Classified intent (weather/document)
        city: Extracted city name for weather queries
        weather_data: Retrieved weather information
        documents: Retrieved documents from vector store
        context: Compiled context for LLM
        response: Final response to user
        error: Error message if any step fails
        metadata: Additional metadata for tracking
    """
    query: str
    intent: Optional[str]
    city: Optional[str]
    weather_data: Optional[Dict[str, Any]]
    documents: Optional[List[Document]]
    context: Optional[str]
    response: Optional[str]
    error: Optional[str]
    metadata: Optional[Dict[str, Any]]


def create_initial_state(query: str) -> GraphState:
    """
    Create an initial state object
    Args:
         query: User's input query

    Returns:
        Initial GraphState
    """
    return GraphState(
        query=query,
        intent=None,
        city=None,
        weather_data=None,
        documents=None,
        context=None,
        response=None,
        error=None,
        metadata={"steps_completed": []}
    )

def update_state_metadata(state: GraphState, step: str) -> GraphState:
    """
    Update state metadata with completed step

    Args:
        state: Current state
        step: Name of completed step

    Returns:
        Updated state
    """
    if state.get("metadata") is None:
        state["metadata"] = {"steps_completed": []}

    state["metadata"]["steps_completed"].append(step)
    return state

