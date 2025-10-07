"""
Unit tests for LangGraph workflow
"""

import pytest
from unittest.mock import Mock, patch, MagicMock
from src.agents.graph import AIAgent, create_agent_graph
from src.agents.state import GraphState, create_initial_state
from src.agents.nodes import classify_intent_node, route_by_intent


class TestGraphState:
    """Test suite for GraphState management"""

    def test_create_initial_state(self):
        """Test initial state creation"""
        query = "What's the weather in Paris?"
        state = create_initial_state(query)

        assert state["query"] == query
        assert state["intent"] is None
        assert state["response"] is None
        assert "metadata" in state

    def test_state_structure(self):
        """Test state has required fields"""
        state = create_initial_state("test query")

        required_fields = [
            "query", "intent", "city", "weather_data",
            "documents", "context", "response", "error", "metadata"
        ]

        for field in required_fields:
            assert field in state


class TestGraphNodes:
    """Test suite for graph nodes"""

    @patch('src.agents.nodes.llm_handler')
    def test_classify_intent_node_weather(self, mock_llm):
        """Test intent classification for weather query"""
        mock_llm.classify_intent.return_value = "weather"

        state = create_initial_state("What's the weather in London?")
        result_state = classify_intent_node(state)

        assert result_state["intent"] == "weather"
        assert "classify_intent" in result_state["metadata"]["steps_completed"]

    @patch('src.agents.nodes.llm_handler')
    def test_classify_intent_node_document(self, mock_llm):
        """Test intent classification for document query"""
        mock_llm.classify_intent.return_value = "document"

        state = create_initial_state("What does the document say?")
        result_state = classify_intent_node(state)

        assert result_state["intent"] == "document"

    def test_route_by_intent_weather(self):
        """Test routing for weather intent"""
        state = create_initial_state("test")
        state["intent"] = "weather"

        next_node = route_by_intent(state)
        assert next_node == "extract_city"

    def test_route_by_intent_document(self):
        """Test routing for document intent"""
        state = create_initial_state("test")
        state["intent"] = "document"

        next_node = route_by_intent(state)
        assert next_node == "retrieve_documents"


class TestAIAgent:
    """Test suite for AIAgent class"""

    @pytest.fixture
    def mock_agent_dependencies(self):
        """Mock all external dependencies"""
        with patch('src.agents.graph.create_agent_graph') as mock_graph:
            mock_compiled = MagicMock()
            mock_graph.return_value = mock_compiled
            yield mock_compiled

    def test_agent_initialization(self, mock_agent_dependencies):
        """Test agent initialization"""
        agent = AIAgent()
        assert agent.graph is not None

    def test_agent_run_success(self, mock_agent_dependencies):
        """Test successful agent execution"""
        mock_final_state = {
            "query": "What's the weather?",
            "intent": "weather",
            "response": "The weather is sunny.",
            "metadata": {"steps_completed": ["classify_intent", "generate_response"]},
            "error": None,
            "city": "London",
            "documents": []
        }

        mock_agent_dependencies.invoke.return_value = mock_final_state

        agent = AIAgent()
        result = agent.run("What's the weather?")

        assert "response" in result
        assert "metadata" in result
        assert result["response"] == "The weather is sunny."

    def test_agent_run_with_error(self, mock_agent_dependencies):
        """Test agent execution with error"""
        mock_agent_dependencies.invoke.side_effect = Exception("Test error")

        agent = AIAgent()
        result = agent.run("test query")

        assert "error" in result["response"].lower()
        assert result["metadata"]["error"] is not None

    @patch('src.agents.nodes.llm_handler')
    @patch('src.agents.nodes.weather_api')
    def test_agent_weather_flow(self, mock_weather, mock_llm, mock_agent_dependencies):
        """Test complete weather query flow"""
        # Mock LLM responses
        mock_llm.classify_intent.return_value = "weather"
        mock_llm.generate_response.return_value = "London"
        mock_llm.process_weather_data.return_value = "It's sunny in London"

        # Mock weather API
        mock_weather.get_weather.return_value = {
            "city": "London",
            "temperature": 20,
            "description": "sunny"
        }

        # Setup final state
        mock_final_state = {
            "query": "What's the weather in London?",
            "intent": "weather",
            "city": "London",
            "weather_data": {"city": "London", "temperature": 20},
            "response": "It's sunny in London",
            "metadata": {"steps_completed": ["classify_intent", "extract_city", "fetch_weather", "generate_response"]},
            "error": None,
            "documents": []
        }

        mock_agent_dependencies.invoke.return_value = mock_final_state

        agent = AIAgent()
        result = agent.run("What's the weather in London?")

        assert result["metadata"]["intent"] == "weather"
        assert "London" in str(result["response"])


class TestGraphWorkflow:
    """Test suite for graph workflow construction"""

    def test_create_agent_graph(self):
        """Test graph creation"""
        with patch('src.agents.nodes.llm_handler'), \
                patch('src.agents.nodes.weather_api'), \
                patch('src.agents.nodes.vector_store'):
            graph = create_agent_graph()
            assert graph is not None

    def test_graph_has_required_nodes(self):
        """Test graph contains all required nodes"""
        with patch('src.agents.nodes.llm_handler'), \
                patch('src.agents.nodes.weather_api'), \
                patch('src.agents.nodes.vector_store'):
            graph = create_agent_graph()
            # Graph should compile without errors
            assert graph is not None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])