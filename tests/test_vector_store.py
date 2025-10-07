"""
Unit tests for Vector Store module
Tests Qdrant vector database operations
"""

import pytest
from unittest.mock import Mock, patch, MagicMock
from langchain.schema import Document
from src.utils.vector_store import QdrantVectorStore, VectorStoreError


class TestQdrantVectorStore:
    """Test suite for QdrantVectorStore class"""

    @pytest.fixture
    def mock_qdrant_client(self):
        """Fixture for mock Qdrant client"""
        with patch('src.utils.vector_store.QdrantClient') as mock:
            yield mock

    @pytest.fixture
    def mock_embedding_handler(self):
        """Fixture for mock embedding handler"""
        with patch('src.utils.vector_store.EmbeddingHandler') as mock:
            # Mock embedding to return 1536-dim vector
            mock.return_value.embed_text.return_value = [0.1] * 1536
            mock.return_value.get_embedding_dimension.return_value = 1536
            yield mock

    @pytest.fixture
    def sample_documents(self):
        """Fixture for sample documents"""
        return [
            Document(
                page_content="This is the first test document about AI.",
                metadata={"source": "test1.pdf", "page": 1}
            ),
            Document(
                page_content="This is the second test document about machine learning.",
                metadata={"source": "test2.pdf", "page": 2}
            ),
            Document(
                page_content="This is the third test document about neural networks.",
                metadata={"source": "test3.pdf", "page": 3}
            )
        ]

    def test_initialization_success(self, mock_qdrant_client, mock_embedding_handler):
        """Test successful vector store initialization"""
        store = QdrantVectorStore()

        assert store.host == "localhost"
        assert store.port == 6333
        assert store.collection_name == "pdf_documents"
        assert store.client is not None
        assert store.embedding_handler is not None

    def test_create_collection_new(self, mock_qdrant_client, mock_embedding_handler):
        """Test creating a new collection"""
        # Setup mock to return no existing collections
        mock_client_instance = MagicMock()
        mock_qdrant_client.return_value = mock_client_instance
        mock_client_instance.get_collections.return_value.collections = []

        store = QdrantVectorStore()
        result = store.create_collection(dimension=1536)

        assert result is True
        mock_client_instance.create_collection.assert_called_once()

    def test_add_documents_success(self, mock_qdrant_client, mock_embedding_handler, sample_documents):
        """Test successfully adding documents to vector store"""
        mock_client_instance = MagicMock()
        mock_qdrant_client.return_value = mock_client_instance
        mock_client_instance.get_collections.return_value.collections = []

        store = QdrantVectorStore()
        count = store.add_documents(sample_documents)

        assert count == len(sample_documents)
        # Verify upsert was called
        assert mock_client_instance.upsert.called

    def test_add_documents_empty_list(self, mock_qdrant_client, mock_embedding_handler):
        """Test adding empty document list"""
        mock_client_instance = MagicMock()
        mock_qdrant_client.return_value = mock_client_instance
        mock_client_instance.get_collections.return_value.collections = []

        store = QdrantVectorStore()
        count = store.add_documents([])

        assert count == 0

    def test_add_documents_batch_processing(self, mock_qdrant_client, mock_embedding_handler):
        """Test batch processing with many documents"""
        mock_client_instance = MagicMock()
        mock_qdrant_client.return_value = mock_client_instance
        mock_client_instance.get_collections.return_value.collections = []

        # Create 250 documents (more than batch_size of 100)
        many_documents = [
            Document(page_content=f"Document {i}", metadata={})
            for i in range(250)
        ]

        store = QdrantVectorStore()
        count = store.add_documents(many_documents, batch_size=100)

        assert count == 250
        # Should be called 3 times (100 + 100 + 50)
        assert mock_client_instance.upsert.call_count == 3

    def test_similarity_search_success(self, mock_qdrant_client, mock_embedding_handler, sample_documents):
        """Test successful similarity search"""
        mock_client_instance = MagicMock()
        mock_qdrant_client.return_value = mock_client_instance

        # Mock search results
        mock_result_1 = MagicMock()
        mock_result_1.payload = {
            "text": "Test document about AI",
            "metadata": {"source": "test.pdf"}
        }
        mock_result_1.score = 0.95

        mock_result_2 = MagicMock()
        mock_result_2.payload = {
            "text": "Another document about ML",
            "metadata": {"source": "test2.pdf"}
        }
        mock_result_2.score = 0.85

        mock_client_instance.search.return_value = [mock_result_1, mock_result_2]

        store = QdrantVectorStore()
        results = store.similarity_search("What is AI?", k=2)

        assert len(results) == 2
        assert results[0][1] == 0.95  # Check first score
        assert results[1][1] == 0.85  # Check second score
        assert isinstance(results[0][0], Document)  # Check it's a Document

    def test_similarity_search_no_results(self, mock_qdrant_client, mock_embedding_handler):
        """Test similarity search with no results"""
        mock_client_instance = MagicMock()
        mock_qdrant_client.return_value = mock_client_instance
        mock_client_instance.search.return_value = []

        store = QdrantVectorStore()
        results = store.similarity_search("Query with no matches", k=4)

        assert len(results) == 0

    def test_similarity_search_with_threshold(self, mock_qdrant_client, mock_embedding_handler):
        """Test similarity search with score threshold"""
        mock_client_instance = MagicMock()
        mock_qdrant_client.return_value = mock_client_instance

        # Mock result that meets threshold
        mock_result = MagicMock()
        mock_result.payload = {"text": "Relevant doc", "metadata": {}}
        mock_result.score = 0.8
        mock_client_instance.search.return_value = [mock_result]

        store = QdrantVectorStore()
        results = store.similarity_search(
            "Test query",
            k=4,
            score_threshold=0.7
        )

        # Verify threshold was passed to search
        call_args = mock_client_instance.search.call_args
        assert call_args.kwargs['score_threshold'] == 0.7

    def test_similarity_search_error(self, mock_qdrant_client, mock_embedding_handler):
        """Test similarity search with error"""
        mock_client_instance = MagicMock()
        mock_qdrant_client.return_value = mock_client_instance
        mock_client_instance.search.side_effect = Exception("Search failed")

        store = QdrantVectorStore()

        with pytest.raises(VectorStoreError) as exc_info:
            store.similarity_search("Test query")

        assert "failed to search" in str(exc_info.value).lower()

    def test_delete_collection(self, mock_qdrant_client, mock_embedding_handler):
        """Test deleting a collection"""
        mock_client_instance = MagicMock()
        mock_qdrant_client.return_value = mock_client_instance

        store = QdrantVectorStore()
        result = store.delete_collection()

        assert result is True
        mock_client_instance.delete_collection.assert_called_once_with(
            collection_name="pdf_documents"
        )

    def test_delete_collection_error(self, mock_qdrant_client, mock_embedding_handler):
        """Test deleting collection with error"""
        mock_client_instance = MagicMock()
        mock_qdrant_client.return_value = mock_client_instance
        mock_client_instance.delete_collection.side_effect = Exception("Delete failed")

        store = QdrantVectorStore()

        with pytest.raises(VectorStoreError):
            store.delete_collection()

    def test_get_collection_info(self, mock_qdrant_client, mock_embedding_handler):
        """Test getting collection information"""
        mock_client_instance = MagicMock()
        mock_qdrant_client.return_value = mock_client_instance

        # Mock collection info
        mock_info = MagicMock()
        mock_info.vectors_count = 100
        mock_info.points_count = 100
        mock_info.status = "green"
        mock_client_instance.get_collection.return_value = mock_info

        store = QdrantVectorStore()
        info = store.get_collection_info()

        assert info["name"] == "pdf_documents"
        assert info["vectors_count"] == 100
        assert info["points_count"] == 100
        assert info["status"] == "green"

    def test_get_collection_info_error(self, mock_qdrant_client, mock_embedding_handler):
        """Test getting collection info with error"""
        mock_client_instance = MagicMock()
        mock_qdrant_client.return_value = mock_client_instance
        mock_client_instance.get_collection.side_effect = Exception("Collection not found")

        store = QdrantVectorStore()

        with pytest.raises(VectorStoreError):
            store.get_collection_info()

    def test_embedding_generation_called(self, mock_qdrant_client, mock_embedding_handler, sample_documents):
        """Test that embeddings are generated for each document"""
        mock_client_instance = MagicMock()
        mock_qdrant_client.return_value = mock_client_instance
        mock_client_instance.get_collections.return_value.collections = []

        # Get the mock embedding handler instance
        mock_embed_instance = mock_embedding_handler.return_value

        store = QdrantVectorStore()
        store.add_documents(sample_documents)

        # Verify embedding was called for each document
        assert mock_embed_instance.embed_text.call_count == len(sample_documents)

    def test_custom_collection_name(self, mock_qdrant_client, mock_embedding_handler):
        """Test initialization with custom collection name"""
        mock_client_instance = MagicMock()
        mock_qdrant_client.return_value = mock_client_instance

        store = QdrantVectorStore(collection_name="custom_collection")

        assert store.collection_name == "custom_collection"

    def test_custom_host_and_port(self, mock_qdrant_client, mock_embedding_handler):
        """Test initialization with custom host and port"""
        mock_client_instance = MagicMock()
        mock_qdrant_client.return_value = mock_client_instance

        store = QdrantVectorStore(host="custom-host", port=9999)

        assert store.host == "custom-host"
        assert store.port == 9999

        # Verify client was called with custom values
        mock_qdrant_client.assert_called_with(host="custom-host", port=9999)

# Helper function tests
class TestVectorStoreHelpers:
    """Test any helper functions in vector_store module"""

    def test_vector_store_can_be_imported(self):
        """Test that vector store module can be imported"""
        from src.utils.vector_store import QdrantVectorStore, VectorStoreError

        assert QdrantVectorStore is not None
        assert VectorStoreError is not None

    def test_vector_store_error_is_exception(self):
        """Test that VectorStoreError is an Exception"""
        from src.utils.vector_store import VectorStoreError

        error = VectorStoreError("Test error")
        assert isinstance(error, Exception)
        assert str(error) == "Test error"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])