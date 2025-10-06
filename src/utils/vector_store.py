"""
Vector Store module
Handles Qdrant vector database operations for storing
and retrieving embeddings
"""

import logging
from typing import List, Dict, Optional, Tuple
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct,
    Filter,
    FieldCondition,
    MatchValue
)
from langchain.schema import Document
from src.config import Config
from src.utils.embeddings import EmbeddingHandler

logger = logging.getLogger(__name__)

class VectorStoreError(Exception):
    """Custom exception for vector store errors"""
    pass

class QdrantVectorStore:
    """Handler for Qdrant vector database operations"""

    def __init__(
        self,
        host: str = None,
        port: int = None,
        collection_name: str = None,
        embedding_handler: EmbeddingHandler = None
    ):
        """
        Initialize Qdrant vector store

        Args:
            host: Qdrant host
            port: Qdrant port
            collection_name: Name of the collection
            embedding_handler: EmbeddingHandler instance
        """
        self.host = host or Config.QDRANT_HOST
        self.port = port or Config.QDRANT_PORT
        self.collection_name = collection_name or Config.COLLECTION_NAME
        self.embedding_handler = embedding_handler or EmbeddingHandler()

        try:
            self.client = QdrantClient(host=self.host, port=self.port)
            # Test connection
            self.client.get_collections()
            logger.info(f"Connected to Qdrant at {self.host}:{self.port}")
        except ConnectionRefusedError:
            raise VectorStoreError(
                f"Cannot connect to Qdrant at {self.host}:{self.port}. "
                "Make sure Qdrant is running:\n"
                "  docker run -d -p 6333:6333 qdrant/qdrant"
            )
        except Exception as e:
            raise VectorStoreError(f"Failed to connect to Qdrant: {e}")

    def create_collection(self, dimension: int = None) -> bool:
        """
        Create a new collection in Qdrant

        Args:
            dimension: Vector dimension

        Returns:
            True if successful
        """
        try:
            dimension = dimension or self.embedding_handler.get_embedding_dimension()

            # Try to create collection
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(size=dimension, distance=Distance.COSINE)
            )
            logger.info(f"Created collection '{self.collection_name}' with dimension {dimension}")
        except Exception as e:
            # If already exists, that's fine
            if "already exists" in str(e).lower():
                logger.info(f"Collection '{self.collection_name}' already exists")
            else:
                raise VectorStoreError(f"Failed to create collection: {e}")

        return True


    def add_documents(
        self,
        documents: List[Document],
        batch_size: int = 100
    ) -> int:
        """
        Add documents to the vector store

        Args:
            documents: List of LangChain Document objects
            batch_size: Number of documents to process per batch

        Returns:
            Number of documents added
        """

        try:
            # Ensure collection exists
            self.create_collection()

            points = []

            for idx, doc in enumerate(documents):
                # Generate embedding
                embedding = self.embedding_handler.embed_text(doc.page_content)

                # Create point
                point = PointStruct(
                    id=idx,
                    vector=embedding,
                    payload={
                        "text": doc.page_content,
                        "metadata": doc.metadata
                    }
                )
                points.append(point)

                # Upload in batches
                if len(points) >= batch_size:
                    self.client.upsert(
                        collection_name=self.collection_name,
                        points=points
                    )
                    logger.info(f"Uploaded batch of {len(points)} documents")
                    points = []

            # Upload remaining points
            if points:
                self.client.upsert(
                    collection_name=self.collection_name,
                    points=points
                )
                logger.info(f"Uploaded final batch of {len(points)} documents")

            logger.info(f"Successfully added {len(documents)} documents to vector store")
            return len(documents)

        except Exception as e:
            raise VectorStoreError(f"Failed to add documents: {e}")

    def similarity_search(
        self,
        query: str,
        k: int = 4,
        score_threshold: float = 0.7
    ) -> List[Tuple[Document, float]]:
        """
        Search for similar documents

        Args:
            query: Search query text
            k: Number of results to return
            score_threshold: Minimum similarity score

        Returns:
            List of tuples (Document, score)
        """
        try:
            # Generate query embedding
            query_embedding = self.embedding_handler.embed_text(query)

            # Search
            results = self.client.search(
                collection_name=self.collection_name,
                query_vector=query_embedding,
                limit=k,
                score_threshold=score_threshold
            )

            # Convert to Document objects
            documents_with_scores = []
            for result in results:
                doc = Document(
                    page_content=result.payload["text"],
                    metadata=result.payload.get("metadata", {})
                )
                documents_with_scores.append((doc, result.score))

            logger.info(f"Found {len(documents_with_scores)} similar documents")
            return documents_with_scores

        except Exception as e:
            raise VectorStoreError(f"Failed to search: {e}")

    def delete_collection(self) -> bool:
        """
        Delete the collection

        Returns:
            True if successful
        """
        try:
            self.client.delete_collection(collection_name=self.collection_name)
            logger.info(f"Deleted collection '{self.collection_name}'")
            return True
        except Exception as e:
            raise VectorStoreError(f"Failed to delete collection: {e}")


    def get_collection_info(self) -> Dict:
        """
        Get informatin about the collection

        Returns:
            Dictionary with collection information
        """
        try:
            info = self.client.get_collection(collection_name=self.collection_name)
            return {
                "name": self.collection_name,
                "vectors_count": info.vectors_count,
                "points_count": info.points_count,
                "status": info.status
            }
        except Exception as e:
            raise VectorStoreError(f"Failed to get collection info: {e}")

