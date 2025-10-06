"""
Configuration module for AI Pipeline
Centralizes all configuration settings and environment variables
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# load environment variables
load_dotenv()

class Config:
    """Application configuration"""

    # API KEYS
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
    OPENWEATHER_API_KEY = os.getenv("OPENWEATHER_API_KEY")
    LANGSMITH_API_KEY = os.getenv("LANGSMITH_API_KEY")

    # LangSmith Configuration
    LANGSMITH_PROJECT = os.getenv("LANGSMITH_PROJECT", "ai-pipeline-project")
    LANGSMITH_TRACING = os.getenv("LANGSMITH_TRACING", "true").lower() == "true"

    # Vector Database Configuration
    QDRANT_HOST = os.getenv("QDRANT_HOST", "localhost")
    QDRANT_PORT = int(os.getenv("QDRANT_PORT", "6333"))
    COLLECTION_NAME = os.getenv("COLLECTION_NAME", "pdf_documents")
    EMBEDDING_DIMENSION = 1536 # OpenAI ada-002 dimension

    # LLM Configuration
    LLM_MODEL = os.getenv("LLM_MODEL", "gpt-3.5-turbo")
    LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.7"))
    LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "1000"))

    # Embedding Configuration
    EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-ada-002")
    CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
    CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "200"))

    # Weather API Configuration
    WEATHER_API_BASE_URL = "https://api.openweathermap.org/data/2.5/weather"
    WEATHER_UNITS = "metric"  # celsius

    # File Paths
    BASE_DIR = Path(__file__).resolve().parent.parent
    DATA_DIR = BASE_DIR / "data"
    PDF_DIR = DATA_DIR / "pdfs"
    LOGS_DIR = BASE_DIR / "logs"

    # Create directories if they don't exist
    DATA_DIR.mkdir(exist_ok=True)
    PDF_DIR.mkdir(exist_ok=True)
    LOGS_DIR.mkdir(exist_ok=True)

    @classmethod
    def validate(cls):
        """Validate required configuration"""
        required_keys = [
            "OPENAI_API_KEY",
            "OPENWEATHER_API_KEY"
        ]

        missing_keys = []
        for key in required_keys:
            if not getattr(cls, key):
                missing_keys.append(key)
        if missing_keys:
            raise ValueError(
                f"Missing required environment variables: {', '.join(missing_keys)}\n"
                "Please create a .env file with required keys."
            )
        return True

# Validate configuration on import
try:
    Config.validate()
except ValueError as e:
    print(f"Configuration Error: {e}")
    # Don't raise in test environments
    if os.getenv("PYTEST_CURRENT_TEST") is None:
        raise

