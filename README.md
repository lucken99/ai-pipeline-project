# AI Pipeline Project

A sophisticated AI pipeline implementing LangGraph, LangChain, RAG (Retrieval-Augmented Generation), and vector databases for intelligent query processing.

## 🎯 Project Overview

This project demonstrates an agentic AI system that can:
- Fetch real-time weather data via OpenWeatherMap API
- Answer questions from PDF documents using RAG
- Intelligently route queries based on intent classification
- Store and retrieve document embeddings using Qdrant vector database
- Provide conversational responses through an LLM

## 🏗️ Architecture

```
User Query → LangGraph Workflow → Decision Node
                ↓                      ↓
          Weather Path          Document Path
                ↓                      ↓
         Weather API          Vector Store Retrieval
                ↓                      ↓
              LLM Processing
                ↓
           Final Response
```

## 🚀 Features

- **LangGraph Workflow**: State-based agent orchestration with conditional routing
- **Dual Functionality**: Weather queries and document Q&A
- **RAG Implementation**: Semantic search over PDF documents
- **Vector Database**: Qdrant for efficient similarity search
- **LangSmith Integration**: LLM tracing and evaluation
- **Streamlit UI**: Interactive chat interface
- **Comprehensive Testing**: Unit tests with pytest
- **Clean Architecture**: Modular, maintainable code structure

## 📋 Prerequisites

- Python 3.9+
- OpenAI API key
- OpenWeatherMap API key
- LangSmith API key (optional, for tracing)
- Qdrant (local or cloud instance)

## 🛠️ Installation

### 1. Clone the Repository

```bash
git clone <repository-url>
cd ai-pipeline-project
```

### 2. Create Virtual Environment

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Setup Environment Variables

Create a `.env` file in the project root:

```env
# Required
OPENAI_API_KEY=your_openai_api_key
OPENWEATHER_API_KEY=your_openweather_api_key

# Optional
LANGSMITH_API_KEY=your_langsmith_api_key
LANGSMITH_PROJECT=ai-pipeline-project
LANGSMITH_TRACING=true

# Qdrant Configuration
QDRANT_HOST=localhost
QDRANT_PORT=6333
COLLECTION_NAME=pdf_documents

# LLM Configuration
LLM_MODEL=gpt-3.5-turbo
LLM_TEMPERATURE=0.7
EMBEDDING_MODEL=text-embedding-ada-002
```

### 5. Start Qdrant

**Using Docker:**
```bash
docker run -p 6333:6333 qdrant/qdrant

# for windows:
docker run -p 6333:6333 -p 6334:6334 -v "%cd%\qdrant_storage:/qdrant/storage" qdrant/qdrant
```

**install locally:**
```bash
pip install qdrant-client
```

## 🎮 Usage

### Running the Streamlit App

```bash
streamlit run app.py
```

Access the app at `http://localhost:8501`

### Using the Agent Programmatically

```python
from src.agents.graph import AIAgent

# Initialize agent
agent = AIAgent()

# Process weather query
result = agent.run("What's the weather in London?")
print(result["response"])

# Process document query (after loading PDFs)
result = agent.run("What does the document say about AI?")
print(result["response"])
```

### Loading PDF Documents

```python
from src.utils.pdf_processor import PDFProcessor
from src.utils.vector_store import QdrantVectorStore

# Process PDF
processor = PDFProcessor()
chunks = processor.process_pdf("path/to/document.pdf")

# Store in vector database
vector_store = QdrantVectorStore()
vector_store.add_documents(chunks)
```


## 📁 Project Structure

```
ai-pipeline-project/
├── src/
│   ├── agents/
│   │   ├── __init__.py
│   │   ├── graph.py          # LangGraph workflow
│   │   ├── nodes.py          # Node implementations
│   │   └── state.py          # State management
│   ├── utils/
│   │   ├── __init__.py
│   │   ├── weather_api.py    # Weather API handler
│   │   ├── pdf_processor.py  # PDF processing
│   │   ├── embeddings.py     # Embedding generation
│   │   ├── vector_store.py   # Qdrant operations
│   │   └── llm_handler.py    # LLM interactions
│   ├── config.py             # Configuration
│   └── __init__.py
├
├
├── data/
│   └── pdfs/                 # PDF storage
├── app.py                    # Streamlit UI
├── requirements.txt
├── .env.example
├
└── README.md
```

## 🔄 Workflow Details

### LangGraph Workflow

1. **Intent Classification**: Determines if query is weather or document-related
2. **Conditional Routing**: 
   - Weather path → Extract city → Fetch weather → Generate response
   - Document path → Retrieve documents → Generate response
3. **Response Generation**: LLM processes data and generates natural language response

### State Flow

```python
GraphState {
    query: str              # User input
    intent: str            # "weather" or "document"
    city: str              # For weather queries
    weather_data: dict     # API response
    documents: list        # Retrieved docs
    context: str           # Compiled context
    response: str          # Final answer
    error: str             # Error messages
    metadata: dict         # Tracking info
}
```

## 📊 LangSmith Integration

LangSmith provides tracing and evaluation for LLM calls:

1. Enable tracing in `.env`:
```env
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=your_key
LANGSMITH_PROJECT=ai-pipeline-project
```

2. View traces at: https://smith.langchain.com

3. Traces include:
   - Input/output for each LLM call
   - Latency metrics
   - Token usage
   - Error tracking

## 🎯 Example Queries

### Weather Queries
- "What's the weather in Tokyo?"
- "Tell me about the temperature in Paris"
- "Is it raining in London right now?"

### Document Queries
- "Summarize the main points in the document"
- "What does the PDF say about machine learning?"
- "Find information about climate change"

## 🐛 Troubleshooting

### Qdrant Connection Issues
```bash
# Check if Qdrant is running
curl http://localhost:6333/collections

# Restart Qdrant
docker restart <container_id>
```

### API Key Errors
Verify your `.env` file has all required keys and is in the project root.

### Import Errors
```bash
# Reinstall dependencies
pip install -r requirements.txt --force-reinstall
```

## 📈 Performance Optimization

- **Batch Processing**: Documents are embedded in batches of 100
- **Caching**: Vector store caches embeddings
- **Chunking Strategy**: 1000 chars with 200 overlap for optimal retrieval
- **Score Threshold**: 0.7 for similarity search to ensure relevance



## 👥 Authors

- Lalit Singh - Initial work
---
