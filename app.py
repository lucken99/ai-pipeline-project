"""
Streamlit UI for AI Pipeline
Interactive chat interface for the AI agent
"""
from http.client import responses

import streamlit as st
import logging
from pathlib import Path
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.agents.graph import AIAgent
from src.utils.pdf_processor import PDFProcessor
from src.utils.vector_store import QdrantVectorStore
from src.config import Config

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Page configuration
st.set_page_config(
    page_title="AI Pipeline Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        font-weight: bold;
    }
    .stAlert {
        margin-top: 1rem;
    }
    </style>
""", unsafe_allow_html=True)


# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []

if "agent" not in st.session_state:
    st.session_state.agent = None

if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

if "documents_loaded" not in st.session_state:
    st.session_state.documents_loaded = False

def initialize_agent():
    """Initialize the AI agent"""
    try:
        if st.session_state.agent is None:
            with st.spinner("Initializing AI Agent..."):
                st.session_state.agent = AIAgent()
                st.session_state.vector_store = QdrantVectorStore()
                st.success("✅ AI Agent initialized successfully!")
    except Exception as e:
        st.error(f"❌ Failed to initialize agent: {e}")
        logger.error(f"Agent initialization faild: {e}")

def load_pdf_documents(uploaded_files):
    """Load and process PDF documents"""
    try:
        pdf_processor = PDFProcessor()
        all_chunks = []

        progress_bar = st.progress(0)
        status_text = st.empty()

        for idx, uploaded_file in enumerate(uploaded_files):
            status_text.text(f"Processing {uploaded_file.name}...")

            # Save uploaded file temporarily
            temp_path = Config.PDF_DIR / uploaded_file.name
            with open(temp_path, "wb") as f:
                f.write(uploaded_file.getbuffer())

            # Process PDF
            chunks = pdf_processor.process_pdf(temp_path)
            all_chunks.extend(chunks)

            progress_bar.progress((idx + 1) / len(uploaded_files))

        # Add to vector store
        status_text.text("Adding documents to vector store...")
        st.session_state.vector_store.add_documents(all_chunks)

        progress_bar.empty()
        status_text.empty()

        st.session_state.documents_loaded = True
        st.success(f"✅ Loaded {len(all_chunks)} document chunks from {len(uploaded_files)} PDFs!")

    except Exception as e:
        st.error(f"❌ Failed to load PDFs: {e}")
        logger.error(f"PDF loading failed: {e}")



def display_message(role, content, metadata=None):
    """Display a chat message"""
    with st.chat_message(role):
        st.markdown(content)

        if metadata and role == "assistant":
            with st.expander("📊 Response Metadata", expanded=False):
                st.json(metadata)

def main():
    """Main application"""

    # Header
    st.markdown('<p class="main-header">🤖 AI Pipeline Assistant</p>', unsafe_allow_html=True)
    st.markdown("*Powered by LangGraph, LangChain & RAG*")

    # Sidebar
    with st.sidebar:
        st.header("⚙️ Configuration")

        # Initialize agent button
        if st.button("🚀 Initialize Agent",type="primary", use_container_width=True):
            initialize_agent()

        st.divider()

        # PDF Upload
        st.header("📄 Upload PDFs")
        uploaded_files = st.file_uploader(
            "Upload PDF documents for RAG",
            type=['pdf'],
            accept_multiple_files=True,
            help="Upload PDFs to enable document-based question answering"
        )

        if uploaded_files and st.button("📥 Load Documents", use_container_width=True):
            if st.session_state.agent is None:
                st.warning("⚠️ Please initialize the agent first!")
            else:
                load_pdf_documents(uploaded_files)


        st.divider()

        # Status indicator
        st.header("📊 Status")

        agent_status = "🟢 Ready" if st.session_state.agent else "🔴 Not initialized"
        st.metric("Agent Status", agent_status)

        docs_status = "🟢 Loaded" if st.session_state.documents_loaded else "🟡 No documents"
        st.metric("Documents", docs_status)

        st.divider()

        # Example queries
        st.header("💡 Example Queries")

        st.markdown("**Weather queries:**")
        st.code("What's the weather in London?")
        st.code("Tell me about the temperature in Tokyo")

        st.markdown("**Document queries:**")
        st.code("Summarize the main topics in the document")
        st.code("What does the document say about...?")

        st.divider()

        # Clear chat button
        if st.button("🗑️ Clear Chat History", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    # Main chat interface
    st.header("💬 Chat")

    # Display chat history
    for message in st.session_state.messages:
        display_message(
            message["role"],
            message["content"],
            message.get("metadata")
        )

    # Chat input
    if prompt := st.chat_input("Ask me about weather or documents..."):

        # Check if agent is initialized
        if st.session_state.agent is None:
            st.error("❌ Please initialize the agent first using the sidebar!")
            return

        # Add user message
        st.session_state.messages.append({
            "role": "user",
            "content": prompt
        })
        display_message("user", prompt)

        # Generate response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    # Run agent
                    result = st.session_state.agent.run(prompt)

                    response = result["response"]
                    metadata = result["metadata"]

                    # Display response
                    st.markdown(response)

                    # Display metadata
                    with st.expander("📊 Response Metadata", expanded=False):
                        st.json(metadata)


                    # Add to message history
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": response,
                        "metadata": metadata
                    })

                except Exception as e:
                    error_msg = f"❌ Error: {str(e)}"
                    st.error(error_msg)
                    logger.error(f"Query processing failed: {e}")

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": error_msg
                    })


if __name__ == "__main__":
    main()