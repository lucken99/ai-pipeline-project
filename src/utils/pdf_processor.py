"""
PDF Processing module
Handles PDF text extraction and chunking for RAG
"""

import logging
from pathlib import Path
from typing import List, Union
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document
from src.config import Config

logger = logging.getLogger(__name__)


class PDFProcessorError(Exception):
    """Custom exception for PDF processing errors"""
    pass


class PDFProcessor:
    """Handler for PDF document processing and chunking"""

    def __init__(
        self,
        chunk_size: int = None,
        chunk_overlap: int = None
    ):
        """
        Initialize PDF processor

        Args:
            chunk_size: Size of text chunks (defaults to Config.CHUNK_SIZE)
            chunk_overlap: Overlap between chunks (defaults to Config.CHUNK_OVERLAP)
        """
        self.chunk_size = chunk_size or Config.CHUNK_SIZE
        self.chunk_overlap = chunk_overlap or Config.CHUNK_OVERLAP

        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )

    def load_pdf(self, pdf_path: Union[str, Path]) -> List[Document]:
        """
        Load and extract text from PDF file

        Args:
            pdf_path: Path to PDF file

        Returns:
            List of Document objects

        Raises:
            PDFProcessorError: If PDF loading fails
        """
        try:
            pdf_path = Path(pdf_path)

            if not pdf_path.exists():
                raise PDFProcessorError(f"PDF file not found: {pdf_path}")

            if pdf_path.suffix.lower() != '.pdf':
                raise PDFProcessorError(f"File is not a PDF: {pdf_path}")

            logger.info(f"Loading PDF: {pdf_path}")
            loader = PyPDFLoader(str(pdf_path))
            documents = loader.load()

            logger.info(f"Loaded {len(documents)} pages from PDF")
            return documents

        except Exception as e:
            raise PDFProcessorError(f"Failed to load PDF: {e}")

    def chunk_documents(self, documents: List[Document]) -> List[Document]:
        """
        Split documents into smaller chunks

        Args:
            documents: List of Document objects

        Returns:
            List of chunked Document objects
        """
        try:
            logger.info(f"Chunking {len(documents)} documents")
            chunks = self.text_splitter.split_documents(documents)
            logger.info(f"Created {len(chunks)} chunks")
            return chunks

        except Exception as e:
            raise PDFProcessorError(f"Failed to chunk documents: {e}")

    def process_pdf(self, pdf_path: Union[str, Path]) -> List[Document]:
        """
        Complete PDF processing pipeline: load and chunk

        Args:
            pdf_path: Path to PDF file

        Returns:
            List of chunked Document objects
        """
        documents = self.load_pdf(pdf_path)
        chunks = self.chunk_documents(documents)
        return chunks

    def process_multiple_pdfs(self, pdf_paths: List[Union[str, Path]]) -> List[Document]:
        """
        Process multiple PDF files

        Args:
            pdf_paths: List of paths to PDF files

        Returns:
            Combined list of chunked Document objects
        """
        all_chunks = []

        for pdf_path in pdf_paths:
            try:
                chunks = self.process_pdf(pdf_path)
                all_chunks.extend(chunks)
            except PDFProcessorError as e:
                logger.error(f"Failed to process {pdf_path}: {e}")
                continue

        logger.info(f"Processed {len(pdf_paths)} PDFs, created {len(all_chunks)} total chunks")
        return all_chunks

    def get_document_summary(self, documents: List[Document]) -> str:
        """
        Generate a summary of processed documents

        Args:
            documents: List of Document objects

        Returns:
            Summary string
        """
        total_chars = sum(len(doc.page_content) for doc in documents)
        sources = set(doc.metadata.get('source', 'Unknown') for doc in documents)

        return (
            f"Document Summary:\n"
            f"Total chunks: {len(documents)}\n"
            f"Total characters: {total_chars:,}\n"
            f"Unique sources: {len(sources)}\n"
            f"Average chunk size: {total_chars // len(documents) if documents else 0}"
        )


# Convenience function
def process_pdf_file(pdf_path: Union[str, Path]) -> List[Document]:
    """
    Convenience function to process a single PDF

    Args:
        pdf_path: Path to PDF file

    Returns:
        List of chunked documents
    """
    processor = PDFProcessor()
    return processor.process_pdf(pdf_path)