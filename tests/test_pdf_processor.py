"""
Unit tests for PDF Processor module
"""

import pytest
from unittest.mock import Mock, patch, MagicMock
from pathlib import Path
from langchain.schema import Document
from src.utils.pdf_processor import PDFProcessor, PDFProcessorError


class TestPDFProcessor:
    """Test suite for PDFProcessor class"""

    @pytest.fixture
    def pdf_processor(self):
        """Fixture to create PDFProcessor instance"""
        return PDFProcessor(chunk_size=500, chunk_overlap=50)

    @pytest.fixture
    def mock_documents(self):
        """Fixture for mock Document objects"""
        return [
            Document(
                page_content="This is page 1 content. " * 50,
                metadata={"source": "test.pdf", "page": 0}
            ),
            Document(
                page_content="This is page 2 content. " * 50,
                metadata={"source": "test.pdf", "page": 1}
            )
        ]

    def test_initialization(self):
        """Test PDFProcessor initialization"""
        processor = PDFProcessor(chunk_size=1000, chunk_overlap=200)
        assert processor.chunk_size == 1000
        assert processor.chunk_overlap == 200

    def test_initialization_default_values(self):
        """Test initialization with default values"""
        processor = PDFProcessor()
        assert processor.chunk_size > 0
        assert processor.chunk_overlap > 0

    @patch('src.utils.pdf_processor.PyPDFLoader')
    def test_load_pdf_success(self, mock_loader, pdf_processor, mock_documents):
        """Test successful PDF loading"""
        mock_loader_instance = MagicMock()
        mock_loader_instance.load.return_value = mock_documents
        mock_loader.return_value = mock_loader_instance

        # Create a temporary PDF path
        with patch('pathlib.Path.exists', return_value=True):
            result = pdf_processor.load_pdf("test.pdf")

        assert len(result) == 2
        assert all(isinstance(doc, Document) for doc in result)

    def test_load_pdf_file_not_found(self, pdf_processor):
        """Test loading non-existent PDF"""
        with pytest.raises(PDFProcessorError) as exc_info:
            pdf_processor.load_pdf("nonexistent.pdf")

        assert "not found" in str(exc_info.value).lower()

    def test_load_pdf_invalid_extension(self, pdf_processor):
        """Test loading file with invalid extension"""
        with patch('pathlib.Path.exists', return_value=True):
            with pytest.raises(PDFProcessorError) as exc_info:
                pdf_processor.load_pdf("test.txt")

            assert "not a pdf" in str(exc_info.value).lower()

    def test_chunk_documents(self, pdf_processor, mock_documents):
        """Test document chunking"""
        chunks = pdf_processor.chunk_documents(mock_documents)

        assert len(chunks) > 0
        assert all(isinstance(chunk, Document) for chunk in chunks)
        assert all(len(chunk.page_content) <= pdf_processor.chunk_size + pdf_processor.chunk_overlap
                   for chunk in chunks)

    def test_chunk_documents_empty_list(self, pdf_processor):
        """Test chunking empty document list"""
        chunks = pdf_processor.chunk_documents([])
        assert len(chunks) == 0

    @patch('src.utils.pdf_processor.PyPDFLoader')
    def test_process_pdf_complete(self, mock_loader, pdf_processor, mock_documents):
        """Test complete PDF processing pipeline"""
        mock_loader_instance = MagicMock()
        mock_loader_instance.load.return_value = mock_documents
        mock_loader.return_value = mock_loader_instance

        with patch('pathlib.Path.exists', return_value=True):
            chunks = pdf_processor.process_pdf("test.pdf")

        assert len(chunks) > 0
        assert all(isinstance(chunk, Document) for chunk in chunks)

    @patch('src.utils.pdf_processor.PyPDFLoader')
    def test_process_multiple_pdfs(self, mock_loader, pdf_processor, mock_documents):
        """Test processing multiple PDFs"""
        mock_loader_instance = MagicMock()
        mock_loader_instance.load.return_value = mock_documents
        mock_loader.return_value = mock_loader_instance

        pdf_paths = ["test1.pdf", "test2.pdf"]

        with patch('pathlib.Path.exists', return_value=True):
            chunks = pdf_processor.process_multiple_pdfs(pdf_paths)

        assert len(chunks) > 0

    def test_get_document_summary(self, pdf_processor, mock_documents):
        """Test document summary generation"""
        summary = pdf_processor.get_document_summary(mock_documents)

        assert "Total chunks" in summary
        assert "2" in summary
        assert "test.pdf" in summary.lower() or "source" in summary.lower()

    def test_get_document_summary_empty(self, pdf_processor):
        """Test summary with no documents"""
        summary = pdf_processor.get_document_summary([])
        assert "0" in summary


if __name__ == "__main__":
    pytest.main([__file__, "-v"])