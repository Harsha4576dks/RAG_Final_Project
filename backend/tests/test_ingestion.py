from unittest.mock import MagicMock, patch

import pytest

from backend.app.rag import ingestion


# Test 1: Verify PDF text extraction
def test_extract_text():

    mock_page = MagicMock()
    mock_page.extract_text.return_value = "Python programming"

    with patch("backend.app.rag.ingestion.PdfReader") as mock_reader:

        mock_reader.return_value.pages = [mock_page]

        result = ingestion.extract_text("sample.pdf")

    assert len(result) == 1
    assert result[0]["page_number"] == 1
    assert result[0]["text"] == "Python programming"


# Test 2: Verify text chunking
def test_create_chunks():

    pages = [
        {
            "page_number": 1,
            "text": "Python is easy.\n\nPython is powerful."
        }
    ]

    result = ingestion.create_chunks(pages)

    assert len(result) == 1
    assert result[0]["page_number"] == 1
    assert "Python is easy." in result[0]["text"]


# Test 3: Verify empty pages
def test_empty_pages():

    result = ingestion.create_chunks([])

    assert result == []


# Test 4: Verify long paragraph chunking
def test_long_paragraph():

    pages = [
        {
            "page_number": 1,
            "text": "Python " * 300
        }
    ]

    result = ingestion.create_chunks(pages)

    assert len(result) > 1

    for chunk in result:
        assert len(chunk["text"]) <= 1000