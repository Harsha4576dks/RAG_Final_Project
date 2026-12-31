from unittest.mock import MagicMock, patch

from backend.app.rag import generation


def test_prepare_context():

    documents = [
        {
            "source": "python.pdf",
            "page_number": 1,
            "text": "Python is a programming language."
        }
    ]

    result = generation.prepare_context(documents)

    assert "[S1]" in result
    assert "python.pdf" in result
    assert "Python is a programming language." in result


def test_generate_answer():

    mock_response = MagicMock()

    mock_response.choices[0].message.content = (
        "Python is a programming language. [S1]"
    )

    with patch(
        "backend.app.rag.generation.client"
    ) as mock_client:

        mock_client.chat.completions.create.return_value = mock_response

        result = generation.generate_answer(
            "What is Python?",
            "[S1] Python is a programming language."
        )

    assert result == "Python is a programming language. [S1]"

    mock_client.chat.completions.create.assert_called_once()


def test_api_failure():

    with patch(
        "backend.app.rag.generation.client"
    ) as mock_client:

        mock_client.chat.completions.create.side_effect = Exception(
            "API unavailable"
        )

        result = generation.generate_answer(
            "What is Python?",
            "Python is a programming language."
        )

    assert result == (
        "Sorry, something went wrong while generating the answer."
    )


def test_no_documents():

    with patch(
        "backend.app.rag.generation.retrieve_documents",
        return_value=[]
    ):

        result = generation.answer_question(
            "What is Python?"
        )

    assert result["answer"] == (
        "I couldn't find relevant information in the uploaded documents."
    )

    assert result["sources"] == []


def test_validate_citations():

    documents = [
        {"text": "Python programming"},
        {"text": "Python functions"}
    ]

    answer = "Python is a language [S1]. It supports functions [S3]."

    result = generation.validate_citations(
        answer,
        documents
    )

    assert result["valid_sources"] == ["S1"]
    assert result["invalid_sources"] == ["S3"]


def test_answer_question():

    fake_documents = [
        {
            "id": "chunk_1",
            "source": "python.pdf",
            "page_number": 1,
            "text": "Python is a programming language."
        }
    ]

    with patch(
        "backend.app.rag.generation.retrieve_documents",
        return_value=fake_documents
    ), patch(
        "backend.app.rag.generation.generate_answer",
        return_value="Python is a programming language. [S1]"
    ):

        result = generation.answer_question(
            "What is Python?"
        )

    assert result["answer"] == (
        "Python is a programming language. [S1]"
    )

    assert len(result["sources"]) == 1
    assert result["sources"][0]["citation"] == "S1"
    assert result["citation_check"]["valid_sources"] == ["S1"]