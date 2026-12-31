from unittest.mock import patch

from backend.app.rag import retrieval


def test_generate_query_embedding():

    fake_embedding = [0.1, 0.2, 0.3]

    with patch(
        "backend.app.rag.retrieval.generate_google_embeddings",
        return_value=[fake_embedding]
    ) as mock_embedding:

        result = retrieval.generate_query_embedding(
            "What is Python?"
        )

    assert result == fake_embedding

    mock_embedding.assert_called_once_with(
        ["What is Python?"],
        task_type="RETRIEVAL_QUERY"
    )


def test_empty_database():

    with patch(
        "backend.app.rag.retrieval.collection"
    ) as mock_collection:

        mock_collection.count.return_value = 0

        result = retrieval.retrieve_documents(
            "What is Python?"
        )

    assert result == []
    mock_collection.query.assert_not_called()


def test_retrieve_documents():

    with patch(
        "backend.app.rag.retrieval.collection"
    ) as mock_collection, patch(
        "backend.app.rag.retrieval.generate_query_embedding",
        return_value=[0.1, 0.2, 0.3]
    ):

        mock_collection.count.return_value = 2

        mock_collection.query.return_value = {
            "ids": [["chunk_1", "chunk_2"]],
            "documents": [[
                "Python is a programming language.",
                "Python supports functions."
            ]],
            "metadatas": [[
                {"source": "python.pdf", "page_number": 1},
                {"source": "python.pdf", "page_number": 2}
            ]],
            "distances": [[0.2, 0.3]]
        }

        result = retrieval.retrieve_documents(
            "What is Python?"
        )

    assert len(result) == 2
    assert result[0]["source"] == "python.pdf"
    assert result[0]["page_number"] == 1
    assert result[0]["text"] == "Python is a programming language."


def test_top_k():

    with patch(
        "backend.app.rag.retrieval.collection"
    ) as mock_collection, patch(
        "backend.app.rag.retrieval.generate_query_embedding",
        return_value=[0.1, 0.2, 0.3]
    ):

        mock_collection.count.return_value = 10

        mock_collection.query.return_value = {
            "ids": [["chunk_1"]],
            "documents": [["Python programming"]],
            "metadatas": [[
                {"source": "python.pdf", "page_number": 1}
            ]],
            "distances": [[0.2]]
        }

        retrieval.retrieve_documents(
            "What is Python?",
            top_k=1
        )

        assert mock_collection.query.call_args.kwargs["n_results"] == 1


def test_source_filter():

    with patch(
        "backend.app.rag.retrieval.collection"
    ) as mock_collection, patch(
        "backend.app.rag.retrieval.generate_query_embedding",
        return_value=[0.1, 0.2, 0.3]
    ):

        mock_collection.count.return_value = 5

        mock_collection.query.return_value = {
            "ids": [["chunk_1"]],
            "documents": [["React components"]],
            "metadatas": [[
                {"source": "react.pdf", "page_number": 1}
            ]],
            "distances": [[0.2]]
        }

        retrieval.retrieve_documents(
            "What is React?",
            source="react.pdf"
        )

        assert mock_collection.query.call_args.kwargs["where"] == {
            "source": "react.pdf"
        }


def test_distance_filter():

    with patch(
        "backend.app.rag.retrieval.collection"
    ) as mock_collection, patch(
        "backend.app.rag.retrieval.generate_query_embedding",
        return_value=[0.1, 0.2, 0.3]
    ):

        mock_collection.count.return_value = 2

        mock_collection.query.return_value = {
            "ids": [["chunk_1", "chunk_2"]],
            "documents": [[
                "Python programming",
                "Unrelated information"
            ]],
            "metadatas": [[
                {"source": "python.pdf", "page_number": 1},
                {"source": "react.pdf", "page_number": 2}
            ]],
            "distances": [[0.2, 0.9]]
        }

        result = retrieval.retrieve_documents(
            "What is Python?",
            max_distance=0.5
        )

    assert len(result) == 1
    assert result[0]["text"] == "Python programming"