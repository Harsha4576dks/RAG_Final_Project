import sys
import chromadb

from dotenv import load_dotenv

from .google_embeddings import generate_google_embeddings

load_dotenv()

client = chromadb.PersistentClient(
    path="./chroma_db"
)

collection = client.get_or_create_collection(
    name = "pdf_documents_google"
)

def generate_query_embedding(question):
    embeddings = generate_google_embeddings(
        [question],
        task_type="RETRIEVAL_QUERY",
    )
    if not embeddings:
        raise ValueError(
            "Failed to generate query embedding"
        )

    return embeddings[0]


def retrieve_documents(question, top_k=5, source=None, max_distance=None):

    if not question or not question.strip():
        return []

    if top_k < 1:
        raise ValueError("top_k must be greater than zero")

    total_chunks = collection.count()
    if total_chunks == 0:
        return []

    query_embedding = generate_query_embedding(question)

    search_options = {
        "query_embeddings": [query_embedding],
        "n_results": min(top_k, total_chunks),
        "include": ["documents", "metadatas", "distances"]
    }

    if source:
        search_options["where"] = {
            "source": source
            }

    results = collection.query(**search_options)

    retrieved_chunks = []

    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]
    ids = results["ids"][0]

    for chunk_id, document, metadata, distance in zip(
         ids,
         documents,
         metadatas,
         distances
    ):

        if max_distance is not None and distance > max_distance:
           continue

        retrieved_chunks.append({
    "id": chunk_id,
    "text": document,
    "source": metadata["source"],
    "page_number": metadata["page_number"],
    "distance": distance
})

    return retrieved_chunks


def check_indexed_documents():

    results = collection.get(
        include=["metadatas"]
    )

    sources = {}

    for metadata in results["metadatas"]:

        filename = metadata["source"]

        sources[filename] = sources.get(filename, 0) + 1

    print("\n========== INDEXED DOCUMENTS ==========")

    print("Total chunks:", collection.count())

    for filename, count in sources.items():
        print(f"{filename}: {count} chunks")

    print("=======================================")



if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")

    check_indexed_documents()

    results = retrieve_documents(
        question="What react how does this work?",
        top_k=5
    )

    if not results:
        if collection.count() == 0:
            print("No documents are indexed. Run ingestion.py first.")
        else:
            print("No relevant documents found for source:", "python.pdf")

    for result in results:
        print("\nSource:", result["source"])
        print("Page:", result["page_number"])
        print("Distance:", result["distance"])
        print("Content:", result["text"])