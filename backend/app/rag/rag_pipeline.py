from .retrieval import retrieve_documents
from .generation import prepare_context, generate_answer, validate_citations


def answer_question(question):

    if not question or not question.strip():
        return {
            "status": "error",
            "answer": "please enter a question",
            "sources": []
        }

    try:
        documents = retrieve_documents(
            question,
            top_k=5,
            max_distance=None
        )

        if not documents:
            return {
                "status": "success",
                "answer": "I couldn't find relevant information in the uploaded documents.",
                "sources": [],
                "citation_check": {
                    "valid_sources": [],
                    "invalid_sources": [],
                    "unused_sources": []
                }
            }

        context = prepare_context(documents)
        answer  = generate_answer(question, context)
        citation_check = validate_citations(
            answer, documents
        )

        sources = []

        for index, document in enumerate(documents, start=1):
            sources.append({
                "citation": f"S{index}",
                "chunk_id": document["id"],
                "source": document["source"],
                "page_number": document["page_number"],
                "text": document["text"],
                "distance": document["distance"]
            })


        return {
            "status": "success",
            "answer": answer,
            "sources": sources,
            "citation_check": citation_check
        }

    except Exception as error:
        print("RAG pipeline error: ", error)

        return {
            "status": "error",
            "answer": "something went wrong while processing your question.",
            "sources": []
        }


if __name__ == "__main__":

    while True:
        question = input("\nAsk a question (or type exit:)")
        if question.lower() == "exit":
            break

        result = answer_question(question)

        print("\nSTATUS:")
        print(result["status"])
        print("\nANSWER:")
        print(result["answer"])
        print("\nSOURCES:")

        for source in result["sources"]:
            print("\nCitation:", source["citation"])
            print("File:", source["source"])
            print("Page:", source["page_number"])
            print("Distance:", source["distance"])
            print("Content:", source["text"])

        if "citation_check" in result:

            print("\nCITATION CHECK:")
            print(result["citation_check"])