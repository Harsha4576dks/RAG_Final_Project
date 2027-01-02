from .retrieval import retrieve_documents
from .generation import prepare_context, generate_answer, validate_citations, rerank_documents, rewrite_query


def answer_question(question, chat_history = None):

    if not question or not question.strip():
        return {
            "status": "error",
            "answer": "please enter a question",
            "sources": []
        }

    try:
        standalone_question = rewrite_query(question, chat_history)
        print("\nRewritten Question:", standalone_question)

        documents = retrieve_documents(
            question,
            top_k=10,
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
                    "unused_sources": [],
                    "citation_details": []
                }
            }

        documents = rerank_documents(
            standalone_question,
            documents,
            top_k=5
        )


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
            "citation_check": citation_check,
            "rewritten_question": standalone_question
        }

    except Exception as error:
        print("RAG pipeline error: ", error)

        return {
            "status": "error",
            "answer": "something went wrong while processing your question.",
            "sources": []
        }


if __name__ == "__main__":

    chat_history = []

    while True:

        question = input("\nAsk a question (or type exit): ")
        if question.lower().strip() == "exit":
            break

        result = answer_question(question, chat_history)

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

        if "citation_check" in result:

            print("\nCITATION CHECK:")
            print(result["citation_check"])


        if result["status"] == "success":

            chat_history.append({
                "role": "user",
                "content": question
            })

            chat_history.append({
                "role": "assistant",
                "content": result["answer"]
            })