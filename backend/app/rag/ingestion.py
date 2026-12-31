import os
import chromadb
from dotenv import load_dotenv
from pypdf import PdfReader

from .google_embeddings import generate_google_embeddings

load_dotenv()

client = chromadb.PersistentClient(
    path="./chroma_db"
)

collection = client.get_or_create_collection(
    name="pdf_documents_google"
)

def extract_text(pdf_path):

    reader = PdfReader(pdf_path)
    pages = []

    for page_number, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        text = text.strip()

        if text:
            pages.append({
                "page_number": page_number + 1,
                "text": text
            })

    return pages


def create_chunks(pages):

    chunks = []
    chunk_size = 1000

    for page in pages:
        paragraphs = [
            p.strip()
            for p in page["text"].split("\n\n")
            if p.strip()
        ]

        current_chunk = ""

        for paragraph in paragraphs:
            if len(paragraph) > chunk_size:
                if current_chunk:
                    chunks.append({
                        "text": current_chunk,
                        "page_number": page["page_number"]
                    })
                    current_chunk = ""

                for start in range(0, len(paragraph), chunk_size):
                    piece = paragraph[start: start + chunk_size].strip()
                    if piece:
                        chunks.append({
                            "text": piece,
                            "page_number": page["page_number"]
                        })

                continue

            if len(current_chunk) + len(paragraph) <= chunk_size:
                current_chunk = (
                    current_chunk + "\n\n" + paragraph
                    if current_chunk else paragraph
                )
            else:
                chunks.append({
                    "text": current_chunk,
                    "page_number": page["page_number"]
                })

                current_chunk = paragraph

        if current_chunk:
            chunks.append({
                "text": current_chunk,
                "page_number": page["page_number"]
            })

    return chunks


def generate_embeddings(chunks):
    texts = [chunk["text"] for chunk in chunks]
    batch_size = 100
    all_embeddings = []

    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        print(f"Processing batch starting at chunk {start}")
        embeddings = generate_google_embeddings(
            batch,
            task_type="RETRIEVAL_DOCUMENT",
        )
        all_embeddings.extend(embeddings)

    return all_embeddings


def store_chunks(chunks, embeddings, source):

    collection.delete( where={"source": source})
    ids = []
    documents = []
    metadatas = []

    for index, chunk in enumerate(chunks):
        ids.append(f"{source}_chunk_{index}")
        documents.append(chunk["text"])

        metadatas.append({
            "source": source,
            "page_number": chunk["page_number"],
            "chunk_number": index
        })

    collection.upsert(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas
    )

    print(f"Successfully indexed {source}")



def ingest_all_pdfs():

    folder_path = "documents"
    for filename in os.listdir(folder_path):
        if filename.lower().endswith(".pdf"):

            pdf_path = os.path.join(
                folder_path,
                filename
            )

            print("\nProcessing:", filename)

            pages = extract_text(pdf_path)
            if not pages:
                print("No extractable text:", filename)
                continue

            chunks = create_chunks(pages)
            if not chunks:
                print("No chunks created:", filename)
                continue

            embeddings = generate_embeddings(chunks)
            
            store_chunks(
                chunks,
                embeddings,
                filename
            )

def ingest_pdf(pdf_path):

    pages = extract_text(pdf_path)
    if not pages:
        raise ValueError("No extractable text found in PDF")

    chunks = create_chunks(pages)
    if not chunks:
        raise ValueError("No chunks were created")

    embeddings = generate_embeddings(chunks)
    source = os.path.basename(pdf_path)
    store_chunks(chunks, embeddings, source)

    return {
        "filename": source,
        "total_pages": len(pages),
        "total_chunks": len(chunks)
    }

if __name__ == "__main__":
    ingest_all_pdfs()