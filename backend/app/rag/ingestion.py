import os
import re
import chromadb
from pathlib import Path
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
        text = text.replace("\r\n", "\n")
        text = re.sub(r"(?<=\w)-\n(?=\w)", "", text)
        text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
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
    chunk_overlap = 150

    for page in pages:
        text = page["text"]
        start = 0

        while start < len(text):
            end = min(
                start + chunk_size,
                len(text)
            )

            if end < len(text):
                 boundary = max(
                    text.rfind(". ", start, end),
                    text.rfind("? ", start, end),
                    text.rfind("! ", start, end),
                    text.rfind("\n", start, end)
                )

                 if boundary > start + chunk_size * 0.7:
                     end = boundary + 1

            chunk_text = text[start:end].strip()

            if chunk_text:
                chunks.append({
                    "text": chunk_text,
                    "page_number": page["page_number"]
                })

            if end >= len(text):
                break

            next_start = end - chunk_overlap

            start = max(next_start, start + 1)

    return chunks


def generate_embeddings(chunks):

    if not chunks:
        return []
    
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

        if len(embeddings) != len(batch):
            raise ValueError("Embedding count does not match chunk count")
        all_embeddings.extend(embeddings)

    return all_embeddings


def store_chunks(chunks, embeddings, source):

    if not chunks:
        raise ValueError("No chunks available")

    if len(chunks) != len(embeddings):
        raise ValueError("Chunks and embeddings count mismatch")
    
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

    collection.delete(
        where={
            "source": source
        }
    )

    collection.upsert(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas
    )

    print(f"Successfully indexed {source}")
    print(f"Total chunks: {len(chunks)}")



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