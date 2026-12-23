import os
import chromadb
from dotenv import load_dotenv
from pypdf import PdfReader
from openai import OpenAI

load_dotenv()

openai_client = OpenAI(
        api_key=os.getenv("OPENROUTER_API_KEY"),
        base_url="https://openrouter.ai/api/v1"
    )

client = chromadb.PersistentClient(
    path="./chroma_db"
)

collection = client.get_or_create_collection(
    name="pdf_documents"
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
