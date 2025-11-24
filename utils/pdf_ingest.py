import sys, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
    
import json
import os
import re
from tqdm import tqdm
from pypdf import PdfReader

from config.config import (
    PDF_PATH,
    CHUNKS_PATH,
    CHUNK_SIZE,
    CHUNK_OVERLAP
)

def extract_text_from_pdf(pdf_path: str) -> list[str]:
    """Extract text from each page of the PDF (returns list of strings)."""
    reader = PdfReader(pdf_path)
    pages = []

    print(f"\nExtracting pages from: {pdf_path}\n")

    for page in tqdm(reader.pages, desc="Extracting PDF pages"):
        try:
            text = page.extract_text() or ""
        except:
            text = ""
        pages.append(text)

    return pages

def clean_text(text: str) -> str:
    """Clean PDF text: normalize whitespace and remove unwanted characters."""
    if not text:
        return ""

    text = text.replace("\xa0", " ")            # NBSP → space
    text = re.sub(r"[^\x00-\x7F]+", " ", text)  # Non-ascii cleanup
    text = text.replace("\r", " ").replace("\n", " ")
    text = re.sub(r"\s{2,}", " ", text).strip()  # Collapse spaces
    return text


def chunk_text_by_words(text: str, chunk_words: int, overlap_words: int) -> list[str]:
    """Chunk text by word count with overlap."""
    if not text:
        return []

    words = text.split()
    chunks = []

    i = 0
    n = len(words)

    while i < n:
        chunk = " ".join(words[i:i + chunk_words])
        chunks.append(chunk)
        i += chunk_words - overlap_words

    return chunks

def create_chunks_from_pdf(pdf_path: str = PDF_PATH, output_path: str = CHUNKS_PATH):
    print(f"\nProcessing PDF: {pdf_path}")

    pages = extract_text_from_pdf(pdf_path)
    all_chunks = []

    for page_number, page_text in enumerate(pages, start=1):
        cleaned = clean_text(page_text)

        page_chunks = chunk_text_by_words(
            cleaned,
            chunk_words=CHUNK_SIZE,
            overlap_words=CHUNK_OVERLAP
        )

        for idx, chunk in enumerate(page_chunks):
            metadata = {
                "source": os.path.basename(pdf_path),
                "page": page_number,
                "chunk_index": idx,
                "text": chunk
            }
            all_chunks.append(metadata)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        for entry in all_chunks:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    print(f"\nSaved {len(all_chunks)} chunks → {output_path}")
    return all_chunks

if __name__ == "__main__":
    create_chunks_from_pdf()
