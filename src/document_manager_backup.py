
import hashlib
import json
from pathlib import Path

import faiss

from pdf_processor import extract_text_from_pdf
from chunker import create_chunks
from embedder import generate_embeddings


PROJECT_DIR = Path(__file__).resolve().parent.parent

DOCUMENT_DIR = PROJECT_DIR / "data" / "documents"
VECTOR_DIR = PROJECT_DIR / "data" / "vector_store"

INDEX_PATH = VECTOR_DIR / "document.index"
METADATA_PATH = VECTOR_DIR / "metadata.json"


def add_pdf_document(uploaded_file):

    DOCUMENT_DIR.mkdir(parents=True, exist_ok=True)
    VECTOR_DIR.mkdir(parents=True, exist_ok=True)

    file_content = uploaded_file.getvalue()

    # Identify the document by its actual content
    document_id = hashlib.sha256(file_content).hexdigest()

    filename = Path(uploaded_file.name).name
    file_path = DOCUMENT_DIR / filename

    with open(file_path, "wb") as file:
        file.write(file_content)

    print(f"Processing: {filename}")

    # Extract PDF text
    pages = extract_text_from_pdf(str(file_path))

    if not pages:
        raise ValueError("No readable text found in this PDF.")

    # Create chunks
    chunks = create_chunks(pages)

    if not chunks:
        raise ValueError("No text chunks could be created.")

    for chunk in chunks:
        chunk["source"] = filename
        chunk["document_id"] = document_id

    # Load existing metadata
    if INDEX_PATH.exists() and METADATA_PATH.exists():

        with open(METADATA_PATH, "r", encoding="utf-8") as file:
            old_metadata = json.load(file)

        # Remove old chunks for this same document.
        # Also remove matching legacy chunks created before
        # document fingerprints were introduced.
        new_contents = {chunk["content"] for chunk in chunks}

        metadata = [
            item for item in old_metadata
            if item.get("document_id") != document_id
            and not (
                "document_id" not in item
                and item.get("content") in new_contents
            )
        ]

    else:
        metadata = []

    # Add updated document chunks
    metadata.extend(chunks)

    # Rebuild the FAISS index
    embeddings = generate_embeddings(metadata)

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    faiss.write_index(index, str(INDEX_PATH))

    with open(METADATA_PATH, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4, ensure_ascii=False)

    return len(chunks)
