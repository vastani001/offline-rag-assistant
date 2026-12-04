
import hashlib
import json
from pathlib import Path
from collections import defaultdict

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
    filename = Path(uploaded_file.name).name

    # Identify the exact PDF using its content hash.
    document_id = hashlib.sha256(file_content).hexdigest()

    file_path = DOCUMENT_DIR / filename

    with open(file_path, "wb") as file:
        file.write(file_content)

    print(f"Processing: {filename}")

    # Extract PDF text.
    pages = extract_text_from_pdf(str(file_path))

    if not pages:
        raise ValueError("No readable text found in this PDF.")

    # Create document chunks.
    chunks = create_chunks(pages)

    if not chunks:
        raise ValueError("No text chunks could be created.")

    for chunk in chunks:
        chunk["source"] = filename
        chunk["document_id"] = document_id

    # Load existing metadata.
    if INDEX_PATH.exists() and METADATA_PATH.exists():
        with open(METADATA_PATH, "r", encoding="utf-8") as file:
            old_metadata = json.load(file)
    else:
        old_metadata = []

    # Group old records without document IDs by source.
    legacy_groups = defaultdict(list)

    for item in old_metadata:
        if "document_id" not in item:
            legacy_groups[item.get("source", "Unknown")].append(item)

    # Compare unique chunk contents to handle repeated legacy chunks.
    new_contents = {
        chunk["content"] for chunk in chunks
    }

    legacy_sources_to_remove = {
        source
        for source, items in legacy_groups.items()
        if {
            item.get("content", "") for item in items
        } == new_contents
    }

    # Remove previous versions by document ID, filename,
    # or a complete legacy content match.
    metadata = [
        item for item in old_metadata
        if item.get("document_id") != document_id
        and item.get("source") != filename
        and item.get("source") not in legacy_sources_to_remove
    ]

    # Add the newly processed chunks.
    metadata.extend(chunks)

    # Rebuild the complete FAISS index.
    embeddings = generate_embeddings(metadata)

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    # Save the updated index and metadata.
    faiss.write_index(index, str(INDEX_PATH))

    with open(METADATA_PATH, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4, ensure_ascii=False)

    print("Document database updated successfully!")

    return len(chunks)
