
import json
from pathlib import Path

import faiss
import numpy as np

from embedder import generate_embeddings


PROJECT_DIR = Path(__file__).resolve().parent.parent
VECTOR_DIR = PROJECT_DIR / "data" / "vector_store"

INDEX_PATH = VECTOR_DIR / "document.index"
METADATA_PATH = VECTOR_DIR / "metadata.json"


def create_vector_database(chunks):

    VECTOR_DIR.mkdir(parents=True, exist_ok=True)

    if INDEX_PATH.exists() and METADATA_PATH.exists():
        index, metadata = load_vector_database()
    else:
        index = None
        metadata = []

    embeddings = generate_embeddings(chunks)

    if index is None:
        dimension = embeddings.shape[1]
        index = faiss.IndexFlatIP(dimension)

    index.add(embeddings)

    metadata.extend(chunks)

    faiss.write_index(index, str(INDEX_PATH))

    with open(METADATA_PATH, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4, ensure_ascii=False)

    print("Documents added to vector database successfully!")


def load_vector_database():

    index = faiss.read_index(str(INDEX_PATH))

    with open(METADATA_PATH, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    return index, metadata


def search_documents(query, index, metadata, top_k=3):

    query_embedding = generate_embeddings(
        [{"content": query}]
    )

    scores, indices = index.search(query_embedding, top_k)

    results = []

    for score, idx in zip(scores[0], indices[0]):

        if idx < 0:
            continue

        results.append({
            "score": float(score),
            "document": metadata[idx]
        })

    return results
