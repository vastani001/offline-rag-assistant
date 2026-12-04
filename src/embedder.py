
import torch
import numpy as np
from sentence_transformers import SentenceTransformer


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print(f"Loading embedding model on {DEVICE}...")

embedding_model = SentenceTransformer(
    MODEL_NAME,
    device=DEVICE
)


def generate_embeddings(chunks):

    texts = [
        chunk["content"] for chunk in chunks
    ]

    embeddings = embedding_model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False
    )

    return np.asarray(embeddings, dtype=np.float32)


if __name__ == "__main__":

    test_chunks = [
        {"content": "Machine learning is a branch of artificial intelligence."}
    ]

    vectors = generate_embeddings(test_chunks)

    print("Embedding shape:", vectors.shape)
    print("Vector norm:", np.linalg.norm(vectors[0]))
