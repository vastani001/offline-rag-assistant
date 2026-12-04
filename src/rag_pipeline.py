
from embedder import generate_embeddings
from vector_store import load_vector_database
from llm import LocalLLM


class RAGAssistant:
    def __init__(self):
        print("Loading document database...")
        self.index, self.metadata = load_vector_database()

        print("Loading local language model...")
        self.llm = LocalLLM()

        # Normalized embeddings use cosine similarity with IndexFlatIP.
        self.similarity_threshold = 0.15

        print("\nRAG Assistant is ready!")

    def ask(self, question, top_k=3):
        if not question.strip():
            return "Please enter a question.", []

        query_embedding = generate_embeddings([
            {"content": question}
        ])

        search_k = min(top_k, self.index.ntotal)

        if search_k == 0:
            return "No documents are available.", []

        scores, indices = self.index.search(
            query_embedding,
            search_k
        )

        retrieved_chunks = []
        sources = []

        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.metadata):
                continue

            # Filter low-relevance results.
            if float(score) < self.similarity_threshold:
                continue

            chunk = self.metadata[idx]

            retrieved_chunks.append(chunk["content"])

            source = {
                "file": chunk["source"],
                "page": chunk["page"]
            }

            if source not in sources:
                sources.append(source)

        if not retrieved_chunks:
            return (
                "I could not find sufficiently relevant information "
                "in the uploaded documents.",
                []
            )

        context = "\n\n".join(retrieved_chunks)

        answer = self.llm.generate(
            question=question,
            context=context
        )

        return answer, sources


if __name__ == "__main__":
    assistant = RAGAssistant()

    print("\n--- Offline RAG Assistant ---")
    print("Type 'exit' to quit.")

    while True:
        question = input("\nAsk a question: ").strip()

        if question.lower() == "exit":
            print("Goodbye!")
            break

        if not question:
            continue

        answer, sources = assistant.ask(question)

        print("\nAI Answer:")
        print(answer)

        print("\nSources:")
        for source in sources:
            print(f"- {source['file']} | Page {source['page']}")
