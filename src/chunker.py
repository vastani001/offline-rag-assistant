
def create_chunks(pages, chunk_size=500, overlap=50):
    """
    Divide extracted PDF text into overlapping chunks.
    Preserve source and page information.
    """

    if chunk_size <= 0:
        raise ValueError("Chunk size must be positive.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("Overlap must be between 0 and chunk_size.")

    chunks = []

    for page_data in pages:

        words = page_data["content"].split()

        start = 0

        while start < len(words):

            end = start + chunk_size

            chunk_text = " ".join(words[start:end])

            chunks.append({
                "source": page_data["source"],
                "page": page_data["page"],
                "content": chunk_text
            })

            start += chunk_size - overlap

    return chunks


if __name__ == "__main__":

    from pdf_processor import extract_pdf

    pages = extract_pdf("data/documents/sample.pdf")

    chunks = create_chunks(
        pages,
        chunk_size=500,
        overlap=50
    )

    print("\nChunking successful!")
    print("Total chunks:", len(chunks))

    for index, chunk in enumerate(chunks[:3], start=1):

        print(f"\n--- Chunk {index} ---")
        print("Source:", chunk["source"])
        print("Page:", chunk["page"])
        print("Content:", chunk["content"][:300])
