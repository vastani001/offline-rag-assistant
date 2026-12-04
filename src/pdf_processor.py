
import pymupdf


def extract_text_from_pdf(pdf_path):

    pages = []

    with pymupdf.open(pdf_path) as pdf:

        for page_number, page in enumerate(pdf, start=1):

            text = page.get_text("text").strip()

            if text:
                pages.append({
                    "source": pdf_path,
                    "page": page_number,
                    "content": text
                })

    return pages


if __name__ == "__main__":

    from pathlib import Path

    project_dir = Path(__file__).resolve().parent.parent
    pdf_path = project_dir / "data" / "documents" / "sample.pdf"

    extracted_pages = extract_text_from_pdf(str(pdf_path))

    print("\nPDF extraction successful!")
    print("Total pages extracted:", len(extracted_pages))

    for page in extracted_pages:
        print(f"\n--- Page {page['page']} ---")
        print(page["content"])
