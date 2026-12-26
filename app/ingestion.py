from pathlib import Path
from dataclasses import dataclass
import pymupdf


BASE_DIR = Path(__file__).resolve().parents[1]
PDF_DIR = BASE_DIR / "data" / "pdfs"


@dataclass
class PageDocument:
    text: str
    source: str
    page: int


def load_pdf(file_path: Path) -> list[PageDocument]:
    documents = []

    with pymupdf.open(file_path) as pdf:
        for page_number, page in enumerate(pdf, start=1):

            text = page.get_text("text", sort=True).strip()

            if not text:
                continue

            documents.append(
                PageDocument(
                    text=text,
                    source=file_path.name,
                    page=page_number
                )
            )

    return documents


def load_pdfs(directory: Path = PDF_DIR) -> list[PageDocument]:
    documents = []

    pdf_files = sorted(directory.glob("*.pdf"))

    if not pdf_files:
        raise FileNotFoundError("No PDF files found")

    for file_path in pdf_files:

        pages = load_pdf(file_path)
        documents.extend(pages)

        print(f"Loaded: {file_path.name} | Text pages: {len(pages)}")

    return documents


if __name__ == "__main__":

    documents = load_pdfs()

    print(f"\nTotal extracted pages: {len(documents)}")

    if documents:
        print("\nSample document:")
        print("Source:", documents[0].source)
        print("Page:", documents[0].page)
        print("Text:", documents[0].text[:500])