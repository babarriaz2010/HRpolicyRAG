from app.ingestion import load_pdfs


def test_pdf_ingestion():
    documents = load_pdfs()

    assert len(documents) > 0

    for document in documents:
        assert document.text.strip()
        assert document.source.endswith(".pdf")
        assert document.page >= 1


def test_all_documents_loaded():
    documents = load_pdfs()

    sources = {document.source for document in documents}

    assert len(sources) == 10