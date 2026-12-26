import numpy as np
import pytest

from app.embeddings import EmbeddingService


@pytest.fixture(scope="module")
def embedding_service():

    return EmbeddingService()


def test_embedding_dimensions(embedding_service):

    texts = [
        "Employee sickness absence policy",
        "Annual leave entitlement",
    ]

    embeddings = embedding_service.embed_texts(texts)

    assert embeddings.shape == (2, 384)


def test_normalized_embeddings(embedding_service):

    embeddings = embedding_service.embed_texts(
        ["Employee grievance procedure"]
    )

    magnitude = np.linalg.norm(embeddings[0])

    assert np.isclose(magnitude, 1.0, atol=1e-6)


def test_query_embedding(embedding_service):

    embedding = embedding_service.embed_query(
        "What is the probation policy?"
    )

    assert embedding.shape == (384,)


def test_empty_texts(embedding_service):

    embeddings = embedding_service.embed_texts([])

    assert embeddings.shape == (0, 384)


def test_empty_query(embedding_service):

    with pytest.raises(ValueError):

        embedding_service.embed_query(" ")