from app.citations import (
    extract_citations,
    validate_citations,
)


SOURCES = [
    {
        "source_id": "S1",
        "document": "grievance.pdf",
        "page": 5,
    },
    {
        "source_id": "S2",
        "document": "grievance.pdf",
        "page": 8,
    },
]


def test_extract_citations():

    answer = "Policy information [S1] and [S2]."

    assert extract_citations(answer) == [
        "S1",
        "S2",
    ]


def test_duplicate_citations():

    answer = "Policy [S1]. More information [S1]."

    assert extract_citations(answer) == ["S1"]


def test_valid_citations():

    result = validate_citations(
        "Policy information [S1].",
        SOURCES,
    )

    assert result.is_valid

    assert result.invalid_ids == []

    assert len(result.cited_sources) == 1


def test_invalid_citations():

    result = validate_citations(
        "Policy information [S1] and [S9].",
        SOURCES,
    )

    assert not result.is_valid

    assert result.invalid_ids == ["S9"]


def test_missing_citations():

    result = validate_citations(
        "Employees must follow the policy.",
        SOURCES,
    )

    assert not result.is_valid

    assert not result.has_citations


def test_citation_source_mapping():

    result = validate_citations(
        "Policy information [S2].",
        SOURCES,
    )

    assert result.cited_sources[0]["page"] == 8

    assert (
        result.cited_sources[0]["document"]
        == "grievance.pdf"
    )

    
def test_grouped_citations():

    answer = (
        "Policy information [S1, S2, S3]. "
        "Additional information [S2]."
    )

    assert extract_citations(answer) == [
        "S1",
        "S2",
        "S3",
    ]    