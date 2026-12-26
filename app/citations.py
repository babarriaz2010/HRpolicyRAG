import re

from dataclasses import dataclass


CITATION_PATTERN = re.compile(
    r"\[(S\d+(?:\s*,\s*S\d+)*)\]"
)



@dataclass
class CitationValidationResult:

    is_valid: bool
    cited_ids: list[str]
    invalid_ids: list[str]
    cited_sources: list[dict]
    has_citations: bool


def extract_citations(answer: str) -> list[str]:

    groups = CITATION_PATTERN.findall(answer)

    citations = [
        source_id
        for group in groups
        for source_id in re.findall(r"S\d+", group)
    ]

    return list(dict.fromkeys(citations))


def validate_citations(
    answer: str,
    sources: list[dict],
) -> CitationValidationResult:

    cited_ids = extract_citations(answer)

    source_map = {
        source["source_id"]: source
        for source in sources
    }

    invalid_ids = [
        citation_id
        for citation_id in cited_ids
        if citation_id not in source_map
    ]

    cited_sources = [
        source_map[citation_id]
        for citation_id in cited_ids
        if citation_id in source_map
    ]

    has_citations = bool(cited_ids)

    is_valid = (
        has_citations
        and not invalid_ids
    )

    return CitationValidationResult(
        is_valid=is_valid,
        cited_ids=cited_ids,
        invalid_ids=invalid_ids,
        cited_sources=cited_sources,
        has_citations=has_citations,
    )


if __name__ == "__main__":

    sources = [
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

    answer = (
        "Employees may raise a grievance [S1]. "
        "Additional requirements are described [S2]. "
        "Another claim references [S9]."
    )

    result = validate_citations(
        answer=answer,
        sources=sources,
    )

    print("Answer:", answer)

    print("\nValidation passed:", result.is_valid)

    print("Detected citations:", result.cited_ids)

    print("Invalid citations:", result.invalid_ids)

    print("Valid sources:", result.cited_sources)