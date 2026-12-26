from unittest.mock import Mock

from app.guardrails import AnswerGuardrail


def test_supported_answer():

    llm = Mock()

    llm.generate.return_value = """
    {
        "supported": true,
        "reason": "Supported by the policy",
        "unsupported_claims": []
    }
    """

    guardrail = AnswerGuardrail(llm)

    result = guardrail.validate(
        question="Test question",
        answer="Supported answer [S1]",
        chunks=[],
    )

    assert result.supported is True


def test_unsupported_answer():

    llm = Mock()

    llm.generate.return_value = """
    {
        "supported": false,
        "reason": "Invented deadline",
        "unsupported_claims": ["Two-hour deadline"]
    }
    """

    guardrail = AnswerGuardrail(llm)

    result = guardrail.validate(
        question="Test question",
        answer="Unsupported answer [S1]",
        chunks=[],
    )

    assert result.supported is False

    assert len(result.unsupported_claims) == 1


def test_invalid_verification_response():

    llm = Mock()

    llm.generate.return_value = "Invalid JSON"

    guardrail = AnswerGuardrail(llm)

    result = guardrail.validate(
        question="Test question",
        answer="Test answer",
        chunks=[],
    )

    assert result.supported is False


def test_verification_api_failure():

    llm = Mock()

    llm.generate.side_effect = RuntimeError(
        "API unavailable"
    )

    guardrail = AnswerGuardrail(llm)

    result = guardrail.validate(
        question="Test question",
        answer="Test answer",
        chunks=[],
    )

    assert result.supported is False


def test_invalid_boolean_type():

    llm = Mock()

    llm.generate.return_value = """
    {
        "supported": "true",
        "reason": "Invalid type",
        "unsupported_claims": []
    }
    """

    guardrail = AnswerGuardrail(llm)

    result = guardrail.validate(
        question="Test question",
        answer="Test answer",
        chunks=[],
    )

    assert result.supported is False