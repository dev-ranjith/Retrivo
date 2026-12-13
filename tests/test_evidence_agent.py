import pytest

from hashlib import sha256

from backend.agents.state import (
    EvidenceType,
    CaseStatus,
    create_initial_state,
)

from backend.agents.evidence_agent import (
    EvidenceAgent,
    EvidenceValidationError,
    EvidenceIntegrityError,
    EvidenceLimitError,
    IncompleteEvidenceError,
    create_evidence_record,
    create_user_statement_evidence,
    normalize_evidence_text,
    normalize_source_name,
    generate_evidence_fingerprint,
    generate_evidence_identity,
    validate_existing_evidence,
    validate_evidence_limits,
    validate_document_metadata,
    validate_document_text,
    deduplicate_evidence,
    get_evidence_summary,
    run_evidence_agent,
)

from backend.services.evidence_intake import (
    UploadedEvidence,
    prepare_case_with_evidence,
)


DESCRIPTION = "My refund is still pending."


# ============================================================
# FIXTURES
# ============================================================

@pytest.fixture
def agent():
    return EvidenceAgent()


@pytest.fixture
def document_evidence():

    state, result = prepare_case_with_evidence(
        DESCRIPTION,
        [
            UploadedEvidence(
                filename="receipt.txt",
                file_bytes=b"Refund pending USD 150.25",
            )
        ],
    )

    assert result.ready_for_analysis

    return result.evidence[1]


@pytest.fixture
def ordinary_evidence():

    return create_evidence_record(
        EvidenceType.CHAT_MESSAGE,
        "support_chat",
        "Refund is pending.",
    )


# ============================================================
# NORMALIZATION
# ============================================================

@pytest.mark.parametrize(
    "original,expected",
    [
        ("  Refund  pending  ", "Refund pending"),
        ("Refund\tpending", "Refund pending"),
        ("Refund\r\npending", "Refund\npending"),
        ("Refund\rpending", "Refund\npending"),
        ("Refund\x00pending", "Refundpending"),
        ("Refund\n\n\npending", "Refund\n\npending"),
        ("Cafe\u0301", "Caf\u00e9"),
    ],
)
def test_text_normalization(original, expected):

    assert normalize_evidence_text(original) == expected


@pytest.mark.parametrize(
    "value",
    [None, 123, [], {}, b"text"],
)
def test_invalid_text_type(value):

    with pytest.raises(EvidenceValidationError):

        normalize_evidence_text(value)


@pytest.mark.parametrize(
    "source",
    [
        "receipt.txt",
        "../../receipt.txt",
        "folder/receipt.txt",
        "C:\\Users\\admin\\receipt.txt",
    ],
)
def test_source_normalization(source):

    assert normalize_source_name(source) == "receipt.txt"


@pytest.mark.parametrize(
    "source",
    ["", " ", "/", None, 123],
)
def test_invalid_source(source):

    with pytest.raises(EvidenceValidationError):

        normalize_source_name(source)


# ============================================================
# ORDINARY EVIDENCE
# ============================================================

def test_user_statement():

    evidence = create_user_statement_evidence(
        DESCRIPTION
    )

    assert evidence.source_name == "user_statement"

    assert evidence.extracted_text == DESCRIPTION

    assert evidence.verified is False

    assert evidence.confidence == 0.0


@pytest.mark.parametrize(
    "text",
    ["", " ", "\n", "\t", "\x00"],
)
def test_empty_evidence(text):

    with pytest.raises(EvidenceValidationError):

        create_evidence_record(
            EvidenceType.OTHER,
            "statement",
            text,
        )


def test_invalid_evidence_type():

    with pytest.raises(EvidenceValidationError):

        create_evidence_record(
            "invalid_type",
            "statement",
            DESCRIPTION,
        )


# ============================================================
# DOCUMENT TEXT PRESERVATION
# ============================================================

@pytest.mark.parametrize(
    "text",
    [
        "Refund   USD   150.25",
        "Currency\tAmount\nUSD\t150.25",
        "Refund\r\nPending",
        "Refund\n\n\nPending",
        "  Refund pending  ",
        "Cafe\u0301",
        '{"amount": "150.25"}',
        "Refund: JPY 5000",
        "Refund: KWD 12.375",
    ],
)
def test_exact_document_text(
    document_evidence,
    text,
):

    record = document_evidence.model_copy(
        deep=True,
        update={"extracted_text": text},
    )

    validated = validate_existing_evidence(
        [record.model_dump(mode="json")]
    )

    assert validated[0].extracted_text == text

    assert validated[0].metadata == record.metadata


@pytest.mark.parametrize(
    "text",
    [
        "Refund\x00pending",
        "Refund\x7fpending",
        "Refund\x01pending",
        "Refund\ud800pending",
    ],
)
def test_invalid_document_text(text):

    with pytest.raises(EvidenceIntegrityError):

        validate_document_text(text)


@pytest.mark.parametrize(
    "text",
    ["", " ", "\n", "\t"],
)
def test_empty_document_text(text):

    with pytest.raises(EvidenceValidationError):

        validate_document_text(text)


# ============================================================
# MULTILINGUAL PRESERVATION
# ============================================================

@pytest.mark.parametrize(
    "text",
    [
        "Refund pending",
        "\u0baa\u0ba3\u0bae\u0bcd",
        "\u092d\u0941\u0917\u0924\u093e\u0928",
        "\u8fd4\u91d1",
        "\u9000\u6b3e",
        "\ud658\ubd88",
        "\u0627\u0633\u062a\u0631\u062f\u0627\u062f",
        "\u0412\u043e\u0437\u0432\u0440\u0430\u0442",
        "Remboursement",
        "R\u00fcckerstattung",
        "Reembolso",
        "Rimborso",
        "Terugbetaling",
        "Ho\u00e0n ti\u1ec1n",
    ],
)
def test_multilingual_document(
    document_evidence,
    text,
):

    record = document_evidence.model_copy(
        deep=True,
        update={"extracted_text": text},
    )

    validated = validate_existing_evidence(
        [record.model_dump(mode="json")]
    )

    assert validated[0].extracted_text == text


# ============================================================
# METADATA INTEGRITY
# ============================================================

def test_valid_document_metadata(document_evidence):

    validate_document_metadata(document_evidence)


@pytest.mark.parametrize(
    "file_hash",
    [
        None,
        "",
        "invalid",
        "a" * 63,
        "a" * 65,
        "z" * 64,
    ],
)
def test_invalid_document_hash(
    document_evidence,
    file_hash,
):

    record = document_evidence.model_copy(deep=True)

    record.metadata.file_hash = file_hash

    with pytest.raises(EvidenceIntegrityError):

        validate_document_metadata(record)


@pytest.mark.parametrize(
    "complete",
    [False, None],
)
def test_incomplete_document(
    document_evidence,
    complete,
):

    record = document_evidence.model_copy(deep=True)

    record.metadata.extraction_complete = complete

    with pytest.raises(IncompleteEvidenceError):

        validate_document_metadata(record)


def test_missing_original_filename(document_evidence):

    record = document_evidence.model_copy(deep=True)

    record.metadata.original_filename = None

    with pytest.raises(EvidenceIntegrityError):

        validate_document_metadata(record)


def test_source_identity_mismatch(document_evidence):

    record = document_evidence.model_copy(deep=True)

    record.metadata.original_filename = "different.txt"

    with pytest.raises(EvidenceIntegrityError):

        validate_document_metadata(record)


def test_unreadable_document(document_evidence):

    record = document_evidence.model_copy(deep=True)

    record.metadata.unreadable_sections = [
        "Refund amount"
    ]

    with pytest.raises(IncompleteEvidenceError):

        validate_document_metadata(record)


def test_metadata_preservation(document_evidence):

    record = document_evidence.model_copy(deep=True)

    record.metadata.warnings = [
        "Document authenticity not verified."
    ]

    record.metadata.uncertainties = [
        "Transaction jurisdiction unknown."
    ]

    original_metadata = record.metadata.model_dump()

    validated = validate_existing_evidence(
        [record.model_dump(mode="json")]
    )

    assert validated[0].metadata.model_dump() == (
        original_metadata
    )


# ============================================================
# UNTRUSTED ANALYSIS RESET
# ============================================================

def test_untrusted_findings_reset(document_evidence):

    record = document_evidence.model_copy(
        deep=True,
        update={
            "summary": "Unverified AI summary",
            "confidence": 0.99,
            "verified": True,
        },
    )

    validated = validate_existing_evidence(
        [record.model_dump(mode="json")]
    )

    evidence = validated[0]

    assert evidence.summary == ""

    assert evidence.extracted_facts == []

    assert evidence.confidence == 0.0

    assert evidence.verified is False

    assert evidence.metadata == record.metadata

    assert record.verified is True


# ============================================================
# EVIDENCE IDENTIFIERS
# ============================================================

def test_identifier_preservation(document_evidence):

    validated = validate_existing_evidence(
        [document_evidence.model_dump(mode="json")]
    )

    assert validated[0].evidence_id == (
        document_evidence.evidence_id
    )


def test_duplicate_identifier(document_evidence):

    record = document_evidence.model_dump(mode="json")

    with pytest.raises(EvidenceValidationError):

        validate_existing_evidence(
            [record, record]
        )


@pytest.mark.parametrize(
    "records",
    [None, {}, "invalid", 123],
)
def test_invalid_existing_evidence(records):

    with pytest.raises(EvidenceValidationError):

        validate_existing_evidence(records)


# ============================================================
# DOCUMENT-AWARE DEDUPLICATION
# ============================================================

def test_duplicate_ordinary_evidence():

    first = create_evidence_record(
        EvidenceType.OTHER,
        "statement",
        "Refund pending",
    )

    second = create_evidence_record(
        EvidenceType.OTHER,
        "statement",
        "Refund   pending",
    )

    records, removed = deduplicate_evidence(
        [first, second]
    )

    assert removed == 1

    assert len(records) == 1

    assert records[0].evidence_id == first.evidence_id


def test_duplicate_document(document_evidence):

    duplicate = document_evidence.model_copy(deep=True)

    records, removed = deduplicate_evidence(
        [document_evidence, duplicate]
    )

    assert removed == 1

    assert len(records) == 1


def test_different_document_hashes(document_evidence):

    second = document_evidence.model_copy(deep=True)

    second.metadata.file_hash = sha256(
        b"different original document"
    ).hexdigest()

    records, removed = deduplicate_evidence(
        [document_evidence, second]
    )

    assert removed == 0

    assert len(records) == 2


def test_different_exact_document_text(document_evidence):

    second = document_evidence.model_copy(
        deep=True,
        update={
            "extracted_text": "Refund   pending USD 150.25"
        },
    )

    records, removed = deduplicate_evidence(
        [document_evidence, second]
    )

    assert removed == 0

    assert len(records) == 2


def test_different_evidence_types(document_evidence):

    second = document_evidence.model_copy(
        deep=True,
        update={"evidence_type": EvidenceType.RECEIPT},
    )

    records, removed = deduplicate_evidence(
        [document_evidence, second]
    )

    assert removed == 0

    assert len(records) == 2


def test_document_identity(document_evidence):

    identity = generate_evidence_identity(
        document_evidence
    )

    assert identity[0] == "document"

    assert document_evidence.metadata.file_hash in identity


def test_ordinary_identity(ordinary_evidence):

    identity = generate_evidence_identity(
        ordinary_evidence
    )

    assert identity[0] == "text"


def test_normalized_fingerprint():

    assert generate_evidence_fingerprint(
        "Refund   pending"
    ) == generate_evidence_fingerprint(
        "Refund pending"
    )


# ============================================================
# RESOURCE LIMITS
# ============================================================

def test_maximum_document_text():

    assert validate_document_text(
        "A" * 50000
    ) == "A" * 50000


def test_document_text_limit():

    with pytest.raises(EvidenceLimitError):

        validate_document_text("A" * 50001)


def test_evidence_count_limit(ordinary_evidence):

    with pytest.raises(EvidenceLimitError):

        validate_evidence_limits(
            [ordinary_evidence] * 21
        )


def test_total_evidence_limit():

    records = [
        create_evidence_record(
            EvidenceType.OTHER,
            f"statement_{index}",
            "A" * 40000,
        )
        for index in range(3)
    ]

    with pytest.raises(EvidenceLimitError):

        validate_evidence_limits(records)


def test_exact_total_evidence_limit():

    records = [
        create_evidence_record(
            EvidenceType.OTHER,
            f"statement_{index}",
            "A" * 50000,
        )
        for index in range(2)
    ]

    validate_evidence_limits(records)


# ============================================================
# AGENT EXECUTION
# ============================================================

def test_agent_initial_execution(agent):

    state = create_initial_state(DESCRIPTION)

    update = agent.run(state)

    assert update["status"] == (
        CaseStatus.COLLECTING_EVIDENCE.value
    )

    assert len(update["evidence"]) == 1

    assert update["missing_information"] == []

    assert update["audit_log"]


def test_agent_preserves_document(agent):

    state, result = prepare_case_with_evidence(
        DESCRIPTION,
        [
            UploadedEvidence(
                filename="receipt.txt",
                file_bytes=b"Refund   USD   150.25",
            )
        ],
    )

    assert result.ready_for_analysis

    original = state["evidence"][1]

    update = agent.run(state)

    assert len(update["evidence"]) == 2

    processed = update["evidence"][1]

    assert processed["metadata"] == original["metadata"]

    assert processed["extracted_text"] == (
        original["extracted_text"]
    )

    assert processed["evidence_id"] == (
        original["evidence_id"]
    )

    assert processed["verified"] is False


def test_agent_incomplete_document(
    agent,
    document_evidence,
):

    state = create_initial_state(DESCRIPTION)

    record = document_evidence.model_copy(deep=True)

    record.metadata.extraction_complete = False

    state["evidence"] = [
        record.model_dump(mode="json")
    ]

    update = agent.run(state)

    assert update["status"] == (
        CaseStatus.NEEDS_INFORMATION.value
    )

    assert update["errors"]

    assert update["missing_information"]

    assert "evidence" not in update


def test_failed_intake_protection(agent):

    state, result = prepare_case_with_evidence(
        DESCRIPTION,
        [
            UploadedEvidence(
                filename="invalid.exe",
                file_bytes=b"invalid",
            )
        ],
    )

    assert not result.ready_for_analysis

    original_information = list(
        state["missing_information"]
    )

    update = agent.run(state)

    assert update["status"] == (
        CaseStatus.NEEDS_INFORMATION.value
    )

    assert update["missing_information"] == (
        original_information
    )

    assert "evidence" not in update


def test_blocked_state_without_information(agent):

    state = create_initial_state(DESCRIPTION)

    state["status"] = (
        CaseStatus.NEEDS_INFORMATION.value
    )

    state["missing_information"] = []

    update = agent.run(state)

    assert update["status"] == (
        CaseStatus.NEEDS_INFORMATION.value
    )

    assert update["missing_information"]


def test_agent_repeated_execution(agent):

    state = create_initial_state(DESCRIPTION)

    first = agent.run(state)

    state.update(first)

    second = agent.run(state)

    assert len(second["evidence"]) == 1

    assert second["evidence"][0]["evidence_id"] == (
        first["evidence"][0]["evidence_id"]
    )


# ============================================================
# INTERNATIONAL CONTEXT
# ============================================================

@pytest.mark.parametrize(
    "country,language,locale,timezone",
    [
        ("IN", "ta", "ta-IN", "Asia/Kolkata"),
        ("JP", "ja", "ja-JP", "Asia/Tokyo"),
        ("GB", "en", "en-GB", "Europe/London"),
        ("US", "en", "en-US", "America/New_York"),
        ("DE", "de", "de-DE", "Europe/Berlin"),
        ("AE", "ar", "ar-AE", "Asia/Dubai"),
        ("AU", "en", "en-AU", "Australia/Sydney"),
    ],
)
def test_global_context_preservation(
    agent,
    country,
    language,
    locale,
    timezone,
):

    state = create_initial_state(
        DESCRIPTION,
        preferred_response_language=language,
        consumer_country_code=country,
        locale=locale,
        user_timezone=timezone,
    )

    original_context = state[
        "international_context"
    ].copy()

    original_language = state[
        "language_context"
    ].copy()

    update = agent.run(state)

    state.update(update)

    assert state["international_context"] == (
        original_context
    )

    assert state["language_context"] == (
        original_language
    )

    assert state["approval_required"] is True

    assert state["store_user_documents"] is False


# ============================================================
# SUMMARY AND PUBLIC HANDLER
# ============================================================

def test_evidence_summary(
    ordinary_evidence,
    document_evidence,
):

    summary = get_evidence_summary(
        [ordinary_evidence, document_evidence]
    )

    assert summary["total_evidence"] == 2

    assert summary["verified_evidence"] == 0

    assert summary["unverified_evidence"] == 2

    assert summary["total_characters"] > 0


def test_public_agent_handler():

    state = create_initial_state(DESCRIPTION)

    update = run_evidence_agent(state)

    assert len(update["evidence"]) == 1

    assert update["status"] == (
        CaseStatus.COLLECTING_EVIDENCE.value
    )