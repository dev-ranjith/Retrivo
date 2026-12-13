
import json
import operator

from datetime import datetime
from decimal import Decimal
from typing import get_type_hints

import pytest

from pydantic import ValidationError

from backend.core.config import settings

from backend.agents.state import (
    ActionStatus,
    ActionType,
    AgentError,
    AgentEvent,
    AgentName,
    AgentState,
    ApprovalRecord,
    ApprovalStatus,
    CaseAnalysis,
    CaseFact,
    CaseStatus,
    CaseType,
    ComplaintDraft,
    DatePrecision,
    DocumentMetadata,
    EvidenceRecord,
    EvidenceType,
    ExecutionRecord,
    ExtractionMethod,
    FinancialDetails,
    FollowUpRecord,
    InformationSource,
    InternationalContext,
    InternationalDate,
    LanguageContext,
    MonetaryAmount,
    RecoveryAction,
    RecoveryPlan,
    TimelineEvent,
    create_initial_state,
    generate_id,
    normalize_country_code,
    normalize_currency_code,
    utc_now,
)


SAMPLE_CASE = (
    "I paid INR 3000 for an online order. "
    "The order was cancelled, but I received "
    "only INR 1000 as a refund."
)


# ============================================================
# EXISTING STATE REGRESSION TESTS
# ============================================================

def test_initial_state_creation():
    state = create_initial_state(SAMPLE_CASE)

    assert state["case_id"].startswith("case_")
    assert state["case_type"] == CaseType.UNKNOWN.value
    assert state["status"] == CaseStatus.CREATED.value
    assert state["user_description"] == SAMPLE_CASE


def test_unique_case_identifiers():
    first = create_initial_state(SAMPLE_CASE)
    second = create_initial_state(SAMPLE_CASE)

    assert first["case_id"] != second["case_id"]


def test_custom_case_identifier():
    state = create_initial_state(
        SAMPLE_CASE,
        case_id="case_test_001",
    )

    assert state["case_id"] == "case_test_001"


def test_empty_description():
    with pytest.raises(ValueError):
        create_initial_state("   ")


def test_invalid_description_type():
    with pytest.raises(TypeError):
        create_initial_state(12345)


def test_description_length_limit():
    with pytest.raises(ValueError):
        create_initial_state("a" * 20001)


def test_invalid_case_identifier():
    with pytest.raises(ValueError):
        create_initial_state(
            SAMPLE_CASE,
            case_id=" ",
        )

    with pytest.raises(TypeError):
        create_initial_state(
            SAMPLE_CASE,
            case_id=123,
        )


def test_privacy_defaults():
    state = create_initial_state(SAMPLE_CASE)

    assert state["store_user_documents"] is False
    assert state["approval_required"] is True


def test_workflow_control_defaults():
    state = create_initial_state(SAMPLE_CASE)

    assert state["step_count"] == 0
    assert state["max_steps"] == settings.max_agent_steps
    assert state["current_agent"] == AgentName.SYSTEM.value
    assert state["next_agent"] == AgentName.EVIDENCE.value


def test_initial_audit_log():
    state = create_initial_state(SAMPLE_CASE)

    assert len(state["audit_log"]) == 1

    event = state["audit_log"][0]

    assert event["agent"] == AgentName.SYSTEM.value
    assert event["event_type"] == "case_created"
    assert event["event_id"].startswith("log_")


def test_utc_timestamps():
    state = create_initial_state(SAMPLE_CASE)

    timestamp = datetime.fromisoformat(
        state["created_at"]
    )

    assert timestamp.utcoffset().total_seconds() == 0
    assert state["created_at"] == state["updated_at"]
    assert state["completed_at"] is None


def test_independent_state_memory():
    first = create_initial_state(SAMPLE_CASE)
    second = create_initial_state(SAMPLE_CASE)

    first["evidence"].append(
        {"test": "sample evidence"}
    )

    first["missing_information"].append(
        "Order reference"
    )

    assert second["evidence"] == []
    assert second["missing_information"] == []


def test_evidence_record_creation():
    evidence = EvidenceRecord(
        evidence_type=EvidenceType.RECEIPT,
        source_name="sample_receipt.pdf",
        extracted_text="Amount paid: INR 3000",
        confidence=0.95,
    )

    assert evidence.evidence_id.startswith("ev_")
    assert evidence.evidence_type == EvidenceType.RECEIPT
    assert evidence.confidence == 0.95
    assert evidence.verified is False


def test_invalid_evidence_confidence():
    for confidence in (-0.1, 1.5):
        with pytest.raises(ValidationError):
            EvidenceRecord(
                evidence_type=EvidenceType.RECEIPT,
                source_name="receipt.pdf",
                confidence=confidence,
            )


def test_evidence_text_length_limit():
    with pytest.raises(ValidationError):
        EvidenceRecord(
            evidence_type=EvidenceType.EMAIL,
            source_name="email.txt",
            extracted_text="a" * 50001,
        )


def test_timeline_event():
    event = TimelineEvent(
        event_date="2026-12-01",
        description="Customer paid INR 3000.",
        evidence_ids=["ev_sample_001"],
        confidence=0.95,
    )

    assert event.event_id.startswith("evt_")
    assert event.event_date == "2026-12-01"
    assert event.evidence_ids == ["ev_sample_001"]


def test_financial_calculation():
    financial = FinancialDetails(
        currency="INR",
        minor_unit_exponent=2,
        amount_paid_minor=300000,
        amount_refunded_minor=100000,
    )

    assert financial.pending_amount_minor == 200000
    assert financial.pending_amount_major == Decimal("2000.00")


def test_missing_financial_information():
    financial = FinancialDetails(
        amount_paid_minor=300000,
    )

    assert financial.pending_amount_minor is None


def test_negative_financial_amount():
    with pytest.raises(ValidationError):
        FinancialDetails(
            amount_paid_minor=-1000,
        )


def test_refund_exceeding_payment():
    financial = FinancialDetails(
        currency="USD",
        minor_unit_exponent=2,
        amount_paid_minor=100000,
        amount_refunded_minor=150000,
    )

    assert financial.pending_amount_minor == 0
    assert financial.refund_exceeds_payment is True


def test_case_analysis_model():
    analysis = CaseAnalysis(
        case_type=CaseType.REFUND_PENDING,
        merchant_name="Sample Merchant",
        issue_summary="Partial refund received.",
        financial_details=FinancialDetails(
            currency="INR",
            minor_unit_exponent=2,
            amount_paid_minor=300000,
            amount_refunded_minor=100000,
        ),
        confidence=0.90,
    )

    assert analysis.case_type == CaseType.REFUND_PENDING
    assert analysis.financial_details.pending_amount_minor == 200000


def test_recovery_action_defaults():
    action = RecoveryAction(
        action_type=ActionType.REQUEST_REFUND,
        title="Request remaining refund",
    )

    assert action.action_id.startswith("act_")
    assert action.status == ActionStatus.PENDING
    assert action.requires_approval is True


def test_recovery_plan():
    action = RecoveryAction(
        action_type=ActionType.REQUEST_REFUND,
        title="Request pending refund",
    )

    plan = RecoveryPlan(
        objective="Recover remaining payment",
        strategy="Contact merchant with evidence.",
        actions=[action],
    )

    assert plan.plan_id.startswith("plan_")
    assert len(plan.actions) == 1
    assert plan.actions[0].action_id == action.action_id


def test_complaint_draft():
    draft = ComplaintDraft(
        action_id="act_sample_001",
        recipient="support@example.com",
        subject="Pending refund request",
        body="Please process the remaining refund.",
    )

    assert draft.draft_id.startswith("draft_")
    assert draft.version == 1
    assert draft.action_id == "act_sample_001"


def test_human_approval_defaults():
    approval = ApprovalRecord(
        action_id="act_sample_001",
        draft_id="draft_sample_001",
        draft_version=1,
    )

    assert approval.approval_id.startswith("apr_")
    assert approval.status == ApprovalStatus.PENDING
    assert approval.decided_at is None


def test_execution_record():
    execution = ExecutionRecord(
        action_id="act_sample_001",
    )

    assert execution.execution_id.startswith("exec_")
    assert execution.status == ActionStatus.PENDING
    assert execution.executed_at is None


def test_followup_record():
    followup = FollowUpRecord(
        action_id="act_sample_001",
        reason="Merchant has not responded.",
    )

    assert followup.followup_id.startswith("fu_")
    assert followup.completed is False
    assert followup.response_summary is None


def test_agent_error_record():
    error = AgentError(
        agent=AgentName.EVIDENCE,
        error_code="DOCUMENT_PARSE_FAILED",
        message="Unable to parse sample document.",
    )

    assert error.agent == AgentName.EVIDENCE
    assert error.recoverable is True
    assert error.error_code == "DOCUMENT_PARSE_FAILED"


def test_unknown_field_protection():
    with pytest.raises(ValidationError):
        FinancialDetails(
            currency="INR",
            unexpected_field="invalid",
        )


def test_assignment_validation():
    financial = FinancialDetails(
        amount_paid_minor=300000,
    )

    with pytest.raises(ValidationError):
        financial.amount_paid_minor = -500


def test_audit_log_reducer():
    annotations = get_type_hints(
        AgentState,
        include_extras=True,
    )

    reducer = annotations["audit_log"].__metadata__[0]

    first = [{"event_type": "case_created"}]
    second = [{"event_type": "evidence_processed"}]

    assert reducer is operator.add
    assert reducer(first, second) == first + second


def test_error_log_reducer():
    annotations = get_type_hints(
        AgentState,
        include_extras=True,
    )

    reducer = annotations["errors"].__metadata__[0]

    first = [{"error_code": "ERROR_001"}]
    second = [{"error_code": "ERROR_002"}]

    assert reducer is operator.add
    assert len(reducer(first, second)) == 2


def test_json_serialization():
    state = create_initial_state(SAMPLE_CASE)

    evidence = EvidenceRecord(
        evidence_type=EvidenceType.RECEIPT,
        source_name="sample_receipt.pdf",
    )

    state["evidence"].append(
        evidence.model_dump(mode="json")
    )

    assert json.loads(json.dumps(state)) == state


def test_identifier_generation():
    first = generate_id("test")
    second = generate_id("test")

    assert first.startswith("test_")
    assert first != second


def test_utc_utility():
    timestamp = datetime.fromisoformat(utc_now())

    assert timestamp.utcoffset().total_seconds() == 0


def test_agent_state_integration_report():
    state = create_initial_state(SAMPLE_CASE)

    evidence = EvidenceRecord(
        evidence_type=EvidenceType.RECEIPT,
        source_name="synthetic_receipt.pdf",
        extracted_text="Paid INR 3000",
        confidence=0.95,
    )

    financial = FinancialDetails(
        currency="INR",
        minor_unit_exponent=2,
        amount_paid_minor=300000,
        amount_refunded_minor=100000,
    )

    analysis = CaseAnalysis(
        case_type=CaseType.REFUND_PENDING,
        merchant_name="Sample Merchant",
        issue_summary="Partial refund received.",
        financial_details=financial,
        evidence_ids=[evidence.evidence_id],
        confidence=0.90,
    )

    action = RecoveryAction(
        action_type=ActionType.REQUEST_REFUND,
        title="Recover remaining refund",
        evidence_ids=[evidence.evidence_id],
    )

    plan = RecoveryPlan(
        objective="Recover remaining payment",
        actions=[action],
    )

    draft = ComplaintDraft(
        action_id=action.action_id,
        subject="Pending refund",
        body="Please process the remaining refund.",
        evidence_ids=[evidence.evidence_id],
    )

    approval = ApprovalRecord(
        action_id=action.action_id,
        draft_id=draft.draft_id,
        draft_version=draft.version,
    )

    event = AgentEvent(
        agent=AgentName.DRAFTING,
        event_type="draft_created",
        message="Synthetic complaint draft created.",
    )

    state["case_type"] = CaseType.REFUND_PENDING.value
    state["status"] = CaseStatus.AWAITING_APPROVAL.value

    state["evidence"] = [
        evidence.model_dump(mode="json")
    ]

    state["analysis"] = analysis.model_dump(mode="json")
    state["recovery_plan"] = plan.model_dump(mode="json")

    state["drafts"] = [
        draft.model_dump(mode="json")
    ]

    state["approval_records"] = [
        approval.model_dump(mode="json")
    ]

    state["audit_log"].append(
        event.model_dump(mode="json")
    )

    assert financial.pending_amount_minor == 200000
    assert approval.status == ApprovalStatus.PENDING
    assert state["approval_required"] is True
    assert state["execution_records"] == []
    assert json.loads(json.dumps(state)) == state


# ============================================================
# GLOBAL CURRENCY TESTS
# ============================================================

GLOBAL_CURRENCY_CASES = [
    ("INR", 2, 300000, 100000, "2000.00"),
    ("USD", 2, 15000, 5000, "100.00"),
    ("GBP", 2, 20000, 7500, "125.00"),
    ("EUR", 2, 50000, 20000, "300.00"),
    ("JPY", 0, 15000, 5000, "10000"),
    ("AED", 2, 80000, 30000, "500.00"),
    ("KWD", 3, 125500, 25500, "100.000"),
    ("SGD", 2, 10000, 2500, "75.00"),
    ("AUD", 2, 30000, 10000, "200.00"),
    ("CAD", 2, 15000, 10000, "50.00"),
    ("CHF", 2, 25000, 5000, "200.00"),
    ("KRW", 0, 50000, 20000, "30000"),
    ("BHD", 3, 50000, 10000, "40.000"),
    ("OMR", 3, 75000, 25000, "50.000"),
    ("CNY", 2, 50000, 15000, "350.00"),
]


@pytest.mark.parametrize(
    "currency,exponent,paid,refunded,expected",
    GLOBAL_CURRENCY_CASES,
)
def test_global_currency_calculation(
    currency,
    exponent,
    paid,
    refunded,
    expected,
):
    financial = FinancialDetails(
        currency=currency,
        minor_unit_exponent=exponent,
        amount_paid_minor=paid,
        amount_refunded_minor=refunded,
    )

    assert financial.pending_amount_major == Decimal(expected)
    assert financial.currency == currency


def test_no_default_currency():
    financial = FinancialDetails()

    assert financial.currency is None
    assert financial.minor_unit_exponent is None
    assert financial.pending_amount_minor is None


def test_unknown_currency_blocks_calculation():
    financial = FinancialDetails(
        amount_paid_minor=10000,
        amount_refunded_minor=5000,
    )

    assert financial.pending_amount_minor is None
    assert financial.pending_amount_major is None
    assert financial.refund_exceeds_payment is None


def test_uncertain_currency_blocks_calculation():
    financial = FinancialDetails(
        currency="USD",
        currency_uncertain=True,
        amount_paid_minor=10000,
        amount_refunded_minor=5000,
    )

    assert financial.pending_amount_minor is None


def test_unknown_currency_precision():
    financial = FinancialDetails(
        currency="USD",
        amount_paid_minor=10000,
        amount_refunded_minor=5000,
    )

    assert financial.pending_amount_minor == 5000
    assert financial.pending_amount_major is None


def test_multiple_currency_detection():
    financial = FinancialDetails(
        currency="USD",
        monetary_amounts=[
            MonetaryAmount(
                currency="USD",
                amount_minor=10000,
            ),
            MonetaryAmount(
                currency="EUR",
                amount_minor=5000,
            ),
        ],
    )

    assert financial.detected_currencies == ["EUR", "USD"]
    assert financial.has_multiple_currencies is True


def test_cross_currency_calculation_blocked():
    financial = FinancialDetails(
        currency="USD",
        amount_paid_minor=10000,
        amount_refunded_minor=5000,
        monetary_amounts=[
            MonetaryAmount(
                currency="EUR",
                amount_minor=5000,
            ),
        ],
    )

    assert financial.pending_amount_minor is None
    assert financial.pending_amount_major is None
    assert financial.refund_exceeds_payment is None


def test_explicit_multiple_currency_flag():
    financial = FinancialDetails(
        currency="USD",
        multiple_currencies_detected=True,
        amount_paid_minor=10000,
        amount_refunded_minor=5000,
    )

    assert financial.has_multiple_currencies
    assert financial.pending_amount_minor is None


def test_same_currency_multiple_records():
    financial = FinancialDetails(
        currency="USD",
        minor_unit_exponent=2,
        amount_paid_minor=10000,
        amount_refunded_minor=2500,
        monetary_amounts=[
            MonetaryAmount(
                currency="USD",
                amount_minor=10000,
            ),
            MonetaryAmount(
                currency="USD",
                amount_minor=2500,
            ),
        ],
    )

    assert financial.has_multiple_currencies is False
    assert financial.pending_amount_major == Decimal("75.00")


def test_currency_normalization():
    assert normalize_currency_code(" usd ") == "USD"
    assert normalize_currency_code("eur") == "EUR"
    assert normalize_currency_code(None) is None
    assert normalize_currency_code(" ") is None


@pytest.mark.parametrize(
    "currency",
    ["US", "USDD", "123", "$$$", "€UR"],
)
def test_invalid_currency_code(currency):
    with pytest.raises(ValidationError):
        FinancialDetails(currency=currency)


@pytest.mark.parametrize(
    "amount",
    [1.5, "100", True, -1],
)
def test_invalid_minor_amount(amount):
    with pytest.raises(ValidationError):
        MonetaryAmount(amount_minor=amount)


@pytest.mark.parametrize(
    "exponent",
    [-1, 9, 1.5, True, "2"],
)
def test_invalid_currency_precision(exponent):
    with pytest.raises(ValidationError):
        MonetaryAmount(
            minor_unit_exponent=exponent,
        )


def test_monetary_amount_decimal_conversion():
    amount = MonetaryAmount(
        currency="KWD",
        amount_minor=12345,
        minor_unit_exponent=3,
    )

    assert amount.amount_major == Decimal("12.345")


def test_monetary_amount_missing_currency():
    amount = MonetaryAmount(
        amount_minor=1000,
        minor_unit_exponent=2,
    )

    assert amount.amount_major is None


def test_monetary_amount_missing_precision():
    amount = MonetaryAmount(
        currency="USD",
        amount_minor=1000,
    )

    assert amount.amount_major is None


def test_zero_refund():
    financial = FinancialDetails(
        currency="EUR",
        minor_unit_exponent=2,
        amount_paid_minor=50000,
        amount_refunded_minor=0,
    )

    assert financial.pending_amount_major == Decimal("500.00")


def test_full_refund():
    financial = FinancialDetails(
        currency="GBP",
        minor_unit_exponent=2,
        amount_paid_minor=10000,
        amount_refunded_minor=10000,
    )

    assert financial.pending_amount_minor == 0
    assert financial.refund_exceeds_payment is False


# ============================================================
# INTERNATIONAL CONTEXT TESTS
# ============================================================

def test_no_default_country():
    state = create_initial_state(SAMPLE_CASE)

    context = state["international_context"]

    assert context["consumer_country"] is None
    assert context["consumer_country_code"] is None
    assert context["merchant_country"] is None
    assert context["jurisdiction"] is None


def test_country_code_normalization():
    assert normalize_country_code(" jp ") == "JP"
    assert normalize_country_code("us") == "US"
    assert normalize_country_code(None) is None
    assert normalize_country_code(" ") is None


@pytest.mark.parametrize(
    "country_code",
    ["USA", "1A", "J", "日本", "12"],
)
def test_invalid_country_code(country_code):
    with pytest.raises(ValidationError):
        InternationalContext(
            consumer_country_code=country_code,
        )


def test_user_provided_international_context():
    state = create_initial_state(
        "My refund is pending.",
        consumer_country_code="gb",
        locale="en-GB",
        user_timezone="Europe/London",
    )

    context = state["international_context"]

    assert context["consumer_country_code"] == "GB"
    assert context["locale"] == "en-GB"
    assert context["timezone"] == "Europe/London"
    assert context["source"] == "user_provided"


def test_unknown_jurisdiction():
    context = InternationalContext(
        consumer_country_code="US",
        merchant_country_code="GB",
    )

    assert context.jurisdiction is None
    assert context.jurisdiction_verified is False


def test_cross_border_context():
    context = InternationalContext(
        consumer_country_code="IN",
        merchant_country_code="US",
        cross_border_transaction=True,
        jurisdiction_candidates=[
            "India",
            "United States",
        ],
    )

    assert context.cross_border_transaction is True
    assert len(context.jurisdiction_candidates) == 2
    assert context.jurisdiction_verified is False


def test_international_context_uncertainty():
    context = InternationalContext(
        source=InformationSource.AI_INFERRED,
        confidence=0.45,
        uncertainties=[
            "Merchant country is not confirmed."
        ],
    )

    assert context.confidence == 0.45
    assert context.jurisdiction_verified is False
    assert len(context.uncertainties) == 1


# ============================================================
# MULTILINGUAL STATE TESTS
# ============================================================

MULTILINGUAL_CASES = [
    ("en", "My refund has not arrived."),
    ("ta", "எனது பணம் இன்னும் திரும்ப வரவில்லை."),
    ("hi", "मुझे अभी तक रिफंड नहीं मिला है।"),
    ("kn", "ನನಗೆ ಇನ್ನೂ ಮರುಪಾವತಿ ಸಿಕ್ಕಿಲ್ಲ."),
    ("ja", "まだ返金されていません。"),
    ("zh", "我还没有收到退款。"),
    ("ar", "لم أستلم المبلغ المسترد بعد."),
    ("fr", "Je n'ai pas reçu mon remboursement."),
    ("de", "Ich habe keine Rückerstattung erhalten."),
    ("es", "Todavía no he recibido mi reembolso."),
    ("ko", "아직 환불을 받지 못했습니다."),
    ("pt", "Ainda não recebi meu reembolso."),
]


@pytest.mark.parametrize(
    "language,description",
    MULTILINGUAL_CASES,
)
def test_multilingual_state(language, description):
    state = create_initial_state(
        description,
        preferred_response_language=language,
    )

    assert state["user_description"] == description

    assert (
        state["language_context"]["preferred_response_language"]
        == language
    )

    assert json.loads(
        json.dumps(state, ensure_ascii=False)
    ) == state


def test_no_default_language():
    state = create_initial_state(SAMPLE_CASE)

    context = state["language_context"]

    assert context["user_language"] is None
    assert context["preferred_response_language"] is None
    assert context["document_languages"] == []


def test_multiple_document_languages():
    context = LanguageContext(
        user_language="ta",
        preferred_response_language="en",
        document_languages=["ja", "de", "ar"],
        translation_required=True,
    )

    assert len(context.document_languages) == 3
    assert context.translation_required is True


def test_language_memory_isolation():
    first = create_initial_state(SAMPLE_CASE)
    second = create_initial_state(SAMPLE_CASE)

    first["language_context"]["document_languages"].append(
        "en"
    )

    assert second["language_context"]["document_languages"] == []


# ============================================================
# INTERNATIONAL DATE TESTS
# ============================================================

def test_ambiguous_date_representation():
    date = InternationalDate(
        original_text="03/04/2026",
        ambiguous=True,
        possible_interpretations=[
            "2026-03-04",
            "2026-04-03",
        ],
    )

    assert date.ambiguous is True
    assert date.normalized_date is None
    assert len(date.possible_interpretations) == 2


def test_normalized_date_representation():
    date = InternationalDate(
        original_text="9 December 2026",
        normalized_date="2026-12-09",
        precision=DatePrecision.DAY,
        confidence=1.0,
    )

    assert date.normalized_date == "2026-12-09"
    assert date.ambiguous is False


def test_timezone_representation():
    date = InternationalDate(
        original_text="2026-12-09 09:00 JST",
        normalized_date="2026-12-09T09:00:00+09:00",
        timezone="Asia/Tokyo",
        precision=DatePrecision.DATETIME,
    )

    assert date.timezone == "Asia/Tokyo"
    assert date.precision == DatePrecision.DATETIME


def test_partial_date_precision():
    date = InternationalDate(
        original_text="December 2026",
        normalized_date="2026-12",
        precision=DatePrecision.MONTH,
    )

    assert date.precision == DatePrecision.MONTH
    assert date.normalized_date == "2026-12"


def test_international_timeline_event():
    event = TimelineEvent(
        description="Refund requested.",
        international_date=InternationalDate(
            original_text="03/04/2026",
            ambiguous=True,
            possible_interpretations=[
                "2026-03-04",
                "2026-04-03",
            ],
        ),
    )

    assert event.event_date is None
    assert event.international_date.ambiguous is True


# ============================================================
# UNIVERSAL DOCUMENT METADATA TESTS
# ============================================================

def test_dynamic_document_classification():
    metadata = DocumentMetadata(
        document_type="International freight claim certificate",
        mime_type="application/pdf",
        languages=["en", "de"],
    )

    assert metadata.document_type == (
        "International freight claim certificate"
    )

    assert metadata.languages == ["en", "de"]


def test_document_extraction_metadata():
    metadata = DocumentMetadata(
        extraction_method=ExtractionMethod.AI_VISION,
        extraction_model="synthetic-model",
        scanned_document=True,
        extraction_complete=False,
        unreadable_sections=[
            "Bottom-right transaction reference"
        ],
        uncertainties=[
            "Refund amount partially obscured"
        ],
    )

    assert metadata.scanned_document is True
    assert metadata.extraction_complete is False
    assert len(metadata.unreadable_sections) == 1
    assert len(metadata.uncertainties) == 1


def test_unknown_document_metadata_defaults():
    metadata = DocumentMetadata()

    assert metadata.document_type is None
    assert metadata.languages == []
    assert metadata.scanned_document is None
    assert metadata.extraction_complete is None
    assert metadata.extraction_method == ExtractionMethod.UNKNOWN


def test_document_metadata_isolation():
    first = EvidenceRecord(
        evidence_type=EvidenceType.OTHER,
        source_name="first.txt",
    )

    second = EvidenceRecord(
        evidence_type=EvidenceType.OTHER,
        source_name="second.txt",
    )

    first.metadata.languages.append("ja")

    assert second.metadata.languages == []


def test_invalid_document_page_count():
    with pytest.raises(ValidationError):
        DocumentMetadata(page_count=0)


def test_evidence_metadata_serialization():
    evidence = EvidenceRecord(
        evidence_type=EvidenceType.CONTRACT,
        source_name="contract.pdf",
        metadata=DocumentMetadata(
            document_type="Service agreement",
            languages=["fr", "en"],
            page_count=4,
        ),
    )

    restored = EvidenceRecord.model_validate_json(
        evidence.model_dump_json()
    )

    assert restored == evidence
    assert restored.verified is False


# ============================================================
# GLOBAL CASE INTELLIGENCE TESTS
# ============================================================

def test_dynamic_dispute_category():
    analysis = CaseAnalysis(
        case_type=CaseType.OTHER,
        dispute_category=(
            "Cross-border digital service credit dispute"
        ),
    )

    assert analysis.case_type == CaseType.OTHER
    assert analysis.dispute_category is not None


def test_evidence_backed_fact():
    fact = CaseFact(
        statement="The merchant confirmed a partial refund.",
        evidence_ids=["ev_refund_confirmation"],
        source=InformationSource.DOCUMENT_EXTRACTED,
        confidence=0.95,
    )

    assert fact.fact_id.startswith("fact_")
    assert len(fact.evidence_ids) == 1
    assert fact.independently_verified is False


def test_inferred_fact_not_verified():
    fact = CaseFact(
        statement="The delay may be caused by processing.",
        source=InformationSource.AI_INFERRED,
        confidence=0.40,
    )

    assert fact.independently_verified is False


def test_international_recovery_action():
    action = RecoveryAction(
        action_type=ActionType.REQUEST_REFUND,
        title="Request remaining refund",
        target_country="Japan",
        applicable_jurisdiction=None,
    )

    assert action.target_country == "Japan"
    assert action.requires_approval is True
    assert action.official_source_urls == []


def test_multilingual_complaint_draft():
    draft = ComplaintDraft(
        action_id="act_sample_001",
        language="fr",
        subject="Demande de remboursement",
        body="Veuillez traiter le remboursement restant.",
    )

    assert draft.language == "fr"
    assert draft.version == 1


def test_international_followup():
    followup = FollowUpRecord(
        reason="Awaiting merchant response.",
        scheduled_at="2026-12-15T09:00:00+09:00",
        timezone="Asia/Tokyo",
    )

    assert followup.timezone == "Asia/Tokyo"
    assert followup.completed is False


# ============================================================
# GLOBAL STATE INTEGRATION REPORT
# ============================================================

def test_global_state_integration_report():

    state = create_initial_state(
        "まだ返金されていません。",
        consumer_country_code="JP",
        preferred_response_language="ja",
        locale="ja-JP",
        user_timezone="Asia/Tokyo",
    )

    evidence = EvidenceRecord(
        evidence_type=EvidenceType.REFUND_CONFIRMATION,
        source_name="international_refund.pdf",
        extracted_text="返金額: 5000 JPY",
        metadata=DocumentMetadata(
            document_type="Refund confirmation",
            languages=["ja"],
            extraction_method=ExtractionMethod.PDF_EXTRACTION,
        ),
    )

    financial = FinancialDetails(
        currency="JPY",
        minor_unit_exponent=0,
        amount_paid_minor=15000,
        amount_refunded_minor=5000,
        evidence_ids=[evidence.evidence_id],
    )

    analysis = CaseAnalysis(
        case_type=CaseType.REFUND_PENDING,
        dispute_category="International partial refund",
        international_context=InternationalContext(
            consumer_country_code="JP",
            merchant_country_code="US",
            cross_border_transaction=True,
        ),
        language_context=LanguageContext(
            user_language="ja",
            preferred_response_language="ja",
            document_languages=["ja"],
        ),
        financial_details=financial,
        evidence_ids=[evidence.evidence_id],
    )

    state["evidence"] = [
        evidence.model_dump(mode="json")
    ]

    state["analysis"] = analysis.model_dump(mode="json")

    report = {
        "project": "Retrivo",
        "component": "Global Agent State",
        "test_mode": "synthetic",
        "currency_scenarios": len(GLOBAL_CURRENCY_CASES),
        "language_scenarios": len(MULTILINGUAL_CASES),
        "consumer_country": "JP",
        "merchant_country": "US",
        "cross_border_transaction": True,
        "currency": financial.currency,
        "pending_amount": str(
            financial.pending_amount_major
        ),
        "preferred_response_language": "ja",
        "jurisdiction_verified": (
            analysis.international_context.jurisdiction_verified
        ),
        "human_approval_required": state["approval_required"],
        "document_storage": state["store_user_documents"],
        "real_ai_api_calls": 0,
        "real_user_data_used": False,
    }

    print("\nRETRIVO GLOBAL STATE INTEGRATION REPORT")

    print(
        json.dumps(
            report,
            indent=4,
            ensure_ascii=False,
        )
    )

    assert financial.pending_amount_major == Decimal("10000")
    assert analysis.international_context.jurisdiction is None
    assert analysis.international_context.jurisdiction_verified is False
    assert state["approval_required"] is True
    assert state["store_user_documents"] is False
    assert state["execution_records"] == []
    assert json.loads(json.dumps(state)) == state
