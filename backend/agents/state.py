
from datetime import datetime, timezone
from decimal import Decimal
from enum import Enum
from typing import Annotated, TypedDict
from uuid import uuid4

import operator

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
)

from backend.core.config import settings


# ============================================================
# ENUMERATIONS
# ============================================================

class CaseType(str, Enum):

    UNKNOWN = "unknown"
    REFUND_PENDING = "refund_pending"
    INCORRECT_CHARGE = "incorrect_charge"
    DUPLICATE_PAYMENT = "duplicate_payment"
    FAILED_TRANSACTION = "failed_transaction"
    ORDER_NOT_DELIVERED = "order_not_delivered"
    CANCELLED_ORDER = "cancelled_order"
    SUBSCRIPTION_DISPUTE = "subscription_dispute"
    WARRANTY_DISPUTE = "warranty_dispute"
    DAMAGED_PRODUCT = "damaged_product"
    WRONG_PRODUCT = "wrong_product"
    SERVICE_NOT_PROVIDED = "service_not_provided"
    UNAUTHORIZED_TRANSACTION = "unauthorized_transaction"
    BILLING_DISPUTE = "billing_dispute"
    TRAVEL_DISPUTE = "travel_dispute"
    INSURANCE_DISPUTE = "insurance_dispute"
    CONTRACT_DISPUTE = "contract_dispute"
    OTHER = "other"


class CaseStatus(str, Enum):

    CREATED = "created"
    COLLECTING_EVIDENCE = "collecting_evidence"
    ANALYZING = "analyzing"
    NEEDS_INFORMATION = "needs_information"
    PLANNING = "planning"
    DRAFTING = "drafting"
    AWAITING_APPROVAL = "awaiting_approval"
    APPROVED = "approved"
    REJECTED = "rejected"
    EXECUTING = "executing"
    FOLLOW_UP_REQUIRED = "follow_up_required"
    RESOLVED = "resolved"
    FAILED = "failed"
    CANCELLED = "cancelled"


class EvidenceType(str, Enum):

    RECEIPT = "receipt"
    INVOICE = "invoice"
    SCREENSHOT = "screenshot"
    EMAIL = "email"
    CHAT_MESSAGE = "chat_message"
    BANK_STATEMENT = "bank_statement"
    PAYMENT_CONFIRMATION = "payment_confirmation"
    REFUND_CONFIRMATION = "refund_confirmation"
    POLICY_DOCUMENT = "policy_document"
    CONTRACT = "contract"
    WARRANTY_DOCUMENT = "warranty_document"
    SHIPPING_DOCUMENT = "shipping_document"
    TRAVEL_DOCUMENT = "travel_document"
    SUBSCRIPTION_DOCUMENT = "subscription_document"
    SPREADSHEET = "spreadsheet"
    HANDWRITTEN_DOCUMENT = "handwritten_document"
    SCANNED_DOCUMENT = "scanned_document"
    OFFICIAL_CORRESPONDENCE = "official_correspondence"
    OTHER = "other"


class ActionType(str, Enum):

    REQUEST_INFORMATION = "request_information"
    CONTACT_MERCHANT = "contact_merchant"
    REQUEST_REFUND = "request_refund"
    SEND_FOLLOW_UP = "send_follow_up"
    ESCALATE_COMPLAINT = "escalate_complaint"
    CONTACT_PAYMENT_PROVIDER = "contact_payment_provider"
    PREPARE_CONSUMER_COMPLAINT = "prepare_consumer_complaint"
    REQUEST_REPLACEMENT = "request_replacement"
    REQUEST_REPAIR = "request_repair"
    REQUEST_CANCELLATION = "request_cancellation"
    DISPUTE_TRANSACTION = "dispute_transaction"
    WAIT_FOR_RESPONSE = "wait_for_response"
    CLOSE_CASE = "close_case"


class ActionStatus(str, Enum):

    PENDING = "pending"
    AWAITING_APPROVAL = "awaiting_approval"
    APPROVED = "approved"
    REJECTED = "rejected"
    EXECUTING = "executing"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class ApprovalStatus(str, Enum):

    NOT_REQUESTED = "not_requested"
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"


class AgentName(str, Enum):

    EVIDENCE = "evidence_agent"
    ANALYSIS = "analysis_agent"
    PLANNING = "planning_agent"
    DRAFTING = "drafting_agent"
    APPROVAL = "approval_agent"
    EXECUTION = "execution_agent"
    FOLLOW_UP = "followup_agent"
    SYSTEM = "system"


class InformationSource(str, Enum):

    UNKNOWN = "unknown"
    USER_PROVIDED = "user_provided"
    DOCUMENT_EXTRACTED = "document_extracted"
    AI_INFERRED = "ai_inferred"
    OFFICIAL_SOURCE = "official_source"


class ExtractionMethod(str, Enum):

    UNKNOWN = "unknown"
    USER_INPUT = "user_input"
    TEXT_EXTRACTION = "text_extraction"
    PDF_EXTRACTION = "pdf_extraction"
    AI_VISION = "ai_vision"
    OCR = "ocr"
    DOCUMENT_PARSER = "document_parser"
    SPREADSHEET_PARSER = "spreadsheet_parser"


class DatePrecision(str, Enum):

    UNKNOWN = "unknown"
    YEAR = "year"
    MONTH = "month"
    DAY = "day"
    DATETIME = "datetime"


# ============================================================
# UTILITY FUNCTIONS
# ============================================================

def utc_now() -> str:

    return datetime.now(timezone.utc).isoformat()


def generate_id(prefix: str) -> str:

    return f"{prefix}_{uuid4().hex}"


def normalize_currency_code(
    value: str | None,
) -> str | None:

    if value is None:
        return None

    value = value.strip().upper()

    if not value:
        return None

    if (
        len(value) != 3
        or not value.isascii()
        or not value.isalpha()
    ):

        raise ValueError(
            "Currency code must contain "
            "three ASCII letters."
        )

    return value


def normalize_country_code(
    value: str | None,
) -> str | None:

    if value is None:
        return None

    value = value.strip().upper()

    if not value:
        return None

    if (
        len(value) != 2
        or not value.isascii()
        or not value.isalpha()
    ):

        raise ValueError(
            "Country code must contain "
            "two ASCII letters."
        )

    return value


# ============================================================
# BASE DATA MODEL
# ============================================================

class StateModel(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
    )


# ============================================================
# GLOBAL INTERNATIONAL CONTEXT
# ============================================================

class InternationalContext(StateModel):

    consumer_country: str | None = None

    consumer_country_code: str | None = None

    merchant_country: str | None = None

    merchant_country_code: str | None = None

    transaction_country: str | None = None

    transaction_country_code: str | None = None

    jurisdiction: str | None = None

    jurisdiction_verified: bool = False

    jurisdiction_candidates: list[str] = Field(
        default_factory=list
    )

    locale: str | None = None

    timezone: str | None = None

    cross_border_transaction: bool | None = None

    source: InformationSource = (
        InformationSource.UNKNOWN
    )

    evidence_ids: list[str] = Field(
        default_factory=list
    )

    uncertainties: list[str] = Field(
        default_factory=list
    )

    confidence: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
    )

    @field_validator(
        "consumer_country_code",
        "merchant_country_code",
        "transaction_country_code",
    )
    @classmethod
    def validate_country_codes(cls, value):

        return normalize_country_code(value)


# ============================================================
# MULTILINGUAL CONTEXT
# ============================================================

class LanguageContext(StateModel):

    user_language: str | None = None

    preferred_response_language: str | None = None

    document_languages: list[str] = Field(
        default_factory=list
    )

    merchant_language: str | None = None

    translation_required: bool | None = None

    language_detection_confidence: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
    )

    uncertainties: list[str] = Field(
        default_factory=list
    )


# ============================================================
# INTERNATIONAL DATE REPRESENTATION
# ============================================================

class InternationalDate(StateModel):

    original_text: str | None = None

    normalized_date: str | None = None

    timezone: str | None = None

    precision: DatePrecision = (
        DatePrecision.UNKNOWN
    )

    ambiguous: bool = False

    possible_interpretations: list[str] = Field(
        default_factory=list
    )

    evidence_ids: list[str] = Field(
        default_factory=list
    )

    confidence: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
    )


# ============================================================
# UNIVERSAL DOCUMENT METADATA
# ============================================================

class DocumentMetadata(StateModel):

    document_type: str | None = None

    mime_type: str | None = None

    file_extension: str | None = None

    original_filename: str | None = None

    file_hash: str | None = None

    page_count: int | None = Field(
        default=None,
        ge=1,
    )

    languages: list[str] = Field(
        default_factory=list
    )

    extraction_method: ExtractionMethod = (
        ExtractionMethod.UNKNOWN
    )

    extraction_model: str | None = None

    scanned_document: bool | None = None

    handwritten_document: bool | None = None

    extraction_complete: bool | None = None

    unreadable_sections: list[str] = Field(
        default_factory=list
    )

    uncertainties: list[str] = Field(
        default_factory=list
    )

    warnings: list[str] = Field(
        default_factory=list
    )


# ============================================================
# EVIDENCE RECORD
# ============================================================

class EvidenceRecord(StateModel):

    evidence_id: str = Field(
        default_factory=lambda: generate_id("ev")
    )

    evidence_type: EvidenceType

    source_name: str = Field(
        min_length=1,
        max_length=255,
    )

    extracted_text: str = Field(
        default="",
        max_length=50000,
    )

    summary: str = ""

    extracted_facts: list[str] = Field(
        default_factory=list
    )

    metadata: DocumentMetadata = Field(
        default_factory=DocumentMetadata
    )

    confidence: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
    )

    verified: bool = False

    created_at: str = Field(
        default_factory=utc_now
    )


# ============================================================
# TIMELINE EVENT
# ============================================================

class TimelineEvent(StateModel):

    event_id: str = Field(
        default_factory=lambda: generate_id("evt")
    )

    event_date: str | None = None

    international_date: InternationalDate | None = None

    description: str = Field(
        min_length=1
    )

    evidence_ids: list[str] = Field(
        default_factory=list
    )

    confidence: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
    )

    created_at: str = Field(
        default_factory=utc_now
    )


# ============================================================
# GLOBAL MONETARY AMOUNT
# ============================================================

class MonetaryAmount(StateModel):

    currency: str | None = None

    amount_minor: int | None = Field(
        default=None,
        ge=0,
        strict=True,
    )

    minor_unit_exponent: int | None = Field(
        default=None,
        ge=0,
        le=8,
        strict=True,
    )

    original_text: str | None = None

    amount_type: str | None = None

    evidence_ids: list[str] = Field(
        default_factory=list
    )

    confidence: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
    )

    @field_validator("currency")
    @classmethod
    def validate_currency(cls, value):

        return normalize_currency_code(value)

    @property
    def amount_major(self) -> Decimal | None:

        if (
            self.currency is None
            or self.amount_minor is None
            or self.minor_unit_exponent is None
        ):

            return None

        return Decimal(
            self.amount_minor
        ).scaleb(
            -self.minor_unit_exponent
        )


# ============================================================
# FINANCIAL DETAILS
# ============================================================

class FinancialDetails(StateModel):

    currency: str | None = None

    minor_unit_exponent: int | None = Field(
        default=None,
        ge=0,
        le=8,
        strict=True,
    )

    amount_paid_minor: int | None = Field(
        default=None,
        ge=0,
        strict=True,
    )

    amount_refunded_minor: int | None = Field(
        default=None,
        ge=0,
        strict=True,
    )

    amount_disputed_minor: int | None = Field(
        default=None,
        ge=0,
        strict=True,
    )

    monetary_amounts: list[MonetaryAmount] = Field(
        default_factory=list
    )

    multiple_currencies_detected: bool = False

    currency_uncertain: bool = False

    original_amount_texts: list[str] = Field(
        default_factory=list
    )

    evidence_ids: list[str] = Field(
        default_factory=list
    )

    uncertainties: list[str] = Field(
        default_factory=list
    )

    @field_validator("currency")
    @classmethod
    def validate_currency(cls, value):

        return normalize_currency_code(value)

    @property
    def detected_currencies(self) -> list[str]:

        currencies = {
            amount.currency
            for amount in self.monetary_amounts
            if amount.currency is not None
        }

        if self.currency is not None:

            currencies.add(self.currency)

        return sorted(currencies)

    @property
    def has_multiple_currencies(self) -> bool:

        return (
            self.multiple_currencies_detected
            or len(self.detected_currencies) > 1
        )

    @property
    def pending_amount_minor(self) -> int | None:

        if self.currency is None:

            return None

        if self.currency_uncertain:

            return None

        if self.has_multiple_currencies:

            return None

        if self.amount_paid_minor is None:

            return None

        if self.amount_refunded_minor is None:

            return None

        return max(
            0,
            self.amount_paid_minor
            - self.amount_refunded_minor,
        )

    @property
    def pending_amount_major(self) -> Decimal | None:

        pending = self.pending_amount_minor

        if (
            pending is None
            or self.minor_unit_exponent is None
        ):

            return None

        return Decimal(pending).scaleb(
            -self.minor_unit_exponent
        )

    @property
    def refund_exceeds_payment(self) -> bool | None:

        if (
            self.currency is None
            or self.currency_uncertain
            or self.has_multiple_currencies
            or self.amount_paid_minor is None
            or self.amount_refunded_minor is None
        ):

            return None

        return (
            self.amount_refunded_minor
            > self.amount_paid_minor
        )


# ============================================================
# EVIDENCE-BACKED CASE FACT
# ============================================================

class CaseFact(StateModel):

    fact_id: str = Field(
        default_factory=lambda: generate_id("fact")
    )

    statement: str = Field(
        min_length=1,
        max_length=5000,
    )

    evidence_ids: list[str] = Field(
        default_factory=list
    )

    source: InformationSource = (
        InformationSource.UNKNOWN
    )

    confidence: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
    )

    independently_verified: bool = False


# ============================================================
# CASE ANALYSIS
# ============================================================

class CaseAnalysis(StateModel):

    case_type: CaseType = CaseType.UNKNOWN

    dispute_category: str | None = None

    merchant_name: str | None = None

    order_reference: str | None = None

    transaction_reference: str | None = None

    issue_summary: str = ""

    root_cause: str | None = None

    international_context: InternationalContext = Field(
        default_factory=InternationalContext
    )

    language_context: LanguageContext = Field(
        default_factory=LanguageContext
    )

    financial_details: FinancialDetails = Field(
        default_factory=FinancialDetails
    )

    confirmed_facts: list[str] = Field(
        default_factory=list
    )

    evidence_backed_facts: list[CaseFact] = Field(
        default_factory=list
    )

    missing_information: list[str] = Field(
        default_factory=list
    )

    conflicting_information: list[str] = Field(
        default_factory=list
    )

    risk_factors: list[str] = Field(
        default_factory=list
    )

    uncertainties: list[str] = Field(
        default_factory=list
    )

    evidence_ids: list[str] = Field(
        default_factory=list
    )

    confidence: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
    )


# ============================================================
# RECOVERY ACTION
# ============================================================

class RecoveryAction(StateModel):

    action_id: str = Field(
        default_factory=lambda: generate_id("act")
    )

    action_type: ActionType

    title: str = Field(
        min_length=1
    )

    description: str = ""

    reason: str = ""

    priority: int = Field(
        default=1,
        ge=1,
    )

    status: ActionStatus = ActionStatus.PENDING

    requires_approval: bool = True

    target_country: str | None = None

    applicable_jurisdiction: str | None = None

    official_source_urls: list[str] = Field(
        default_factory=list
    )

    evidence_ids: list[str] = Field(
        default_factory=list
    )

    dependencies: list[str] = Field(
        default_factory=list
    )

    created_at: str = Field(
        default_factory=utc_now
    )


# ============================================================
# RECOVERY PLAN
# ============================================================

class RecoveryPlan(StateModel):

    plan_id: str = Field(
        default_factory=lambda: generate_id("plan")
    )

    objective: str = Field(
        min_length=1
    )

    strategy: str = ""

    actions: list[RecoveryAction] = Field(
        default_factory=list
    )

    assumptions: list[str] = Field(
        default_factory=list
    )

    limitations: list[str] = Field(
        default_factory=list
    )

    jurisdiction: str | None = None

    response_language: str | None = None

    official_source_urls: list[str] = Field(
        default_factory=list
    )

    created_at: str = Field(
        default_factory=utc_now
    )


# ============================================================
# COMPLAINT DRAFT
# ============================================================

class ComplaintDraft(StateModel):

    draft_id: str = Field(
        default_factory=lambda: generate_id("draft")
    )

    action_id: str

    recipient: str | None = None

    subject: str = ""

    body: str = Field(
        min_length=1
    )

    language: str | None = None

    jurisdiction: str | None = None

    evidence_ids: list[str] = Field(
        default_factory=list
    )

    version: int = Field(
        default=1,
        ge=1,
    )

    created_at: str = Field(
        default_factory=utc_now
    )


# ============================================================
# HUMAN APPROVAL
# ============================================================

class ApprovalRecord(StateModel):

    approval_id: str = Field(
        default_factory=lambda: generate_id("apr")
    )

    action_id: str

    draft_id: str | None = None

    draft_version: int | None = Field(
        default=None,
        ge=1,
    )

    status: ApprovalStatus = ApprovalStatus.PENDING

    user_feedback: str | None = None

    requested_at: str = Field(
        default_factory=utc_now
    )

    decided_at: str | None = None


# ============================================================
# EXECUTION RECORD
# ============================================================

class ExecutionRecord(StateModel):

    execution_id: str = Field(
        default_factory=lambda: generate_id("exec")
    )

    action_id: str

    approval_id: str | None = None

    status: ActionStatus = ActionStatus.PENDING

    result_summary: str = ""

    external_reference: str | None = None

    error_code: str | None = None

    executed_at: str | None = None


# ============================================================
# FOLLOW-UP RECORD
# ============================================================

class FollowUpRecord(StateModel):

    followup_id: str = Field(
        default_factory=lambda: generate_id("fu")
    )

    action_id: str | None = None

    reason: str = Field(
        min_length=1
    )

    scheduled_at: str | None = None

    timezone: str | None = None

    completed: bool = False

    response_summary: str | None = None

    created_at: str = Field(
        default_factory=utc_now
    )


# ============================================================
# AGENT AUDIT EVENT
# ============================================================

class AgentEvent(StateModel):

    event_id: str = Field(
        default_factory=lambda: generate_id("log")
    )

    agent: AgentName

    event_type: str

    message: str

    model_id: str | None = None

    timestamp: str = Field(
        default_factory=utc_now
    )


# ============================================================
# AGENT ERROR
# ============================================================

class AgentError(StateModel):

    agent: AgentName

    error_code: str

    message: str

    recoverable: bool = True

    timestamp: str = Field(
        default_factory=utc_now
    )


# ============================================================
# CENTRAL LANGGRAPH STATE
# ============================================================

class AgentState(TypedDict):

    case_id: str

    case_type: str

    status: str

    user_description: str

    international_context: dict

    language_context: dict

    evidence: list[dict]

    timeline: list[dict]

    analysis: dict | None

    missing_information: list[str]

    recovery_plan: dict | None

    drafts: list[dict]

    approval_required: bool

    approval_records: list[dict]

    execution_records: list[dict]

    followups: list[dict]

    current_agent: str

    next_agent: str | None

    step_count: int

    max_steps: int

    audit_log: Annotated[
        list[dict],
        operator.add,
    ]

    errors: Annotated[
        list[dict],
        operator.add,
    ]

    store_user_documents: bool

    created_at: str

    updated_at: str

    completed_at: str | None


# ============================================================
# INITIAL STATE FACTORY
# ============================================================

def create_initial_state(
    user_description: str,
    case_id: str | None = None,
    *,
    preferred_response_language: str | None = None,
    consumer_country_code: str | None = None,
    locale: str | None = None,
    user_timezone: str | None = None,
) -> AgentState:

    if not isinstance(user_description, str):

        raise TypeError(
            "User description must be a string."
        )

    description = user_description.strip()

    if not description:

        raise ValueError(
            "User description cannot be empty."
        )

    if len(description) > 20000:

        raise ValueError(
            "User description exceeds 20000 characters."
        )

    if case_id is not None:

        if not isinstance(case_id, str):

            raise TypeError(
                "Case ID must be a string."
            )

        if not case_id.strip():

            raise ValueError(
                "Case ID cannot be empty."
            )

    timestamp = utc_now()

    international_context = InternationalContext(
        consumer_country_code=consumer_country_code,
        locale=locale,
        timezone=user_timezone,
        source=(
            InformationSource.USER_PROVIDED
            if any([
                consumer_country_code,
                locale,
                user_timezone,
            ])
            else InformationSource.UNKNOWN
        ),
    )

    language_context = LanguageContext(
        preferred_response_language=(
            preferred_response_language
        )
    )

    initial_event = AgentEvent(
        agent=AgentName.SYSTEM,
        event_type="case_created",
        message="Retrivo case initialized.",
    )

    return AgentState(

        case_id=(
            case_id.strip()
            if case_id is not None
            else generate_id("case")
        ),

        case_type=CaseType.UNKNOWN.value,

        status=CaseStatus.CREATED.value,

        user_description=description,

        international_context=(
            international_context.model_dump(
                mode="json"
            )
        ),

        language_context=(
            language_context.model_dump(
                mode="json"
            )
        ),

        evidence=[],

        timeline=[],

        analysis=None,

        missing_information=[],

        recovery_plan=None,

        drafts=[],

        approval_required=True,

        approval_records=[],

        execution_records=[],

        followups=[],

        current_agent=AgentName.SYSTEM.value,

        next_agent=AgentName.EVIDENCE.value,

        step_count=0,

        max_steps=settings.max_agent_steps,

        audit_log=[
            initial_event.model_dump(mode="json")
        ],

        errors=[],

        store_user_documents=False,

        created_at=timestamp,

        updated_at=timestamp,

        completed_at=None,

    )
