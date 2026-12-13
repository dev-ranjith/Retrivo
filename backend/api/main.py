
from collections import deque
from contextlib import contextmanager
from threading import Lock
from time import monotonic

from typing import Annotated

from fastapi import (
    FastAPI,
    Depends,
    HTTPException,
    UploadFile,
    File,
    Form,
    Query,
    Request,
)

from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError
from fastapi.security import (
    HTTPBearer,
    HTTPAuthorizationCredentials,
)

from pydantic import BaseModel, Field, ConfigDict

from starlette.concurrency import run_in_threadpool

from backend.services.database import (
    get_database_service,
    DatabaseError,
    AuthenticationError,
    CaseNotFoundError,
    VersionConflictError,
    DatabaseValidationError,
)

from backend.services.workflow import (
    recovery_workflow,
    WorkflowError,
    get_workflow_capabilities,
)

from backend.services.evidence_intake import (
    UploadedEvidence,
    EvidenceIntakeError,
)

from backend.agents.approval_agent import ApprovalError
from backend.agents.followup_agent import FollowUpError


MAX_FILE_BYTES = 10 * 1024 * 1024
MAX_TOTAL_BYTES = 25 * 1024 * 1024
MAX_FILES = 10


app = FastAPI(
    title="Retrivo API",
    description="Consumer Recovery Agent",
    version="0.1.0",
)



MAX_UPLOAD_REQUEST_BYTES = 27 * 1024 * 1024
MAX_STANDARD_REQUEST_BYTES = 256 * 1024


class RequestSizeLimitMiddleware:

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):

        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        method = scope.get("method", "")
        path = scope.get("path", "")

        if method == "POST" and path.rstrip("/") == "/api/cases":
            limit = MAX_UPLOAD_REQUEST_BYTES
        else:
            limit = MAX_STANDARD_REQUEST_BYTES

        async def reject(status_code, detail):

            response = JSONResponse(
                status_code=status_code,
                content={"detail": detail},
                headers={
                    "Cache-Control": "no-store",
                    "X-Content-Type-Options": "nosniff",
                    "Referrer-Policy": "no-referrer",
                },
            )

            await response(scope, receive, send)

        lengths = [
            value
            for key, value in scope.get("headers", [])
            if key.lower() == b"content-length"
        ]

        if lengths:

            try:

                if len(lengths) != 1 or not lengths[0].isdigit():
                    raise ValueError

                declared_length = int(lengths[0])

            except ValueError:

                await reject(
                    400,
                    "Invalid request length.",
                )
                return

            if declared_length > limit:

                await reject(
                    413,
                    "Request exceeds the allowed size.",
                )
                return

        chunks = []
        received_bytes = 0

        while True:

            message = await receive()

            if message["type"] == "http.disconnect":
                return

            if message["type"] != "http.request":
                continue

            body = message.get("body", b"")
            received_bytes += len(body)

            if received_bytes > limit:

                await reject(
                    413,
                    "Request exceeds the allowed size.",
                )
                return

            if body:
                chunks.append(body)

            if not message.get("more_body", False):
                break

        index = 0

        async def replay_receive():

            nonlocal index

            if index < len(chunks):

                body = chunks[index]
                index += 1

                return {
                    "type": "http.request",
                    "body": body,
                    "more_body": index < len(chunks),
                }

            if index == 0:

                index += 1

                return {
                    "type": "http.request",
                    "body": b"",
                    "more_body": False,
                }

            return await receive()

        await self.app(
            scope,
            replay_receive,
            send,
        )


app.add_middleware(RequestSizeLimitMiddleware)


security = HTTPBearer(auto_error=False)


# --------------------------------------------------
# Authentication
# --------------------------------------------------

def get_access_token(
    credentials: Annotated[
        HTTPAuthorizationCredentials | None,
        Depends(security),
    ],
):

    if credentials is None:
        raise HTTPException(
            status_code=401,
            detail="Authentication required.",
        )

    token = credentials.credentials

    if not token or len(token) > 16000:
        raise HTTPException(
            status_code=401,
            detail="Invalid access token.",
        )

    return token


AccessToken = Annotated[str, Depends(get_access_token)]


# --------------------------------------------------
# Request Models
# --------------------------------------------------

class RequestModel(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )


class VersionRequest(RequestModel):

    expected_version: int = Field(
        ge=1,
        strict=True,
    )


class ProcessRequest(VersionRequest):

    allow_ai_processing: bool = Field(
        strict=True,
    )


class RetryRequest(ProcessRequest):

    additional_information: str | None = Field(
        default=None,
        min_length=1,
        max_length=10000,
    )


class ApprovalRequest(VersionRequest):

    action_id: str = Field(
        min_length=1,
        max_length=128,
    )


class DraftEditRequest(ApprovalRequest):

    subject: str = Field(
        min_length=1,
        max_length=250,
    )

    body: str = Field(
        min_length=1,
        max_length=10000,
    )

    expected_draft_id: str = Field(
        min_length=1,
        max_length=128,
    )

    expected_draft_version: int = Field(
        ge=1,
        strict=True,
    )


class ApprovalDecisionRequest(VersionRequest):

    approval_id: str = Field(
        min_length=1,
        max_length=128,
    )

    approved: bool = Field(strict=True)

    feedback: str | None = Field(
        default=None,
        max_length=2000,
    )


class ActionCompletionRequest(ApprovalRequest):

    confirmed: bool = Field(strict=True)

    result_summary: str = Field(
        min_length=1,
        max_length=5000,
    )

    external_reference: str | None = Field(
        default=None,
        max_length=255,
    )


class FollowUpRequest(VersionRequest):

    reason: str = Field(
        min_length=1,
        max_length=5000,
    )

    scheduled_at: str = Field(
        min_length=1,
        max_length=100,
    )

    action_id: str | None = Field(
        default=None,
        max_length=128,
    )


class FollowUpCompletionRequest(VersionRequest):

    followup_id: str = Field(
        min_length=1,
        max_length=128,
    )

    response_summary: str = Field(
        min_length=1,
        max_length=5000,
    )


class ResolveRequest(VersionRequest):

    confirmed: bool = Field(strict=True)

    resolution_summary: str = Field(
        min_length=1,
        max_length=5000,
    )


class DeleteRequest(VersionRequest):

    confirmed: bool = Field(strict=True)


# --------------------------------------------------
# Safe Error Handling
# --------------------------------------------------

@app.exception_handler(RequestValidationError)
async def request_validation_error(request, exc):

    return JSONResponse(
        status_code=422,
        content={
            "detail": (
                "Invalid request. Check the required "
                "fields and input limits."
            )
        },
    )


@app.exception_handler(AuthenticationError)
async def authentication_error(request, exc):

    return JSONResponse(
        status_code=401,
        content={
            "detail": "Invalid or expired authentication."
        },
    )


@app.exception_handler(CaseNotFoundError)
async def case_not_found(request, exc):

    return JSONResponse(
        status_code=404,
        content={"detail": "Case not found."},
    )


@app.exception_handler(VersionConflictError)
async def version_conflict(request, exc):

    return JSONResponse(
        status_code=409,
        content={
            "detail": (
                "Case has changed. Refresh and try again."
            )
        },
    )


async def invalid_operation(request, exc):

    return JSONResponse(
        status_code=400,
        content={
            "detail": "Invalid case operation or input."
        },
    )


for error_type in (
    WorkflowError,
    ApprovalError,
    FollowUpError,
    EvidenceIntakeError,
    DatabaseValidationError,
):

    app.add_exception_handler(
        error_type,
        invalid_operation,
    )


@app.exception_handler(DatabaseError)
async def database_error(request, exc):

    return JSONResponse(
        status_code=503,
        content={
            "detail": "Database temporarily unavailable."
        },
    )


@app.exception_handler(Exception)
async def unexpected_error(request, exc):

    return JSONResponse(
        status_code=500,
        content={
            "detail": "An unexpected error occurred."
        },
    )


@app.middleware("http")
async def security_headers(request: Request, call_next):

    response = await call_next(request)

    response.headers["Cache-Control"] = "no-store"

    response.headers[
        "X-Content-Type-Options"
    ] = "nosniff"

    response.headers[
        "Referrer-Policy"
    ] = "no-referrer"

    return response


# --------------------------------------------------
# Internal Case Operations
# --------------------------------------------------


_usage_lock = Lock()
_usage_history = {}
_active_users = set()

MAX_TRACKED_USERS = 10000
MAX_ACTIVE_WORKFLOWS = 2


@contextmanager
def protect_expensive_operation(user_id, operation):

    now = monotonic()
    limit = 5 if operation == "create" else 3
    key = (str(user_id), operation)

    with _usage_lock:

        for old_key in list(_usage_history):

            history = _usage_history[old_key]

            while history and history[0] <= now - 3600:
                history.popleft()

            if not history:
                del _usage_history[old_key]

        if (
            str(user_id) in _active_users
            or len(_active_users) >= MAX_ACTIVE_WORKFLOWS
        ):
            raise HTTPException(
                status_code=429,
                detail="Processing capacity reached. Try again shortly.",
                headers={"Retry-After": "30"},
            )

        if (
            key not in _usage_history
            and len(_usage_history) >= MAX_TRACKED_USERS
        ):
            raise HTTPException(
                status_code=429,
                detail="Service capacity reached.",
                headers={"Retry-After": "60"},
            )

        history = _usage_history.setdefault(key, deque())

        if len(history) >= limit:

            retry_after = max(
                1,
                int(3600 - (now - history[0])) + 1,
            )

            raise HTTPException(
                status_code=429,
                detail="Hourly processing limit reached.",
                headers={
                    "Retry-After": str(retry_after)
                },
            )

        history.append(now)
        _active_users.add(str(user_id))

    try:
        yield

    finally:

        with _usage_lock:
            _active_users.discard(str(user_id))


def update_owned_case(
    token,
    case_id,
    expected_version,
    operation,
):

    db = get_database_service()

    row = db.get_case(token, case_id)

    if row["version"] != expected_version:

        raise VersionConflictError(
            "Case version conflict."
        )

    updated_state = operation(row["state"])

    return db.update_case(
        token,
        case_id,
        updated_state,
        expected_version,
    )


# --------------------------------------------------
# Public Endpoints
# --------------------------------------------------

@app.get("/api")
def root():

    return {
        "application": "Retrivo",
        "tagline": "Get back what's yours.",
        "version": "0.1.0",
    }


@app.get("/health")
def health():

    return {
        "status": "running",
        "service": "retrivo-api",
    }


@app.get("/api/capabilities")
def capabilities():

    return get_workflow_capabilities()


# --------------------------------------------------
# Case Creation and Evidence Upload
# --------------------------------------------------

@app.post("/api/cases", status_code=201)
async def create_case(
    token: AccessToken,
    user_description: Annotated[
        str,
        Form(min_length=1, max_length=10000),
    ],
    allow_ai_vision: Annotated[
        bool,
        Form(),
    ] = False,
    preferred_response_language: Annotated[
        str | None,
        Form(max_length=50),
    ] = None,
    consumer_country_code: Annotated[
        str | None,
        Form(max_length=2),
    ] = None,
    locale: Annotated[
        str | None,
        Form(max_length=50),
    ] = None,
    user_timezone: Annotated[
        str | None,
        Form(max_length=100),
    ] = None,
    files: Annotated[
        list[UploadFile] | None,
        File(),
    ] = None,
):

    db = get_database_service()

    uploads = []
    total_bytes = 0
    files = files or []

    try:

        # Authenticate before document extraction.

        user_id = await run_in_threadpool(
            db.authenticate_user,
            token,
        )

        with protect_expensive_operation(user_id, "create"):
            if not user_description.strip():

                raise HTTPException(
                    status_code=400,
                    detail="Describe your consumer issue.",
                )

            if len(files) > MAX_FILES:

                raise HTTPException(
                    status_code=413,
                    detail="Maximum 10 files allowed.",
                )

            for uploaded_file in files:

                content = await uploaded_file.read(
                    MAX_FILE_BYTES + 1
                )

                if not content:

                    raise HTTPException(
                        status_code=400,
                        detail="Empty file uploaded.",
                    )

                if len(content) > MAX_FILE_BYTES:

                    raise HTTPException(
                        status_code=413,
                        detail="Maximum file size is 10 MB.",
                    )

                total_bytes += len(content)

                if total_bytes > MAX_TOTAL_BYTES:

                    raise HTTPException(
                        status_code=413,
                        detail="Total upload limit is 25 MB.",
                    )

                uploads.append(
                    UploadedEvidence(
                        filename=uploaded_file.filename,
                        file_bytes=content,
                        allow_ai_vision=allow_ai_vision,
                    )
                )

            state, intake_result = await run_in_threadpool(
                recovery_workflow.create_case,
                user_description,
                uploads,
                preferred_response_language=(
                    preferred_response_language
                ),
                consumer_country_code=(
                    consumer_country_code
                ),
                locale=locale,
                user_timezone=user_timezone,
            )

            row = await run_in_threadpool(
                db.create_case,
                token,
                state,
            )

            return {
                "case": row,
                "intake": {
                    "ready_for_analysis": (
                        intake_result.ready_for_analysis
                    ),
                    "successful_uploads": (
                        intake_result.successful_uploads
                    ),
                    "failed_uploads": (
                        intake_result.failed_uploads
                    ),
                    "duplicate_uploads": (
                        intake_result.duplicate_uploads
                    ),
                    "failures": [
                        failure.model_dump(mode="json")
                        for failure in intake_result.failures
                    ],
                },
            }

    finally:

        for uploaded_file in files:
            await uploaded_file.close()


# --------------------------------------------------
# Case Retrieval
# --------------------------------------------------

@app.get("/api/cases")
def list_cases(
    token: AccessToken,
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
):

    return get_database_service().list_cases(
        token,
        limit,
        offset,
    )


@app.get("/api/cases/{case_id}")
def get_case(
    case_id: str,
    token: AccessToken,
):

    return get_database_service().get_case(
        token,
        case_id,
    )


# --------------------------------------------------
# AI Workflow
# --------------------------------------------------

@app.post("/api/cases/{case_id}/process")
def process_case(
    case_id: str,
    body: ProcessRequest,
    token: AccessToken,
):

    user_id = get_database_service().authenticate_user(token)

    with protect_expensive_operation(user_id, "analysis"):
        return update_owned_case(
            token,
            case_id,
            body.expected_version,
            lambda state: recovery_workflow.process_case(
                state,
                allow_ai_processing=(
                    body.allow_ai_processing
                ),
            ),
        )


# --------------------------------------------------
# Existing Case Retry
# --------------------------------------------------

@app.post("/api/cases/{case_id}/retry")
def retry_case(
    case_id: str,
    body: RetryRequest,
    token: AccessToken,
):

    if body.allow_ai_processing is not True:

        raise HTTPException(
            status_code=400,
            detail=(
                "Explicit AI processing consent "
                "is required."
            ),
        )

    user_id = get_database_service().authenticate_user(token)

    with protect_expensive_operation(user_id, "analysis"):
        return update_owned_case(
            token,
            case_id,
            body.expected_version,
            lambda state: recovery_workflow.retry_case(
                state,
                additional_information=(
                    body.additional_information
                ),
                allow_ai_processing=(
                    body.allow_ai_processing
                ),
            ),
        )


# --------------------------------------------------
# Human Approval
# --------------------------------------------------

@app.post("/api/cases/{case_id}/approval/request")
def request_approval(
    case_id: str,
    body: ApprovalRequest,
    token: AccessToken,
):

    return update_owned_case(
        token,
        case_id,
        body.expected_version,
        lambda state: recovery_workflow.request_approval(
            state,
            body.action_id,
        ),
    )


@app.patch("/api/cases/{case_id}/draft")
def edit_draft(
    case_id: str,
    body: DraftEditRequest,
    token: AccessToken,
):

    return update_owned_case(
        token,
        case_id,
        body.expected_version,
        lambda state: recovery_workflow.edit_draft(
            state,
            body.action_id,
            body.subject,
            body.body,
            body.expected_draft_id,
            body.expected_draft_version,
        ),
    )


@app.post("/api/cases/{case_id}/approval/decide")
def decide_approval(
    case_id: str,
    body: ApprovalDecisionRequest,
    token: AccessToken,
):

    return update_owned_case(
        token,
        case_id,
        body.expected_version,
        lambda state: recovery_workflow.decide_approval(
            state,
            body.approval_id,
            body.approved,
            body.feedback,
        ),
    )


# --------------------------------------------------
# Action Completion
# --------------------------------------------------

@app.post("/api/cases/{case_id}/actions/complete")
def complete_action(
    case_id: str,
    body: ActionCompletionRequest,
    token: AccessToken,
):

    return update_owned_case(
        token,
        case_id,
        body.expected_version,
        lambda state: (
            recovery_workflow.record_action_completion(
                state,
                body.action_id,
                body.confirmed,
                body.result_summary,
                body.external_reference,
            )
        ),
    )


# --------------------------------------------------
# Follow-Up Management
# --------------------------------------------------

@app.post("/api/cases/{case_id}/followups")
def schedule_followup(
    case_id: str,
    body: FollowUpRequest,
    token: AccessToken,
):

    return update_owned_case(
        token,
        case_id,
        body.expected_version,
        lambda state: recovery_workflow.schedule_followup(
            state,
            body.reason,
            body.scheduled_at,
            body.action_id,
        ),
    )


@app.get("/api/cases/{case_id}/followups/due")
def due_followups(
    case_id: str,
    token: AccessToken,
):

    row = get_database_service().get_case(
        token,
        case_id,
    )

    return recovery_workflow.get_due_followups(
        row["state"]
    )


@app.post("/api/cases/{case_id}/followups/complete")
def complete_followup(
    case_id: str,
    body: FollowUpCompletionRequest,
    token: AccessToken,
):

    return update_owned_case(
        token,
        case_id,
        body.expected_version,
        lambda state: recovery_workflow.complete_followup(
            state,
            body.followup_id,
            body.response_summary,
        ),
    )


# --------------------------------------------------
# Case Resolution
# --------------------------------------------------

@app.post("/api/cases/{case_id}/resolve")
def resolve_case(
    case_id: str,
    body: ResolveRequest,
    token: AccessToken,
):

    return update_owned_case(
        token,
        case_id,
        body.expected_version,
        lambda state: recovery_workflow.resolve_case(
            state,
            body.confirmed,
            body.resolution_summary,
        ),
    )


# --------------------------------------------------
# Secure Case Deletion
# --------------------------------------------------

@app.delete("/api/cases/{case_id}")
def delete_case(
    case_id: str,
    body: DeleteRequest,
    token: AccessToken,
):

    return get_database_service().delete_case(
        token,
        case_id,
        body.expected_version,
        body.confirmed,
    )


# --------------------------------------------------
# PRODUCTION FRONTEND
# --------------------------------------------------

from pathlib import Path
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

FRONTEND_DIST = (
    Path(__file__).resolve().parents[2]
    / "frontend"
    / "dist"
)

if (FRONTEND_DIST / "index.html").is_file():

    if (FRONTEND_DIST / "assets").is_dir():

        app.mount(
            "/assets",
            StaticFiles(
                directory=str(FRONTEND_DIST / "assets")
            ),
            name="frontend-assets",
        )

    @app.get("/retrivo.svg", include_in_schema=False)
    def frontend_favicon():

        return FileResponse(
            FRONTEND_DIST / "retrivo.svg",
            media_type="image/svg+xml",
        )

    @app.get("/", include_in_schema=False)
    @app.get("/app", include_in_schema=False)
    def frontend_application():

        return FileResponse(
            FRONTEND_DIST / "index.html",
            media_type="text/html",
        )
