import json
import os
import re

from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit
from uuid import UUID

import httpx

from dotenv import load_dotenv

from backend.agents.state import CaseStatus


PROJECT_ROOT = Path(__file__).resolve().parents[2]

load_dotenv(
    dotenv_path=PROJECT_ROOT / ".env"
)

MAX_STATE_BYTES = 2_000_000
MAX_LIST_LIMIT = 100
REQUEST_TIMEOUT = 20

CASE_ID_PATTERN = re.compile(
    r"^[A-Za-z0-9_-]{1,128}$"
)


class DatabaseError(Exception):
    pass


class DatabaseConfigurationError(DatabaseError):
    pass


class AuthenticationError(DatabaseError):
    pass


class CaseNotFoundError(DatabaseError):
    pass


class VersionConflictError(DatabaseError):
    pass


class DatabaseValidationError(DatabaseError):
    pass


def utc_now():

    return datetime.now(
        timezone.utc
    ).isoformat()


def validate_case_id(case_id):

    if (
        not isinstance(case_id, str)
        or not CASE_ID_PATTERN.fullmatch(case_id)
    ):
        raise DatabaseValidationError(
            "Invalid case identifier."
        )

    return case_id


def validate_version(version):

    if type(version) is not int or version < 1:
        raise DatabaseValidationError(
            "Invalid case version."
        )

    return version


def validate_state(state):

    if not isinstance(state, dict):
        raise DatabaseValidationError(
            "Case state must be an object."
        )

    validate_case_id(
        state.get("case_id")
    )

    valid_statuses = {
        status.value
        for status in CaseStatus
    }

    if state.get("status") not in valid_statuses:
        raise DatabaseValidationError(
            "Invalid case status."
        )

    if state.get("approval_required") is not True:
        raise DatabaseValidationError(
            "Mandatory approval policy is missing."
        )

    if state.get("store_user_documents") is not False:
        raise DatabaseValidationError(
            "Raw document storage is disabled."
        )

    try:

        encoded = json.dumps(
            state,
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")

    except (TypeError, ValueError, UnicodeError) as exc:

        raise DatabaseValidationError(
            "Case state is not valid JSON."
        ) from exc

    if len(encoded) > MAX_STATE_BYTES:
        raise DatabaseValidationError(
            "Case storage limit exceeded."
        )

    return json.loads(encoded)


class DatabaseService:

    def __init__(self):

        self.url = os.getenv(
            "SUPABASE_URL", ""
        ).strip().rstrip("/")

        self.publishable_key = os.getenv(
            "SUPABASE_PUBLISHABLE_KEY", ""
        ).strip()

        self.secret_key = os.getenv(
            "SUPABASE_SECRET_KEY", ""
        ).strip()

        self.validate_configuration()

    def validate_configuration(self):

        try:

            parsed = urlsplit(self.url)

            valid_url = (
                parsed.scheme == "https"
                and bool(parsed.hostname)
                and parsed.hostname.endswith(".supabase.co")
                and parsed.port in {None, 443}
                and not parsed.path
                and not parsed.query
                and not parsed.fragment
                and not parsed.username
                and not parsed.password
            )

        except ValueError:

            valid_url = False

        if not valid_url:
            raise DatabaseConfigurationError(
                "Invalid Supabase project URL."
            )

        if not self.publishable_key.startswith(
            "sb_publishable_"
        ):
            raise DatabaseConfigurationError(
                "Publishable key is missing or invalid."
            )

        if not self.secret_key.startswith(
            "sb_secret_"
        ):
            raise DatabaseConfigurationError(
                "Secret key is missing or invalid."
            )

    def _request(
        self,
        method,
        path,
        headers,
        params=None,
        payload=None,
    ):

        try:

            with httpx.Client(
                timeout=REQUEST_TIMEOUT,
                follow_redirects=False,
                trust_env=False,
            ) as client:

                response = client.request(
                    method=method,
                    url=f"{self.url}{path}",
                    headers=headers,
                    params=params,
                    json=payload,
                )

                return response

        except httpx.HTTPError:

            raise DatabaseError(
                "Database service is temporarily unavailable."
            ) from None

    def _read_json(self, response):

        try:

            return response.json()

        except ValueError:

            raise DatabaseError(
                "Invalid database response."
            ) from None

    def _read_rows(self, response):

        rows = self._read_json(response)

        if not isinstance(rows, list):
            raise DatabaseError(
                "Unexpected database response."
            )

        return rows

    def _backend_headers(self):

        return {
            "apikey": self.secret_key,
            "Content-Type": "application/json",
            "Prefer": "return=representation",
        }

    def authenticate_user(self, access_token):

        if (
            not isinstance(access_token, str)
            or not access_token.strip()
            or len(access_token) > 16000
            or "\r" in access_token
            or "\n" in access_token
        ):
            raise AuthenticationError(
                "Valid authentication is required."
            )

        response = self._request(
            method="GET",
            path="/auth/v1/user",
            headers={
                "apikey": self.publishable_key,
                "Authorization": (
                    f"Bearer {access_token.strip()}"
                ),
            },
        )

        if response.status_code in {401, 403}:
            raise AuthenticationError(
                "Session is invalid or expired."
            )

        if response.status_code != 200:
            raise DatabaseError(
                "Authentication service unavailable."
            )

        data = self._read_json(response)

        if not isinstance(data, dict):
            raise AuthenticationError(
                "Invalid authentication response."
            )

        try:

            return str(
                UUID(data["id"])
            )

        except (KeyError, ValueError, TypeError):

            raise AuthenticationError(
                "Invalid authenticated user."
            ) from None

    def create_case(
        self,
        access_token,
        state,
    ):

        user_id = self.authenticate_user(
            access_token
        )

        state = validate_state(state)

        now = utc_now()

        state["updated_at"] = now

        payload = {
            "case_id": state["case_id"],
            "user_id": user_id,
            "status": state["status"],
            "state": state,
            "version": 1,
            "created_at": now,
            "updated_at": now,
        }

        response = self._request(
            method="POST",
            path="/rest/v1/cases",
            headers=self._backend_headers(),
            payload=payload,
        )

        if response.status_code == 409:
            raise VersionConflictError(
                "Case identifier already exists."
            )

        if response.status_code != 201:
            raise DatabaseError(
                "Unable to create case."
            )

        rows = self._read_rows(response)

        if len(rows) != 1:
            raise DatabaseError(
                "Case creation could not be confirmed."
            )

        return rows[0]

    def get_case(
        self,
        access_token,
        case_id,
    ):

        user_id = self.authenticate_user(
            access_token
        )

        case_id = validate_case_id(case_id)

        response = self._request(
            method="GET",
            path="/rest/v1/cases",
            headers=self._backend_headers(),
            params={
                "case_id": f"eq.{case_id}",
                "user_id": f"eq.{user_id}",
                "select": "*",
                "limit": 1,
            },
        )

        if response.status_code != 200:
            raise DatabaseError(
                "Unable to retrieve case."
            )

        rows = self._read_rows(response)

        if not rows:
            raise CaseNotFoundError(
                "Case not found."
            )

        return rows[0]

    def list_cases(
        self,
        access_token,
        limit=20,
        offset=0,
    ):

        user_id = self.authenticate_user(
            access_token
        )

        if (
            type(limit) is not int
            or not 1 <= limit <= MAX_LIST_LIMIT
        ):
            raise DatabaseValidationError(
                "Invalid list limit."
            )

        if type(offset) is not int or offset < 0:
            raise DatabaseValidationError(
                "Invalid list offset."
            )

        response = self._request(
            method="GET",
            path="/rest/v1/cases",
            headers=self._backend_headers(),
            params={
                "user_id": f"eq.{user_id}",
                "select": (
                    "case_id,status,version,"
                    "created_at,updated_at"
                ),
                "order": "updated_at.desc,case_id.asc",
                "limit": limit,
                "offset": offset,
            },
        )

        if response.status_code != 200:
            raise DatabaseError(
                "Unable to list cases."
            )

        return self._read_rows(response)

    def update_case(
        self,
        access_token,
        case_id,
        state,
        expected_version,
    ):

        user_id = self.authenticate_user(
            access_token
        )

        case_id = validate_case_id(case_id)

        expected_version = validate_version(
            expected_version
        )

        state = validate_state(state)

        if state["case_id"] != case_id:
            raise DatabaseValidationError(
                "Case identifier mismatch."
            )

        now = utc_now()

        state["updated_at"] = now

        payload = {
            "status": state["status"],
            "state": state,
            "version": expected_version + 1,
            "updated_at": now,
        }

        response = self._request(
            method="PATCH",
            path="/rest/v1/cases",
            headers=self._backend_headers(),
            params={
                "case_id": f"eq.{case_id}",
                "user_id": f"eq.{user_id}",
                "version": f"eq.{expected_version}",
            },
            payload=payload,
        )

        if response.status_code != 200:
            raise DatabaseError(
                "Unable to update case."
            )

        rows = self._read_rows(response)

        if not rows:
            raise VersionConflictError(
                "Case unavailable or changed. Reload and retry."
            )

        if len(rows) != 1:
            raise DatabaseError(
                "Unexpected case update result."
            )

        return rows[0]

    def delete_case(
        self,
        access_token,
        case_id,
        expected_version,
        confirmed,
    ):

        if confirmed is not True:
            raise DatabaseValidationError(
                "Explicit deletion confirmation required."
            )

        user_id = self.authenticate_user(
            access_token
        )

        case_id = validate_case_id(case_id)

        expected_version = validate_version(
            expected_version
        )

        response = self._request(
            method="DELETE",
            path="/rest/v1/cases",
            headers=self._backend_headers(),
            params={
                "case_id": f"eq.{case_id}",
                "user_id": f"eq.{user_id}",
                "version": f"eq.{expected_version}",
            },
        )

        if response.status_code != 200:
            raise DatabaseError(
                "Unable to delete case."
            )

        rows = self._read_rows(response)

        if not rows:
            raise VersionConflictError(
                "Case unavailable or changed. Reload and retry."
            )

        if len(rows) != 1:
            raise DatabaseError(
                "Unexpected case deletion result."
            )

        return {
            "case_id": case_id,
            "deleted": True,
        }


def get_database_service():

    return DatabaseService()