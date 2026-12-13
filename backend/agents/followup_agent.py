from copy import deepcopy
from datetime import datetime, timezone
from uuid import uuid4

from backend.agents.state import (
    AgentState,
    CaseStatus,
    ActionStatus,
    ApprovalStatus,
    ExecutionRecord,
    FollowUpRecord,
)

from backend.agents.approval_agent import (
    load_review_data,
    find_action,
    get_latest_draft,
    ensure_dependencies_completed,
)

from backend.agents.drafting_agent import (
    DRAFTABLE_ACTIONS,
)


MAX_SUMMARY_LENGTH = 5000
MAX_REFERENCE_LENGTH = 255
MAX_FOLLOWUPS = 50


class FollowUpError(Exception):
    pass


def utc_now():

    return datetime.now(timezone.utc).isoformat()


def validate_text(value, maximum_length):

    if not isinstance(value, str):
        raise FollowUpError("Invalid text value.")

    value = value.strip()

    if not value or len(value) > maximum_length:
        raise FollowUpError("Invalid text length.")

    if "\x00" in value:
        raise FollowUpError("Invalid text characters.")

    return value


def normalize_scheduled_at(value):

    if not isinstance(value, str):
        raise FollowUpError("Invalid follow-up date.")

    try:

        parsed = datetime.fromisoformat(
            value.replace("Z", "+00:00")
        )

    except ValueError as exc:

        raise FollowUpError(
            "Use a valid ISO 8601 date and time."
        ) from exc

    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise FollowUpError(
            "A timezone offset is required."
        )

    if parsed <= datetime.now(timezone.utc):
        raise FollowUpError(
            "Follow-up date must be in the future."
        )

    return parsed.astimezone(
        timezone.utc
    ).isoformat()


def ensure_active_case(state):

    if state.get("status") in {
        CaseStatus.RESOLVED.value,
        CaseStatus.CANCELLED.value,
        CaseStatus.FAILED.value,
    }:
        raise FollowUpError(
            "This case is no longer active."
        )


def load_followups(state):

    records = [
        FollowUpRecord.model_validate(item)
        for item in state.get("followups", [])
    ]

    identifiers = [
        item.followup_id
        for item in records
    ]

    if len(identifiers) != len(set(identifiers)):
        raise FollowUpError(
            "Duplicate follow-up identifiers."
        )

    return records


def load_executions(state):

    records = [
        ExecutionRecord.model_validate(item)
        for item in state.get("execution_records", [])
    ]

    identifiers = [
        item.execution_id
        for item in records
    ]

    if len(identifiers) != len(set(identifiers)):
        raise FollowUpError(
            "Duplicate execution identifiers."
        )

    return records


class FollowUpAgent:

    def record_action_completion(
        self,
        state: AgentState,
        action_id: str,
        confirmed: bool,
        result_summary: str,
        external_reference: str | None = None,
    ):

        ensure_active_case(state)

        if confirmed is not True:
            raise FollowUpError(
                "Explicit completion confirmation required."
            )

        result_summary = validate_text(
            result_summary,
            MAX_SUMMARY_LENGTH,
        )

        if external_reference is not None:

            external_reference = validate_text(
                external_reference,
                MAX_REFERENCE_LENGTH,
            )

        plan, drafts, approvals = load_review_data(
            deepcopy(state)
        )

        action = find_action(plan, action_id)

        if action.status != ActionStatus.APPROVED:
            raise FollowUpError(
                "Action must be approved before completion."
            )

        if action.requires_approval is not True:
            raise FollowUpError(
                "Mandatory approval policy is missing."
            )

        ensure_dependencies_completed(
            plan,
            action,
        )

        latest = get_latest_draft(
            drafts,
            action_id,
        )

        if (
            action.action_type.value
            in DRAFTABLE_ACTIONS
            and latest is None
        ):
            raise FollowUpError(
                "Required complaint draft is missing."
            )

        valid_approvals = [
            record
            for record in approvals
            if (
                record.action_id == action_id
                and record.status == ApprovalStatus.APPROVED
                and record.decided_at is not None
                and record.draft_id == (
                    latest.draft_id if latest else None
                )
                and record.draft_version == (
                    latest.version if latest else None
                )
            )
        ]

        if len(valid_approvals) != 1:
            raise FollowUpError(
                "A valid current approval is required."
            )

        approval = valid_approvals[0]

        executions = load_executions(state)

        if any(
            record.action_id == action_id
            and record.status == ActionStatus.COMPLETED
            for record in executions
        ):
            raise FollowUpError(
                "Action completion already recorded."
            )

        execution = ExecutionRecord(
            execution_id=f"exec_{uuid4().hex}",
            action_id=action_id,
            approval_id=approval.approval_id,
            status=ActionStatus.COMPLETED,
            result_summary=(
                "User-reported completion: "
                + result_summary
            ),
            external_reference=external_reference,
            executed_at=utc_now(),
        )

        executions.append(execution)

        action.status = ActionStatus.COMPLETED

        return {
            "recovery_plan": plan.model_dump(
                mode="json"
            ),
            "execution_records": [
                record.model_dump(mode="json")
                for record in executions
            ],
            "status": CaseStatus.FOLLOW_UP_REQUIRED.value,
        }

    def schedule_followup(
        self,
        state: AgentState,
        reason: str,
        scheduled_at: str,
        action_id: str | None = None,
    ):

        ensure_active_case(state)

        reason = validate_text(
            reason,
            MAX_SUMMARY_LENGTH,
        )

        scheduled_at = normalize_scheduled_at(
            scheduled_at
        )

        plan, _, _ = load_review_data(
            deepcopy(state)
        )

        if action_id is not None:
            find_action(plan, action_id)

        followups = load_followups(state)

        if len(followups) >= MAX_FOLLOWUPS:
            raise FollowUpError(
                "Maximum follow-up limit reached."
            )

        if any(
            not item.completed
            and item.action_id == action_id
            and item.scheduled_at == scheduled_at
            and item.reason == reason
            for item in followups
        ):
            raise FollowUpError(
                "Duplicate follow-up already exists."
            )

        followup = FollowUpRecord(
            followup_id=f"followup_{uuid4().hex}",
            action_id=action_id,
            reason=reason,
            scheduled_at=scheduled_at,
            timezone="UTC",
            completed=False,
            created_at=utc_now(),
        )

        followups.append(followup)

        return {
            "followups": [
                item.model_dump(mode="json")
                for item in followups
            ],
        }

    def complete_followup(
        self,
        state: AgentState,
        followup_id: str,
        response_summary: str,
    ):

        ensure_active_case(state)

        response_summary = validate_text(
            response_summary,
            MAX_SUMMARY_LENGTH,
        )

        followups = load_followups(state)

        followup = next(
            (
                item
                for item in followups
                if item.followup_id == followup_id
            ),
            None,
        )

        if followup is None:
            raise FollowUpError(
                "Follow-up not found."
            )

        if followup.completed:
            raise FollowUpError(
                "Follow-up already completed."
            )

        followup.completed = True

        followup.response_summary = (
            "User-reported response: "
            + response_summary
        )

        return {
            "followups": [
                item.model_dump(mode="json")
                for item in followups
            ],
        }

    def get_due_followups(
        self,
        state: AgentState,
    ):

        if state.get("status") in {
            CaseStatus.RESOLVED.value,
            CaseStatus.CANCELLED.value,
            CaseStatus.FAILED.value,
        }:
            return []

        now = datetime.now(timezone.utc)

        due = []

        for item in load_followups(state):

            if item.completed or not item.scheduled_at:
                continue

            try:

                scheduled = datetime.fromisoformat(
                    item.scheduled_at.replace(
                        "Z", "+00:00"
                    )
                )

                if scheduled.tzinfo is None:
                    continue

                if scheduled <= now:

                    due.append(
                        item.model_dump(mode="json")
                    )

            except ValueError:
                continue

        return due

    def resolve_case(
        self,
        state: AgentState,
        confirmed: bool,
        resolution_summary: str,
    ):

        ensure_active_case(state)

        if confirmed is not True:
            raise FollowUpError(
                "Explicit resolution confirmation required."
            )

        resolution_summary = validate_text(
            resolution_summary,
            MAX_SUMMARY_LENGTH,
        )

        plan, _, approvals = load_review_data(
            deepcopy(state)
        )

        followups = load_followups(state)

        if any(
            action.status == ActionStatus.EXECUTING
            for action in plan.actions
        ):
            raise FollowUpError(
                "An action is currently executing."
            )

        # Cancel remaining actions because the consumer
        # has confirmed that the dispute is resolved.

        for action in plan.actions:

            if action.status not in {
                ActionStatus.COMPLETED,
                ActionStatus.CANCELLED,
            }:
                action.status = ActionStatus.CANCELLED

        for record in approvals:

            if record.status in {
                ApprovalStatus.PENDING,
                ApprovalStatus.APPROVED,
            } and any(
                action.action_id == record.action_id
                and action.status == ActionStatus.CANCELLED
                for action in plan.actions
            ):

                record.status = ApprovalStatus.REJECTED

                record.user_feedback = (
                    "Authorization withdrawn because "
                    "the consumer resolved the case."
                )

                record.decided_at = utc_now()

        resolution = FollowUpRecord(
            followup_id=f"followup_{uuid4().hex}",
            reason="Consumer-confirmed case resolution",
            completed=True,
            response_summary=resolution_summary,
            created_at=utc_now(),
        )

        followups.append(resolution)

        return {
            "recovery_plan": plan.model_dump(
                mode="json"
            ),
            "approval_records": [
                item.model_dump(mode="json")
                for item in approvals
            ],
            "followups": [
                item.model_dump(mode="json")
                for item in followups
            ],
            "status": CaseStatus.RESOLVED.value,
            "completed_at": utc_now(),
            "next_agent": None,
        }

    def run(self, state: AgentState):

        # No automatic submission, completion,
        # resolution or external communication.

        if state.get("status") in {
            CaseStatus.RESOLVED.value,
            CaseStatus.CANCELLED.value,
            CaseStatus.FAILED.value,
        }:
            return {}

        return {
            "status": CaseStatus.FOLLOW_UP_REQUIRED.value,
        }


followup_agent = FollowUpAgent()


def run_followup_agent(state: AgentState):

    return followup_agent.run(state)
