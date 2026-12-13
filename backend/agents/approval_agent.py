from copy import deepcopy
from datetime import datetime, timezone
from uuid import uuid4

from backend.agents.state import (
    AgentState,
    RecoveryPlan,
    ComplaintDraft,
    ApprovalRecord,
    ApprovalStatus,
    ActionStatus,
    CaseStatus,
)

from backend.agents.drafting_agent import (
    DRAFTABLE_ACTIONS,
    MAX_SUBJECT_LENGTH,
    MAX_DRAFT_LENGTH,
)


class ApprovalError(Exception):
    pass


def utc_now():

    return datetime.now(
        timezone.utc
    ).isoformat()


def validate_review_state(state):

    allowed_statuses = {
        CaseStatus.DRAFTING.value,
        CaseStatus.AWAITING_APPROVAL.value,
        CaseStatus.APPROVED.value,
        CaseStatus.REJECTED.value,
        CaseStatus.FOLLOW_UP_REQUIRED.value,
    }

    if state.get("status") not in allowed_statuses:
        raise ApprovalError(
            "Case is not available for review."
        )

    if state.get("approval_required") is not True:
        raise ApprovalError(
            "Mandatory approval policy is missing."
        )


def load_review_data(state):

    validate_review_state(state)

    raw_plan = state.get("recovery_plan")

    if not raw_plan:
        raise ApprovalError(
            "Recovery plan is unavailable."
        )

    plan = RecoveryPlan.model_validate(raw_plan)

    drafts = [
        ComplaintDraft.model_validate(item)
        for item in state.get("drafts", [])
    ]

    approvals = [
        ApprovalRecord.model_validate(item)
        for item in state.get("approval_records", [])
    ]

    action_ids = [
        action.action_id
        for action in plan.actions
    ]

    if len(action_ids) != len(set(action_ids)):
        raise ApprovalError(
            "Duplicate recovery action identifiers."
        )

    draft_ids = [
        draft.draft_id
        for draft in drafts
    ]

    if len(draft_ids) != len(set(draft_ids)):
        raise ApprovalError(
            "Duplicate draft identifiers."
        )

    approval_ids = [
        record.approval_id
        for record in approvals
    ]

    if len(approval_ids) != len(set(approval_ids)):
        raise ApprovalError(
            "Duplicate approval identifiers."
        )

    known_actions = set(action_ids)

    if any(
        draft.action_id not in known_actions
        for draft in drafts
    ):
        raise ApprovalError(
            "Unknown draft action reference."
        )

    if any(
        record.action_id not in known_actions
        for record in approvals
    ):
        raise ApprovalError(
            "Unknown approval action reference."
        )

    return plan, drafts, approvals


def find_action(plan, action_id):

    for action in plan.actions:

        if action.action_id == action_id:
            return action

    raise ApprovalError(
        "Recovery action not found."
    )


def get_latest_draft(drafts, action_id):

    matching = [
        draft
        for draft in drafts
        if draft.action_id == action_id
    ]

    if not matching:
        return None

    versions = [
        draft.version
        for draft in matching
    ]

    if len(versions) != len(set(versions)):
        raise ApprovalError(
            "Duplicate draft versions."
        )

    return max(
        matching,
        key=lambda draft: draft.version,
    )


def ensure_dependencies_completed(plan, action):

    completed_ids = {
        item.action_id
        for item in plan.actions
        if item.status == ActionStatus.COMPLETED
    }

    if not set(action.dependencies).issubset(
        completed_ids
    ):
        raise ApprovalError(
            "Complete prerequisite actions first."
        )


def validate_editable_action(action):

    allowed = {
        ActionStatus.PENDING,
        ActionStatus.AWAITING_APPROVAL,
        ActionStatus.APPROVED,
        ActionStatus.REJECTED,
    }

    if action.status not in allowed:
        raise ApprovalError(
            "This action cannot be modified."
        )


def serialize_review_update(
    plan,
    drafts,
    approvals,
    status,
):

    return {
        "recovery_plan": plan.model_dump(
            mode="json"
        ),
        "drafts": [
            draft.model_dump(mode="json")
            for draft in drafts
        ],
        "approval_records": [
            record.model_dump(mode="json")
            for record in approvals
        ],
        "status": status.value,
    }


class ApprovalAgent:

    def request_approval(
        self,
        state: AgentState,
        action_id: str,
    ):

        plan, drafts, approvals = load_review_data(
            deepcopy(state)
        )

        action = find_action(plan, action_id)

        if action.status not in {
            ActionStatus.PENDING,
            ActionStatus.REJECTED,
        }:
            raise ApprovalError(
                "Action is not ready for approval."
            )

        if action.requires_approval is not True:
            raise ApprovalError(
                "Action approval policy is invalid."
            )

        ensure_dependencies_completed(plan, action)

        draft = get_latest_draft(
            drafts,
            action_id,
        )

        if (
            action.action_type.value
            in DRAFTABLE_ACTIONS
            and draft is None
        ):
            raise ApprovalError(
                "A complaint draft is required."
            )

        if any(
            record.action_id == action_id
            and record.status == ApprovalStatus.PENDING
            for record in approvals
        ):
            raise ApprovalError(
                "An approval request already exists."
            )

        record = ApprovalRecord(
            approval_id=f"approval_{uuid4().hex}",
            action_id=action_id,
            draft_id=draft.draft_id if draft else None,
            draft_version=draft.version if draft else None,
            status=ApprovalStatus.PENDING,
            requested_at=utc_now(),
        )

        approvals.append(record)

        action.status = ActionStatus.AWAITING_APPROVAL

        return serialize_review_update(
            plan,
            drafts,
            approvals,
            CaseStatus.AWAITING_APPROVAL,
        )

    def edit_draft(
        self,
        state: AgentState,
        action_id: str,
        subject: str,
        body: str,
        expected_draft_id: str,
        expected_version: int,
    ):

        plan, drafts, approvals = load_review_data(
            deepcopy(state)
        )

        action = find_action(plan, action_id)

        validate_editable_action(action)

        current = get_latest_draft(
            drafts,
            action_id,
        )

        if current is None:
            raise ApprovalError(
                "Complaint draft not found."
            )

        if (
            current.draft_id != expected_draft_id
            or current.version != expected_version
        ):
            raise ApprovalError(
                "Draft changed. Reload before editing."
            )

        if not isinstance(subject, str):
            raise ApprovalError(
                "Invalid draft subject."
            )

        if not isinstance(body, str):
            raise ApprovalError(
                "Invalid draft body."
            )

        subject = subject.strip()
        body = body.strip()

        if not 1 <= len(subject) <= MAX_SUBJECT_LENGTH:
            raise ApprovalError(
                "Invalid draft subject length."
            )

        if not 1 <= len(body) <= MAX_DRAFT_LENGTH:
            raise ApprovalError(
                "Invalid draft body length."
            )

        if any(
            char in subject
            for char in ("\r", "\n", "\x00")
        ):
            raise ApprovalError(
                "Invalid subject characters."
            )

        if "\x00" in body:
            raise ApprovalError(
                "Invalid draft body characters."
            )

        revised = ComplaintDraft(
            draft_id=f"draft_{uuid4().hex}",
            action_id=action_id,
            recipient=None,
            subject=subject,
            body=body,
            language=current.language,
            jurisdiction=None,
            evidence_ids=current.evidence_ids.copy(),
            version=current.version + 1,
            created_at=utc_now(),
        )

        drafts.append(revised)

        # Invalidate approvals for older draft versions.

        for record in approvals:

            if (
                record.action_id == action_id
                and record.status in {
                    ApprovalStatus.PENDING,
                    ApprovalStatus.APPROVED,
                }
            ):

                record.status = ApprovalStatus.REJECTED

                record.user_feedback = (
                    "Approval invalidated by draft revision."
                )

                record.decided_at = utc_now()

        action.status = ActionStatus.PENDING

        return serialize_review_update(
            plan,
            drafts,
            approvals,
            CaseStatus.AWAITING_APPROVAL,
        )

    def decide(
        self,
        state: AgentState,
        approval_id: str,
        approved: bool,
        feedback: str | None = None,
    ):

        if type(approved) is not bool:
            raise ApprovalError(
                "Explicit approval decision required."
            )

        if feedback is not None:

            if not isinstance(feedback, str):
                raise ApprovalError(
                    "Invalid approval feedback."
                )

            if len(feedback) > 2000:
                raise ApprovalError(
                    "Approval feedback is too long."
                )

        plan, drafts, approvals = load_review_data(
            deepcopy(state)
        )

        record = next(
            (
                item
                for item in approvals
                if item.approval_id == approval_id
            ),
            None,
        )

        if record is None:
            raise ApprovalError(
                "Approval request not found."
            )

        if record.status != ApprovalStatus.PENDING:
            raise ApprovalError(
                "Approval request is no longer pending."
            )

        action = find_action(
            plan,
            record.action_id,
        )

        if action.status != ActionStatus.AWAITING_APPROVAL:
            raise ApprovalError(
                "Action is not awaiting approval."
            )

        if action.requires_approval is not True:
            raise ApprovalError(
                "Invalid action approval policy."
            )

        latest = get_latest_draft(
            drafts,
            action.action_id,
        )

        if (
            action.action_type.value in DRAFTABLE_ACTIONS
            and latest is None
        ):
            raise ApprovalError(
                "Required complaint draft is missing."
            )

        if latest is not None:

            if (
                record.draft_id != latest.draft_id
                or record.draft_version != latest.version
            ):
                raise ApprovalError(
                    "Approval refers to an outdated draft."
                )

        elif (
            record.draft_id is not None
            or record.draft_version is not None
        ):
            raise ApprovalError(
                "Invalid approval draft reference."
            )

        if approved:

            ensure_dependencies_completed(
                plan,
                action,
            )

            record.status = ApprovalStatus.APPROVED
            action.status = ActionStatus.APPROVED

            status = CaseStatus.APPROVED

        else:

            record.status = ApprovalStatus.REJECTED
            action.status = ActionStatus.REJECTED

            status = CaseStatus.AWAITING_APPROVAL

        record.user_feedback = feedback
        record.decided_at = utc_now()

        return serialize_review_update(
            plan,
            drafts,
            approvals,
            status,
        )

    def run(self, state: AgentState):

        # Graph execution must never approve on behalf
        # of the consumer.

        if state.get("status") not in {
            CaseStatus.DRAFTING.value,
            CaseStatus.AWAITING_APPROVAL.value,
        }:
            return {}

        return {
            "status": CaseStatus.AWAITING_APPROVAL.value,
        }


approval_agent = ApprovalAgent()


def run_approval_agent(state: AgentState):

    return approval_agent.run(state)