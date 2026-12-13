
from enum import Enum

from backend.agents.state import (
    AgentState,
    CaseStatus,
    ApprovalStatus,
    ActionStatus,
    RecoveryPlan,
    ApprovalRecord,
    ComplaintDraft,
)

from pydantic import ValidationError


# ============================================================
# ROUTING DESTINATIONS
# ============================================================

class Route(str, Enum):

    EVIDENCE = "evidence_agent"

    ANALYSIS = "analysis_agent"

    PLANNING = "planning_agent"

    DRAFTING = "drafting_agent"

    APPROVAL = "approval_agent"

    EXECUTION = "execution_agent"

    FOLLOW_UP = "followup_agent"

    END = "__end__"


# ============================================================
# TERMINAL CASE STATES
# ============================================================

TERMINAL_STATUSES = frozenset({

    CaseStatus.RESOLVED.value,

    CaseStatus.FAILED.value,

    CaseStatus.CANCELLED.value,

    CaseStatus.REJECTED.value,

})


# ============================================================
# WORKFLOW SAFETY CHECKS
# ============================================================

def is_terminal_state(
    state: AgentState,
) -> bool:

    return state["status"] in TERMINAL_STATUSES


def has_reached_step_limit(
    state: AgentState,
) -> bool:

    step_count = state["step_count"]

    max_steps = state["max_steps"]

    if type(step_count) is not int:

        return True

    if type(max_steps) is not int:

        return True

    if step_count < 0 or max_steps <= 0:

        return True

    return step_count >= max_steps


def has_fatal_error(
    state: AgentState,
) -> bool:

    return any(

        error.get("recoverable") is not True

        for error in state.get("errors", [])

    )


def should_stop(
    state: AgentState,
) -> bool:

    return (

        is_terminal_state(state)

        or has_reached_step_limit(state)

        or has_fatal_error(state)

    )


# ============================================================
# INFORMATION CHECKS
# ============================================================

def needs_more_information(
    state: AgentState,
) -> bool:

    if state["status"] == CaseStatus.NEEDS_INFORMATION.value:

        return True

    if not state.get("analysis"):

        return True

    if state.get("missing_information"):

        return True

    analysis = state["analysis"]

    if analysis.get("missing_information"):

        return True

    if analysis.get("conflicting_information"):

        return True

    return False


# ============================================================
# RECOVERY PLAN VALIDATION
# ============================================================

def get_valid_plan(
    state: AgentState,
) -> RecoveryPlan | None:

    raw_plan = state.get("recovery_plan")

    if not raw_plan:

        return None

    try:

        plan = RecoveryPlan.model_validate(raw_plan)

    except (ValidationError, TypeError):

        return None

    if not plan.actions:

        return None

    action_ids = [

        action.action_id

        for action in plan.actions

    ]

    if len(action_ids) != len(set(action_ids)):

        return None

    return plan


def has_recovery_plan(
    state: AgentState,
) -> bool:

    return get_valid_plan(state) is not None


# ============================================================
# APPROVAL VALIDATION
# ============================================================

def get_valid_approvals(
    state: AgentState,
) -> list[ApprovalRecord]:

    approvals = []

    for record in state.get("approval_records", []):

        try:

            approval = ApprovalRecord.model_validate(
                record
            )

        except (ValidationError, TypeError):

            return []

        approvals.append(approval)

    return approvals


def get_valid_drafts(
    state: AgentState,
) -> list[ComplaintDraft]:

    drafts = []

    for record in state.get("drafts", []):

        try:

            draft = ComplaintDraft.model_validate(
                record
            )

        except (ValidationError, TypeError):

            return []

        drafts.append(draft)

    return drafts


def has_valid_human_approval(
    state: AgentState,
    action_id: str,
) -> bool:

    # Never permit approval protection to be disabled.

    if state.get("approval_required") is not True:

        return False

    plan = get_valid_plan(state)

    if plan is None:

        return False

    matching_actions = [

        action

        for action in plan.actions

        if action.action_id == action_id

    ]

    if len(matching_actions) != 1:

        return False

    action = matching_actions[0]

    if action.status != ActionStatus.APPROVED:

        return False

    approvals = [

        approval

        for approval in get_valid_approvals(state)

        if approval.action_id == action_id

    ]

    # Ambiguous or duplicate approval records
    # must be resolved before execution.

    if len(approvals) != 1:

        return False

    approval = approvals[0]

    if approval.status != ApprovalStatus.APPROVED:

        return False

    if not approval.decided_at:

        return False

    drafts = [

        draft

        for draft in get_valid_drafts(state)

        if draft.action_id == action_id

    ]

    # If drafts exist, approval must reference
    # the latest draft and its exact version.

    if drafts:

        latest_version = max(

            draft.version

            for draft in drafts

        )

        latest_drafts = [

            draft

            for draft in drafts

            if draft.version == latest_version

        ]

        if len(latest_drafts) != 1:

            return False

        latest_draft = latest_drafts[0]

        if approval.draft_id != latest_draft.draft_id:

            return False

        if approval.draft_version != latest_draft.version:

            return False

    else:

        if approval.draft_id is not None:

            return False

        if approval.draft_version is not None:

            return False

    return True


# ============================================================
# ACTION DEPENDENCY CHECKS
# ============================================================

def dependencies_completed(
    state: AgentState,
    action_id: str,
) -> bool:

    plan = get_valid_plan(state)

    if plan is None:

        return False

    actions = {

        action.action_id: action

        for action in plan.actions

    }

    action = actions.get(action_id)

    if action is None:

        return False

    for dependency_id in action.dependencies:

        if dependency_id == action_id:

            return False

        dependency = actions.get(dependency_id)

        if dependency is None:

            return False

        if dependency.status != ActionStatus.COMPLETED:

            return False

    return True


# ============================================================
# EXECUTION ELIGIBILITY
# ============================================================

def get_executable_action_ids(
    state: AgentState,
) -> list[str]:

    if should_stop(state):

        return []

    if state["status"] != CaseStatus.APPROVED.value:

        return []

    plan = get_valid_plan(state)

    if plan is None:

        return []

    executable = []

    for action in sorted(

        plan.actions,

        key=lambda item: item.priority,

    ):

        if action.status != ActionStatus.APPROVED:

            continue

        if not has_valid_human_approval(

            state,

            action.action_id,

        ):

            continue

        if not dependencies_completed(

            state,

            action.action_id,

        ):

            continue

        # Prevent execution of actions already recorded
        # as completed or currently executing.

        already_processed = any(

            record.get("action_id") == action.action_id

            and record.get("status") in {

                ActionStatus.COMPLETED.value,

                ActionStatus.EXECUTING.value,

            }

            for record in state.get(
                "execution_records",
                [],
            )

        )

        if already_processed:

            continue

        executable.append(action.action_id)

    return executable


def can_execute(
    state: AgentState,
) -> bool:

    return bool(

        get_executable_action_ids(state)

    )


# ============================================================
# ROUTING AFTER EVIDENCE COLLECTION
# ============================================================

def route_after_evidence(
    state: AgentState,
) -> str:

    if should_stop(state):

        return Route.END.value

    if state["status"] == CaseStatus.NEEDS_INFORMATION.value:

        return Route.END.value

    return Route.ANALYSIS.value


# ============================================================
# ROUTING AFTER CASE ANALYSIS
# ============================================================

def route_after_analysis(
    state: AgentState,
) -> str:

    if should_stop(state):

        return Route.END.value

    if needs_more_information(state):

        return Route.END.value

    return Route.PLANNING.value


# ============================================================
# ROUTING AFTER RECOVERY PLANNING
# ============================================================

def route_after_planning(
    state: AgentState,
) -> str:

    if should_stop(state):

        return Route.END.value

    if not has_recovery_plan(state):

        return Route.END.value

    return Route.DRAFTING.value


# ============================================================
# ROUTING AFTER COMPLAINT DRAFTING
# ============================================================

def route_after_drafting(
    state: AgentState,
) -> str:

    if should_stop(state):

        return Route.END.value

    if not has_recovery_plan(state):

        return Route.END.value

    if not get_valid_drafts(state):

        return Route.END.value

    return Route.APPROVAL.value


# ============================================================
# ROUTING AFTER HUMAN APPROVAL
# ============================================================

def route_after_approval(
    state: AgentState,
) -> str:

    if should_stop(state):

        return Route.END.value

    if can_execute(state):

        return Route.EXECUTION.value

    # Pending, rejected, invalid or outdated
    # approvals must never trigger execution.

    return Route.END.value


# ============================================================
# ROUTING AFTER EXECUTION
# ============================================================

def route_after_execution(
    state: AgentState,
) -> str:

    if should_stop(state):

        return Route.END.value

    completed_actions = [

        record

        for record in state.get(
            "execution_records",
            [],
        )

        if record.get("status")
        == ActionStatus.COMPLETED.value

    ]

    if not completed_actions:

        return Route.END.value

    return Route.FOLLOW_UP.value


# ============================================================
# ROUTING AFTER FOLLOW-UP
# ============================================================

def route_after_followup(
    state: AgentState,
) -> str:

    # Stop the current workflow invocation.
    # Future follow-ups will be resumed separately.

    return Route.END.value
