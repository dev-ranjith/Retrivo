
import json

import pytest

from backend.agents.state import (
    ActionStatus,
    ActionType,
    AgentError,
    AgentName,
    ApprovalRecord,
    ApprovalStatus,
    CaseAnalysis,
    CaseStatus,
    CaseType,
    ComplaintDraft,
    ExecutionRecord,
    RecoveryAction,
    RecoveryPlan,
    create_initial_state,
    utc_now,
)

from backend.agents.conditions import (
    Route,
    is_terminal_state,
    has_reached_step_limit,
    has_fatal_error,
    should_stop,
    needs_more_information,
    get_valid_plan,
    has_recovery_plan,
    has_valid_human_approval,
    dependencies_completed,
    get_executable_action_ids,
    can_execute,
    route_after_evidence,
    route_after_analysis,
    route_after_planning,
    route_after_drafting,
    route_after_approval,
    route_after_execution,
    route_after_followup,
)


# ============================================================
# SYNTHETIC TEST STATE FACTORY
# ============================================================

def create_test_state():

    return create_initial_state(
        "I paid INR 3000 for an online order "
        "and received only INR 1000 as a refund."
    )


def create_analyzed_state():

    state = create_test_state()

    analysis = CaseAnalysis(
        case_type=CaseType.REFUND_PENDING,
        merchant_name="Sample Merchant",
        issue_summary="Partial refund received.",
        confidence=0.95,
    )

    state["analysis"] = analysis.model_dump(
        mode="json"
    )

    state["case_type"] = (
        CaseType.REFUND_PENDING.value
    )

    state["status"] = CaseStatus.ANALYZING.value

    return state


def create_planned_state():

    state = create_analyzed_state()

    action = RecoveryAction(
        action_type=ActionType.REQUEST_REFUND,
        title="Request remaining refund",
        description="Request INR 2000 from merchant.",
    )

    plan = RecoveryPlan(
        objective="Recover remaining refund",
        actions=[action],
    )

    state["recovery_plan"] = plan.model_dump(
        mode="json"
    )

    state["status"] = CaseStatus.PLANNING.value

    return state, action


def create_drafted_state():

    state, action = create_planned_state()

    draft = ComplaintDraft(
        action_id=action.action_id,
        recipient="support@example.com",
        subject="Pending refund request",
        body="Please review the remaining INR 2000.",
    )

    state["drafts"] = [
        draft.model_dump(mode="json")
    ]

    state["status"] = CaseStatus.DRAFTING.value

    return state, action, draft


def create_approved_state():

    state, action, draft = create_drafted_state()

    approval = ApprovalRecord(
        action_id=action.action_id,
        draft_id=draft.draft_id,
        draft_version=draft.version,
        status=ApprovalStatus.APPROVED,
        decided_at=utc_now(),
    )

    state["approval_records"] = [
        approval.model_dump(mode="json")
    ]

    state["recovery_plan"]["actions"][0][
        "status"
    ] = ActionStatus.APPROVED.value

    state["status"] = CaseStatus.APPROVED.value

    return state, action, draft, approval


# ============================================================
# TEST 01: INITIAL WORKFLOW ROUTING
# ============================================================

def test_initial_workflow_routing():

    state = create_test_state()

    assert route_after_evidence(state) == (
        Route.ANALYSIS.value
    )

    assert not should_stop(state)


# ============================================================
# TEST 02: TERMINAL CASE STATES
# ============================================================

def test_terminal_case_states():

    state = create_test_state()

    statuses = [
        CaseStatus.RESOLVED,
        CaseStatus.FAILED,
        CaseStatus.CANCELLED,
        CaseStatus.REJECTED,
    ]

    for status in statuses:

        state["status"] = status.value

        assert is_terminal_state(state)

        assert should_stop(state)

        assert route_after_evidence(state) == (
            Route.END.value
        )


# ============================================================
# TEST 03: ACTIVE CASE STATE
# ============================================================

def test_active_case_state():

    state = create_test_state()

    assert not is_terminal_state(state)


# ============================================================
# TEST 04: WORKFLOW STEP LIMIT
# ============================================================

def test_workflow_step_limit():

    state = create_test_state()

    state["step_count"] = state["max_steps"]

    assert has_reached_step_limit(state)

    assert should_stop(state)

    assert route_after_evidence(state) == (
        Route.END.value
    )


# ============================================================
# TEST 05: INVALID STEP COUNTER
# ============================================================

def test_invalid_step_counter():

    state = create_test_state()

    state["step_count"] = -1

    assert has_reached_step_limit(state)

    state["step_count"] = "invalid"

    assert has_reached_step_limit(state)

    state["step_count"] = True

    assert has_reached_step_limit(state)


# ============================================================
# TEST 06: INVALID MAXIMUM STEPS
# ============================================================

def test_invalid_maximum_steps():

    state = create_test_state()

    state["max_steps"] = 0

    assert has_reached_step_limit(state)

    state["max_steps"] = -10

    assert has_reached_step_limit(state)

    state["max_steps"] = "invalid"

    assert has_reached_step_limit(state)


# ============================================================
# TEST 07: FATAL ERROR PROTECTION
# ============================================================

def test_fatal_error_protection():

    state = create_test_state()

    error = AgentError(
        agent=AgentName.EVIDENCE,
        error_code="FATAL_ERROR",
        message="Synthetic fatal error.",
        recoverable=False,
    )

    state["errors"].append(
        error.model_dump(mode="json")
    )

    assert has_fatal_error(state)

    assert should_stop(state)

    assert route_after_evidence(state) == (
        Route.END.value
    )


# ============================================================
# TEST 08: RECOVERABLE ERROR
# ============================================================

def test_recoverable_error():

    state = create_test_state()

    error = AgentError(
        agent=AgentName.EVIDENCE,
        error_code="TEMPORARY_ERROR",
        message="Synthetic recoverable error.",
        recoverable=True,
    )

    state["errors"].append(
        error.model_dump(mode="json")
    )

    assert not has_fatal_error(state)

    assert not should_stop(state)


# ============================================================
# TEST 09: MISSING CASE ANALYSIS
# ============================================================

def test_missing_case_analysis():

    state = create_test_state()

    assert needs_more_information(state)

    assert route_after_analysis(state) == (
        Route.END.value
    )


# ============================================================
# TEST 10: MISSING USER INFORMATION
# ============================================================

def test_missing_user_information():

    state = create_analyzed_state()

    state["missing_information"] = [
        "Order reference"
    ]

    assert needs_more_information(state)

    assert route_after_analysis(state) == (
        Route.END.value
    )


# ============================================================
# TEST 11: MISSING ANALYSIS INFORMATION
# ============================================================

def test_missing_analysis_information():

    state = create_analyzed_state()

    state["analysis"]["missing_information"] = [
        "Payment confirmation"
    ]

    assert needs_more_information(state)

    assert route_after_analysis(state) == (
        Route.END.value
    )


# ============================================================
# TEST 12: CONFLICTING INFORMATION
# ============================================================

def test_conflicting_information():

    state = create_analyzed_state()

    state["analysis"]["conflicting_information"] = [
        "Receipt and user amounts differ."
    ]

    assert needs_more_information(state)

    assert route_after_analysis(state) == (
        Route.END.value
    )


# ============================================================
# TEST 13: SUFFICIENT CASE INFORMATION
# ============================================================

def test_sufficient_case_information():

    state = create_analyzed_state()

    assert not needs_more_information(state)

    assert route_after_analysis(state) == (
        Route.PLANNING.value
    )


# ============================================================
# TEST 14: NEEDS INFORMATION STATUS
# ============================================================

def test_needs_information_status():

    state = create_analyzed_state()

    state["status"] = (
        CaseStatus.NEEDS_INFORMATION.value
    )

    assert needs_more_information(state)

    assert route_after_evidence(state) == (
        Route.END.value
    )


# ============================================================
# TEST 15: MISSING RECOVERY PLAN
# ============================================================

def test_missing_recovery_plan():

    state = create_analyzed_state()

    assert get_valid_plan(state) is None

    assert not has_recovery_plan(state)

    assert route_after_planning(state) == (
        Route.END.value
    )


# ============================================================
# TEST 16: INVALID RECOVERY PLAN
# ============================================================

def test_invalid_recovery_plan():

    state = create_analyzed_state()

    state["recovery_plan"] = {
        "invalid_field": "invalid"
    }

    assert get_valid_plan(state) is None

    assert not has_recovery_plan(state)


# ============================================================
# TEST 17: EMPTY RECOVERY PLAN
# ============================================================

def test_empty_recovery_plan():

    state = create_analyzed_state()

    plan = RecoveryPlan(
        objective="Recover refund",
        actions=[],
    )

    state["recovery_plan"] = plan.model_dump(
        mode="json"
    )

    assert not has_recovery_plan(state)


# ============================================================
# TEST 18: DUPLICATE ACTION IDENTIFIERS
# ============================================================

def test_duplicate_action_identifiers():

    state, _ = create_planned_state()

    action = state["recovery_plan"]["actions"][0]

    state["recovery_plan"]["actions"].append(
        action.copy()
    )

    assert not has_recovery_plan(state)


# ============================================================
# TEST 19: VALID RECOVERY PLAN
# ============================================================

def test_valid_recovery_plan():

    state, _ = create_planned_state()

    assert has_recovery_plan(state)

    assert route_after_planning(state) == (
        Route.DRAFTING.value
    )


# ============================================================
# TEST 20: MISSING COMPLAINT DRAFT
# ============================================================

def test_missing_complaint_draft():

    state, _ = create_planned_state()

    assert route_after_drafting(state) == (
        Route.END.value
    )


# ============================================================
# TEST 21: VALID COMPLAINT DRAFT
# ============================================================

def test_valid_complaint_draft():

    state, _, _ = create_drafted_state()

    assert route_after_drafting(state) == (
        Route.APPROVAL.value
    )


# ============================================================
# TEST 22: PENDING HUMAN APPROVAL
# ============================================================

def test_pending_human_approval():

    state, action, draft = create_drafted_state()

    approval = ApprovalRecord(
        action_id=action.action_id,
        draft_id=draft.draft_id,
        draft_version=draft.version,
    )

    state["approval_records"] = [
        approval.model_dump(mode="json")
    ]

    state["status"] = (
        CaseStatus.AWAITING_APPROVAL.value
    )

    assert not can_execute(state)

    assert route_after_approval(state) == (
        Route.END.value
    )


# ============================================================
# TEST 23: VALID HUMAN APPROVAL
# ============================================================

def test_valid_human_approval():

    state, action, _, _ = create_approved_state()

    assert has_valid_human_approval(
        state,
        action.action_id,
    )

    assert can_execute(state)

    assert route_after_approval(state) == (
        Route.EXECUTION.value
    )


# ============================================================
# TEST 24: APPROVAL BYPASS PROTECTION
# ============================================================

def test_approval_bypass_protection():

    state, _, _, _ = create_approved_state()

    state["approval_required"] = False

    assert not can_execute(state)

    assert route_after_approval(state) == (
        Route.END.value
    )


# ============================================================
# TEST 25: MISSING APPROVAL RECORD
# ============================================================

def test_missing_approval_record():

    state, _, _, _ = create_approved_state()

    state["approval_records"] = []

    assert not can_execute(state)


# ============================================================
# TEST 26: REJECTED APPROVAL
# ============================================================

def test_rejected_approval():

    state, _, _, _ = create_approved_state()

    state["approval_records"][0]["status"] = (
        ApprovalStatus.REJECTED.value
    )

    assert not can_execute(state)


# ============================================================
# TEST 27: MISSING APPROVAL TIMESTAMP
# ============================================================

def test_missing_approval_timestamp():

    state, _, _, _ = create_approved_state()

    state["approval_records"][0]["decided_at"] = None

    assert not can_execute(state)


# ============================================================
# TEST 28: INCORRECT DRAFT IDENTIFIER
# ============================================================

def test_incorrect_draft_identifier():

    state, _, _, _ = create_approved_state()

    state["approval_records"][0]["draft_id"] = (
        "draft_incorrect"
    )

    assert not can_execute(state)


# ============================================================
# TEST 29: OUTDATED DRAFT VERSION
# ============================================================

def test_outdated_draft_version():

    state, action, _, _ = create_approved_state()

    updated_draft = ComplaintDraft(
        action_id=action.action_id,
        subject="Updated refund request",
        body="Updated complaint content.",
        version=2,
    )

    state["drafts"].append(
        updated_draft.model_dump(mode="json")
    )

    assert not can_execute(state)


# ============================================================
# TEST 30: DUPLICATE APPROVAL RECORDS
# ============================================================

def test_duplicate_approval_records():

    state, _, _, _ = create_approved_state()

    approval = state["approval_records"][0]

    state["approval_records"].append(
        approval.copy()
    )

    assert not can_execute(state)


# ============================================================
# TEST 31: INCOMPLETE ACTION DEPENDENCY
# ============================================================

def test_incomplete_action_dependency():

    state, action, _, _ = create_approved_state()

    prerequisite = RecoveryAction(
        action_type=ActionType.REQUEST_INFORMATION,
        title="Collect payment confirmation",
    )

    state["recovery_plan"]["actions"].append(
        prerequisite.model_dump(mode="json")
    )

    state["recovery_plan"]["actions"][0][
        "dependencies"
    ] = [prerequisite.action_id]

    assert not dependencies_completed(
        state,
        action.action_id,
    )

    assert not can_execute(state)


# ============================================================
# TEST 32: COMPLETED ACTION DEPENDENCY
# ============================================================

def test_completed_action_dependency():

    state, action, _, _ = create_approved_state()

    prerequisite = RecoveryAction(
        action_type=ActionType.REQUEST_INFORMATION,
        title="Collect payment confirmation",
        status=ActionStatus.COMPLETED,
    )

    state["recovery_plan"]["actions"].append(
        prerequisite.model_dump(mode="json")
    )

    state["recovery_plan"]["actions"][0][
        "dependencies"
    ] = [prerequisite.action_id]

    assert dependencies_completed(
        state,
        action.action_id,
    )

    assert can_execute(state)


# ============================================================
# TEST 33: SELF DEPENDENCY PROTECTION
# ============================================================

def test_self_dependency_protection():

    state, action, _, _ = create_approved_state()

    state["recovery_plan"]["actions"][0][
        "dependencies"
    ] = [action.action_id]

    assert not dependencies_completed(
        state,
        action.action_id,
    )

    assert not can_execute(state)


# ============================================================
# TEST 34: UNKNOWN ACTION DEPENDENCY
# ============================================================

def test_unknown_action_dependency():

    state, action, _, _ = create_approved_state()

    state["recovery_plan"]["actions"][0][
        "dependencies"
    ] = ["act_unknown"]

    assert not dependencies_completed(
        state,
        action.action_id,
    )

    assert not can_execute(state)


# ============================================================
# TEST 35: DUPLICATE EXECUTION PROTECTION
# ============================================================

def test_duplicate_execution_protection():

    state, action, _, approval = (
        create_approved_state()
    )

    execution = ExecutionRecord(
        action_id=action.action_id,
        approval_id=approval.approval_id,
        status=ActionStatus.COMPLETED,
        executed_at=utc_now(),
    )

    state["execution_records"] = [
        execution.model_dump(mode="json")
    ]

    assert not can_execute(state)


# ============================================================
# TEST 36: CONCURRENT EXECUTION PROTECTION
# ============================================================

def test_existing_execution_record_protection():

    state, action, _, approval = (
        create_approved_state()
    )

    execution = ExecutionRecord(
        action_id=action.action_id,
        approval_id=approval.approval_id,
        status=ActionStatus.EXECUTING,
    )

    state["execution_records"] = [
        execution.model_dump(mode="json")
    ]

    assert not can_execute(state)


# ============================================================
# TEST 37: EXECUTION STEP LIMIT
# ============================================================

def test_execution_step_limit():

    state, _, _, _ = create_approved_state()

    state["step_count"] = state["max_steps"]

    assert not can_execute(state)

    assert route_after_approval(state) == (
        Route.END.value
    )


# ============================================================
# TEST 38: SUCCESSFUL EXECUTION ROUTING
# ============================================================

def test_successful_execution_routing():

    state, action, _, approval = (
        create_approved_state()
    )

    execution = ExecutionRecord(
        action_id=action.action_id,
        approval_id=approval.approval_id,
        status=ActionStatus.COMPLETED,
        executed_at=utc_now(),
    )

    state["execution_records"] = [
        execution.model_dump(mode="json")
    ]

    state["status"] = (
        CaseStatus.FOLLOW_UP_REQUIRED.value
    )

    assert route_after_execution(state) == (
        Route.FOLLOW_UP.value
    )


# ============================================================
# TEST 39: FAILED EXECUTION ROUTING
# ============================================================

def test_failed_execution_routing():

    state, action, _, approval = (
        create_approved_state()
    )

    execution = ExecutionRecord(
        action_id=action.action_id,
        approval_id=approval.approval_id,
        status=ActionStatus.FAILED,
        error_code="SYNTHETIC_FAILURE",
    )

    state["execution_records"] = [
        execution.model_dump(mode="json")
    ]

    assert route_after_execution(state) == (
        Route.END.value
    )


# ============================================================
# TEST 40: FOLLOW-UP TERMINATION
# ============================================================

def test_followup_termination():

    state = create_test_state()

    assert route_after_followup(state) == (
        Route.END.value
    )


# ============================================================
# TEST 41: CONDITIONAL ROUTING INTEGRATION
# ============================================================

def test_conditional_routing_integration():

    initial_state = create_test_state()

    analyzed_state = create_analyzed_state()

    planned_state, _ = create_planned_state()

    drafted_state, _, _ = create_drafted_state()

    approved_state, action, _, approval = (
        create_approved_state()
    )

    routes = [
        route_after_evidence(initial_state),
        route_after_analysis(analyzed_state),
        route_after_planning(planned_state),
        route_after_drafting(drafted_state),
        route_after_approval(approved_state),
    ]

    expected_routes = [
        Route.ANALYSIS.value,
        Route.PLANNING.value,
        Route.DRAFTING.value,
        Route.APPROVAL.value,
        Route.EXECUTION.value,
    ]

    assert routes == expected_routes

    executable_actions = get_executable_action_ids(
        approved_state
    )

    assert executable_actions == [
        action.action_id
    ]

    execution = ExecutionRecord(
        action_id=action.action_id,
        approval_id=approval.approval_id,
        status=ActionStatus.COMPLETED,
        executed_at=utc_now(),
    )

    approved_state["execution_records"] = [
        execution.model_dump(mode="json")
    ]

    approved_state["status"] = (
        CaseStatus.FOLLOW_UP_REQUIRED.value
    )

    routes.append(
        route_after_execution(approved_state)
    )

    routes.append(
        route_after_followup(approved_state)
    )

    assert routes[-2:] == [
        Route.FOLLOW_UP.value,
        Route.END.value,
    ]

    report = {
        "workflow_routes": routes,
        "human_approval_required": True,
        "approved_actions": len(executable_actions),
        "unauthorized_execution_blocked": (
            not can_execute(drafted_state)
        ),
        "duplicate_execution_blocked": (
            not can_execute(approved_state)
        ),
        "workflow_terminated": (
            routes[-1] == Route.END.value
        ),
        "external_api_calls": 0,
        "real_external_actions": 0,
    }

    print(
        "\nRETRIVO CONDITIONAL ROUTING REPORT"
    )

    print(
        json.dumps(
            report,
            indent=4,
        )
    )

    assert report["unauthorized_execution_blocked"]

    assert report["duplicate_execution_blocked"]

    assert report["workflow_terminated"]
