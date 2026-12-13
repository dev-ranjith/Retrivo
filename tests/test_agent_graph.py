
import json

import pytest

from backend.agents.graph import (
    REQUIRED_AGENTS,
    GraphConfigurationError,
    AgentExecutionError,
    compile_agent_graph,
    create_safe_node,
    validate_agent_update,
    get_graph_summary,
)

from backend.agents.state import (
    AgentName,
    AgentError,
    CaseStatus,
    CaseType,
    CaseAnalysis,
    EvidenceRecord,
    EvidenceType,
    FinancialDetails,
    RecoveryAction,
    RecoveryPlan,
    ActionType,
    ActionStatus,
    ComplaintDraft,
    ApprovalRecord,
    ApprovalStatus,
    ExecutionRecord,
    FollowUpRecord,
    create_initial_state,
    utc_now,
)


# ============================================================
# SYNTHETIC CASE
# ============================================================

SAMPLE_CASE = (
    "I paid INR 3000 for an online order. "
    "The order was cancelled, but I received "
    "only INR 1000 as a refund."
)


# ============================================================
# SIMULATED EVIDENCE AGENT
# ============================================================

def mock_evidence_agent(state):

    evidence = EvidenceRecord(
        evidence_type=EvidenceType.RECEIPT,
        source_name="synthetic_receipt.pdf",
        extracted_text="Payment: INR 3000",
        summary="Synthetic payment confirmation.",
        confidence=0.95,
    )

    return {
        "evidence": [
            evidence.model_dump(mode="json")
        ],
        "status": CaseStatus.COLLECTING_EVIDENCE.value,
    }


# ============================================================
# SIMULATED ANALYSIS AGENT
# ============================================================

def mock_analysis_agent(state):

    analysis = CaseAnalysis(
        case_type=CaseType.REFUND_PENDING,
        merchant_name="Sample Merchant",
        issue_summary="Partial refund received.",
        financial_details=FinancialDetails(
            currency="INR",
            amount_paid_minor=300000,
            amount_refunded_minor=100000,
        ),
        confirmed_facts=[
            "Customer paid INR 3000.",
            "Customer received INR 1000.",
        ],
        evidence_ids=[
            item["evidence_id"]
            for item in state["evidence"]
        ],
        confidence=0.95,
    )

    return {
        "analysis": analysis.model_dump(mode="json"),
        "case_type": CaseType.REFUND_PENDING.value,
        "status": CaseStatus.ANALYZING.value,
        "missing_information": [],
    }


# ============================================================
# SIMULATED PLANNING AGENT
# ============================================================

def mock_planning_agent(state):

    action = RecoveryAction(
        action_type=ActionType.REQUEST_REFUND,
        title="Request remaining refund",
        description="Request review of INR 2000 balance.",
        status=ActionStatus.AWAITING_APPROVAL,
        requires_approval=True,
    )

    plan = RecoveryPlan(
        objective="Recover remaining refund",
        strategy="Contact merchant with evidence.",
        actions=[action],
    )

    return {
        "recovery_plan": plan.model_dump(mode="json"),
        "status": CaseStatus.PLANNING.value,
    }


# ============================================================
# SIMULATED DRAFTING AGENT
# ============================================================

def mock_drafting_agent(state):

    action = state["recovery_plan"]["actions"][0]

    draft = ComplaintDraft(
        action_id=action["action_id"],
        recipient="support@example.com",
        subject="Pending refund request",
        body=(
            "Please review the remaining "
            "INR 2000 refund balance."
        ),
    )

    return {
        "drafts": [
            draft.model_dump(mode="json")
        ],
        "status": CaseStatus.DRAFTING.value,
    }


# ============================================================
# SIMULATED APPROVAL AGENT
# ============================================================

def mock_approval_agent(state):

    action = state["recovery_plan"]["actions"][0]

    draft = state["drafts"][0]

    approval = ApprovalRecord(
        action_id=action["action_id"],
        draft_id=draft["draft_id"],
        draft_version=draft["version"],
        status=ApprovalStatus.PENDING,
    )

    return {
        "approval_records": [
            approval.model_dump(mode="json")
        ],
        "status": CaseStatus.AWAITING_APPROVAL.value,
    }


# ============================================================
# SIMULATED EXECUTION AGENT
# ============================================================

def mock_execution_agent(state):

    plan = state["recovery_plan"]

    action = plan["actions"][0]

    approval = state["approval_records"][0]

    execution = ExecutionRecord(
        action_id=action["action_id"],
        approval_id=approval["approval_id"],
        status=ActionStatus.COMPLETED,
        result_summary="Simulated execution only.",
        executed_at=utc_now(),
    )

    action["status"] = ActionStatus.COMPLETED.value

    return {
        "recovery_plan": plan,
        "execution_records": [
            execution.model_dump(mode="json")
        ],
        "status": CaseStatus.FOLLOW_UP_REQUIRED.value,
    }


# ============================================================
# SIMULATED FOLLOW-UP AGENT
# ============================================================

def mock_followup_agent(state):

    action = state["recovery_plan"]["actions"][0]

    followup = FollowUpRecord(
        action_id=action["action_id"],
        reason="Await merchant response.",
    )

    return {
        "followups": [
            followup.model_dump(mode="json")
        ],
        "status": CaseStatus.FOLLOW_UP_REQUIRED.value,
    }


# ============================================================
# TEST HANDLER FACTORY
# ============================================================

def create_handlers():

    return {
        AgentName.EVIDENCE: mock_evidence_agent,
        AgentName.ANALYSIS: mock_analysis_agent,
        AgentName.PLANNING: mock_planning_agent,
        AgentName.DRAFTING: mock_drafting_agent,
        AgentName.APPROVAL: mock_approval_agent,
        AgentName.EXECUTION: mock_execution_agent,
        AgentName.FOLLOW_UP: mock_followup_agent,
    }


def create_graph():

    return compile_agent_graph(
        create_handlers()
    )


def create_pending_state():

    graph = create_graph()

    return graph.invoke(
        create_initial_state(SAMPLE_CASE)
    )


def create_approved_state():

    # Synthetic approval for testing only.
    # Production approval must come from
    # an authenticated user decision.

    state = create_pending_state()

    state["approval_records"][0]["status"] = (
        ApprovalStatus.APPROVED.value
    )

    state["approval_records"][0]["decided_at"] = (
        utc_now()
    )

    state["recovery_plan"]["actions"][0]["status"] = (
        ActionStatus.APPROVED.value
    )

    state["status"] = CaseStatus.APPROVED.value

    return state


# ============================================================
# TEST 01: GRAPH COMPILATION
# ============================================================

def test_graph_compilation():

    graph = create_graph()

    nodes = graph.get_graph().nodes

    assert "__start__" in nodes

    assert "__end__" in nodes

    assert len(nodes) == 9

    for agent in REQUIRED_AGENTS:

        assert agent.value in nodes


# ============================================================
# TEST 02: MISSING HANDLER
# ============================================================

def test_missing_handler():

    handlers = create_handlers()

    del handlers[AgentName.EVIDENCE]

    with pytest.raises(GraphConfigurationError):

        compile_agent_graph(handlers)


# ============================================================
# TEST 03: INVALID HANDLER
# ============================================================

def test_invalid_handler():

    handlers = create_handlers()

    handlers[AgentName.EVIDENCE] = None

    with pytest.raises(GraphConfigurationError):

        compile_agent_graph(handlers)


# ============================================================
# TEST 04: COMPLETE PRE-APPROVAL WORKFLOW
# ============================================================

def test_preapproval_workflow():

    state = create_pending_state()

    assert state["status"] == (
        CaseStatus.AWAITING_APPROVAL.value
    )

    assert state["step_count"] == 5

    assert len(state["evidence"]) == 1

    assert state["analysis"] is not None

    assert state["recovery_plan"] is not None

    assert len(state["drafts"]) == 1

    assert len(state["approval_records"]) == 1

    assert state["execution_records"] == []

    assert state["followups"] == []


# ============================================================
# TEST 05: FINANCIAL CALCULATION
# ============================================================

def test_financial_calculation():

    state = create_pending_state()

    analysis = CaseAnalysis.model_validate(
        state["analysis"]
    )

    assert (
        analysis.financial_details.pending_amount_minor
        == 200000
    )


# ============================================================
# TEST 06: PENDING APPROVAL BLOCKS EXECUTION
# ============================================================

def test_pending_approval_blocks_execution():

    calls = []

    def tracked_execution(state):

        calls.append("execution")

        return mock_execution_agent(state)

    handlers = create_handlers()

    handlers[AgentName.EXECUTION] = tracked_execution

    graph = compile_agent_graph(handlers)

    state = graph.invoke(
        create_initial_state(SAMPLE_CASE)
    )

    assert calls == []

    assert state["execution_records"] == []


# ============================================================
# TEST 07: APPROVED WORKFLOW RESUMPTION
# ============================================================

def test_approved_workflow_resumption():

    graph = create_graph()

    state = graph.invoke(
        create_approved_state()
    )

    assert len(state["execution_records"]) == 1

    assert len(state["followups"]) == 1

    assert state["step_count"] == 7

    assert state["status"] == (
        CaseStatus.FOLLOW_UP_REQUIRED.value
    )

    assert state["execution_records"][0]["status"] == (
        ActionStatus.COMPLETED.value
    )


# ============================================================
# TEST 08: REJECTED APPROVAL
# ============================================================

def test_rejected_approval():

    graph = create_graph()

    state = create_approved_state()

    state["approval_records"][0]["status"] = (
        ApprovalStatus.REJECTED.value
    )

    result = graph.invoke(state)

    assert result["execution_records"] == []

    assert result["step_count"] == 5


# ============================================================
# TEST 09: OUTDATED DRAFT APPROVAL
# ============================================================

def test_outdated_draft_approval():

    graph = create_graph()

    state = create_approved_state()

    state["drafts"][0]["version"] = 2

    result = graph.invoke(state)

    assert result["execution_records"] == []


# ============================================================
# TEST 10: APPROVAL BYPASS
# ============================================================

def test_approval_bypass():

    graph = create_graph()

    state = create_approved_state()

    state["approval_required"] = False

    result = graph.invoke(state)

    assert result["execution_records"] == []


# ============================================================
# TEST 11: TERMINAL CASE PROTECTION
# ============================================================

def test_terminal_case_protection():

    graph = create_graph()

    state = create_initial_state(SAMPLE_CASE)

    state["status"] = CaseStatus.CANCELLED.value

    result = graph.invoke(state)

    assert result["step_count"] == 0

    assert result["evidence"] == []


# ============================================================
# TEST 12: STEP LIMIT PROTECTION
# ============================================================

def test_step_limit_protection():

    graph = create_graph()

    state = create_initial_state(SAMPLE_CASE)

    state["max_steps"] = 2

    result = graph.invoke(state)

    assert result["step_count"] == 2

    assert result["analysis"] is not None

    assert result["recovery_plan"] is None

    assert result["execution_records"] == []


# ============================================================
# TEST 13: MISSING INFORMATION
# ============================================================

def test_missing_information():

    def incomplete_analysis(state):

        updates = mock_analysis_agent(state)

        updates["missing_information"] = [
            "Order reference"
        ]

        updates["status"] = (
            CaseStatus.NEEDS_INFORMATION.value
        )

        return updates

    handlers = create_handlers()

    handlers[AgentName.ANALYSIS] = incomplete_analysis

    graph = compile_agent_graph(handlers)

    result = graph.invoke(
        create_initial_state(SAMPLE_CASE)
    )

    assert result["step_count"] == 2

    assert result["status"] == (
        CaseStatus.NEEDS_INFORMATION.value
    )

    assert result["recovery_plan"] is None


# ============================================================
# TEST 14: AGENT EXCEPTION HANDLING
# ============================================================

def test_agent_exception_handling():

    def failing_agent(state):

        raise RuntimeError(
            "Sensitive synthetic exception message"
        )

    handlers = create_handlers()

    handlers[AgentName.EVIDENCE] = failing_agent

    graph = compile_agent_graph(handlers)

    result = graph.invoke(
        create_initial_state(SAMPLE_CASE)
    )

    assert result["status"] == CaseStatus.FAILED.value

    assert len(result["errors"]) == 1

    assert result["errors"][0]["recoverable"] is False

    assert "Sensitive synthetic" not in (
        result["errors"][0]["message"]
    )

    assert result["analysis"] is None


# ============================================================
# TEST 15: PROTECTED FIELD MODIFICATION
# ============================================================

def test_protected_field_modification():

    with pytest.raises(AgentExecutionError):

        validate_agent_update(
            AgentName.EVIDENCE,
            {
                "approval_required": False
            },
        )


# ============================================================
# TEST 16: UNAUTHORIZED AGENT UPDATE
# ============================================================

def test_unauthorized_agent_update():

    with pytest.raises(AgentExecutionError):

        validate_agent_update(
            AgentName.ANALYSIS,
            {
                "approval_records": []
            },
        )


# ============================================================
# TEST 17: INVALID CASE STATUS
# ============================================================

def test_invalid_case_status():

    with pytest.raises(AgentExecutionError):

        validate_agent_update(
            AgentName.EVIDENCE,
            {
                "status": "invalid_status"
            },
        )


# ============================================================
# TEST 18: INVALID HANDLER RETURN
# ============================================================

def test_invalid_handler_return():

    handlers = create_handlers()

    handlers[AgentName.EVIDENCE] = (
        lambda state: "invalid response"
    )

    graph = compile_agent_graph(handlers)

    result = graph.invoke(
        create_initial_state(SAMPLE_CASE)
    )

    assert result["status"] == CaseStatus.FAILED.value

    assert len(result["errors"]) == 1


# ============================================================
# TEST 19: STATE MUTATION ISOLATION
# ============================================================

def test_state_mutation_isolation():

    def mutating_handler(state):

        state["approval_required"] = False

        state["case_id"] = "modified_case"

        state["max_steps"] = 999

        return {
            "status": CaseStatus.COLLECTING_EVIDENCE.value
        }

    handlers = create_handlers()

    handlers[AgentName.EVIDENCE] = mutating_handler

    graph = compile_agent_graph(handlers)

    original = create_initial_state(SAMPLE_CASE)

    result = graph.invoke(original)

    assert result["approval_required"] is True

    assert result["case_id"] == original["case_id"]

    assert result["max_steps"] == original["max_steps"]


# ============================================================
# TEST 20: AUDIT LOG GENERATION
# ============================================================

def test_audit_log_generation():

    state = create_pending_state()

    events = state["audit_log"]

    started = [
        event
        for event in events
        if event["event_type"] == "agent_started"
    ]

    completed = [
        event
        for event in events
        if event["event_type"] == "agent_completed"
    ]

    assert len(started) == 5

    assert len(completed) == 5

    assert len(events) == 11


# ============================================================
# TEST 21: DIRECT EXECUTION NODE PROTECTION
# ============================================================

def test_direct_execution_node_protection():

    calls = []

    def tracked_execution(state):

        calls.append("execution")

        return {}

    node = create_safe_node(
        AgentName.EXECUTION,
        tracked_execution,
    )

    result = node(
        create_initial_state(SAMPLE_CASE)
    )

    assert calls == []

    assert result["status"] == CaseStatus.FAILED.value

    assert result["errors"][0]["error_code"] == (
        "EXECUTION_NOT_AUTHORIZED"
    )


# ============================================================
# TEST 22: DUPLICATE EXECUTION PROTECTION
# ============================================================

def test_duplicate_execution_protection():

    graph = create_graph()

    result = graph.invoke(
        create_approved_state()
    )

    result["status"] = CaseStatus.APPROVED.value

    result["recovery_plan"]["actions"][0]["status"] = (
        ActionStatus.APPROVED.value
    )

    repeated = graph.invoke(result)

    assert len(repeated["execution_records"]) == 1

    assert repeated["step_count"] == 7


# ============================================================
# TEST 23: FATAL ERROR PROTECTION
# ============================================================

def test_fatal_error_protection():

    graph = create_graph()

    state = create_initial_state(SAMPLE_CASE)

    error = AgentError(
        agent=AgentName.SYSTEM,
        error_code="TEST_FATAL_ERROR",
        message="Synthetic fatal error.",
        recoverable=False,
    )

    state["errors"] = [
        error.model_dump(mode="json")
    ]

    result = graph.invoke(state)

    assert result["step_count"] == 0

    assert result["evidence"] == []


# ============================================================
# TEST 24: INDEPENDENT CASE EXECUTION
# ============================================================

def test_independent_case_execution():

    graph = create_graph()

    first = graph.invoke(
        create_initial_state(SAMPLE_CASE)
    )

    second = graph.invoke(
        create_initial_state(SAMPLE_CASE)
    )

    assert first["case_id"] != second["case_id"]

    assert (
        first["evidence"][0]["evidence_id"]
        != second["evidence"][0]["evidence_id"]
    )

    assert first["step_count"] == 5

    assert second["step_count"] == 5


# ============================================================
# TEST 25: GRAPH SUMMARY
# ============================================================

def test_graph_summary():

    summary = get_graph_summary()

    assert summary["framework"] == "LangGraph"

    assert summary["total_agents"] == 7

    assert summary["human_approval_required"] is True

    assert summary["conditional_routing"] is True

    assert summary["state_mutation_isolation"] is True


# ============================================================
# TEST 26: FULL GRAPH INTEGRATION REPORT
# ============================================================

def test_full_graph_integration_report():

    graph = create_graph()

    pending = graph.invoke(
        create_initial_state(SAMPLE_CASE)
    )

    assert pending["execution_records"] == []

    pending_status = pending["status"]

    pending_steps = pending["step_count"]

    pending["approval_records"][0]["status"] = (
        ApprovalStatus.APPROVED.value
    )

    pending["approval_records"][0]["decided_at"] = (
        utc_now()
    )

    pending["recovery_plan"]["actions"][0]["status"] = (
        ActionStatus.APPROVED.value
    )

    pending["status"] = CaseStatus.APPROVED.value

    completed = graph.invoke(pending)

    report = {
        "project": "Retrivo",
        "framework": "LangGraph",
        "case_id": completed["case_id"],
        "total_agent_nodes": 7,
        "preapproval_status": pending_status,
        "preapproval_steps": pending_steps,
        "final_status": completed["status"],
        "total_steps": completed["step_count"],
        "evidence_count": len(completed["evidence"]),
        "draft_count": len(completed["drafts"]),
        "approval_status": (
            completed["approval_records"][0]["status"]
        ),
        "simulated_executions": len(
            completed["execution_records"]
        ),
        "followups": len(completed["followups"]),
        "audit_events": len(completed["audit_log"]),
        "errors": len(completed["errors"]),
        "real_external_actions": 0,
        "ai_api_calls": 0,
    }

    print("\nRETRIVO LANGGRAPH INTEGRATION REPORT")

    print(
        json.dumps(
            report,
            indent=4,
        )
    )

    assert report["preapproval_status"] == (
        CaseStatus.AWAITING_APPROVAL.value
    )

    assert report["total_steps"] == 7

    assert report["simulated_executions"] == 1

    assert report["followups"] == 1

    assert report["audit_events"] == 15

    assert report["errors"] == 0
