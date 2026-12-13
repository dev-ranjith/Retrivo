
from collections.abc import Callable, Mapping
from copy import deepcopy

from langgraph.graph import (
    StateGraph,
    START,
    END,
)

from backend.agents.state import (
    AgentState,
    AgentName,
    AgentEvent,
    AgentError,
    CaseStatus,
    utc_now,
)

from backend.agents.conditions import (
    Route,
    should_stop,
    has_reached_step_limit,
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
# GRAPH EXCEPTIONS
# ============================================================

class GraphConfigurationError(Exception):

    pass


class AgentExecutionError(Exception):

    pass


# ============================================================
# AGENT HANDLER TYPE
# ============================================================

AgentHandler = Callable[
    [AgentState],
    dict,
]


# ============================================================
# REQUIRED WORKFLOW AGENTS
# ============================================================

REQUIRED_AGENTS = (

    AgentName.EVIDENCE,

    AgentName.ANALYSIS,

    AgentName.PLANNING,

    AgentName.DRAFTING,

    AgentName.APPROVAL,

    AgentName.EXECUTION,

    AgentName.FOLLOW_UP,

)


# ============================================================
# PROTECTED STATE FIELDS
# ============================================================

PROTECTED_FIELDS = frozenset({

    "case_id",

    "created_at",

    "user_description",

    "approval_required",

    "store_user_documents",

    "max_steps",

    "step_count",

    "current_agent",

    "next_agent",

    "updated_at",

})


# ============================================================
# AGENT-SPECIFIC UPDATE PERMISSIONS
# ============================================================

AGENT_ALLOWED_FIELDS = {

    AgentName.EVIDENCE: frozenset({

        "evidence",

        "timeline",

        "missing_information",

        "status",

    }),

    AgentName.ANALYSIS: frozenset({

        "analysis",

        "case_type",

        "timeline",

        "missing_information",

        "status",

    }),

    AgentName.PLANNING: frozenset({

        "recovery_plan",

        "missing_information",

        "status",

    }),

    AgentName.DRAFTING: frozenset({

        "drafts",

        "status",

    }),

    AgentName.APPROVAL: frozenset({

        "approval_records",

        "recovery_plan",

        "status",

    }),

    AgentName.EXECUTION: frozenset({

        "execution_records",

        "recovery_plan",

        "status",

    }),

    AgentName.FOLLOW_UP: frozenset({

        "followups",

        "status",

        "completed_at",

    }),

}


COMMON_ALLOWED_FIELDS = frozenset({

    "audit_log",

    "errors",

})


# ============================================================
# AGENT UPDATE VALIDATION
# ============================================================

def validate_agent_update(
    agent_name: AgentName,
    updates: dict,
) -> None:

    if not isinstance(updates, dict):

        raise AgentExecutionError(
            "Agent must return a dictionary."
        )

    protected_updates = (
        set(updates) & PROTECTED_FIELDS
    )

    if protected_updates:

        raise AgentExecutionError(
            "Agent attempted to modify protected fields."
        )

    allowed_fields = (

        AGENT_ALLOWED_FIELDS[agent_name]

        | COMMON_ALLOWED_FIELDS

    )

    unauthorized_fields = (
        set(updates) - allowed_fields
    )

    if unauthorized_fields:

        raise AgentExecutionError(
            "Agent attempted unauthorized state updates."
        )

    if "status" in updates:

        try:

            CaseStatus(updates["status"])

        except (ValueError, TypeError):

            raise AgentExecutionError(
                "Agent returned an invalid case status."
            ) from None

    for field in ("audit_log", "errors"):

        if field not in updates:

            continue

        records = updates[field]

        if not isinstance(records, list):

            raise AgentExecutionError(
                f"{field} must be a list."
            )

        model = (
            AgentEvent
            if field == "audit_log"
            else AgentError
        )

        for record in records:

            try:

                model.model_validate(record)

            except (ValueError, TypeError):

                raise AgentExecutionError(
                    f"Invalid record in {field}."
                ) from None


# ============================================================
# AUDIT EVENT FACTORY
# ============================================================

def create_audit_event(
    agent_name: AgentName,
    event_type: str,
    message: str,
) -> dict:

    event = AgentEvent(
        agent=agent_name,
        event_type=event_type,
        message=message,
    )

    return event.model_dump(mode="json")


# ============================================================
# FAILURE UPDATE
# ============================================================

def create_failure_update(
    state: AgentState,
    agent_name: AgentName,
    error_code: str,
    message: str,
) -> dict:

    error = AgentError(
        agent=agent_name,
        error_code=error_code,
        message=message,
        recoverable=False,
    )

    return {

        "status": CaseStatus.FAILED.value,

        "current_agent": agent_name.value,

        "next_agent": None,

        "updated_at": utc_now(),

        "errors": [
            error.model_dump(mode="json")
        ],

        "audit_log": [

            create_audit_event(
                agent_name,
                "agent_failed",
                message,
            )

        ],

    }


# ============================================================
# SAFE AGENT NODE WRAPPER
# ============================================================

def create_safe_node(
    agent_name: AgentName,
    handler: AgentHandler,
) -> AgentHandler:

    def safe_node(
        state: AgentState,
    ) -> dict:

        # Stop before executing a handler if
        # the workflow is no longer eligible.

        if should_stop(state):

            return {

                "next_agent": None,

                "updated_at": utc_now(),

                "audit_log": [

                    create_audit_event(
                        agent_name,
                        "agent_skipped",
                        "Workflow safety check stopped execution.",
                    )

                ],

            }

        # Mandatory execution checkpoint.
        # No external action handler can run
        # without eligible human approval.

        if agent_name == AgentName.EXECUTION:

            if not can_execute(state):

                return create_failure_update(

                    state,

                    agent_name,

                    "EXECUTION_NOT_AUTHORIZED",

                    "Execution blocked by approval validation.",

                )

        try:

            # Prevent handlers from directly
            # mutating the original graph state.

            isolated_state = deepcopy(state)

            updates = handler(isolated_state)

            validate_agent_update(
                agent_name,
                updates,
            )

            updates = deepcopy(updates)

            existing_events = updates.pop(
                "audit_log",
                [],
            )

            audit_events = [

                create_audit_event(
                    agent_name,
                    "agent_started",
                    f"{agent_name.value} started.",
                ),

                *existing_events,

                create_audit_event(
                    agent_name,
                    "agent_completed",
                    f"{agent_name.value} completed.",
                ),

            ]

            updates.update({

                "current_agent": agent_name.value,

                "step_count": state["step_count"] + 1,

                "updated_at": utc_now(),

                "next_agent": None,

                "audit_log": audit_events,

            })

            return updates

        except Exception as error:

            # Avoid logging raw exception messages,
            # which could contain sensitive information.

            failure = create_failure_update(

                state,

                agent_name,

                "AGENT_EXECUTION_FAILED",

                f"Agent failed: {type(error).__name__}",

            )

            failure["step_count"] = (
                state["step_count"] + 1
            )

            return failure

    return safe_node


# ============================================================
# HANDLER CONFIGURATION VALIDATION
# ============================================================

def validate_handlers(
    handlers: Mapping[AgentName, AgentHandler],
) -> None:

    missing_agents = [

        agent.value

        for agent in REQUIRED_AGENTS

        if agent not in handlers

    ]

    if missing_agents:

        raise GraphConfigurationError(

            "Missing agent handlers: "

            + ", ".join(missing_agents)

        )

    for agent in REQUIRED_AGENTS:

        if not callable(handlers[agent]):

            raise GraphConfigurationError(

                f"Invalid handler: {agent.value}"

            )


# ============================================================
# INITIAL ENTRY ROUTING
# ============================================================

def route_from_start(
    state: AgentState,
) -> str:

    if should_stop(state):

        return Route.END.value

    status = state["status"]

    if status == CaseStatus.CREATED.value:

        return Route.EVIDENCE.value

    # Approval resumption is permitted only
    # after validating execution eligibility.

    if status == CaseStatus.APPROVED.value:

        if can_execute(state):

            return Route.EXECUTION.value

    # Other states must be resumed through
    # a dedicated workflow service.

    return Route.END.value


# ============================================================
# GRAPH CONSTRUCTION
# ============================================================

def build_agent_graph(
    handlers: Mapping[AgentName, AgentHandler],
):

    validate_handlers(handlers)

    graph = StateGraph(AgentState)

    # Register all seven workflow nodes.

    for agent in REQUIRED_AGENTS:

        graph.add_node(

            agent.value,

            create_safe_node(
                agent,
                handlers[agent],
            ),

        )

    # Initial entry point.

    graph.add_conditional_edges(

        START,

        route_from_start,

        {

            Route.EVIDENCE.value:
                AgentName.EVIDENCE.value,

            Route.EXECUTION.value:
                AgentName.EXECUTION.value,

            Route.END.value:
                END,

        },

    )

    # Evidence -> Analysis

    graph.add_conditional_edges(

        AgentName.EVIDENCE.value,

        route_after_evidence,

        {

            Route.ANALYSIS.value:
                AgentName.ANALYSIS.value,

            Route.END.value:
                END,

        },

    )

    # Analysis -> Planning

    graph.add_conditional_edges(

        AgentName.ANALYSIS.value,

        route_after_analysis,

        {

            Route.PLANNING.value:
                AgentName.PLANNING.value,

            Route.END.value:
                END,

        },

    )

    # Planning -> Drafting

    graph.add_conditional_edges(

        AgentName.PLANNING.value,

        route_after_planning,

        {

            Route.DRAFTING.value:
                AgentName.DRAFTING.value,

            Route.END.value:
                END,

        },

    )

    # Drafting -> Approval

    graph.add_conditional_edges(

        AgentName.DRAFTING.value,

        route_after_drafting,

        {

            Route.APPROVAL.value:
                AgentName.APPROVAL.value,

            Route.END.value:
                END,

        },

    )

    # Approval -> Execution or Stop

    graph.add_conditional_edges(

        AgentName.APPROVAL.value,

        route_after_approval,

        {

            Route.EXECUTION.value:
                AgentName.EXECUTION.value,

            Route.END.value:
                END,

        },

    )

    # Execution -> Follow-up

    graph.add_conditional_edges(

        AgentName.EXECUTION.value,

        route_after_execution,

        {

            Route.FOLLOW_UP.value:
                AgentName.FOLLOW_UP.value,

            Route.END.value:
                END,

        },

    )

    # Follow-up -> End

    graph.add_conditional_edges(

        AgentName.FOLLOW_UP.value,

        route_after_followup,

        {

            Route.END.value:
                END,

        },

    )

    return graph


# ============================================================
# GRAPH COMPILATION
# ============================================================

def compile_agent_graph(
    handlers: Mapping[AgentName, AgentHandler],
    checkpointer=None,
):

    graph = build_agent_graph(
        handlers
    )

    return graph.compile(
        checkpointer=checkpointer
    )


# ============================================================
# GRAPH METADATA
# ============================================================

def get_graph_summary() -> dict:

    return {

        "framework": "LangGraph",

        "architecture": "conditional_state_graph",

        "total_agents": len(REQUIRED_AGENTS),

        "agents": [

            agent.value

            for agent in REQUIRED_AGENTS

        ],

        "human_approval_required": True,

        "protected_state_fields": sorted(
            PROTECTED_FIELDS
        ),

        "agent_update_permissions": {

            agent.value: sorted(fields)

            for agent, fields
            in AGENT_ALLOWED_FIELDS.items()

        },

        "conditional_routing": True,

        "step_limit_checks": True,

        "audit_logging": True,

        "error_handling": True,

        "state_mutation_isolation": True,

    }
