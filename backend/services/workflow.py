
from copy import deepcopy
from datetime import datetime, timezone

from backend.agents.state import AgentState, CaseStatus
from backend.agents.evidence_agent import run_evidence_agent
from backend.agents.analysis_agent import run_analysis_agent
from backend.agents.planning_agent import run_planning_agent
from backend.agents.drafting_agent import run_drafting_agent
from backend.agents.approval_agent import approval_agent
from backend.agents.followup_agent import followup_agent

from backend.services.evidence_intake import (
    prepare_case_with_evidence,
)


class WorkflowError(Exception):
    pass


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def apply_update(state, updates):

    if not isinstance(updates, dict):
        raise WorkflowError("Invalid agent response.")

    protected_fields = {
        "case_id",
        "approval_required",
        "store_user_documents",
        "created_at",
        "max_steps",
    }

    if protected_fields.intersection(updates):
        raise WorkflowError(
            "Agent attempted to modify protected fields."
        )

    result = deepcopy(state)

    for key, value in updates.items():

        if key not in result:
            raise WorkflowError(
                f"Unknown workflow field: {key}"
            )

        if key in {"audit_log", "errors"}:

            if not isinstance(value, list):
                raise WorkflowError(
                    "Invalid workflow log update."
                )

            result[key] = result.get(key, []) + value

        else:
            result[key] = deepcopy(value)

    result["updated_at"] = utc_now()

    return result


class RecoveryWorkflow:

    def _validate_state(self, state):

        if not isinstance(state, dict):
            raise WorkflowError("Invalid case state.")

        if not state.get("case_id"):
            raise WorkflowError("Case ID is required.")

        if state.get("approval_required") is not True:
            raise WorkflowError(
                "Human approval cannot be disabled."
            )

        if state.get("store_user_documents") is not False:
            raise WorkflowError(
                "Raw document storage is not permitted."
            )

        return state

    def _run_agent(
        self,
        state,
        handler,
        agent_name,
        allowed_fields,
    ):

        self._validate_state(state)

        if state["step_count"] >= state["max_steps"]:
            raise WorkflowError(
                "Maximum workflow steps reached."
            )

        updates = handler(deepcopy(state))

        if not isinstance(updates, dict):
            raise WorkflowError("Invalid agent output.")

        unexpected = set(updates) - set(allowed_fields)

        if unexpected:
            raise WorkflowError(
                "Agent returned unauthorized fields."
            )

        result = apply_update(state, updates)

        result["step_count"] += 1
        result["current_agent"] = agent_name

        return self._validate_state(result)

    def _stop_required(self, state):

        return (
            state.get("status") in {
                CaseStatus.NEEDS_INFORMATION.value,
                CaseStatus.AWAITING_APPROVAL.value,
                CaseStatus.RESOLVED.value,
                CaseStatus.FAILED.value,
                CaseStatus.CANCELLED.value,
            }
            or bool(state.get("missing_information"))
        )

    def _validate_ai_consent(self, allow_ai_processing):

        if allow_ai_processing is not True:
            raise WorkflowError(
                "Explicit AI processing consent is required."
            )

    def _validate_retry(self, state):

        self._validate_state(state)

        if state.get("status") not in {
            CaseStatus.NEEDS_INFORMATION.value,
            CaseStatus.FAILED.value,
        }:
            raise WorkflowError(
                "Only incomplete or failed cases "
                "can be retried."
            )

        protected_records = (
            "drafts",
            "approval_records",
            "execution_records",
            "followups",
        )

        if any(
            state.get(field)
            for field in protected_records
        ):
            raise WorkflowError(
                "This case contains existing recovery "
                "records and cannot be safely restarted."
            )

        if state.get("completed_at"):
            raise WorkflowError(
                "Completed cases cannot be restarted."
            )

    def create_case(
        self,
        user_description,
        uploads=None,
        *,
        preferred_response_language=None,
        consumer_country_code=None,
        locale=None,
        user_timezone=None,
    ):

        state, intake_result = prepare_case_with_evidence(
            user_description=user_description,
            uploads=uploads,
            preferred_response_language=(
                preferred_response_language
            ),
            consumer_country_code=consumer_country_code,
            locale=locale,
            user_timezone=user_timezone,
        )

        self._validate_state(state)

        return state, intake_result

    def retry_case(
        self,
        state: AgentState,
        *,
        additional_information=None,
        allow_ai_processing: bool = False,
    ):
        """
        Retry an incomplete case before any drafts,
        approvals or external action records exist.

        Preserve the original case identity and
        existing document evidence.
        """

        self._validate_ai_consent(
            allow_ai_processing
        )

        self._validate_retry(state)

        state = deepcopy(state)

        description = state.get(
            "user_description", ""
        )

        if not isinstance(description, str):
            raise WorkflowError(
                "Invalid existing case description."
            )

        if additional_information is not None:

            if not isinstance(
                additional_information, str
            ):
                raise WorkflowError(
                    "Additional information must be text."
                )

            additional_information = (
                additional_information.strip()
            )

            if not additional_information:
                raise WorkflowError(
                    "Additional information cannot be empty."
                )

            description = (
                description.strip()
                + "\n\nAdditional information:\n"
                + additional_information
            )

        if not description.strip():
            raise WorkflowError(
                "Case description is required."
            )

        if len(description) > 10000:
            raise WorkflowError(
                "Combined case description exceeds "
                "the allowed length."
            )

        if additional_information is not None:

            international_context = state.get(
                "international_context", {}
            )

            language_context = state.get(
                "language_context", {}
            )

            refreshed_state, intake = (
                prepare_case_with_evidence(
                    user_description=description,
                    uploads=None,
                    case_id=state["case_id"],
                    preferred_response_language=(
                        language_context.get(
                            "preferred_response_language"
                        )
                    ),
                    consumer_country_code=(
                        international_context.get(
                            "consumer_country_code"
                        )
                    ),
                    locale=international_context.get(
                        "locale"
                    ),
                    user_timezone=(
                        international_context.get(
                            "timezone"
                        )
                    ),
                )
            )

            if not intake.ready_for_analysis:
                raise WorkflowError(
                    "Additional information could "
                    "not be prepared for analysis."
                )

            refreshed_evidence = (
                refreshed_state.get("evidence", [])
            )

            if not refreshed_evidence:
                raise WorkflowError(
                    "Additional evidence was not created."
                )

            existing_evidence = state.get(
                "evidence", []
            )

            document_evidence = [
                item
                for item in existing_evidence
                if not (
                    item.get("source_name")
                    == "user_statement"
                    and not (
                        item.get("metadata") or {}
                    ).get("file_hash")
                    and not (
                        item.get("metadata") or {}
                    ).get("original_filename")
                )
            ]

            combined_evidence = (
                document_evidence
                + refreshed_evidence
            )

            if len(combined_evidence) > 20:
                raise WorkflowError(
                    "Case evidence limit exceeded."
                )

            evidence_ids = [
                item.get("evidence_id")
                for item in combined_evidence
            ]

            if (
                not all(evidence_ids)
                or len(set(evidence_ids))
                != len(evidence_ids)
            ):
                raise WorkflowError(
                    "Invalid or duplicate evidence IDs."
                )

            total_text = sum(
                len(item.get("extracted_text") or "")
                for item in combined_evidence
            )

            if total_text > 100000:
                raise WorkflowError(
                    "Combined evidence exceeds "
                    "the allowed text limit."
                )

            state["user_description"] = description
            state["evidence"] = combined_evidence

        # Clear derived results from the incomplete
        # attempt without deleting existing documents.

        state["analysis"] = None
        state["recovery_plan"] = None
        state["timeline"] = []
        state["missing_information"] = []
        state["case_type"] = "unknown"

        state["status"] = (
            CaseStatus.COLLECTING_EVIDENCE.value
        )

        state["current_agent"] = None
        state["next_agent"] = None
        state["step_count"] = 0
        state["updated_at"] = utc_now()

        self._validate_state(state)

        return self.process_case(
            state,
            allow_ai_processing=True,
        )

    def process_case(
        self,
        state: AgentState,
        *,
        allow_ai_processing: bool = False,
    ):

        state = deepcopy(state)

        self._validate_state(state)

        self._validate_ai_consent(
            allow_ai_processing
        )

        if state.get("status") not in {
            CaseStatus.CREATED.value,
            CaseStatus.COLLECTING_EVIDENCE.value,
        }:
            raise WorkflowError(
                "Case is not ready for initial processing."
            )

        if (
            state.get("analysis")
            or state.get("recovery_plan")
            or state.get("drafts")
            or state.get("approval_records")
            or state.get("execution_records")
            or state.get("followups")
        ):
            raise WorkflowError(
                "Case has already been processed."
            )

        # 1. Evidence collection

        state = self._run_agent(
            state,
            run_evidence_agent,
            "evidence",
            {
                "evidence",
                "status",
                "missing_information",
                "audit_log",
                "errors",
            },
        )

        if self._stop_required(state):
            return state

        # 2. AI analysis

        state = self._run_agent(
            state,
            run_analysis_agent,
            "analysis",
            {
                "analysis",
                "case_type",
                "timeline",
                "status",
                "missing_information",
                "audit_log",
                "errors",
            },
        )

        if self._stop_required(state):
            return state

        if not state.get("analysis"):
            raise WorkflowError(
                "Case analysis was not generated."
            )

        # 3. Recovery planning

        state = self._run_agent(
            state,
            run_planning_agent,
            "planning",
            {
                "recovery_plan",
                "status",
                "missing_information",
                "audit_log",
                "errors",
            },
        )

        if self._stop_required(state):
            return state

        if not state.get("recovery_plan"):
            raise WorkflowError(
                "Recovery plan was not generated."
            )

        # 4. Complaint drafting

        state = self._run_agent(
            state,
            run_drafting_agent,
            "drafting",
            {
                "drafts",
                "status",
                "missing_information",
                "audit_log",
                "errors",
            },
        )

        if state.get("status") == (
            CaseStatus.AWAITING_APPROVAL.value
        ):
            state["next_agent"] = None
            state["updated_at"] = utc_now()

            return self._validate_state(state)

        if self._stop_required(state):
            return state

        # 5. Mandatory human review

        if state.get("status") != CaseStatus.DRAFTING.value:
            raise WorkflowError(
                "Unexpected drafting status."
            )

        state["status"] = (
            CaseStatus.AWAITING_APPROVAL.value
        )

        state["next_agent"] = None
        state["updated_at"] = utc_now()

        return self._validate_state(state)

    def request_approval(self, state, action_id):

        self._validate_state(state)

        updates = approval_agent.request_approval(
            deepcopy(state),
            action_id,
        )

        return apply_update(state, updates)

    def edit_draft(
        self,
        state,
        action_id,
        subject,
        body,
        expected_draft_id,
        expected_version,
    ):

        self._validate_state(state)

        updates = approval_agent.edit_draft(
            deepcopy(state),
            action_id,
            subject,
            body,
            expected_draft_id,
            expected_version,
        )

        return apply_update(state, updates)

    def decide_approval(
        self,
        state,
        approval_id,
        approved,
        feedback=None,
    ):

        self._validate_state(state)

        updates = approval_agent.decide(
            deepcopy(state),
            approval_id,
            approved,
            feedback,
        )

        return apply_update(state, updates)

    def record_action_completion(
        self,
        state,
        action_id,
        confirmed,
        result_summary,
        external_reference=None,
    ):

        self._validate_state(state)

        updates = followup_agent.record_action_completion(
            deepcopy(state),
            action_id,
            confirmed,
            result_summary,
            external_reference,
        )

        return apply_update(state, updates)

    def schedule_followup(
        self,
        state,
        reason,
        scheduled_at,
        action_id=None,
    ):

        self._validate_state(state)

        updates = followup_agent.schedule_followup(
            deepcopy(state),
            reason,
            scheduled_at,
            action_id,
        )

        return apply_update(state, updates)

    def complete_followup(
        self,
        state,
        followup_id,
        response_summary,
    ):

        self._validate_state(state)

        updates = followup_agent.complete_followup(
            deepcopy(state),
            followup_id,
            response_summary,
        )

        return apply_update(state, updates)

    def get_due_followups(self, state):

        self._validate_state(state)

        return followup_agent.get_due_followups(
            deepcopy(state)
        )

    def resolve_case(
        self,
        state,
        confirmed,
        resolution_summary,
    ):

        self._validate_state(state)

        updates = followup_agent.resolve_case(
            deepcopy(state),
            confirmed,
            resolution_summary,
        )

        return apply_update(state, updates)


recovery_workflow = RecoveryWorkflow()


def get_workflow_capabilities():

    return {
        "project": "Retrivo",
        "evidence_intake": True,
        "ai_analysis": True,
        "recovery_planning": True,
        "complaint_drafting": True,
        "human_approval_required": True,
        "draft_editing": True,
        "case_tracking": True,
        "followup_management": True,
        "case_resolution": True,
        "case_retry": True,
        "additional_case_information": True,
        "ai_processing_consent_required": True,
        "automatic_external_submission": False,
        "automatic_payments": False,
        "raw_document_storage": False,
    }
