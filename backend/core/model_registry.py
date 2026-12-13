
from enum import Enum

from typing import FrozenSet, Tuple

from pydantic import BaseModel, ConfigDict, Field


# ============================================================
# AI PROVIDERS
# ============================================================

class Provider(str, Enum):

    GEMINI = "gemini"

    GROQ = "groq"


# ============================================================
# MODEL CAPABILITIES
# ============================================================

class Capability(str, Enum):

    TEXT_GENERATION = "text_generation"

    JSON_OUTPUT = "json_output"

    TOOL_CALLING = "tool_calling"

    VISION = "vision"


# ============================================================
# TASK TYPES
# ============================================================

class TaskType(str, Enum):

    GENERAL = "general"

    REASONING = "reasoning"

    PLANNING = "planning"

    EXTRACTION = "extraction"

    TOOL_EXECUTION = "tool_execution"

    SUMMARIZATION = "summarization"

    EVIDENCE_ANALYSIS = "evidence_analysis"


# ============================================================
# MODEL CONFIGURATION
# ============================================================

class ModelConfig(BaseModel):

    model_config = ConfigDict(
        frozen=True
    )

    provider: Provider

    model_name: str

    display_name: str

    capabilities: FrozenSet[Capability]

    priority: int = Field(ge=1)

    enabled: bool = True

    free_tier_verified: bool = False

    benchmark_latency: float = Field(ge=0)

    description: str

    @property
    def model_id(self) -> str:

        return (
            f"{self.provider.value}:"
            f"{self.model_name}"
        )


# ============================================================
# VERIFIED MODEL REGISTRY
# ============================================================

MODEL_REGISTRY: Tuple[ModelConfig, ...] = (

    # --------------------------------------------------------
    # PRIMARY REASONING MODEL
    # --------------------------------------------------------

    ModelConfig(

        provider=Provider.GROQ,

        model_name="openai/gpt-oss-120b",

        display_name="GPT-OSS 120B",

        capabilities=frozenset({

            Capability.TEXT_GENERATION,

            Capability.JSON_OUTPUT,

            Capability.TOOL_CALLING,

        }),

        priority=1,

        enabled=True,

        free_tier_verified=True,

        benchmark_latency=0.99,

        description=(
            "Primary model for reasoning, "
            "planning and complex agent tasks."
        ),

    ),

    # --------------------------------------------------------
    # SECONDARY REASONING MODEL
    # --------------------------------------------------------

    ModelConfig(

        provider=Provider.GROQ,

        model_name="openai/gpt-oss-20b",

        display_name="GPT-OSS 20B",

        capabilities=frozenset({

            Capability.TEXT_GENERATION,

            Capability.JSON_OUTPUT,

            Capability.TOOL_CALLING,

        }),

        priority=2,

        enabled=True,

        free_tier_verified=True,

        benchmark_latency=0.68,

        description=(
            "Secondary model for routine tasks "
            "and fast fallback."
        ),

    ),

    # --------------------------------------------------------
    # VERIFIED MULTIMODAL MODEL
    # --------------------------------------------------------

    ModelConfig(

        provider=Provider.GEMINI,

        model_name="gemini-3.5-flash-lite",

        display_name="Gemini 3.5 Flash Lite",

        capabilities=frozenset({

            Capability.TEXT_GENERATION,

            Capability.JSON_OUTPUT,

            Capability.TOOL_CALLING,

            Capability.VISION,

        }),

        priority=3,

        enabled=True,

        free_tier_verified=True,

        benchmark_latency=6.93,

        description=(
            "Cross-provider fallback and primary "
            "multimodal evidence analysis model. "
            "Native vision capability passed all "
            "9 synthetic screenshot checks with "
            "a measured latency of 2.786 seconds."
        ),

    ),

    # --------------------------------------------------------
    # ADDITIONAL TEXT FALLBACK MODEL
    # --------------------------------------------------------

    ModelConfig(

        provider=Provider.GROQ,

        model_name="qwen/qwen3.8-27b",

        display_name="Qwen 3.8 27B",

        capabilities=frozenset({

            Capability.TEXT_GENERATION,

            Capability.JSON_OUTPUT,

        }),

        priority=4,

        enabled=True,

        free_tier_verified=True,

        benchmark_latency=0.28,

        description=(
            "Additional text generation and JSON "
            "fallback. Tool calling is not "
            "currently qualified."
        ),

    ),

)


# ============================================================
# TASK CAPABILITY REQUIREMENTS
# ============================================================

TASK_REQUIREMENTS = {

    TaskType.GENERAL: frozenset({

        Capability.TEXT_GENERATION,

    }),

    TaskType.REASONING: frozenset({

        Capability.TEXT_GENERATION,

        Capability.JSON_OUTPUT,

    }),

    TaskType.PLANNING: frozenset({

        Capability.TEXT_GENERATION,

        Capability.JSON_OUTPUT,

    }),

    TaskType.EXTRACTION: frozenset({

        Capability.JSON_OUTPUT,

    }),

    TaskType.TOOL_EXECUTION: frozenset({

        Capability.TOOL_CALLING,

    }),

    TaskType.SUMMARIZATION: frozenset({

        Capability.TEXT_GENERATION,

    }),

    TaskType.EVIDENCE_ANALYSIS: frozenset({

        Capability.VISION,

        Capability.JSON_OUTPUT,

    }),

}


# ============================================================
# GET ALL REGISTERED MODELS
# ============================================================

def get_all_models() -> list[ModelConfig]:

    return sorted(

        MODEL_REGISTRY,

        key=lambda model: model.priority,

    )


# ============================================================
# GET ENABLED MODELS
# ============================================================

def get_enabled_models() -> list[ModelConfig]:

    return [

        model

        for model in get_all_models()

        if model.enabled

    ]


# ============================================================
# CAPABILITY-BASED MODEL SELECTION
# ============================================================

def get_models_for_task(

    task_type: TaskType,

    *,

    require_verified_free_tier: bool = True,

) -> list[ModelConfig]:

    required_capabilities = TASK_REQUIREMENTS[
        task_type
    ]

    return [

        model

        for model in get_enabled_models()

        if required_capabilities.issubset(
            model.capabilities
        )

        and (

            not require_verified_free_tier

            or model.free_tier_verified

        )

    ]


# ============================================================
# MODEL LOOKUP
# ============================================================

def get_model_by_id(
    model_id: str,
) -> ModelConfig | None:

    for model in MODEL_REGISTRY:

        if model.model_id == model_id:

            return model

    return None


# ============================================================
# PROVIDER MODEL LOOKUP
# ============================================================

def get_provider_models(
    provider: Provider,
) -> list[ModelConfig]:

    return [

        model

        for model in get_enabled_models()

        if model.provider == provider

    ]


# ============================================================
# REGISTRY SUMMARY
# ============================================================

def get_registry_summary() -> dict:

    return {

        "total_models": len(
            MODEL_REGISTRY
        ),

        "enabled_models": len(
            get_enabled_models()
        ),

        "providers": sorted({

            model.provider.value

            for model in MODEL_REGISTRY

        }),

        "tool_calling_models": len(

            get_models_for_task(

                TaskType.TOOL_EXECUTION,

                require_verified_free_tier=False,

            )

        ),

        "vision_models": len(

            get_models_for_task(

                TaskType.EVIDENCE_ANALYSIS,

                require_verified_free_tier=False,

            )

        ),

        "verified_free_tier_models": sum(

            model.free_tier_verified

            for model in MODEL_REGISTRY

        ),

    }
