from pathlib import Path
from typing import Any, Literal

from pydantic import SecretStr, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from client.images import DEFAULT_USER_AGENT

# Planning-phase modes accepted by ``llm_agent_plan_mode``.
PlanMode = Literal["off", "only", "auto", "existing"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        cli_parse_args=True,
        cli_kebab_case=True,
        frozen=True
    )

    llm_host: str = Field(default="http://localhost:8080", description="The base URL of the LLM service.")
    api_base: str | None = Field(
        default=None,
        description="Explicit OpenAI-compatible base URL passed to litellm (falls back to llm_host).",
    )
    model_name: str = Field(default="gpt-4", description="The name of the LLM model to use.")
    api_key: SecretStr = Field(
        default=SecretStr("none"),
        description="API key for the provider; defaults to 'none' for local servers that do not check it.",
    )
    timeout: int = Field(default=90, description="Timeout in seconds for API requests.")

    # --- Client defaults ---------------------------------------------------
    default_temperature: float | None = Field(default=None, description="Default sampling temperature.")
    default_max_tokens: int | None = Field(
        default=None,
        description="Default completion token cap (None lets the model decide).",
    )
    enable_thinking: bool | None = Field(
        default=None,
        description="Default thinking toggle. None leaves the provider default untouched; "
        "True/False sends chat_template_kwargs.enable_thinking (llama.cpp / vLLM).",
    )
    num_retries: int = Field(default=2, ge=0, description="Retries litellm performs on transient failures.")

    # --- Image inputs ------------------------------------------------------
    image_max_side: int = Field(
        default=1568,
        ge=64,
        description="Longest side (px) an input image is scaled down to before being sent.",
    )
    image_jpeg_quality: int = Field(
        default=85,
        ge=1,
        le=95,
        description="JPEG quality used when re-encoding opaque images (images with alpha stay PNG).",
    )
    image_max_download_bytes: int = Field(
        default=20 * 1024 * 1024,
        ge=1,
        description="Abort remote image downloads larger than this many bytes.",
    )
    image_download_timeout: int = Field(
        default=20,
        ge=1,
        description="Timeout in seconds for remote image downloads.",
    )
    image_user_agent: str = Field(
        default=DEFAULT_USER_AGENT,
        description="User-Agent sent with image downloads; some CDNs reject unknown clients.",
    )

    # --- Tool loop guards --------------------------------------------------
    max_agent_loop: int = Field(
        default=200,
        ge=1,
        description="Hard stop after this many assistant/model turns in one agent run.",
    )
    max_tool_calls: int = Field(
        default=25,
        ge=1,
        description="Tool executions before further calls are rejected with an error message.",
    )
    max_consecutive_tool_errors: int = Field(
        default=3,
        ge=1,
        description="Consecutive failing tools before a guard reminder is injected and the counter resets.",
    )
    max_identical_tool_calls: int = Field(
        default=4,
        ge=2,
        description="Occurrences of the same tool + arguments before the call is blocked and reported.",
    )
    max_stagnant_rounds: int = Field(
        default=3,
        ge=2,
        description="Hard stop when the same tool-call/result cycle repeats this many times.",
    )

    # --- Logging -----------------------------------------------------------
    log_level: str = Field(
        default="INFO",
        description="Python logging level for the console: DEBUG, INFO, WARNING, ERROR or CRITICAL.",
    )
    log_file_level: str = Field(
        default="INFO",
        description="Logging level for the log file; independent of log_level so a quiet console keeps a full run record.",
    )
    log_dir: str = Field(
        default="logs",
        description="Directory for run log files, created on demand; empty disables file logging.",
    )
    log_file_prefix: str = Field(
        default="agent",
        description="Log file name prefix; the active file is <prefix>-YYYY-MM-DD.log.",
    )
    log_file: str = Field(
        default="",
        description="Exact log file path overriding log_dir/log_file_prefix; empty uses the dated file.",
    )
    log_rotate_max_bytes: int = Field(
        default=5 * 1024 * 1024,
        ge=1024,
        description="Rotate the active log file once it reaches this many bytes.",
    )
    log_rotate_backups: int = Field(
        default=5,
        ge=0,
        description="Number of rotated log files kept next to the active one.",
    )
    log_payloads: bool = Field(
        default=False,
        description="Log full request/response payloads at DEBUG level (secrets are redacted).",
    )

    # --- Demo (main.py) ----------------------------------------------------
    llm_show_thinking: bool = Field(
        default=False,
        description="Print the model's reasoning block in the demo output.",
    )
    llm_demo_tools: bool = Field(
        default=False,
        description="Run the multi-turn tool-calling demo instead of the chat demo.",
    )
    llm_demo_stream: bool = Field(
        default=False,
        description="Run the streaming demo instead of the non-streaming chat demo.",
    )
    llm_demo_image: str = Field(
        default="",
        description="Describe this image (local path, HTTP(S) URL or data URL) instead of running a chat demo; empty disables.",
    )

    # --- Agent entry point (scripts/run_agent.py) --------------------------
    llm_agent_dir: Path = Field(
        default=Path("agent_dir"),
        description="Root directory the agent file tools may access; paths outside it are rejected.",
    )
    llm_agent_goal: str | None = Field(
        default=None,
        description="Goal for scripts/run_agent.py; empty runs an interactive session when llm_agent_interactive is set.",
    )
    llm_agent_instructions: str | None = Field(
        default=None,
        description="System instructions for scripts/run_agent.py; empty uses the built-in task prompt.",
    )
    llm_agent_tools: bool = Field(
        default=True,
        description="Enable in scripts/run_agent.py.",
    )
    llm_agent_interactive: bool = Field(
        default=False,
        description="Run an interactive multi-turn session in scripts/run_agent.py.",
    )
    llm_agent_max_seconds: float | None = Field(
        default=None,
        description="Wall-clock budget (seconds) for the agent tool loop; empty uses the guard default.",
    )
    llm_agent_verbose_loop: bool = Field(
        default=False,
        description="Print one metrics line plus the assistant message after every agent loop.",
    )

    # --- Planning phase (cli/run_agent.py) --------------------------------
    llm_agent_plan_mode: PlanMode = Field(
        default="off",
        description="Planning phase: 'off' runs the goal directly, 'only' writes a plan and stops, "
        "'auto' plans then executes, 'existing' executes the plan already on disk.",
    )
    llm_agent_plan_dir: str = Field(
        default="plans",
        description="Directory (relative to llm_agent_dir) the planner writes plan files into.",
    )
    llm_agent_plan_file: str = Field(
        default="",
        description="Exact plan path relative to llm_agent_dir, overriding the generated name; "
        "pins which plan 'existing' mode loads.",
    )
    llm_agent_plan_max_loop: int = Field(
        default=8,
        ge=1,
        description="Assistant turns the planner may take; kept separate from max_agent_loop so a "
        "runaway planner cannot starve the executor.",
    )
    llm_agent_plan_max_calls: int = Field(
        default=20,
        ge=1,
        description="Tool executions the planner may make; kept separate from max_tool_calls.",
    )
    llm_agent_planner_model: str = Field(
        default="",
        description="Model for the planner; empty reuses model_name.",
    )
    llm_agent_planner_api_base: str = Field(
        default="",
        description="Base URL for the planner; empty reuses api_base/llm_host.",
    )
    llm_agent_planner_api_key: SecretStr = Field(
        default=SecretStr(""),
        description="API key for the planner; empty reuses api_key.",
    )

    # --- Chat demo overrides (CLI / script arguments) ----------------------
    llm_prompt: str | None = Field(
        default=None,
        description="Chat demo prompt; empty uses the built-in prompt.",
    )
    llm_system_prompt: str | None = Field(
        default=None,
        description="Chat demo system prompt; empty uses the built-in system prompt.",
    )
    llm_images: list[str] = Field(
        default_factory=list,
        description="Chat demo image sources (local paths, HTTP(S) URLs or data URLs).",
    )


def planner_settings(settings: Settings) -> Settings:
    """Copy of ``settings`` with the planner overrides layered over the base config.

    Only non-empty values replace their base counterpart, so an unset planner model
    or key transparently falls back to the executor's configuration. ``model_copy``
    is used rather than a second ``Settings()`` so ``cli_parse_args`` does not consume
    ``sys.argv`` twice.
    """
    updates: dict[str, Any] = {}
    model = settings.llm_agent_planner_model.strip()
    if model:
        updates["model_name"] = model
    api_base = settings.llm_agent_planner_api_base.strip()
    if api_base:
        updates["api_base"] = api_base
    api_key = settings.llm_agent_planner_api_key.get_secret_value().strip()
    if api_key:
        updates["api_key"] = SecretStr(api_key)
    return settings.model_copy(update=updates) if updates else settings

