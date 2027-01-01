"""The web settings overlay: an editable-by-the-UI layer over the frozen Settings.

Console and CLI runs keep reading ``.env`` — untouched. What the settings page
edits lands in a single web-only JSON overlay (``.web-settings.json``, resolved
relative to the process CWD, the same rule ``.env`` follows), and worker
subprocesses always receive the fully resolved configuration through an explicit
spawn environment (``web.workers.build_worker_env``), so an edit applies to the
next run without any process re-reading a file it never had.

Validation is the Settings model itself: candidate values go through
``Settings(_cli_parse_args=[], _env_file=None, **updates)`` and only fields that
pass construction are applied, via ``model_copy`` (frozen-safe). Secrets are
write-only: the API never returns their value, only whether one is set.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import SecretStr, ValidationError

from core.config import Settings

LOGGER = logging.getLogger(__name__)

#: The overlay file, next to ``.env`` — resolved relative to the process CWD.
WEB_SETTINGS_FILE = ".web-settings.json"


@dataclass(frozen=True)
class FieldSpec:
    """How the settings page renders, explains and validates one field."""

    name: str
    label: str
    kind: str  # text | int | float | bool | choice | secret
    group: str = "Model"
    section: str = ""  # sub-heading inside the group (see SETTINGS_SECTIONS)
    options: tuple[str, ...] = ()
    #: value → plain-language meaning, for every option of a choice field
    option_help: tuple[tuple[str, str], ...] = ()
    help: str = ""
    common: bool = False  # shown on the Essential surface (else Advanced)
    restart: bool = False  # only a server restart applies it (host/port rebind)
    secret: bool = False  # write-only; the API never returns its value
    nullable: bool = False  # bool: renders as provider default / true / false
    min: float | None = None  # numeric hints for the input (validation is pydantic's)
    max: float | None = None
    step: float | None = None


EXEC_MODES = ("disabled", "manual", "review", "job", "permissive", "dangerous")
PLAN_MODES = ("off", "only", "auto", "existing")
#: Plan modes offered in the settings UI and mode chip (``existing`` stays env/CLI only).
PLAN_MODE_OPTIONS = ("off", "only", "auto")
REVIEWER_MODES = ("off", "review", "fix")
EMBED_MODES = ("local", "openai", "ollama", "huggingface")
LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR")

#: Every choice field's option help, reused where the vocabulary repeats.
_EXEC_HELP = (
    ("disabled", "The agent never gets a command tool."),
    ("manual", "Every command asks you for approval before it runs."),
    ("review", "A reviewer agent auto-approves safe commands, asks for medium-risk ones and rejects risky ones (asks you when risky)."),
    ("job", "Unattended: safe and medium-risk commands run on their own, risky ones are rejected. Never asks (the default for scheduled jobs)."),
    ("permissive", "Safe and medium-risk commands run on their own; risky ones ask you, and run if the question times out."),
    ("dangerous", "Everything runs without any review. Only for a sandboxed machine."),
)
_PLAN_HELP = (
    ("off", "No plan: the agent works straight from the goal."),
    ("only", "Write or revise a plan, then stop — no execution."),
    ("auto", "Write a plan, then execute it. On an existing task the plan is revised from the conversation and the new goal."),
)
_REVIEW_HELP = (
    ("off", "No post-run audit; a deterministic checklist reconciliation runs instead."),
    ("review", "After the goal turn a read-only reviewer verifies the plan steps and reports."),
    ("fix", "Review, then feed the findings back to the agent and re-verify, up to the fix-round budget."),
)
_LEVEL_HELP = (
    ("DEBUG", "Everything, including provider payloads. Noisy."),
    ("INFO", "Lifecycle and summaries; the usual choice."),
    ("WARNING", "Only problems worth acting on."),
    ("ERROR", "Only failures."),
)

#: The editable surface, in display order. Anything not listed here stays a
#: ``.env``/CLI concern (demo flags, goal overrides, planner model routing that
#: rarely changes). Common=Essential; the rest live behind the Advanced toggle.
EDITABLE_FIELDS: tuple[FieldSpec, ...] = (
    # --- Model -----------------------------------------------------------
    FieldSpec(
        "model_name", "Model", "text", "Model", common=True,
        help="Which model to use, with a provider prefix (e.g. openai/gpt-4o or "
        "openai/qwen3-32b). The prefix is required — without it the request fails.",
    ),
    FieldSpec(
        "api_base", "API base URL", "text", "Model", common=True,
        help="Base URL of the OpenAI-compatible endpoint (e.g. "
        "http://localhost:8080/v1). Empty falls back to the provider default, "
        "then to the Legacy fallback host.",
    ),
    FieldSpec(
        "api_key", "API key", "secret", "Model", common=True, secret=True,
        help="Key for the API endpoint. Only needed when the server requires "
        "authentication; local servers usually accept any value.",
    ),
    FieldSpec(
        "default_temperature", "Temperature", "float", "Model", common=True,
        nullable=True, min=0.0, max=2.0, step=0.1,
        help="Sampling temperature: 0 is deterministic, ~0.7 creative, ≥1 wild. "
        "Empty leaves the provider's own default.",
    ),
    FieldSpec(
        "default_max_tokens", "Max response tokens", "int", "Model", common=True,
        nullable=True, min=1,
        help="Ceiling on the length of one model answer. Empty means no limit; "
        "too low can truncate answers before they finish.",
    ),
    FieldSpec(
        "enable_thinking", "Thinking", "bool", "Model", common=True, nullable=True,
        help="Ask reasoning models to show their step-by-step thinking. "
        "Unset lets the provider decide.",
    ),
    FieldSpec(
        "timeout", "Request timeout (s)", "int", "Model", common=True, min=1,
        help="How long to wait for one model request before giving up.",
    ),
    FieldSpec(
        "num_retries", "Retries", "int", "Model", min=0,
        help="Automatic retries on transient network/provider errors.",
    ),
    FieldSpec(
        "llm_host", "Legacy fallback host", "text", "Model",
        help="Older URL used when api_base is empty. Rarely needed.",
    ),
    FieldSpec(
        "image_max_side", "Image max side (px)", "int", "Model", min=64, step=64,
        help="Images are downscaled so their longest side never exceeds this. "
        "Lower values save tokens; too low hurts detail.",
    ),
    FieldSpec(
        "image_jpeg_quality", "Image JPEG quality", "int", "Model", min=1, max=95,
        help="Compression quality when images are re-encoded as JPEG (1 worst, 95 best).",
    ),
    FieldSpec(
        "image_max_download_bytes", "Image download cap (bytes)", "int", "Model", min=1,
        help="Stop downloading remote images past this size.",
    ),
    FieldSpec(
        "image_download_timeout", "Image download timeout (s)", "int", "Model", min=1,
        help="Seconds to wait when fetching a remote image.",
    ),
    FieldSpec(
        "image_user_agent", "Image download user agent", "text", "Model",
        help="User agent sent when downloading images; some CDNs reject default clients.",
    ),
    # --- Agent -----------------------------------------------------------
    FieldSpec(
        "max_agent_loop", "Max agent turns", "int", "Agent", common=True, min=1,
        help="How many assistant turns a run may take. Raising it lets long tasks "
        "keep going; lowering it stops runaway loops sooner.",
    ),
    FieldSpec(
        "max_tool_calls_per_loop", "Max calls per turn", "int", "Agent",
        common=True, min=1,
        help="Tool calls allowed in a single assistant turn (the cap resets every turn).",
    ),
    FieldSpec(
        "llm_agent_exec_mode", "Execution mode", "choice", "Agent", common=True,
        options=EXEC_MODES, option_help=_EXEC_HELP,
        help="How shell commands are authorised: reviewed, asked, or free. "
        "See the Dependencies page for what the agent can actually run.",
    ),
    FieldSpec(
        "llm_agent_plan_mode", "Plan mode", "choice", "Agent", common=True,
        options=PLAN_MODE_OPTIONS, option_help=_PLAN_HELP,
        help="Whether the agent first writes a plan file with checkable steps.",
    ),
    FieldSpec(
        "llm_agent_task_reviewer_mode", "Task reviewer", "choice", "Agent",
        common=True, options=REVIEWER_MODES, option_help=_REVIEW_HELP,
        help="Audit what the agent did against the plan once the goal turn is done.",
    ),
    FieldSpec(
        "llm_agent_access_mode", "File access mode", "choice", "Agent",
        common=True, options=("limited", "full"),
        option_help=(
            ("limited", "File tools are confined to the workspace folders."),
            ("full", "File tools may read and write anywhere this server user can (the default)."),
        ),
        help="How far file tools may reach on this machine.",
    ),
    FieldSpec(
        "llm_agent_max_seconds", "Max run seconds", "float", "Agent",
        common=True, nullable=True, min=1,
        help="Stop a run after this many wall-clock seconds. Empty means no limit.",
    ),
    FieldSpec(
        "llm_agent_tools", "Agent tools", "bool", "Agent", common=True,
        help="Master switch for the agent's file/web tools. Off gives a pure chat run.",
    ),
    FieldSpec(
        "llm_agent_exec_timeout", "Command timeout (s)", "int", "Agent",
        common=True, min=1,
        help="Maximum seconds one shell command may run before it is killed.",
    ),
    FieldSpec(
        "llm_agent_exec_approval_timeout", "Approval timeout (s)", "int", "Agent",
        common=True, min=1,
        help="How long to wait for your answer on a command approval. In permissive "
        "mode an expired prompt runs the command; in review mode it is rejected.",
    ),
    FieldSpec(
        "max_consecutive_tool_errors", "Max consecutive tool errors", "int", "Agent",
        min=1,
        help="Stops the run after this many failed tool calls in a row (guards against loops on a broken tool).",
    ),
    FieldSpec(
        "max_identical_tool_calls", "Max identical tool calls", "int", "Agent",
        min=2,
        help="Stops the run once the same tool call with the same arguments repeats this often.",
    ),
    FieldSpec(
        "max_stagnant_rounds", "Max stagnant rounds", "int", "Agent", min=2,
        help="Stop after this many rounds in a row that change nothing.",
    ),
    FieldSpec(
        "llm_agent_max_tokens", "Max tokens per call", "int", "Agent", min=0,
        help="Completion cap per model call. 0 means unlimited (provider default).",
    ),
    FieldSpec(
        "llm_agent_tool_only", "Only allow tools", "text", "Agent",
        help="Comma-separated allow-list: when set, the agent keeps only these tools (intersected with its own list).",
    ),
    FieldSpec(
        "llm_agent_tool_deny", "Deny tools", "text", "Agent",
        help="Comma-separated tool names removed from every agent for this deployment.",
    ),
    FieldSpec(
        "llm_agent_tool_disabled", "Disabled tools", "text", "Agent",
        help="Comma-separated tool names removed everywhere (wins over the deny list).",
    ),
    FieldSpec(
        "llm_agent_subagent_max_loop", "Sub-agent max turns", "int", "Agent", min=1,
        help="Assistant turns a delegated investigation/browsing run may take.",
    ),
    FieldSpec(
        "llm_agent_subagent_max_calls", "Sub-agent max calls/turn", "int", "Agent", min=1,
        help="Tool calls one sub-agent turn may make (resets each turn).",
    ),
    FieldSpec(
        "llm_agent_subagent_max_tokens", "Sub-agent max tokens", "int", "Agent", min=0,
        help="Completion cap per sub-agent model call. 0 means unlimited.",
    ),
    FieldSpec(
        "llm_agent_exec_max_output_chars", "Command output cap (chars)", "int",
        "Agent", min=0,
        help="Captured stdout/stderr kept per command; 0 disables the cap.",
    ),
    # --- Planning & review ----------------------------------------------
    FieldSpec(
        "llm_agent_plan_max_loop", "Plan max turns", "int", "Planning & review",
        common=True, min=1,
        help="Assistant turns the planner may take while writing the plan.",
    ),
    FieldSpec(
        "llm_agent_plan_max_calls", "Plan max calls/turn", "int", "Planning & review",
        common=True, min=1,
        help="Tool calls one planner turn may make (resets each turn).",
    ),
    FieldSpec(
        "llm_agent_plan_interactive", "Interactive planning", "bool", "Planning & review",
        common=True,
        help="After the planner drafts or revises a plan, ask up to N clarifying questions "
        "(a card in the web UI; on the terminal when stdin is interactive) and replan once "
        "with the answers.",
    ),
    FieldSpec(
        "llm_agent_plan_max_questions", "Plan questions", "int", "Planning & review", min=1,
        help="Maximum clarifying questions one interactive plan refinement may ask.",
    ),
    FieldSpec(
        "llm_agent_plan_answer_timeout", "Plan answer timeout (s)", "int",
        "Planning & review", min=0,
        help="Seconds to wait for one answer before accepting the recommended option; "
        "0 waits indefinitely.",
    ),
    FieldSpec(
        "llm_agent_plan_history_chars", "Plan history budget (chars)", "int",
        "Planning & review", min=0,
        help="How much prior conversation (oldest dropped first) the planner sees when "
        "revising a plan on an existing task; 0 omits the history.",
    ),
    FieldSpec(
        "llm_agent_plan_summary", "Plan summary", "bool", "Planning & review",
        common=True,
        help="After the final plan is written (including any interactive refinement), "
        "ask the planner model for a short summary of the plan and show it in the chat "
        "and CLI. Costs one extra model call on the planner config.",
    ),
    FieldSpec(
        "llm_agent_task_reviewer_max_loop", "Review max turns", "int",
        "Planning & review", common=True, min=1,
        help="Assistant turns the task reviewer may take while auditing.",
    ),
    FieldSpec(
        "llm_agent_task_reviewer_max_calls", "Review max calls/turn", "int",
        "Planning & review", common=True, min=1,
        help="Tool calls one reviewer turn may make (resets each turn).",
    ),
    FieldSpec(
        "llm_agent_task_reviewer_max_rounds", "Fix rounds", "int",
        "Planning & review", common=True, min=1,
        help="In fix mode: how many feedback-and-re-review rounds are allowed.",
    ),
    FieldSpec(
        "llm_agent_task_reviewer_max_tokens", "Review max tokens", "int",
        "Planning & review", min=0,
        help="Completion cap per reviewer model call. 0 means unlimited.",
    ),
    FieldSpec(
        "llm_agent_planner_model", "Planner model", "text", "Planning & review",
        help="Model for the plan-writing agent; empty reuses the main model.",
    ),
    FieldSpec(
        "llm_agent_planner_api_base", "Planner API base", "text", "Planning & review",
        help="Endpoint for the planner model; empty reuses the main one.",
    ),
    FieldSpec(
        "llm_agent_planner_api_key", "Planner API key", "secret", "Planning & review",
        secret=True,
        help="Key for the planner endpoint; empty reuses the main key.",
    ),
    FieldSpec(
        "llm_agent_planner_context_tokens", "Planner context (tokens)", "int",
        "Planning & review", min=0,
        help="Context window for the planner; 0 reuses the main setting.",
    ),
    FieldSpec(
        "llm_agent_planner_thinking", "Planner thinking", "bool", "Planning & review",
        nullable=True,
        help="Thinking toggle for the planner; unsets reuse the main setting.",
    ),
    FieldSpec(
        "llm_agent_planner_max_tokens", "Planner max tokens", "int", "Planning & review",
        min=0,
        help="Completion cap per planner model call. 0 means unlimited.",
    ),
    FieldSpec(
        "llm_agent_command_reviewer_read_files", "Reviewer reads files", "bool",
        "Planning & review",
        help="Let the command reviewer inspect files a command touches before approving it. "
        "Off keeps reviews a single fast turn.",
    ),
    FieldSpec(
        "llm_agent_command_reviewer_json_format", "Reviewer JSON format", "bool",
        "Planning & review",
        help="Ask the command reviewer for JSON verdicts. Disable only for providers that reject response formats.",
    ),
    FieldSpec(
        "llm_agent_command_reviewer_model", "Command reviewer model", "text",
        "Planning & review",
        help="Model judging shell commands; empty reuses the main model.",
    ),
    FieldSpec(
        "llm_agent_command_reviewer_api_base", "Command reviewer API base", "text",
        "Planning & review",
        help="Endpoint for the command reviewer; empty reuses the main one.",
    ),
    FieldSpec(
        "llm_agent_command_reviewer_api_key", "Command reviewer API key", "secret",
        "Planning & review", secret=True,
        help="Key for the command reviewer endpoint; empty reuses the main key.",
    ),
    FieldSpec(
        "llm_agent_command_reviewer_context_tokens", "Command reviewer context (tokens)",
        "int", "Planning & review", min=0,
        help="Context window for the command reviewer; 0 reuses the main setting.",
    ),
    FieldSpec(
        "llm_agent_command_reviewer_thinking", "Command reviewer thinking", "bool",
        "Planning & review", nullable=True,
        help="Thinking toggle for the command reviewer; unsets reuse the main setting.",
    ),
    FieldSpec(
        "llm_agent_command_reviewer_max_tokens", "Command reviewer max tokens", "int",
        "Planning & review", min=1,
        help="Completion cap per command-review turn (the verdict is short JSON).",
    ),
    FieldSpec(
        "llm_agent_command_reviewer_max_loop", "Command reviewer max turns", "int",
        "Planning & review", min=1,
        help="Assistant turns the command reviewer may take.",
    ),
    FieldSpec(
        "llm_agent_command_reviewer_max_calls", "Command reviewer max calls/turn", "int",
        "Planning & review", min=1,
        help="Tool calls one command-review turn may make.",
    ),
    FieldSpec(
        "llm_agent_vision_model", "Vision model", "text", "Planning & review",
        help="Model describing images (describe_image); empty reuses the main model.",
    ),
    FieldSpec(
        "llm_agent_vision_api_base", "Vision API base", "text", "Planning & review",
        help="Endpoint for the vision model; empty reuses the main one.",
    ),
    FieldSpec(
        "llm_agent_vision_api_key", "Vision API key", "secret", "Planning & review",
        secret=True,
        help="Key for the vision endpoint; empty reuses the main key.",
    ),
    FieldSpec(
        "llm_agent_vision_context_tokens", "Vision context (tokens)", "int",
        "Planning & review", min=0,
        help="Context window for image description; 0 reuses the main setting.",
    ),
    FieldSpec(
        "llm_agent_vision_thinking", "Vision thinking", "bool", "Planning & review",
        nullable=True,
        help="Thinking toggle for the vision model; unsets reuse the main setting.",
    ),
    FieldSpec(
        "llm_agent_vision_max_tokens", "Vision max tokens", "int", "Planning & review",
        min=0,
        help="Completion cap per describe_image turn. 0 means unlimited.",
    ),
    FieldSpec(
        "llm_agent_vision_max_images", "Vision max images/call", "int",
        "Planning & review", min=1,
        help="How many images one describe_image call may inspect.",
    ),
    FieldSpec(
        "llm_agent_computer_model", "Computer agent model", "text", "Planning & review",
        help="Model for the computer-use sub-agent; empty reuses the main model.",
    ),
    FieldSpec(
        "llm_agent_computer_api_base", "Computer agent API base", "text",
        "Planning & review",
        help="Endpoint for the computer sub-agent; empty reuses the main one.",
    ),
    FieldSpec(
        "llm_agent_computer_api_key", "Computer agent API key", "secret",
        "Planning & review", secret=True,
        help="Key for the computer sub-agent endpoint; empty reuses the main key.",
    ),
    FieldSpec(
        "llm_agent_computer_context_tokens", "Computer agent context (tokens)", "int",
        "Planning & review", min=0,
        help="Context window for the computer sub-agent; 0 reuses the main setting.",
    ),
    FieldSpec(
        "llm_agent_computer_thinking", "Computer agent thinking", "bool",
        "Planning & review", nullable=True,
        help="Thinking toggle for the computer sub-agent; unsets reuse the main setting.",
    ),
    # --- Context ---------------------------------------------------------
    FieldSpec(
        "llm_context_tokens", "Context window (tokens)", "int", "Context",
        common=True, min=1,
        help="The model's maximum context length. Used to decide when to compact; "
        "a wrong (too high) value can overflow the provider.",
    ),
    FieldSpec(
        "llm_context_compact_ratio", "Compact ratio", "float", "Context",
        common=True, min=0.1, max=1.0, step=0.05,
        help="Share of the context window that triggers compaction (summarising older "
        "turns into a checkpoint). 0.75 = compact at 75%.",
    ),
    FieldSpec(
        "llm_context_keep_last", "Keep last turns", "int", "Context", common=True,
        min=1,
        help="How many of the most recent assistant turns survive compaction untouched.",
    ),
    FieldSpec(
        "llm_tool_result_max_chars", "Tool result cap (chars)", "int", "Context",
        common=True, min=0,
        help="Tool output truncated to this many characters before entering the "
        "conversation. 0 means no cap.",
    ),
    FieldSpec(
        "llm_context_reserve_tokens", "Reserve tokens", "int", "Context", min=0,
        help="Tokens kept free for the answer so the prompt must end sooner.",
    ),
    FieldSpec(
        "llm_context_elide_ratio", "Elide ratio", "float", "Context",
        min=0.0, max=1.0, step=0.05,
        help="Share of the window where older tool results start being replaced by placeholders.",
    ),
    FieldSpec(
        "llm_context_summary", "Compaction summary", "bool", "Context",
        help="Ask the model to summarise elided turns before compacting.",
    ),
    FieldSpec(
        "llm_context_summary_max_words", "Summary max words", "int", "Context",
        min=500, max=10000,
        help="Length budget for the compaction summary.",
    ),
    FieldSpec(
        "llm_context_summary_model", "Summary model", "text", "Context",
        help="Model writing compaction summaries; empty reuses the main model.",
    ),
    FieldSpec(
        "llm_context_summary_api_base", "Summary API base", "text", "Context",
        help="Endpoint for the summary model; empty reuses the main one.",
    ),
    FieldSpec(
        "llm_context_summary_api_key", "Summary API key", "secret", "Context",
        secret=True,
        help="Key for the summary endpoint; empty reuses the main key.",
    ),
    FieldSpec(
        "llm_context_summary_context_tokens", "Summary context (tokens)", "int",
        "Context", min=0,
        help="Context window for the summary model; 0 reuses the main setting.",
    ),
    FieldSpec(
        "llm_context_summary_thinking", "Summary thinking", "bool", "Context",
        nullable=True,
        help="Thinking toggle for the summary model; unsets reuse the main setting.",
    ),
    FieldSpec(
        "llm_tool_result_keep_last", "Keep last tool results", "int", "Context",
        min=1,
        help="Minimum number of recent tool results always kept in full.",
    ),
    FieldSpec(
        "llm_tool_result_keep_bytes", "Tool results byte budget", "int", "Context",
        min=0,
        help="Total bytes of tool results kept before elision kicks in. 0 disables elision.",
    ),
    FieldSpec(
        "llm_tool_result_dedupe", "Dedupe tool results", "bool", "Context",
        help="Answer identical consecutive tool calls from the previous result instead of running again.",
    ),
    # --- Tools -----------------------------------------------------------
    FieldSpec(
        "browser_mcp_command", "Browser MCP command", "text", "Tools",
        common=True,
        help="Command starting the Playwright MCP browser (e.g. npx playwright mcp). "
        "Empty disables the browser_explore tool entirely.",
    ),
    FieldSpec(
        "computer_mcp_command", "Computer MCP command", "text", "Tools",
        common=True,
        help="Command starting the desktop-control driver. Empty disables computer use.",
    ),
    FieldSpec(
        "browser_headless", "Headless browser", "bool", "Tools",
        help="Run the browser without a visible window.",
    ),
    FieldSpec(
        "browser_timeout", "Browser timeout (s)", "float", "Tools", min=1,
        help="Seconds a single browser action may take.",
    ),
    FieldSpec(
        "llm_agent_browser_auto_describe", "Describe screenshots", "bool", "Tools",
        help="Send browser screenshots to the vision model automatically so the agent "
        "can reason about what it rendered.",
    ),
    FieldSpec(
        "llm_agent_browser_max_loop", "Browser max turns", "int", "Tools", min=1,
        help="Assistant turns the browser sub-agent may take.",
    ),
    FieldSpec(
        "llm_agent_browser_max_calls", "Browser max calls/turn", "int", "Tools",
        min=1,
        help="Tool calls one browser sub-agent turn may make.",
    ),
    FieldSpec(
        "computer_timeout", "Computer action timeout (s)", "float", "Tools", min=1,
        help="Seconds a single desktop action may take.",
    ),
    FieldSpec(
        "llm_agent_computer_auto_describe", "Describe screen", "bool", "Tools",
        help="Send desktop screenshots to the vision model automatically.",
    ),
    FieldSpec(
        "llm_agent_computer_max_loop", "Computer max turns", "int", "Tools", min=1,
        help="Assistant turns the computer sub-agent may take.",
    ),
    FieldSpec(
        "llm_agent_computer_max_calls", "Computer max calls/turn", "int", "Tools",
        min=1,
        help="Tool calls one computer sub-agent turn may make.",
    ),
    FieldSpec(
        "web_search_url", "Web search endpoint", "text", "Tools",
        help="SerpAPI-style endpoint used by the web_search tool; empty drops the tool.",
    ),
    FieldSpec(
        "web_fetch_url", "Web fetch endpoint", "text", "Tools",
        help="Fetch endpoint used by the web_fetch tool; empty drops the tool.",
    ),
    FieldSpec(
        "web_timeout", "Web timeout (s)", "float", "Tools", min=1,
        help="Seconds web_search/web_fetch may take.",
    ),
    FieldSpec(
        "web_browser_timeout", "Browser fetch timeout (s)", "float", "Tools", min=1,
        help="Seconds browser_fetch (headless page rendering) may take; usually needs to be higher than the web timeout.",
    ),
    FieldSpec(
        "llm_agent_skills", "Skills", "bool", "Tools",
        help="Enable the reusable skills library (search, read, author).",
    ),
    FieldSpec(
        "llm_agent_skill_creation", "Skill authoring", "choice", "Tools",
        options=("off", "on"),
        option_help=(
            ("on", "The agent may hand off authoring new skills (save_skill)."),
            ("off", "Skills stay read-only; nothing new can be saved."),
        ),
        help="Whether the agent is allowed to create new skills.",
    ),
    FieldSpec(
        "llm_agent_skills_dir", "Skills directory", "text", "Tools",
        help="Where skills are stored (relative to the agent dir).",
    ),
    FieldSpec(
        "llm_agent_skill_dedupe_threshold", "Skill dupe threshold", "float", "Tools",
        min=0.0, max=1.0, step=0.05,
        help="Similarity above which a saved skill is treated as a duplicate of an existing one.",
    ),
    FieldSpec(
        "llm_agent_skill_recall_k", "Skill recall K", "int", "Tools", min=1,
        help="How many skills one search returns.",
    ),
    FieldSpec(
        "llm_agent_skill_recall_max_chars", "Skill recall cap (chars)", "int", "Tools",
        min=0,
        help="Character cap per skill search result; 0 means unlimited.",
    ),
    FieldSpec(
        "llm_agent_skill_author_max_loop", "Skill author max turns", "int", "Tools",
        min=1,
        help="Assistant turns the skill-author sub-agent may take.",
    ),
    FieldSpec(
        "llm_agent_global_memory_dir", "Global memory dir", "text", "Tools",
        help="Where cross-run global memory is stored (relative to the agent dir).",
    ),
    FieldSpec(
        "llm_agent_global_memory_embedding_function", "Memory embeddings", "choice",
        "Tools", options=EMBED_MODES,
        option_help=(
            ("local", "Local ONNX model bundled with Chroma — no API call."),
            ("openai", "OpenAI embeddings API (needs the OpenAI key)."),
            ("ollama", "Local Ollama embeddings endpoint."),
            ("huggingface", "Hugging Face embeddings endpoint."),
        ),
        help="Which embedding backend vectorises global memory.",
    ),
    FieldSpec(
        "llm_agent_global_memory_embedding_model", "Memory embedding model", "text",
        "Tools",
        help="Embedding model name for the chosen backend; empty uses its default.",
    ),
    FieldSpec(
        "llm_agent_global_memory_auto_recall", "Auto-recall memory", "bool", "Tools",
        common=True,
        help="Recall relevant global-memory records into the executor's instructions at "
        "the start of each run (bounded by the recall settings). Off leaves only the "
        "global_memory_recall tool.",
    ),
    FieldSpec(
        "llm_agent_global_memory_recall_k", "Memory recall K", "int", "Tools", min=1,
        help="How many memory records one recall query returns.",
    ),
    FieldSpec(
        "llm_agent_global_memory_recall_max_chars", "Memory recall cap (chars)", "int",
        "Tools", min=0,
        help="Character cap per recall result; 0 means unlimited.",
    ),
    FieldSpec(
        "llm_agent_global_memory_content_max_chars", "Memory content cap (chars)", "int",
        "Tools", min=1,
        help="Longest memory record stored; longer content is truncated.",
    ),
    FieldSpec(
        "llm_agent_global_memory_dedupe_threshold", "Memory dupe threshold", "float",
        "Tools", min=0.0, max=1.0, step=0.05,
        help="Similarity above which a new memory updates the nearest old record instead of adding a duplicate.",
    ),
    # --- Integrations ------------------------------------------------------
    FieldSpec(
        "notify_enabled", "Desktop notifications", "choice", "Integrations",
        options=("auto", "on", "off"),
        option_help=(
            ("auto", "Notify when nobody is looking at the UI (default)."),
            ("on", "Always notify."),
            ("off", "Never notify."),
        ),
        help="Send a desktop notification when a run needs attention or finishes.",
    ),
    FieldSpec(
        "notify_events", "Notify events", "text", "Integrations",
        help="Comma-separated run events that notify: approval, completion, failure (and approvals_silent).",
    ),
    FieldSpec(
        "notify_min_seconds", "Notify min seconds", "int", "Integrations", min=0,
        help="Skip run-completion notices for runs shorter than this many seconds "
        "(default 300 = 5 minutes); failures always notify.",
    ),
    FieldSpec(
        "telegram_bot_token", "Telegram bot token", "secret", "Integrations",
        secret=True,
        help="Bot token for Telegram delivery of run reports; empty disables Telegram.",
    ),
    FieldSpec(
        "telegram_chat_id", "Telegram chat id", "text", "Integrations",
        help="Chat that receives Telegram notifications and files.",
    ),
    FieldSpec(
        "telegram_file_chat_id", "Telegram file chat id", "text", "Integrations",
        help="Separate chat for file drops; empty sends files to the main chat.",
    ),
    FieldSpec(
        "telegram_max_sends", "Telegram max sends/run", "int", "Integrations", min=1,
        help="Per-run cap on Telegram messages/files.",
    ),
    # --- Workspace & storage ---------------------------------------------
    FieldSpec(
        "llm_agent_dir", "Agent dir", "text", "Workspace & storage",
        help="Everything the agent keeps (tasks, plans, runtime, tasks dir) lives under it.",
    ),
    FieldSpec(
        "llm_agent_workspace", "Workspace", "text", "Workspace & storage",
        common=True,
        help="Folder shared between agent and user — the default location for its "
        "file tools. Empty uses the agent dir.",
    ),
    FieldSpec(
        "llm_agent_evidence_dir", "Evidence dir", "text", "Workspace & storage",
        help="Where fetched web payloads are stored per task.",
    ),
    FieldSpec(
        "llm_agent_task_memory_dir", "Task memory dir", "text", "Workspace & storage",
        help="Where a task's working-notes memory lives.",
    ),
    FieldSpec(
        "llm_agent_journal_dir", "Journal dir", "text", "Workspace & storage",
        help="Append-only journal of agent actions per task; empty disables journalling.",
    ),
    # --- Logging ----------------------------------------------------------
    FieldSpec(
        "log_level", "Console log level", "choice", "Logging",
        options=LEVELS, option_help=_LEVEL_HELP,
        help="Verbosity of the server console and run logs shown in the UI.",
    ),
    FieldSpec(
        "log_file_level", "Log file level", "choice", "Logging",
        options=LEVELS, option_help=_LEVEL_HELP,
        help="Verbosity written to the on-disk log files; usually INFO.",
    ),
    FieldSpec(
        "log_dir", "Log directory", "text", "Logging",
        help="Where log files are written; empty logs to console only.",
    ),
    FieldSpec(
        "log_file_prefix", "Log file prefix", "text", "Logging",
        help="File names start with this (agent-YYYY-MM-DD.log by default).",
    ),
    FieldSpec(
        "log_file", "Log file", "text", "Logging",
        help="Exact log file path, overriding the directory/prefix; empty uses the dated name.",
    ),
    FieldSpec(
        "log_rotate_max_bytes", "Log rotate size (bytes)", "int", "Logging", min=1024,
        help="Rotate a log file once it exceeds this size.",
    ),
    FieldSpec(
        "log_rotate_backups", "Log backups", "int", "Logging", min=0,
        help="How many rotated log files to keep.",
    ),
    FieldSpec(
        "log_payloads", "Log payloads", "bool", "Logging",
        help="Log full request/response bodies. Verbose and potentially large; off by default.",
    ),
    # --- Server -----------------------------------------------------------
    FieldSpec(
        "web_auth_token", "Access token", "secret", "Server", secret=True,
        help="Bearer token clients must send. Empty is fine on a private machine; "
        "set it whenever the server is reachable by others.",
    ),
    FieldSpec(
        "web_host", "Bind host", "text", "Server", restart=True,
        help="Address the server listens on. 0.0.0.0 (default) accepts connections "
        "on every interface; 127.0.0.1 keeps it localhost-only.",
    ),
    FieldSpec(
        "web_port", "Port", "int", "Server", restart=True, min=1, max=65535,
        help="TCP port for the web UI and API.",
    ),
    FieldSpec(
        "web_upload_max_bytes", "Max attachment size (bytes)", "int", "Server", min=1,
        help="Largest single file the conversation UI may attach to a message. "
        "The upload endpoint refuses anything larger.",
    ),
    FieldSpec(
        "web_upload_max_files", "Max attachments per message", "int", "Server", min=1,
        help="Most files one conversation message may carry.",
    ),
    # --- Jobs -------------------------------------------------------------
    FieldSpec(
        "llm_agent_schedule_enabled", "Agent scheduling tool", "bool", "Jobs",
        help="Let the agent create, edit and cancel scheduled jobs with schedule_job.",
    ),
    FieldSpec(
        "llm_agent_schedule_min_interval_minutes", "Min schedule interval (min)", "int",
        "Jobs", min=1,
        help="Shortest allowed gap between two fires of a job.",
    ),
    FieldSpec(
        "llm_agent_schedule_max_jobs", "Max agent-created jobs", "int", "Jobs", min=1,
        help="Most agent-created scheduled jobs that may exist at once.",
    ),
    FieldSpec(
        "llm_agent_job_skill_creation", "Allow jobs to create skills", "bool", "Jobs",
        help="Let scheduled job runs author or update skills via save_skill. Off by "
        "default: jobs run unattended and would change the shared skills library "
        "without review.",
    ),
    FieldSpec(
        "web_jobs_enabled", "Run scheduler in server", "bool", "Jobs",
        help="Fire due jobs while the web server is running.",
    ),
    FieldSpec(
        "web_jobs_tick_seconds", "Scheduler tick (seconds)", "float", "Jobs", min=1,
        help="How often the scheduler checks for due jobs.",
    ),
    FieldSpec(
        "web_jobs_max_concurrent", "Max concurrent job runs", "int", "Jobs", min=1,
        help="Most scheduled job runs executing at the same time.",
    ),
    FieldSpec(
        "web_jobs_default_retention_runs", "Keep last runs (default)", "int", "Jobs",
        min=1,
        help="Default number of recent runs kept per job.",
    ),
    FieldSpec(
        "web_jobs_default_retention_days", "Retention days (default)", "int", "Jobs",
        min=0,
        help="Default max age of a job run in days; 0 disables the age rule.",
    ),
)

FIELD_BY_NAME = {spec.name: spec for spec in EDITABLE_FIELDS}

#: Groups in display order (the settings page's left nav).
GROUPS = (
    "Model",
    "Agent",
    "Planning & review",
    "Context",
    "Tools",
    "Integrations",
    "Workspace & storage",
    "Logging",
    "Server",
    "Jobs",
)

#: Sub-headings inside each group, by purpose (settings page). Every editable field
#: belongs to exactly one section; order here is the intended heading order.
SETTINGS_SECTIONS: dict[str, tuple[tuple[str, tuple[str, ...]], ...]] = {
    "Model": (
        ("Connection", ("model_name", "api_base", "api_key", "llm_host")),
        ("Generation", ("default_temperature", "default_max_tokens", "enable_thinking")),
        ("Reliability", ("timeout", "num_retries")),
        (
            "Images",
            (
                "image_max_side",
                "image_jpeg_quality",
                "image_max_download_bytes",
                "image_download_timeout",
                "image_user_agent",
            ),
        ),
    ),
    "Agent": (
        (
            "Loop limits",
            (
                "max_agent_loop",
                "max_tool_calls_per_loop",
                "llm_agent_max_seconds",
                "max_consecutive_tool_errors",
                "max_identical_tool_calls",
                "max_stagnant_rounds",
                "llm_agent_max_tokens",
            ),
        ),
        (
            "Autonomy",
            (
                "llm_agent_exec_mode",
                "llm_agent_plan_mode",
                "llm_agent_task_reviewer_mode",
                "llm_agent_access_mode",
            ),
        ),
        (
            "Tool policy",
            (
                "llm_agent_tools",
                "llm_agent_tool_only",
                "llm_agent_tool_deny",
                "llm_agent_tool_disabled",
            ),
        ),
        (
            "Execution",
            (
                "llm_agent_exec_timeout",
                "llm_agent_exec_approval_timeout",
                "llm_agent_exec_max_output_chars",
            ),
        ),
        (
            "Sub-agents",
            (
                "llm_agent_subagent_max_loop",
                "llm_agent_subagent_max_calls",
                "llm_agent_subagent_max_tokens",
            ),
        ),
    ),
    "Planning & review": (
        (
            "Planning",
            (
                "llm_agent_plan_max_loop",
                "llm_agent_plan_max_calls",
                "llm_agent_plan_interactive",
                "llm_agent_plan_max_questions",
                "llm_agent_plan_answer_timeout",
                "llm_agent_plan_history_chars",
                "llm_agent_plan_summary",
            ),
        ),
        (
            "Task reviewer",
            (
                "llm_agent_task_reviewer_max_loop",
                "llm_agent_task_reviewer_max_calls",
                "llm_agent_task_reviewer_max_rounds",
                "llm_agent_task_reviewer_max_tokens",
            ),
        ),
        (
            "Planner model",
            (
                "llm_agent_planner_model",
                "llm_agent_planner_api_base",
                "llm_agent_planner_api_key",
                "llm_agent_planner_context_tokens",
                "llm_agent_planner_thinking",
                "llm_agent_planner_max_tokens",
            ),
        ),
        (
            "Command reviewer",
            (
                "llm_agent_command_reviewer_read_files",
                "llm_agent_command_reviewer_json_format",
                "llm_agent_command_reviewer_model",
                "llm_agent_command_reviewer_api_base",
                "llm_agent_command_reviewer_api_key",
                "llm_agent_command_reviewer_context_tokens",
                "llm_agent_command_reviewer_thinking",
                "llm_agent_command_reviewer_max_tokens",
                "llm_agent_command_reviewer_max_loop",
                "llm_agent_command_reviewer_max_calls",
            ),
        ),
        (
            "Vision",
            (
                "llm_agent_vision_model",
                "llm_agent_vision_api_base",
                "llm_agent_vision_api_key",
                "llm_agent_vision_context_tokens",
                "llm_agent_vision_thinking",
                "llm_agent_vision_max_tokens",
                "llm_agent_vision_max_images",
            ),
        ),
        (
            "Computer agent",
            (
                "llm_agent_computer_model",
                "llm_agent_computer_api_base",
                "llm_agent_computer_api_key",
                "llm_agent_computer_context_tokens",
                "llm_agent_computer_thinking",
            ),
        ),
    ),
    "Context": (
        (
            "Window & compaction",
            (
                "llm_context_tokens",
                "llm_context_compact_ratio",
                "llm_context_keep_last",
                "llm_context_reserve_tokens",
                "llm_context_elide_ratio",
                "llm_context_summary",
                "llm_context_summary_max_words",
            ),
        ),
        (
            "Tool results",
            (
                "llm_tool_result_max_chars",
                "llm_tool_result_keep_last",
                "llm_tool_result_keep_bytes",
                "llm_tool_result_dedupe",
            ),
        ),
        (
            "Compaction model",
            (
                "llm_context_summary_model",
                "llm_context_summary_api_base",
                "llm_context_summary_api_key",
                "llm_context_summary_context_tokens",
                "llm_context_summary_thinking",
            ),
        ),
    ),
    "Tools": (
        (
            "Browser",
            (
                "browser_mcp_command",
                "browser_headless",
                "browser_timeout",
                "llm_agent_browser_auto_describe",
                "llm_agent_browser_max_loop",
                "llm_agent_browser_max_calls",
            ),
        ),
        (
            "Computer",
            (
                "computer_mcp_command",
                "computer_timeout",
                "llm_agent_computer_auto_describe",
                "llm_agent_computer_max_loop",
                "llm_agent_computer_max_calls",
            ),
        ),
        (
            "Web",
            ("web_search_url", "web_fetch_url", "web_timeout", "web_browser_timeout"),
        ),
        (
            "Skills",
            (
                "llm_agent_skills",
                "llm_agent_skill_creation",
                "llm_agent_skills_dir",
                "llm_agent_skill_dedupe_threshold",
                "llm_agent_skill_recall_k",
                "llm_agent_skill_recall_max_chars",
                "llm_agent_skill_author_max_loop",
            ),
        ),
        (
            "Global memory",
            (
                "llm_agent_global_memory_dir",
                "llm_agent_global_memory_embedding_function",
                "llm_agent_global_memory_embedding_model",
                "llm_agent_global_memory_auto_recall",
                "llm_agent_global_memory_recall_k",
                "llm_agent_global_memory_recall_max_chars",
                "llm_agent_global_memory_content_max_chars",
                "llm_agent_global_memory_dedupe_threshold",
            ),
        ),
    ),
    "Integrations": (
        ("Notifications", ("notify_enabled", "notify_events", "notify_min_seconds")),
        (
            "Telegram",
            (
                "telegram_bot_token",
                "telegram_chat_id",
                "telegram_file_chat_id",
                "telegram_max_sends",
            ),
        ),
    ),
    "Workspace & storage": (
        ("Core paths", ("llm_agent_workspace", "llm_agent_dir")),
        (
            "Task storage",
            (
                "llm_agent_evidence_dir",
                "llm_agent_task_memory_dir",
                "llm_agent_journal_dir",
            ),
        ),
    ),
    "Logging": (
        (
            "Levels & payloads",
            ("log_level", "log_file_level", "log_payloads"),
        ),
        ("Destinations", ("log_dir", "log_file_prefix", "log_file")),
        ("Rotation", ("log_rotate_max_bytes", "log_rotate_backups")),
    ),
    "Server": (
        ("Security", ("web_auth_token",)),
        ("Attachments", ("web_upload_max_bytes", "web_upload_max_files")),
        ("Binding", ("web_host", "web_port")),
    ),
    "Jobs": (
        (
            "Scheduling",
            (
                "llm_agent_schedule_enabled",
                "llm_agent_schedule_min_interval_minutes",
                "llm_agent_schedule_max_jobs",
                "llm_agent_job_skill_creation",
                "web_jobs_enabled",
                "web_jobs_tick_seconds",
                "web_jobs_max_concurrent",
            ),
        ),
        (
            "Retention",
            ("web_jobs_default_retention_runs", "web_jobs_default_retention_days"),
        ),
    ),
}

#: Field name -> section heading; derived so the page and tests share one source.
SECTION_BY_FIELD: dict[str, str] = {
    name: section
    for entries in SETTINGS_SECTIONS.values()
    for section, names in entries
    for name in names
}


def overlay_path() -> Path:
    """The overlay file location (CWD-relative, like ``.env``)."""
    return Path.cwd() / WEB_SETTINGS_FILE


def load_overlay(path: Path | None = None) -> dict[str, Any]:
    """The overlay values; a missing or corrupt overlay reads as empty."""
    target = path if path is not None else overlay_path()
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {str(key): value for key, value in data.items() if key in FIELD_BY_NAME}


def write_overlay(values: dict[str, Any], path: Path | None = None) -> Path:
    """Atomically merge ``values`` into the overlay; returns its path.

    The overlay can hold ``api_key``/``web_auth_token``/Telegram tokens, so it
    is written owner-only (0600) like an ``.env``.
    """
    target = path if path is not None else overlay_path()
    merged = load_overlay(target)
    merged.update(values)
    temporary = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(merged, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    # Owner-only before the replace, so no window has the file world-readable.
    os.chmod(temporary, 0o600)
    os.replace(temporary, target)
    return target


def validate_updates(updates: dict[str, Any]) -> dict[str, Any]:
    """The subset of ``updates`` the Settings model accepts, keyed by field.

    Unknown keys and model-level validation failures raise ``ValueError`` per
    field, phrased for the settings page. Coercion (str→int, "true"→bool, …) is
    pydantic's, same as an ``.env`` entry.
    """
    unknown = sorted(key for key in updates if key not in FIELD_BY_NAME)
    if unknown:
        raise ValueError(f"not editable here: {', '.join(unknown)}")
    if not updates:
        return {}
    try:
        candidate = Settings(_cli_parse_args=[], _env_file=None, **updates)
    except ValidationError as exc:
        problems = [
            f"{'.'.join(str(part) for part in err['loc']) or 'settings'}: {err['msg']}"
            for err in exc.errors()
        ]
        raise ValueError("; ".join(problems) or "invalid value") from exc
    validated = candidate.model_dump()
    return {key: validated[key] for key in updates}


def apply_overlay(settings: Settings) -> Settings:
    """``settings`` with the persisted overlay applied; a broken overlay is ignored."""
    overlay = load_overlay()
    if not overlay:
        return settings
    try:
        updates = validate_updates(overlay)
    except ValueError as exc:
        LOGGER.warning("web settings overlay ignored: %s", exc)
        return settings
    return settings.model_copy(update=updates)


def field_descriptors(settings: Settings) -> list[dict[str, Any]]:
    """The edit surface: one descriptor per field, with its value and provenance.

    Provenance is ``overlay`` / ``env`` / ``default`` so the page can say where a
    value came from; secret fields never carry a value, only ``value_set``.
    """
    overlay = load_overlay()
    current = settings.model_dump()
    descriptors: list[dict[str, Any]] = []
    for spec in EDITABLE_FIELDS:
        value = current.get(spec.name)
        entry: dict[str, Any] = {
            "name": spec.name,
            "label": spec.label,
            "kind": spec.kind,
            "group": spec.group,
            "section": spec.section or SECTION_BY_FIELD.get(spec.name, ""),
            "options": list(spec.options),
            "option_help": dict(spec.option_help),
            "help": spec.help,
            "common": spec.common,
            "restart": spec.restart,
            "nullable": spec.nullable,
            "min": spec.min,
            "max": spec.max,
            "step": spec.step,
            "source": (
                "overlay"
                if spec.name in overlay
                else "env"
                if os.environ.get(spec.name.upper())
                else "default"
            ),
        }
        if spec.secret:
            # Write-only: the value never leaves the server, only whether one exists.
            if isinstance(value, SecretStr):
                text = value.get_secret_value()
                entry["value_set"] = bool(text) and text != "none"
            else:
                entry["value_set"] = bool(value)
            entry["value"] = ""
        else:
            entry["value"] = value
            entry["value_set"] = False
        descriptors.append(entry)
    return descriptors