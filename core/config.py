from pathlib import Path
from typing import Any, Literal

from pydantic import SecretStr, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from client.images import DEFAULT_USER_AGENT

# Planning-phase modes accepted by ``llm_agent_plan_mode``.
PlanMode = Literal["off", "only", "auto", "existing"]

# Command-execution authorization modes accepted by ``llm_agent_exec_mode``,
# ordered by increasing autonomy. ``job`` is the unattended policy (SAFE/MEDIUM
# auto-approved, RISKY rejected, never asks).
ExecMode = Literal["disabled", "manual", "review", "job", "permissive", "dangerous"]

# Filesystem access modes accepted by ``llm_agent_access_mode``.
AccessMode = Literal["limited", "full"]


# Post-run review modes accepted by ``llm_agent_task_reviewer_mode``.
TaskReviewerMode = Literal["off", "review", "fix"]

# Notification enablement accepted by ``llm_agent_notify_enabled``: "auto" detects
# a desktop environment, "on" forces the desktop channel, "off" disables everything.
NotifyMode = Literal["auto", "on", "off"]

# Embedding functions accepted by ``llm_agent_global_memory_embedding_function``.
GlobalMemoryEmbeddingFunction = Literal["local", "openai", "ollama", "huggingface"]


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

    # --- Web tools (tools/web.py) ------------------------------------------
    web_search_url: str = Field(
        default="",
        description="SearXNG-compatible search endpoint used by web_search. Empty removes the "
        "tool from the agent, planner and sub-agent toolsets.",
    )
    web_fetch_url: str = Field(
        default="",
        description="Crawler endpoint used by web_fetch. Empty removes the tool from the agent, "
        "planner and sub-agent toolsets.",
    )
    web_timeout: float = Field(
        default=30.0,
        gt=0,
        description="Timeout in seconds applied to web_search and web_fetch requests.",
    )
    web_browser_timeout: float = Field(
        default=60.0,
        gt=0,
        description="Timeout in seconds for browser_fetch requests. "
        "Higher than web_timeout because a real browser takes longer to launch.",
    )

    # --- Browser tools (tools/browser.py) ----------------------------------
    browser_mcp_command: str = Field(
        default="npx --yes @playwright/mcp@0.0.86 --browser chromium",
        description="Command that launches the Playwright MCP server behind browser_explore. "
        "Enabled by default; set it to an empty string to disable the tool. Requires "
        "Node.js 20+ and npx, and the browser installed once with "
        "'npx @playwright/mcp@0.0.86 install-browser chrome-for-testing'.",
    )
    browser_headless: bool = Field(
        default=True,
        description="Run the browser headless; False shows a window (needs a display server).",
    )
    browser_timeout: float = Field(
        default=120.0,
        gt=0,
        description="Seconds one browser tool call may take before it is aborted.",
    )
    llm_agent_browser_auto_describe: bool = Field(
        default=True,
        description="After every browser screenshot, run the vision reviewer automatically and "
        "return the description with the screenshot path. The browser sub-agent then calls only "
        "browser_take_screenshot (with a required purpose) and no longer calls describe_image. "
        "Set false to keep the separate describe_image step.",
    )

    # --- Computer tools (tools/computer.py) --------------------------------
    computer_mcp_command: str = Field(
        default="env CUA_DRIVER_RS_ENABLE_WAYLAND=1 cua-driver mcp",
        description="Command that launches the Cua Driver MCP server behind computer_use. "
        "Empty disables the tool. Set to 'cua-driver mcp' once the driver is installed "
        "(see README: Computer use).",
    )
    computer_timeout: float = Field(
        default=120.0,
        gt=0,
        description="Seconds one computer tool call may take before it is aborted.",
    )
    llm_agent_computer_auto_describe: bool = Field(
        default=True,
        description="After every screen read, run the vision reviewer automatically and "
        "return the description with the screenshot path. The computer sub-agent then "
        "calls only get_window_state/get_desktop_state (with a required purpose) and no "
        "longer calls describe_image. Set false to keep the separate describe_image step.",
    )

    # --- Tool loop guards --------------------------------------------------
    max_agent_loop: int = Field(
        default=500,
        ge=1,
        description="Hard stop after this many assistant/model turns in one agent run.",
    )
    max_tool_calls_per_loop: int = Field(
        default=25,
        ge=1,
        description="Tool executions allowed in one assistant turn; later calls in that same "
        "turn are rejected with an error message. The whole run has no tool-call cap.",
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

    # --- Notifications -----------------------------------------------------
    notify_enabled: NotifyMode = Field(
        default="auto",
        description="Desktop notifications: 'auto' notifies when a desktop environment is detected "
        "(not under CI, not headless), 'on' forces the desktop channel, 'off' disables everything.",
    )
    notify_events: str = Field(
        default="approval,approval_silent,failure,completion",
        description="Comma-separated events to deliver: approval, approval_silent, failure, completion. "
        "Empty means every event; unknown names are ignored.",
    )
    notify_min_seconds: int = Field(
        default=300,
        ge=0,
        description="Skip the run-completion notification when the whole run finished in under this "
        "many seconds (failures always notify; default 300 = 5 minutes); 0 notifies every "
        "completion.",
    )

    # --- Telegram ----------------------------------------------------------
    telegram_bot_token: str = Field(
        default="",
        description="Telegram bot token; empty disables Telegram entirely. Never logged.",
    )
    telegram_chat_id: str = Field(
        default="",
        description="Telegram chat id that receives run notifications; required to enable the channel.",
    )
    telegram_file_chat_id: str = Field(
        default="",
        description="Telegram chat id that receives sent files; falls back to telegram_chat_id.",
    )
    telegram_max_sends: int = Field(
        default=5,
        ge=1,
        description="Per-run cap on send_file_to_user calls; beyond it the tool refuses further sends.",
    )

    # --- Scheduled jobs (agents/jobs.py, tools/schedule.py) ---------------
    llm_agent_schedule_enabled: bool = Field(
        default=True,
        description="Give the executor the schedule_job tool so it can create, edit and "
        "cancel scheduled jobs (which run unattended in 'job' exec mode by default).",
    )
    llm_agent_schedule_min_interval_minutes: int = Field(
        default=15,
        ge=1,
        description="Shortest allowed gap between two fires of a scheduled job; "
        "faster cron schedules are rejected when the agent creates or edits a job.",
    )
    llm_agent_schedule_max_jobs: int = Field(
        default=50,
        ge=1,
        description="Most agent-created scheduled jobs that may exist at once; a new "
        "create is refused beyond this cap.",
    )
    llm_agent_job_skill_creation: bool = Field(
        default=False,
        description="Allow scheduled job runs to author or update skills via save_skill. "
        "Off by default: jobs run unattended and would change the shared skills library "
        "without review; the read-only skills tool stays available either way.",
    )

    # --- Web interface (web/) ---------------------------------------------
    web_host: str = Field(
        default="0.0.0.0",
        description="Host the web interface binds to (web/app.py); 0.0.0.0 accepts "
        "connections on every interface. Set web_auth_token when exposed beyond localhost.",
    )
    web_port: int = Field(
        default=8300,
        ge=1,
        le=65535,
        description="Port the web interface listens on (web/app.py).",
    )
    web_auth_token: str = Field(
        default="",
        description="Bearer token every /api/ request must send when set; empty disables "
        "authentication. Never logged.",
    )
    web_upload_max_bytes: int = Field(
        default=32 * 1024 * 1024,
        ge=1,
        description="Largest single file the conversation UI may attach to a message (bytes). "
        "The upload endpoint refuses anything larger with a 413.",
    )
    web_upload_max_files: int = Field(
        default=10,
        ge=1,
        description="Most attachments one conversation message may carry; extra ids are refused.",
    )
    web_jobs_enabled: bool = Field(
        default=True,
        description="Run the scheduled-jobs tick loop inside the web server so due jobs "
        "fire automatically while it is up.",
    )
    web_jobs_tick_seconds: float = Field(
        default=15.0,
        ge=1.0,
        description="Seconds between scheduler ticks that check for due jobs.",
    )
    web_jobs_max_concurrent: int = Field(
        default=2,
        ge=1,
        description="Most scheduled job runs allowed to execute at the same time.",
    )
    web_jobs_default_retention_runs: int = Field(
        default=20,
        ge=1,
        description="Default number of recent runs a job keeps (per-job override available).",
    )
    web_jobs_default_retention_days: int = Field(
        default=30,
        ge=0,
        description="Default maximum age in days of a job run before it is pruned; "
        "0 disables the age rule (the newest run is always kept).",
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
    llm_agent_access_mode: AccessMode = Field(
        default="full",
        description="Filesystem access mode. 'limited' confines every file tool to the shared "
        "workspace plus this task's .task/ storage and rejects absolute paths, '..' and "
        "escaping symlinks. 'full' removes the sandbox so file tools reach the whole system, "
        "defaults the workspace to ~/mel-workspace, and blocks privilege escalation (sudo).",
    )
    llm_agent_dir: Path = Field(
        default=Path(".agent-dir"),
        description="Container holding the shared workspace and one directory per task "
        "(tasks/<id>/storage and tasks/<id>/runtime); paths outside it are rejected.",
    )
    llm_agent_workspace: Path | None = Field(
        default=None,
        description="Shared, persistent workspace the agent browses and writes (user inputs and "
        "outputs). Empty selects the mode default: llm_agent_dir/shared-workspace in limited "
        "mode, ~/mel-workspace in full mode. A set value is used as-is when absolute, else "
        "resolved against llm_agent_dir, in both modes.",
    )
    llm_agent_goal: str | None = Field(
        default=None,
        description="Goal for scripts/run_agent.py; empty runs an interactive session when llm_agent_interactive is set.",
    )
    llm_agent_goal_file: str = Field(
        default="",
        description="Read the goal from this UTF-8 file at startup, mutually exclusive with "
        "llm_agent_goal; relative to the process working directory.",
    )
    llm_agent_goal_file_max_bytes: int = Field(
        default=1024 * 1024,
        ge=1,
        description="Reject a goal file larger than this many bytes. The goal text becomes the "
        "first user message, so it has to fit the model context.",
    )
    llm_agent_instructions: str | None = Field(
        default=None,
        description="System instructions for scripts/run_agent.py; empty uses the built-in task prompt.",
    )
    llm_agent_tools: bool = Field(
        default=True,
        description="Enable in scripts/run_agent.py.",
    )
    llm_agent_tool_only: str = Field(
        default="",
        description="Comma-separated tool names kept for every agent (executor, planner and "
        "sub-agent). It narrows each agent's own policy and can never widen it; empty keeps the "
        "policy unchanged.",
    )
    llm_agent_tool_deny: str = Field(
        default="",
        description="Comma-separated tool names removed from every agent (executor, planner and "
        "sub-agent) for this run. Deny always wins over an allow-list; empty removes nothing.",
    )
    llm_agent_tool_disabled: str = Field(
        default="computer_use,create_directory,move_path,delete_path,search_names,search_content,investigate,browser_fetch",
        description="Comma-separated tool names disabled for every agent on every run. A disabled "
        "tool is not built, not offered and its prompt text is left out of the system prompt. "
        "Always wins over an allow-list; empty disables nothing.",
    )
    llm_agent_interactive: bool = Field(
        default=False,
        description="Run an interactive multi-turn session in scripts/run_agent.py.",
    )
    llm_agent_resume: bool = Field(
        default=False,
        description="Resume the most recent task instead of starting a new one.",
    )
    llm_agent_task_id: str = Field(
        default="",
        description="Resume this specific task id (under tasks/); empty starts a new task.",
    )
    llm_agent_max_seconds: float | None = Field(
        default=None,
        description="Wall-clock budget (seconds) for the agent tool loop; empty uses the guard default.",
    )
    llm_agent_max_tokens: int = Field(
        default=0,
        ge=0,
        description="Completion token cap for one executor turn; 0 sends no max_tokens "
        "(unlimited) and overrides any global DEFAULT_MAX_TOKENS.",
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
    llm_agent_replan: bool = Field(
        default=False,
        description="When resuming a task that already has a plan, regenerate it from the existing "
        "plan, state, workspace and goal instead of reusing it. Ignored on a fresh task and in "
        "review-only mode.",
    )
    llm_agent_plan_interactive: bool = Field(
        default=True,
        description="After the planner drafts or revises a plan, ask the user up to "
        "llm_agent_plan_max_questions clarifying questions and replan once with the answers. "
        "In the web UI the questions are a card in the chat; on the CLI stdin prompts are "
        "used and a non-TTY stdin skips the questionnaire.",
    )
    llm_agent_plan_max_questions: int = Field(
        default=5,
        ge=1,
        description="Maximum number of clarifying questions one interactive plan refinement "
        "may ask; the model's batch is truncated to this.",
    )
    llm_agent_plan_answer_timeout: int = Field(
        default=600,
        ge=0,
        description="Seconds to wait for one answer to an interactive plan question before "
        "accepting the recommended option; 0 waits indefinitely.",
    )
    llm_agent_plan_history_chars: int = Field(
        default=24_000,
        ge=0,
        description="How many characters of prior conversation (most recent kept, oldest "
        "dropped) the planner sees when revising a plan on an existing task; 0 omits it.",
    )
    llm_agent_plan_summary: bool = Field(
        default=True,
        description="After the final plan (including any interactive refinement), ask the "
        "planner model for a concise summary of the planning and show it in the chat; "
        "on by default, set false to skip the extra planner call.",
    )
    llm_agent_plan_dir: str = Field(
        default="plans",
        description="Directory (relative to this task's .task/ storage) the planner writes plan "
        "files into.",
    )
    llm_agent_plan_file: str = Field(
        default="",
        description="Exact plan path relative to this task's .task/ storage, overriding the "
        "generated name; pins which plan 'existing' mode loads.",
    )
    llm_agent_plan_max_loop: int = Field(
        default=20,
        ge=1,
        description="Assistant turns the planner may take; kept separate from max_agent_loop so a "
        "runaway planner cannot starve the executor.",
    )
    llm_agent_plan_max_calls: int = Field(
        default=20,
        ge=1,
        description="Tool executions the planner may make per assistant turn (the cap resets "
        "each turn); kept separate from max_tool_calls_per_loop.",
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
    llm_agent_planner_context_tokens: int = Field(
        default=0,
        ge=0,
        description="Context window in tokens for the planner; 0 reuses llm_context_tokens.",
    )
    llm_agent_planner_thinking: bool | None = Field(
        default=None,
        description="Thinking toggle for the planner; None reuses enable_thinking.",
    )
    llm_agent_planner_max_tokens: int = Field(
        default=0,
        ge=0,
        description="Completion token cap for one planner turn; 0 sends no max_tokens "
        "(unlimited) and overrides any global DEFAULT_MAX_TOKENS.",
    )

    # --- Task reviewer (agents/task_reviewer.py) --------------------------
    llm_agent_task_review_only: bool = Field(
        default=False,
        description="Run only the task reviewer against an already-executed task "
        "(--task-id, else the latest) and skip the goal turn.",
    )
    llm_agent_task_reviewer_mode: TaskReviewerMode = Field(
        default="off",
        description="Post-run audit of the plan and its state: 'off' keeps the built-in "
        "closing reconciliation turn, 'review' replaces it with a fresh read-only "
        "reviewer that ticks the steps the evidence proves, and 'fix' feeds an "
        "unfinished verdict back to the executor and re-reviews until it passes or "
        "the round cap is reached.",
    )
    llm_agent_task_reviewer_model: str = Field(
        default="",
        description="Model for the task reviewer; empty reuses model_name.",
    )
    llm_agent_task_reviewer_api_base: str = Field(
        default="",
        description="Base URL for the task reviewer; empty reuses api_base/llm_host.",
    )
    llm_agent_task_reviewer_api_key: SecretStr = Field(
        default=SecretStr(""),
        description="API key for the task reviewer; empty reuses api_key.",
    )
    llm_agent_task_reviewer_context_tokens: int = Field(
        default=0,
        ge=0,
        description="Context window in tokens for the task reviewer; "
        "0 reuses llm_context_tokens.",
    )
    llm_agent_task_reviewer_thinking: bool | None = Field(
        default=None,
        description="Thinking toggle for the task reviewer; None reuses enable_thinking.",
    )
    llm_agent_task_reviewer_max_tokens: int = Field(
        default=0,
        ge=0,
        description="Completion token cap for one task-review turn; 0 leaves the "
        "provider default (unlimited) and sends no max_tokens at all.",
    )
    llm_agent_task_reviewer_max_loop: int = Field(
        default=20,
        ge=1,
        description="Tool-using assistant turns one task review may take when it reads "
        "files; one extra no-tools turn then asks it for its final assessment.",
    )
    llm_agent_task_reviewer_max_calls: int = Field(
        default=20,
        ge=1,
        description="Tool executions one task review may make per assistant turn "
        "(the cap resets each turn).",
    )
    llm_agent_task_reviewer_max_rounds: int = Field(
        default=1,
        ge=1,
        description="Fix rounds 'fix' mode may run: each round sends the reviewer's "
        "feedback to the executor and re-reviews the result.",
    )

    # --- Computer sub-agent model (agents/computer_subagent.py) ------------
    llm_agent_computer_model: str = Field(
        default="",
        description="Model for the computer sub-agent; empty reuses model_name.",
    )
    llm_agent_computer_api_base: str = Field(
        default="",
        description="Base URL for the computer sub-agent; empty reuses api_base/llm_host.",
    )
    llm_agent_computer_api_key: SecretStr = Field(
        default=SecretStr(""),
        description="API key for the computer sub-agent; empty reuses api_key.",
    )
    llm_agent_computer_context_tokens: int = Field(
        default=0,
        ge=0,
        description="Context window in tokens for the computer sub-agent; 0 reuses "
        "llm_context_tokens.",
    )
    llm_agent_computer_thinking: bool | None = Field(
        default=None,
        description="Thinking toggle for the computer sub-agent; None reuses enable_thinking.",
    )

    # --- Command execution (tools/execution) ------------------------------
    llm_agent_exec_mode: ExecMode | None = Field(
        default="review",
        description="Authorization policy for exec_command, by increasing autonomy: "
        "'disabled' hides the tool; 'manual' asks the user for every command; 'review' "
        "lets a command reviewer auto-approve SAFE commands, asks for MEDIUM ones and "
        "rejects RISKY ones; 'job' auto-approves SAFE and MEDIUM commands and rejects "
        "RISKY ones without ever asking; 'permissive' auto-approves SAFE and MEDIUM, asks "
        "for RISKY and runs it when the answer times out or no TTY is available; "
        "'dangerous' runs everything. Empty selects the mode default: 'review', in both "
        "limited and full mode.",
    )
    llm_agent_exec_timeout: int = Field(
        default=60,
        ge=1,
        description="Maximum seconds one exec_command may run before it is killed.",
    )
    llm_agent_exec_approval_timeout: int = Field(
        default=300,
        ge=1,
        description="Seconds to wait for the user's approval. What an expired prompt does "
        "depends on the exec mode: 'manual' and 'review' reject the command, 'permissive' "
        "runs it.",
    )
    llm_agent_exec_max_output_chars: int = Field(
        default=8_000,
        ge=0,
        description="Cap on captured stdout and stderr per command; 0 disables the cap.",
    )
    llm_agent_exec_job_max_bytes: int = Field(
        default=1_048_576,
        ge=0,
        description="Maximum bytes each background job keeps in its output log; older "
        "bytes are dropped and reported in read results. 0 disables the cap.",
    )

    # --- Command reviewer (agents/command_reviewer.py) --------------------
    llm_agent_command_reviewer_model: str = Field(
        default="",
        description="Model for the command reviewer; empty reuses model_name.",
    )
    llm_agent_command_reviewer_api_base: str = Field(
        default="",
        description="Base URL for the command reviewer; empty reuses api_base/llm_host.",
    )
    llm_agent_command_reviewer_api_key: SecretStr = Field(
        default=SecretStr(""),
        description="API key for the command reviewer; empty reuses api_key.",
    )
    llm_agent_command_reviewer_context_tokens: int = Field(
        default=0,
        ge=0,
        description="Context window in tokens for the command reviewer; "
        "0 reuses llm_context_tokens.",
    )
    llm_agent_command_reviewer_thinking: bool | None = Field(
        default=None,
        description="Thinking toggle for the command reviewer; "
        "None reuses enable_thinking.",
    )
    llm_agent_command_reviewer_read_files: bool = Field(
        default=True,
        description="Let the command reviewer inspect files a command references "
        "(read_file inside the shared workspace); false keeps the "
        "reviewer a single tool-less turn.",
    )
    llm_agent_command_reviewer_json_format: bool = Field(
        default=True,
        description="Constrain the command reviewer's answer with response_format "
        "{'type': 'json_object'}; disable only for a provider that rejects it.",
    )
    llm_agent_command_reviewer_max_tokens: int = Field(
        default=10_000,
        ge=1,
        description="Completion token cap for one command-review turn; the answer is a "
        "short JSON verdict, so a chatty model cannot spend more than this.",
    )
    llm_agent_command_reviewer_max_loop: int = Field(
        default=6,
        ge=1,
        description="Tool-using assistant turns one command review may take when it reads "
        "files; one extra no-tools turn then forces the JSON verdict.",
    )
    llm_agent_command_reviewer_max_calls: int = Field(
        default=3,
        ge=1,
        description="Tool executions one command review may make per assistant turn "
        "(the cap resets each turn).",
    )

    # --- Vision reviewer (tools/vision.py) --------------------------------
    llm_agent_vision_model: str = Field(
        default="",
        description="Model for the describe_image tool; empty reuses model_name.",
    )
    llm_agent_vision_api_base: str = Field(
        default="",
        description="Base URL for the describe_image tool; empty reuses api_base/llm_host.",
    )
    llm_agent_vision_api_key: SecretStr = Field(
        default=SecretStr(""),
        description="API key for the describe_image tool; empty reuses api_key.",
    )
    llm_agent_vision_context_tokens: int = Field(
        default=0,
        ge=0,
        description="Context window in tokens for the describe_image tool; "
        "0 reuses llm_context_tokens.",
    )
    llm_agent_vision_thinking: bool | None = Field(
        default=None,
        description="Thinking toggle for the describe_image tool; None reuses enable_thinking.",
    )
    llm_agent_vision_max_tokens: int = Field(
        default=0,
        ge=0,
        description="Completion token cap for one describe_image turn; 0 sends no max_tokens "
        "(unlimited) and overrides any global DEFAULT_MAX_TOKENS.",
    )
    llm_agent_vision_max_images: int = Field(
        default=10,
        ge=1,
        description="Maximum number of images one describe_image call may inspect.",
    )

    # --- Context handling ------------------------------------------------
    llm_context_tokens: int = Field(
        default=131_072,
        ge=1,
        description="Model context window in tokens; used for preflight and compaction.",
    )
    llm_context_reserve_tokens: int = Field(
        default=4_096,
        ge=0,
        description="Tokens kept free for the answer; the prompt must fit inside window minus reserve.",
    )
    llm_context_compact_ratio: float = Field(
        default=0.75,
        gt=0.0,
        le=1.0,
        description="Compact the conversation once the estimated prompt reaches this fraction of the budget.",
    )
    llm_context_elide_ratio: float = Field(
        default=0.9,
        ge=0.0,
        le=1.0,
        description="Elide old tool results only once the estimated prompt reaches this fraction of the "
        "budget; below it the context is append-only so the provider prefix cache stays valid.",
    )
    llm_context_keep_last: int = Field(
        default=10,
        ge=1,
        description="Assistant turns kept verbatim when the conversation is compacted.",
    )
    llm_context_summary: bool = Field(
        default=True,
        description="Ask the model for a short summary of the elided turns before compacting.",
    )
    llm_context_summary_max_words: int = Field(
        default=4000,
        ge=500,
        le=10000,
        description="Word budget for the compaction summary.",
    )
    llm_context_summary_model: str = Field(
        default="",
        description="Model used for the compaction summary; empty reuses model_name.",
    )
    llm_context_summary_api_base: str = Field(
        default="",
        description="Base URL for the compaction summary; empty reuses api_base/llm_host.",
    )
    llm_context_summary_api_key: SecretStr = Field(
        default=SecretStr(""),
        description="API key for the compaction summary; empty reuses api_key.",
    )
    llm_context_summary_context_tokens: int = Field(
        default=0,
        ge=0,
        description="Context window in tokens for the compaction summary; 0 reuses "
        "llm_context_tokens.",
    )
    llm_context_summary_thinking: bool | None = Field(
        default=None,
        description="Thinking toggle for the compaction summary; None reuses enable_thinking.",
    )
    llm_tool_result_max_chars: int = Field(
        default=20_000,
        ge=0,
        description="Cap for one tool result before it enters the transcript; 0 disables the cap.",
    )
    llm_tool_result_keep_last: int = Field(
        default=20,
        ge=1,
        description="Minimum number of most recent tool results always kept, even when they exceed the "
        "byte budget; older ones are elided.",
    )
    llm_tool_result_keep_bytes: int = Field(
        default=24_000,
        ge=0,
        description="Byte budget for kept tool results: older ones are elided once the prompt exceeds "
        "llm_context_elide_ratio. 0 disables elision entirely (append-only).",
    )
    llm_tool_result_dedupe: bool = Field(
        default=True,
        description="Answer a repeated read-only tool call from the earlier result instead of running it again.",
    )

    # --- Working memory, evidence and journal ----------------------------
    llm_agent_evidence_dir: str = Field(
        default="evidence",
        description="Directory (relative to this task's .task/ storage) where fetched payloads "
        "are persisted so they survive context elision and compaction.",
    )
    llm_agent_task_memory_dir: str = Field(
        default="memory",
        description="Directory (relative to the task runtime) holding the append-only findings "
        "store and materialized task working-notes view.",
    )
    llm_agent_global_memory_dir: str = Field(
        default="global-memory",
        description="Directory (relative to llm_agent_dir) holding the durable cross-run "
        "global memory (ChromaDB collection shared by the planner, executor and reviewer).",
    )
    llm_agent_global_memory_embedding_function: GlobalMemoryEmbeddingFunction = Field(
        default="local",
        description="Embedding function for the global memory: 'local' runs Chroma's bundled "
        "all-MiniLM-L6-v2 (ONNX, CPU, no API call); 'openai', 'ollama' and 'huggingface' "
        "need their own credentials or endpoint.",
    )
    llm_agent_global_memory_embedding_model: str = Field(
        default="",
        description="Embedding model for the global memory; empty uses the embedding "
        "function's own default.",
    )
    llm_agent_global_memory_auto_recall: bool = Field(
        default=True,
        description="Recall relevant global-memory records into the executor's instructions "
        "at the start of each run, bounded by the recall k/max-chars settings. Off leaves "
        "only the global_memory_recall tool.",
    )
    llm_agent_global_memory_recall_k: int = Field(
        default=5,
        ge=1,
        description="Maximum number of global-memory records returned by one recall query.",
    )
    llm_agent_global_memory_recall_max_chars: int = Field(
        default=10_000,
        ge=0,
        description="Character budget for one global-memory recall result; 0 disables the cap.",
    )
    llm_agent_global_memory_content_max_chars: int = Field(
        default=2_000,
        ge=1,
        description="Maximum length of one global-memory record; longer content is truncated.",
    )
    llm_agent_global_memory_dedupe_threshold: float = Field(
        default=0.90,
        ge=0.0,
        le=1.0,
        description="Cosine similarity above which a saved global-memory record updates the "
        "nearest existing record instead of adding a duplicate.",
    )
    llm_agent_skills: bool = Field(
        default=True,
        description="Enable the reusable skills library: the read-only skills "
        "tool plus the save_skill authoring handoff.",
    )
    llm_agent_skills_dir: str = Field(
        default="skills",
        description="Directory (relative to llm_agent_dir) holding the reusable "
        "skills library; each skill is a folder with a SKILL.md.",
    )
    llm_agent_skill_creation: Literal["off", "on"] = Field(
        default="on",
        description="Whether the executor may hand off skill authoring via "
        "save_skill; the read-only skills tool is offered either way.",
    )
    llm_agent_skill_dedupe_threshold: float = Field(
        default=0.90,
        ge=0.0,
        le=1.0,
        description="Cosine similarity above which a skill search result is "
        "flagged as a near-duplicate of an existing skill.",
    )
    llm_agent_skill_recall_k: int = Field(
        default=5,
        ge=1,
        description="Maximum number of skills returned by one skills search query.",
    )
    llm_agent_skill_recall_max_chars: int = Field(
        default=10_000,
        ge=0,
        description="Character budget for one skills search result; 0 disables the cap.",
    )
    llm_agent_skill_author_max_loop: int = Field(
        default=30,
        ge=1,
        description="Assistant turns the skill-author sub-agent may take; kept "
        "separate from the generic sub-agent budget.",
    )
    llm_agent_journal_dir: str = Field(
        default="journal",
        description="Directory (relative to the task runtime) where the append-only execution "
        "journal is written. Empty disables journalling.",
    )
    llm_agent_subagent_max_loop: int = Field(
        default=20,
        ge=1,
        description="Assistant turns a delegated investigation may take; kept separate from the "
        "executor's max_agent_loop.",
    )
    llm_agent_subagent_max_calls: int = Field(
        default=20,
        ge=1,
        description="Tool executions a delegated investigation may make per assistant turn "
        "(the cap resets each turn); kept separate from max_tool_calls_per_loop.",
    )
    llm_agent_subagent_max_tokens: int = Field(
        default=0,
        ge=0,
        description="Completion token cap for one sub-agent turn; 0 sends no max_tokens "
        "(unlimited) and overrides any global DEFAULT_MAX_TOKENS.",
    )
    llm_agent_browser_max_loop: int = Field(
        default=20,
        ge=1,
        description="Assistant turns the browser sub-agent may take; kept separate from the "
        "generic delegated-investigation budget.",
    )
    llm_agent_browser_max_calls: int = Field(
        default=15,
        ge=1,
        description="Tool executions the browser sub-agent may make per assistant turn (the cap "
        "resets each turn); kept separate from the generic sub-agent budget.",
    )
    llm_agent_computer_max_loop: int = Field(
        default=20,
        ge=1,
        description="Assistant turns the computer sub-agent may take; kept separate from "
        "the generic delegated-investigation budget.",
    )
    llm_agent_computer_max_calls: int = Field(
        default=15,
        ge=1,
        description="Tool executions the computer sub-agent may make per assistant turn "
        "(the cap resets each turn); kept separate from the generic sub-agent budget.",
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


def resolve_exec_mode(settings: Settings) -> str:
    """The effective exec authorization mode for this run.

    An explicit ``llm_agent_exec_mode`` always wins. When it is unset every access mode
    uses ``review``: the command reviewer classifies each command, auto-approves SAFE,
    asks for MEDIUM and rejects RISKY, so no command runs unexamined and nothing runs
    without a decision. ``job`` (unattended safe/medium, no prompt), ``permissive`` and
    ``dangerous`` stay opt-in.
    """
    if settings.llm_agent_exec_mode is not None:
        return settings.llm_agent_exec_mode
    return "review"


def _layer_model_overrides(
    settings: Settings,
    *,
    model: str,
    api_base: str,
    api_key: SecretStr,
    context_tokens: int,
    thinking: bool | None = None,
) -> Settings:
    """Copy of ``settings`` with non-empty per-agent overrides layered on top.

    Empty strings, a zero context size and an unset thinking toggle mean "reuse the
    base configuration", so an unset planner or command reviewer model transparently
    falls back to the executor's configuration. ``model_copy`` is used rather than a
    second ``Settings()`` so ``cli_parse_args`` does not consume ``sys.argv`` twice.
    """
    updates: dict[str, Any] = {}
    model = model.strip()
    if model:
        updates["model_name"] = model
    api_base = api_base.strip()
    if api_base:
        updates["api_base"] = api_base
    key = api_key.get_secret_value().strip()
    if key:
        updates["api_key"] = SecretStr(key)
    if context_tokens > 0:
        updates["llm_context_tokens"] = context_tokens
    if thinking is not None:
        updates["enable_thinking"] = thinking
    return settings.model_copy(update=updates) if updates else settings


def planner_settings(settings: Settings) -> Settings:
    """Copy of ``settings`` with the planner overrides layered over the base config."""
    return _layer_model_overrides(
        settings,
        model=settings.llm_agent_planner_model,
        api_base=settings.llm_agent_planner_api_base,
        api_key=settings.llm_agent_planner_api_key,
        context_tokens=settings.llm_agent_planner_context_tokens,
        thinking=settings.llm_agent_planner_thinking,
    )


def command_reviewer_settings(settings: Settings) -> Settings:
    """Copy of ``settings`` with the command-reviewer overrides layered on top."""
    return _layer_model_overrides(
        settings,
        model=settings.llm_agent_command_reviewer_model,
        api_base=settings.llm_agent_command_reviewer_api_base,
        api_key=settings.llm_agent_command_reviewer_api_key,
        context_tokens=settings.llm_agent_command_reviewer_context_tokens,
        thinking=settings.llm_agent_command_reviewer_thinking,
    )


def task_reviewer_settings(settings: Settings) -> Settings:
    """Copy of ``settings`` with the task-reviewer overrides layered on top."""
    return _layer_model_overrides(
        settings,
        model=settings.llm_agent_task_reviewer_model,
        api_base=settings.llm_agent_task_reviewer_api_base,
        api_key=settings.llm_agent_task_reviewer_api_key,
        context_tokens=settings.llm_agent_task_reviewer_context_tokens,
        thinking=settings.llm_agent_task_reviewer_thinking,
    )


def vision_settings(settings: Settings) -> Settings:
    """Copy of ``settings`` with the describe_image overrides layered on top."""
    return _layer_model_overrides(
        settings,
        model=settings.llm_agent_vision_model,
        api_base=settings.llm_agent_vision_api_base,
        api_key=settings.llm_agent_vision_api_key,
        context_tokens=settings.llm_agent_vision_context_tokens,
        thinking=settings.llm_agent_vision_thinking,
    )


def computer_settings(settings: Settings) -> Settings:
    """Copy of ``settings`` with the computer sub-agent overrides layered on top."""
    return _layer_model_overrides(
        settings,
        model=settings.llm_agent_computer_model,
        api_base=settings.llm_agent_computer_api_base,
        api_key=settings.llm_agent_computer_api_key,
        context_tokens=settings.llm_agent_computer_context_tokens,
        thinking=settings.llm_agent_computer_thinking,
    )


def compaction_settings(settings: Settings) -> Settings:
    """Copy of ``settings`` with the compaction-summary overrides layered on top."""
    return _layer_model_overrides(
        settings,
        model=settings.llm_context_summary_model,
        api_base=settings.llm_context_summary_api_base,
        api_key=settings.llm_context_summary_api_key,
        context_tokens=settings.llm_context_summary_context_tokens,
        thinking=settings.llm_context_summary_thinking,
    )

