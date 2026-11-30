from pydantic import SecretStr, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from models.images import DEFAULT_USER_AGENT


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
    max_tool_iterations: int = Field(default=8, ge=1, description="Assistant turns allowed in one tool loop.")
    max_tool_calls: int = Field(default=200, ge=1, description="Total tool executions allowed in one tool loop.")
    max_consecutive_tool_errors: int = Field(
        default=3,
        ge=1,
        description="Abort the tool loop after this many failing tool executions in a row.",
    )
    max_identical_tool_calls: int = Field(
        default=4,
        ge=2,
        description="Abort when the same tool + arguments recur more than this many times.",
    )

    # --- Logging -----------------------------------------------------------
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

