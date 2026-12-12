"""Runtime configuration loading and chat-model factory for the research agent.

Centralizes environment variable resolution so all entry points (CLI, Streamlit UI,
and unit tests) read identical defaults and validate API credentials consistently.
"""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_CHECKPOINT_DB = Path("data/checkpoints.db")
DEFAULT_KB_DIR = Path("knowledge_base")
DEFAULT_USER_KB_DIR = Path("data/user_kb")
DEFAULT_MAX_STEPS = 4
DEFAULT_TOOL_CACHE_TTL_SECONDS = 300.0
DEFAULT_TOOL_TIMEOUT_SECONDS = 10.0
_PLACEHOLDER_KEY = "your-google-api-key-here"


class ConfigurationError(RuntimeError):
    """Raised when required runtime configuration or credentials are missing."""


@dataclass(frozen=True)
class Settings:
    """Immutable runtime settings for the LangGraph research agent.

    Attributes:
        google_api_key: Google AI Studio API key used by ``ChatGoogleGenerativeAI``.
        gemini_model: Gemini model identifier (defaults to ``gemini-3.5-flash-lite``).
        tavily_api_key: Optional Tavily API key; when present, ``web_search`` uses
            Tavily instead of the default keyless DuckDuckGo backend.
        checkpoint_db_path: Filesystem path to the SQLite checkpoint and thread store.
        knowledge_base_dir: Directory containing local Markdown reference documents.
        max_steps: Upper bound on ``researcher_node`` iterations per user turn.
        tool_cache_ttl_seconds: Time-to-live in seconds for cached ``web_search`` responses.
        tool_timeout_seconds: Network timeout in seconds for external HTTP search calls.
    """

    google_api_key: str
    gemini_model: str = DEFAULT_GEMINI_MODEL
    tavily_api_key: str | None = None
    checkpoint_db_path: Path = DEFAULT_CHECKPOINT_DB
    knowledge_base_dir: Path = DEFAULT_KB_DIR
    user_kb_dir: Path = DEFAULT_USER_KB_DIR
    max_steps: int = DEFAULT_MAX_STEPS
    tool_cache_ttl_seconds: float = DEFAULT_TOOL_CACHE_TTL_SECONDS
    tool_timeout_seconds: float = DEFAULT_TOOL_TIMEOUT_SECONDS


def _project_root() -> Path:
    """Return the repository root directory containing ``src/``."""
    return Path(__file__).resolve().parent.parent


def load_settings(env_file: Path | None = None, *, require_api_key: bool = True) -> Settings:
    """Load runtime settings from a ``.env`` file and process environment variables.

    Accepts either ``GOOGLE_API_KEY`` or ``GEMINI_API_KEY`` so callers with either
    naming convention work without duplicating environment entries.

    Args:
        env_file: Optional explicit path to a ``.env`` file. Defaults to ``<repo>/.env``.
        require_api_key: When ``True``, raises ``ConfigurationError`` if no valid
            Google API key is configured. Set to ``False`` in unit tests using mocked LLMs.

    Returns:
        A populated ``Settings`` instance.

    Raises:
        ConfigurationError: If ``require_api_key`` is ``True`` and the API key is
            missing or left at the template placeholder value.
    """
    root = _project_root()
    dotenv_path = env_file if env_file is not None else root / ".env"
    if dotenv_path.exists():
        load_dotenv(dotenv_path, override=False)

    api_key = (os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY") or "").strip()
    if require_api_key and (not api_key or api_key == _PLACEHOLDER_KEY):
        raise ConfigurationError(
            "GOOGLE_API_KEY is missing or still set to the template placeholder. "
            "Copy .env.example to .env and provide a valid Google AI Studio API key."
        )

    gemini_model = (os.getenv("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL).strip()
    tavily_key = (os.getenv("TAVILY_API_KEY") or "").strip() or None

    raw_db_path = (os.getenv("CHECKPOINT_DB_PATH") or str(DEFAULT_CHECKPOINT_DB)).strip()
    db_path = Path(raw_db_path)
    if not db_path.is_absolute():
        db_path = root / db_path

    raw_kb_dir = (os.getenv("KNOWLEDGE_BASE_DIR") or str(DEFAULT_KB_DIR)).strip()
    kb_dir = Path(raw_kb_dir)
    if not kb_dir.is_absolute():
        kb_dir = root / kb_dir

    raw_user_kb_dir = (os.getenv("USER_KB_DIR") or str(DEFAULT_USER_KB_DIR)).strip()
    user_kb_dir = Path(raw_user_kb_dir)
    if not user_kb_dir.is_absolute():
        user_kb_dir = root / user_kb_dir

    max_steps = int(os.getenv("MAX_STEPS") or DEFAULT_MAX_STEPS)
    cache_ttl = float(os.getenv("TOOL_CACHE_TTL_SECONDS") or DEFAULT_TOOL_CACHE_TTL_SECONDS)
    tool_timeout = float(os.getenv("TOOL_TIMEOUT_SECONDS") or DEFAULT_TOOL_TIMEOUT_SECONDS)

    return Settings(
        google_api_key=api_key,
        gemini_model=gemini_model,
        tavily_api_key=tavily_key,
        checkpoint_db_path=db_path,
        knowledge_base_dir=kb_dir,
        user_kb_dir=user_kb_dir,
        max_steps=max(1, max_steps),
        tool_cache_ttl_seconds=max(0.0, cache_ttl),
        tool_timeout_seconds=max(1.0, tool_timeout),
    )


def build_llm(settings: Settings) -> ChatGoogleGenerativeAI:
    """Instantiate the configured Gemini chat model.

    Sampling parameters such as ``temperature`` are intentionally omitted because
    ``gemini-3.5-flash-lite`` uses fixed sampling defaults and emits warnings when
    overridden.

    Args:
        settings: Validated runtime settings containing ``google_api_key`` and ``gemini_model``.

    Returns:
        A configured ``ChatGoogleGenerativeAI`` instance.

    Raises:
        ConfigurationError: If ``settings.google_api_key`` is empty or a placeholder.
    """
    if not settings.google_api_key or settings.google_api_key == _PLACEHOLDER_KEY:
        raise ConfigurationError("Cannot construct ChatGoogleGenerativeAI without a valid GOOGLE_API_KEY.")

    return ChatGoogleGenerativeAI(
        model=settings.gemini_model,
        google_api_key=settings.google_api_key,
    )
