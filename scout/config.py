"""Configuration: API keys from the environment plus the agent's tuning constants.

Keys are read from environment variables (a local `.env` file is loaded first if
present). Keys are never written to logs, outputs or error messages.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

# ---------------------------------------------------------------------------
# Tuning constants. Named here so each threshold is easy to find and discuss.
# ---------------------------------------------------------------------------
MIN_POSTINGS = 30              # fewer unique postings than this -> broaden the search
MAX_BROADEN_ATTEMPTS = 2       # spec: broaden and refetch at most twice
BATCH_THRESHOLD = 200          # spec: analyse in batches when there are more than 200 postings
BATCH_SIZE = 100               # postings per analysis batch (map step of map-reduce)
LLM_EXTRACTION_CHUNK = 25      # postings per skill-extraction LLM call (keeps prompts small)
LLM_MAX_PARALLEL = 4           # skill-extraction chunks run at the same time (LangGraph max_concurrency)
MAX_TOOL_CALLS_PER_FETCH = 6   # protects the Adzuna quota from a runaway model
ADZUNA_PAGE_SIZE = 50          # Adzuna's maximum results_per_page
DEFAULT_MAX_DAYS_OLD = 30
MAX_DAYS_OLD_CAP = 90
DEFAULT_TARGET_COUNT = 150
TARGET_COUNT_MIN, TARGET_COUNT_MAX = 50, 300
LLM_MAX_ATTEMPTS = 3           # 1 call + up to 2 retries when the model's output is malformed
JUDGEMENT_VOTES = 3            # independent judgement draws; the hiring outlook is their majority label
TOP_SKILLS_IN_BRIEF = 8
MIN_SALARY_SAMPLE_FOR_BAND = 3  # need at least this many postings with pay to recommend a band

# ---------------------------------------------------------------------------
# Adzuna call budget and cache (the key is on a test tier with 25 calls in total).
# Every real HTTP request counts, retries included; cached pages cost nothing.
# ---------------------------------------------------------------------------
ADZUNA_MAX_CALLS_PER_RUN = 4    # hard cap per run; fetch/broaden stop and analyse what they have
ADZUNA_TOTAL_QUOTA = 25         # calls the key allows in total; tracked across runs in usage.json
# Each title needs at least one call, so a plan never has more titles than a run
# has calls; otherwise the last titles are always skipped. 5 is the ceiling on bigger budgets.
MAX_TITLE_VARIANTS = min(5, ADZUNA_MAX_CALLS_PER_RUN)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
ADZUNA_CACHE_DIR = PROJECT_ROOT / ".cache" / "adzuna"       # git-ignored
ADZUNA_RESPONSES_DIR = ADZUNA_CACHE_DIR / "responses"        # one JSON file per result page
ADZUNA_USAGE_FILE = ADZUNA_CACHE_DIR / "usage.json"          # persistent count of real calls
MEMORY_FILE = PROJECT_ROOT / ".cache" / "memory" / "preferences.json"  # long-term memory (git-ignored)
OUTPUTS_DIR = PROJECT_ROOT / "outputs"                       # one folder per run (git-ignored)
SAMPLES_DIR = PROJECT_ROOT / "samples"                       # the two committed sample runs

DEFAULT_ANTHROPIC_MODEL = "claude-opus-5-5"

# Supported LLM providers and the environment variable that holds each one's key.
# "openai_compatible" is any server that speaks the OpenAI Chat Completions API
# (DeepSeek, an LLM gateway, a local server): it needs LLM_BASE_URL and LLM_MODEL.
LLM_KEY_NAMES = {"anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY", "openai_compatible": "LLM_API_KEY"}

# Placeholder values people often leave in a copied .env file.
_PLACEHOLDERS = {"", "changeme", "your-key-here", "xxx", "todo"}


class ConfigError(RuntimeError):
    """Raised when required settings are missing. The message says how to fix it."""


def _clean(value: str | None) -> str:
    """Return a stripped value, or "" if it is empty or an obvious placeholder."""
    value = (value or "").strip().strip('"').strip("'")
    if value.lower() in _PLACEHOLDERS or value.lower().startswith(("your_", "your-", "<")):
        return ""
    return value


@dataclass(frozen=True)
class Settings:
    adzuna_app_id: str
    adzuna_app_key: str
    llm_provider: str          # "anthropic" (default), "openai" or "openai_compatible"
    llm_model: str
    llm_api_key: str
    refusal_fallback: bool     # Anthropic server-side fallback when a model declines a request
    llm_base_url: str = ""     # OpenAI-compatible endpoint, e.g. https://api.deepseek.com
    llm_temperature: float | None = None  # None = provider default (not sent)

    @property
    def llm_key_name(self) -> str:
        return LLM_KEY_NAMES.get(self.llm_provider, "ANTHROPIC_API_KEY")

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None, *, load_env_file: bool = True) -> Settings:
        """Build settings from environment variables (and `.env` when `load_env_file`)."""
        if env is None:
            if load_env_file:
                from dotenv import load_dotenv

                load_dotenv(override=False)  # real environment variables win over .env
            env = os.environ

        provider = _clean(env.get("LLM_PROVIDER")).lower() or "anthropic"
        key = _clean(env.get(LLM_KEY_NAMES.get(provider, "ANTHROPIC_API_KEY")))
        model = _clean(env.get("LLM_MODEL"))
        if provider == "anthropic":
            model = model or DEFAULT_ANTHROPIC_MODEL
        # openai / openai_compatible: no default model, the names differ per provider

        temperature_text = _clean(env.get("LLM_TEMPERATURE"))
        try:
            temperature = float(temperature_text) if temperature_text else None
        except ValueError:
            temperature = None

        return cls(
            adzuna_app_id=_clean(env.get("ADZUNA_APP_ID")),
            adzuna_app_key=_clean(env.get("ADZUNA_APP_KEY")),
            llm_provider=provider,
            llm_model=model,
            llm_api_key=key,
            refusal_fallback=_clean(env.get("ANTHROPIC_REFUSAL_FALLBACK")).lower() not in {"0", "false", "no", "off"},
            llm_base_url=_clean(env.get("LLM_BASE_URL")).rstrip("/"),
            llm_temperature=temperature,
        )

    def missing(self) -> list[str]:
        """Names of required settings that are not set."""
        missing = []
        if not self.adzuna_app_id:
            missing.append("ADZUNA_APP_ID")
        if not self.adzuna_app_key:
            missing.append("ADZUNA_APP_KEY")
        if not self.llm_api_key:
            missing.append(self.llm_key_name)
        if not self.llm_model:
            missing.append("LLM_MODEL")
        if self.llm_provider == "openai_compatible" and not self.llm_base_url.startswith(("https://", "http://")):
            # Never guess the endpoint: the key would be sent to whatever host this names.
            missing.append("LLM_BASE_URL (the provider's OpenAI-compatible endpoint, starting with https://)")
        if self.llm_provider not in LLM_KEY_NAMES:
            missing.append("LLM_PROVIDER (must be 'anthropic', 'openai' or 'openai_compatible')")
        return missing

    def require_complete(self) -> None:
        """Fail fast, before any API call, with a message that says what to do."""
        missing = self.missing()
        if missing:
            raise ConfigError(
                "Missing required settings: " + ", ".join(missing) + "\n"
                "Copy .env.example to .env and fill in your keys:\n"
                "  - Adzuna (free): https://developer.adzuna.com/ -> ADZUNA_APP_ID, ADZUNA_APP_KEY\n"
                f"  - LLM: set {self.llm_key_name} (provider: {self.llm_provider})"
                + (", LLM_BASE_URL and LLM_MODEL from your provider's docs" if self.llm_provider == "openai_compatible" else "")
                + "\n"
                "The test suite needs no keys: run `python -m pytest`."
            )
