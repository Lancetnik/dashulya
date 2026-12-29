import os
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from aiogram.utils.token import TokenValidationError, validate_token
from dotenv import load_dotenv

# Keep inline image payloads below Telegram's cloud download limit and bound RAM use.
IMAGE_MAX_BYTES = 20_000_000


@dataclass(frozen=True)
class Settings:
    bot_token: str = field(repr=False)
    openai_api_key: str = field(repr=False)
    owner_user_id: int
    keenable_api_key: str = field(default="", repr=False)
    openai_model: str = "gpt-6-luna"
    openai_decision_model: str = "gpt-6-luna"
    database_url: str = field(
        default_factory=lambda: os.getenv(
            "DATABASE_URL", "postgresql://localhost/dashulya"
        ),
        repr=False,
    )
    log_path: Path = Path("var/logs/dashulya.log")
    bot_timezone: str = "Europe/Moscow"
    healthcheck_path: Path | None = None
    owner_author_ids: tuple[int, ...] = ()
    model_provider: str = "openai"
    compatible_api_key: str = field(default="", repr=False)
    compatible_base_url: str = ""
    image_provider: str = "openai"
    image_model: str = ""
    image_user_daily_limit: int = 2
    image_chat_daily_limit: int = 20

    @property
    def image_generation_enabled(self) -> bool:
        return bool(self.image_model)


def _author_ids(value: str) -> tuple[int, ...]:
    error_message = (
        "OWNER_AUTHOR_IDS must contain nonzero numeric sender IDs separated by commas."
    )
    try:
        result = tuple(
            dict.fromkeys(int(part.strip()) for part in value.split(",") if part.strip())
        )
    except ValueError:
        raise ValueError(error_message) from None
    if 0 in result:
        raise ValueError(error_message)
    return result


def _provider(name: str, value: str) -> str:
    provider = value.strip().lower() or "openai"
    if provider not in {"openai", "compatible"}:
        error_message = f"{name} must be openai or compatible."
        raise ValueError(error_message)
    return provider


def _base_url(name: str, value: str) -> str:
    url = value.strip()
    parsed = urlsplit(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        error_message = f"{name} must be an http(s) URL."
        raise ValueError(error_message)
    return url.rstrip("/")


def _positive_limit(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        value = 0
    if value <= 0:
        error_message = f"{name} must be a positive integer."
        raise ValueError(error_message)
    return value


def _provider_settings() -> tuple[str, str, str, str, str]:
    model_provider = _provider("MODEL_PROVIDER", os.getenv("MODEL_PROVIDER", ""))
    compatible_api_key = os.getenv("COMPATIBLE_API_KEY", "").strip()
    raw_base_url = os.getenv("COMPATIBLE_BASE_URL", "").strip()
    compatible_base_url = (
        _base_url("COMPATIBLE_BASE_URL", raw_base_url) if raw_base_url else ""
    )
    image_provider = _provider("IMAGE_PROVIDER", os.getenv("IMAGE_PROVIDER", ""))
    image_model = os.getenv("IMAGE_MODEL", "").strip()
    if "compatible" in {model_provider, image_provider}:
        if not compatible_api_key:
            error_message = "COMPATIBLE_API_KEY is required for the compatible provider."
            raise ValueError(error_message)
        if not compatible_base_url:
            error_message = "COMPATIBLE_BASE_URL is required for the compatible provider."
            raise ValueError(error_message)
    if image_provider == "compatible" and not image_model:
        error_message = "IMAGE_MODEL is required for the compatible image provider."
        raise ValueError(error_message)
    return (
        model_provider,
        compatible_api_key,
        compatible_base_url,
        image_provider,
        image_model,
    )


def load_settings() -> Settings:
    load_dotenv(Path.cwd() / ".env", override=False)
    token = os.getenv("BOT_TOKEN", "").strip()
    if not token:
        error_message = "Set BOT_TOKEN in .env or the environment."
        raise ValueError(error_message)
    try:
        validate_token(token)
    except TokenValidationError:
        error_message = "BOT_TOKEN is malformed. Check the token from @BotFather."
        raise ValueError(error_message) from None
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        error_message = "Set OPENAI_API_KEY in .env or the environment."
        raise ValueError(error_message)
    owner_id = os.getenv("OWNER_USER_ID", "").strip()
    if not owner_id:
        error_message = "Set OWNER_USER_ID to your numeric Telegram user ID in .env or the environment."
        raise ValueError(error_message)
    try:
        owner_user_id = int(owner_id)
    except ValueError:
        error_message = "OWNER_USER_ID must be a positive Telegram user ID."
        raise ValueError(error_message) from None
    if owner_user_id <= 0:
        error_message = "OWNER_USER_ID must be a positive Telegram user ID."
        raise ValueError(error_message)
    bot_timezone = os.getenv("BOT_TIMEZONE", "").strip() or "Europe/Moscow"
    try:
        ZoneInfo(bot_timezone)
    except ZoneInfoNotFoundError, ValueError:
        error_message = (
            "BOT_TIMEZONE must be a valid IANA timezone, such as Europe/Moscow."
        )
        raise ValueError(error_message) from None
    database_url = os.getenv("DATABASE_URL", "").strip()
    try:
        parsed = urlsplit(database_url)
        if (
            parsed.scheme not in {"postgresql", "postgres"}
            or not parsed.hostname
            or not parsed.path.strip("/")
        ):
            raise ValueError
    except ValueError:
        error_message = "Set DATABASE_URL to a PostgreSQL connection URL."
        raise ValueError(error_message) from None
    (
        model_provider,
        compatible_api_key,
        compatible_base_url,
        image_provider,
        image_model,
    ) = _provider_settings()
    return Settings(
        bot_token=token,
        openai_api_key=api_key,
        owner_user_id=owner_user_id,
        owner_author_ids=_author_ids(os.getenv("OWNER_AUTHOR_IDS", "")),
        openai_model=os.getenv("OPENAI_MODEL", "").strip() or "gpt-6-luna",
        openai_decision_model=os.getenv("OPENAI_DECISION_MODEL", "").strip()
        or "gpt-6-luna",
        database_url=database_url,
        log_path=Path(os.getenv("LOG_PATH") or "var/logs/dashulya.log"),
        bot_timezone=bot_timezone,
        keenable_api_key=os.getenv("KEENABLE_API_KEY", "").strip(),
        healthcheck_path=Path(value)
        if (value := os.getenv("HEALTHCHECK_PATH"))
        else None,
        model_provider=model_provider,
        compatible_api_key=compatible_api_key,
        compatible_base_url=compatible_base_url,
        image_provider=image_provider,
        image_model=image_model,
        image_user_daily_limit=_positive_limit("IMAGE_USER_DAILY_LIMIT", 2),
        image_chat_daily_limit=_positive_limit("IMAGE_CHAT_DAILY_LIMIT", 20),
    )
