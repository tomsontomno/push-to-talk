"""
Configuration module: loads .env and provides typed access to all settings.

All config is centralized here. Modules import `get_config()` to access settings.
"""

import os
import sys
import logging
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Optional

from dotenv import load_dotenv

logger = logging.getLogger(__name__)


@dataclass
class Config:
    """Typed configuration container."""

    # Required
    google_cloud_project: str = ""
    google_application_credentials: str = ""

    # Optional with defaults
    region: str = "eu"
    speed: float = 2.0
    hotkey: str = "<ctrl>+<shift>+z"
    language_codes: List[str] = field(default_factory=lambda: ["auto"])
    recordings_dir: Path = Path.home() / ".pushtotalk" / "recordings"

    # Internal
    sample_rate: int = 16000  # Hz, optimal for Chirp 3
    channels: int = 1  # mono
    sample_width: int = 2  # 16-bit
    flush_interval: float = 5.0  # seconds between disk flushes
    min_recording_seconds: float = 2.0  # grace period to prevent accidental stop
    chunk_max_seconds: float = 55.0  # max chunk length for sync API
    api_timeout: int = 60  # seconds per API call
    api_retries: int = 3  # retries per chunk
    max_concurrent_chunks: int = 4  # parallel API calls

    def validate(self) -> List[str]:
        """Validate config and return list of errors."""
        errors = []
        if not self.google_cloud_project:
            errors.append("GOOGLE_CLOUD_PROJECT is required in .env")
        if not self.google_application_credentials:
            errors.append("GOOGLE_APPLICATION_CREDENTIALS is required in .env")
        elif not Path(self.google_application_credentials).is_file():
            errors.append(
                f"GOOGLE_APPLICATION_CREDENTIALS file not found: "
                f"{self.google_application_credentials}"
            )
        if not (1.0 <= self.speed <= 3.0):
            errors.append(f"PTT_SPEED must be between 1.0 and 3.0, got {self.speed}")
        return errors


_config: Config | None = None


def load_config(env_path: Path | None = None) -> Config:
    """Load configuration from .env file and environment variables."""
    global _config

    # Find .env: check CWD, then script directory, then home
    if env_path and env_path.is_file():
        load_dotenv(env_path)
    else:
        search_paths = [
            Path.cwd() / ".env",
            Path(__file__).parent.parent / ".env",
            Path.home() / ".pushtotalk" / ".env",
        ]
        for p in search_paths:
            if p.is_file():
                load_dotenv(p)
                logger.info(f"Loaded .env from {p}")
                break
        else:
            logger.warning("No .env file found. Using environment variables only.")

    config = Config()

    # Required
    config.google_cloud_project = os.getenv("GOOGLE_CLOUD_PROJECT", "")
    config.google_application_credentials = os.getenv(
        "GOOGLE_APPLICATION_CREDENTIALS", ""
    )

    # Optional
    config.region = os.getenv("PTT_REGION", config.region)

    speed_str = os.getenv("PTT_SPEED", "")
    if speed_str:
        try:
            config.speed = float(speed_str)
        except ValueError:
            logger.warning(f"Invalid PTT_SPEED '{speed_str}', using default {config.speed}")

    config.hotkey = os.getenv("PTT_HOTKEY", config.hotkey)

    lang_str = os.getenv("PTT_LANGUAGE_CODES", "")
    if lang_str:
        config.language_codes = [code.strip() for code in lang_str.split(",")]

    rec_dir = os.getenv("PTT_RECORDINGS_DIR", "")
    if rec_dir:
        config.recordings_dir = Path(rec_dir).expanduser()

    # Ensure recordings directory exists
    config.recordings_dir.mkdir(parents=True, exist_ok=True)

    _config = config
    return config


def get_config() -> Config:
    """Get the current configuration. Must call load_config() first."""
    if _config is None:
        return load_config()
    return _config


def update_speed(new_speed: float) -> None:
    """Update speed at runtime (from settings UI) and persist to .env."""
    config = get_config()
    if 1.0 <= new_speed <= 3.0:
        config.speed = new_speed
        _persist_speed_to_env(new_speed)
        logger.info(f"Speed updated to {new_speed}x")
    else:
        logger.warning(f"Speed {new_speed} out of range [1.0, 3.0], ignoring.")


def _persist_speed_to_env(speed: float) -> None:
    """Write the speed value back to the .env file."""
    import re

    env_path = _find_env_path()
    if not env_path or not env_path.exists():
        return

    try:
        content = env_path.read_text()
        # Update existing PTT_SPEED line
        new_content, count = re.subn(
            r"^PTT_SPEED=.*$",
            f"PTT_SPEED={speed:.2f}",
            content,
            flags=re.MULTILINE,
        )
        if count == 0:
            # Add the line if it doesn't exist
            new_content = content.rstrip() + f"\nPTT_SPEED={speed:.2f}\n"

        env_path.write_text(new_content)
    except Exception as e:
        logger.warning(f"Could not persist speed to .env: {e}")


def _find_env_path() -> Optional[Path]:
    """Find the .env file path."""
    # Check common locations
    candidates = [
        Path(__file__).parent.parent / ".env",  # project root
        Path.cwd() / ".env",
    ]
    for p in candidates:
        if p.exists():
            return p
    return None

