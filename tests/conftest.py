"""Shared fixtures.

Every test runs against a throwaway XDG root. The suite must never be able to
read, write, or delete anything under the real configuration or the real
recordings folder — which holds gigabytes of audio that exists in exactly one
copy.
"""

from __future__ import annotations

import numpy as np
import pytest

from pushtotalk import settings as settings_module


@pytest.fixture(autouse=True)
def isolated_xdg(tmp_path, monkeypatch):
    """Point every XDG base directory at a temporary root."""
    for variable in (
        "XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_STATE_HOME",
        "XDG_CACHE_HOME", "XDG_RUNTIME_DIR",
    ):
        directory = tmp_path / variable.lower()
        directory.mkdir(parents=True, exist_ok=True)
        monkeypatch.setenv(variable, str(directory))

    # A HOME inside the sandbox, so the legacy-path fallbacks in paths.py
    # cannot resolve to the real ~/.pushtotalk.
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr("pathlib.Path.home", lambda: home)

    import importlib

    from pushtotalk import credentials, paths

    importlib.reload(paths)
    monkeypatch.setattr(paths, "LEGACY_HOME", home / ".pushtotalk")

    # Point the .env search at a file inside the sandbox that does not exist.
    # Without this, `credentials.load()` walks up to the checkout and reads the
    # developer's real .env, which permanently injects PTT_* and provider keys
    # into os.environ — monkeypatch cannot undo a dotenv write, so one test
    # doing that would silently change the defaults every later test sees.
    monkeypatch.setenv("PTT_ENV_FILE", str(tmp_path / "absent.env"))
    monkeypatch.setattr(credentials, "_loaded_from", None, raising=False)
    monkeypatch.setattr(credentials, "_load_attempted", False, raising=False)

    for leaked in (
        "PTT_SPEED", "PTT_REGION", "PTT_HOTKEY", "PTT_LANGUAGE_CODES",
        "PTT_RECORDINGS_DIR", "PTT_TRANSCRIPTS_DIR", "PTT_ARCHIVE",
        "GEMINI_API_KEY", "GOOGLE_API_KEY", "DEEPGRAM_API_KEY",
        "GOOGLE_CLOUD_PROJECT", "GOOGLE_APPLICATION_CREDENTIALS",
    ):
        monkeypatch.delenv(leaked, raising=False)

    settings_module.reset_for_tests()
    yield tmp_path
    settings_module.reset_for_tests()


@pytest.fixture
def settings(tmp_path):
    """Default settings with storage pointed at the sandbox."""
    from dataclasses import replace

    base = settings_module.Settings()
    return replace(
        base,
        storage=replace(
            base.storage,
            recordings_dir=tmp_path / "recordings",
            transcripts_dir=tmp_path / "transcripts",
        ),
    )


@pytest.fixture
def rng():
    """A seeded generator, so a failure is always reproducible."""
    return np.random.default_rng(20260726)


def speech_like(seconds: float, sample_rate: int = 16000,
                amplitude: float = 0.25) -> np.ndarray:
    """Synthesise a signal with speech-like structure.

    Three tones inside the detection band under a syllable-rate envelope. Not
    speech, but it exercises the same band-energy path a voice does.
    """
    t = np.arange(int(seconds * sample_rate)) / sample_rate
    tone = sum(np.sin(2 * np.pi * f * t) for f in (420.0, 900.0, 2100.0)) / 3.0
    envelope = 0.5 + 0.5 * np.sin(2 * np.pi * 4.5 * t)
    return (amplitude * tone * envelope).astype(np.float64)


def quiet(seconds: float, sample_rate: int = 16000,
          amplitude: float = 0.0008, seed: int = 5) -> np.ndarray:
    """Room tone: low-level broadband noise."""
    generator = np.random.default_rng(seed)
    return amplitude * generator.standard_normal(int(seconds * sample_rate))


def to_int16(signal: np.ndarray) -> np.ndarray:
    """Convert a float signal in roughly -1..1 to int16 samples."""
    return np.clip(signal * 32767, -32768, 32767).astype(np.int16)
