"""Settings: coercion, clamping, atomic saves, and surviving a corrupt file."""

from __future__ import annotations

import json

import pytest

from pushtotalk import paths
from pushtotalk import settings as settings_module
from pushtotalk.settings import Settings


class TestCoercion:
    def test_defaults_are_valid(self):
        current = Settings()
        # 7.9 so that a displayed whole "8" has already passed the threshold.
        assert current.audio.misclick_seconds == 7.9
        assert current.speed.speed == 1.5
        assert current.ask.model == "gemini-flash-lite-latest"
        assert current.storage.retention_enabled is False

    def test_out_of_range_numbers_are_clamped_and_reported(self):
        current, notes = Settings.from_dict({"speed": {"speed": 99.0}})
        # 2.0 is the ceiling because past it the measured word error rate does
        # not degrade, it collapses — see SpeedSettings.
        assert current.speed.speed == settings_module.MAX_SPEED == 2.0
        assert any("clamped" in note for note in notes)

    def test_wrong_types_fall_back_to_defaults(self):
        current, notes = Settings.from_dict({
            "audio": {"misclick_seconds": "six"},
            "silence": {"enabled": 42},
        })
        assert current.audio.misclick_seconds == 7.9
        assert current.silence.enabled is True
        assert len(notes) == 2

    def test_string_booleans_are_accepted(self):
        current, _ = Settings.from_dict({"silence": {"enabled": "false"}})
        assert current.silence.enabled is False

    def test_unknown_choice_falls_back(self):
        current, notes = Settings.from_dict(
            {"interface": {"overlay_position": "Middle Of Nowhere"}}
        )
        assert current.interface.overlay_position == "Top Center"
        assert notes

    def test_language_codes_accept_a_comma_string(self):
        current, _ = Settings.from_dict(
            {"transcription": {"language_codes": "de-DE, en-US"}}
        )
        assert current.transcription.language_codes == ["de-DE", "en-US"]

    def test_empty_language_list_falls_back(self):
        current, notes = Settings.from_dict(
            {"transcription": {"language_codes": []}}
        )
        assert current.transcription.language_codes == ["auto"]
        assert notes

    def test_garbage_sections_are_ignored(self):
        current, _ = Settings.from_dict({"audio": "not a mapping"})
        assert current.audio.misclick_seconds == 7.9

    def test_ask_defaults_to_a_cheap_fast_model(self):
        """Ask mode is triggered by a keystroke many times a day, so the
        default has to be one that costs a fraction of a cent per question."""
        ask = Settings().ask
        assert ask.model == "gemini-flash-lite-latest"
        assert 0.0 <= ask.temperature <= 2.0

    def test_ask_temperature_is_clamped(self):
        current, notes = Settings.from_dict({"ask": {"temperature": 9.0}})
        assert current.ask.temperature == 2.0
        assert notes

    def test_a_foreign_ask_model_is_replaced(self):
        """Settings written before Ask mode moved to Gemini name a model no
        Gemini endpoint knows; keeping it would 404 on the first question."""
        current, notes = Settings.from_dict({"ask": {"model": "claude-opus-5"}})
        assert current.ask.model == "gemini-flash-lite-latest"
        assert any("not a Gemini model" in note for note in notes)

    def test_a_gemini_model_is_kept(self):
        current, notes = Settings.from_dict({"ask": {"model": "gemini-3.1-flash-lite"}})
        assert current.ask.model == "gemini-3.1-flash-lite"
        assert notes == []

    def test_a_gemma_model_is_accepted(self):
        current, _ = Settings.from_dict({"ask": {"model": "gemma-3-27b-it"}})
        assert current.ask.model == "gemma-3-27b-it"


class TestRoundTrip:
    def test_to_dict_is_json_serialisable(self):
        payload = Settings().to_dict()
        text = json.dumps(payload)
        assert "schema_version" in payload
        assert isinstance(payload["storage"]["recordings_dir"], str)
        assert json.loads(text) == payload

    def test_survives_a_round_trip(self):
        from dataclasses import replace

        original = Settings()
        original = replace(
            original, speed=replace(original.speed, speed=1.75)
        )
        restored, notes = Settings.from_dict(original.to_dict())
        assert notes == []
        assert restored.speed.speed == 1.75
        assert restored.audio == original.audio


class TestPersistence:
    def test_save_then_load(self):
        from dataclasses import replace

        current = Settings()
        current = replace(
            current, audio=replace(current.audio, misclick_seconds=3.5)
        )
        settings_module.save(current)

        settings_module.reset_for_tests()
        loaded, notes = settings_module.load()
        assert loaded.audio.misclick_seconds == 3.5
        assert notes == []

    def test_save_is_atomic_leaving_no_temp_files(self):
        settings_module.save(Settings())
        leftovers = list(paths.config_dir().glob("*.tmp*"))
        assert leftovers == []

    def test_corrupt_file_is_moved_aside_not_deleted(self):
        path = paths.settings_file()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{ this is not json", encoding="utf-8")

        settings_module.reset_for_tests()
        loaded, notes = settings_module.load()

        assert loaded.speed.speed == 1.5  # defaults are in use
        assert any("corrupt" in note for note in notes)
        # The user's file still exists somewhere.
        backups = list(path.parent.glob("settings.json.corrupt-*"))
        assert len(backups) == 1
        assert "not json" in backups[0].read_text(encoding="utf-8")

    def test_non_object_json_is_treated_as_corrupt(self):
        path = paths.settings_file()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("[1, 2, 3]", encoding="utf-8")

        settings_module.reset_for_tests()
        _loaded, notes = settings_module.load()
        assert any("corrupt" in note for note in notes)

    def test_update_rejects_unknown_sections(self):
        with pytest.raises(TypeError, match="Unknown settings section"):
            settings_module.update(nonsense={})

    def test_update_persists_and_returns(self):
        from dataclasses import replace

        current = settings_module.get()
        updated = settings_module.update(
            speed=replace(current.speed, speed=1.25)
        )
        assert updated.speed.speed == 1.25
        assert settings_module.get().speed.speed == 1.25

    def test_listeners_are_notified(self):
        seen = []
        settings_module.subscribe(seen.append)
        settings_module.save(Settings())
        assert len(seen) == 1

    def test_a_failing_listener_does_not_break_the_save(self):
        def broken(_settings):
            raise RuntimeError("listener exploded")

        calls = []
        settings_module.subscribe(broken)
        settings_module.subscribe(calls.append)
        settings_module.save(Settings())
        assert calls  # the second listener still ran


class TestMigration:
    def test_imports_legacy_environment_values(self, monkeypatch):
        monkeypatch.setenv("PTT_SPEED", "1.5")
        monkeypatch.setenv("PTT_REGION", "us")
        monkeypatch.setenv("PTT_LANGUAGE_CODES", "de-DE,en-US")

        settings_module.reset_for_tests()
        loaded, _ = settings_module.load()

        assert loaded.speed.speed == 1.5
        assert loaded.transcription.region == "us"
        assert loaded.transcription.language_codes == ["de-DE", "en-US"]

    def test_imports_legacy_prefs_file(self, monkeypatch):
        legacy = paths.LEGACY_HOME
        legacy.mkdir(parents=True, exist_ok=True)
        (legacy / "prefs.json").write_text(
            json.dumps({"show_overlay": False, "overlay_position": "Bottom Right"}),
            encoding="utf-8",
        )

        settings_module.reset_for_tests()
        loaded, _ = settings_module.load()

        assert loaded.interface.show_overlay is False
        assert loaded.interface.overlay_position == "Bottom Right"

    def test_legacy_files_are_left_in_place(self, monkeypatch):
        monkeypatch.setenv("PTT_SPEED", "1.5")
        legacy = paths.LEGACY_HOME
        legacy.mkdir(parents=True, exist_ok=True)
        prefs = legacy / "prefs.json"
        prefs.write_text(json.dumps({"show_overlay": False}), encoding="utf-8")

        settings_module.reset_for_tests()
        settings_module.load()

        assert prefs.is_file()  # nothing was moved or deleted

    def test_no_legacy_state_means_plain_defaults(self):
        settings_module.reset_for_tests()
        loaded, notes = settings_module.load()
        assert loaded == Settings()
        assert notes == []


class TestConvergence:
    """A file that needed correcting should stop needing it."""

    def test_corrections_are_written_back(self):
        path = paths.settings_file()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps({"ask": {"model": "claude-opus-5"}, "speed": {"speed": 99}}),
            encoding="utf-8",
        )

        settings_module.reset_for_tests()
        _first, notes = settings_module.load()
        assert notes

        # Second load of the now-corrected file must be clean.
        settings_module.reset_for_tests()
        second, notes_again = settings_module.load()
        assert notes_again == []
        assert second.ask.model == "gemini-flash-lite-latest"
        assert second.speed.speed == settings_module.MAX_SPEED

    def test_a_clean_file_is_not_rewritten(self):
        settings_module.save(Settings())
        before = paths.settings_file().stat().st_mtime_ns

        settings_module.reset_for_tests()
        _loaded, notes = settings_module.load()
        assert notes == []
        assert paths.settings_file().stat().st_mtime_ns == before

    def test_a_tidied_value_is_written_back_even_without_a_warning(self):
        """Rounding produces no warning, but the file should still end up
        saying what the app is actually using."""
        path = paths.settings_file()
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = Settings().to_dict()
        payload["speed"]["speed"] = 1.3999999999999995
        path.write_text(json.dumps(payload), encoding="utf-8")

        settings_module.reset_for_tests()
        loaded, notes = settings_module.load()
        assert loaded.speed.speed == 1.4
        assert notes == []

        stored = json.loads(path.read_text(encoding="utf-8"))
        assert stored["speed"]["speed"] == 1.4


class TestSchemaMigration:
    """A changed default should move — unless the user chose the old value."""

    def _write(self, document):
        path = paths.settings_file()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(document), encoding="utf-8")
        settings_module.reset_for_tests()
        return settings_module.load()

    def test_a_stale_default_is_advanced(self):
        loaded, notes = self._write({
            "schema_version": 2,
            "audio": {"misclick_seconds": 6.0},
            "hotkeys": {"transcribe": "auto", "ask": "<ctrl>+<shift>+a"},
        })
        assert loaded.audio.misclick_seconds == 7.9
        assert loaded.hotkeys.ask == ""
        assert any("old default" in note for note in notes)

    def test_a_chosen_value_survives(self):
        loaded, _ = self._write({
            "schema_version": 2,
            "audio": {"misclick_seconds": 2.5},
            "hotkeys": {"transcribe": "auto", "ask": "<ctrl>+<alt>+q"},
        })
        assert loaded.audio.misclick_seconds == 2.5
        assert loaded.hotkeys.ask == "<ctrl>+<alt>+q"

    def test_a_current_document_is_untouched(self):
        loaded, notes = self._write({
            "schema_version": settings_module.SCHEMA_VERSION,
            "audio": {"misclick_seconds": 6.0},
        })
        assert loaded.audio.misclick_seconds == 6.0  # deliberate at this version
        assert notes == []

    def test_a_missing_version_is_treated_as_ancient(self):
        loaded, _ = self._write({"audio": {"misclick_seconds": 6.0}})
        assert loaded.audio.misclick_seconds == 7.9

    def test_a_garbage_version_does_not_crash(self):
        loaded, _ = self._write({
            "schema_version": "banana",
            "audio": {"misclick_seconds": 6.0},
        })
        assert loaded.audio.misclick_seconds == 7.9

    def test_the_upgrade_is_written_back_once(self):
        self._write({
            "schema_version": 2, "audio": {"misclick_seconds": 6.0},
        })
        settings_module.reset_for_tests()
        _again, notes = settings_module.load()
        assert notes == []  # converged


class TestProviderLimits:
    """Values pinned by what the provider actually accepts and bills."""

    def test_chunk_length_cannot_exceed_the_sync_api_ceiling(self):
        """Over 60s the recognize endpoint rejects the audio outright, so a
        larger value would fail every chunk rather than just be slow."""
        current, notes = Settings.from_dict(
            {"transcription": {"chunk_max_seconds": 120.0}}
        )
        assert current.transcription.chunk_max_seconds == (
            settings_module.MAX_CHUNK_SECONDS
        )
        assert settings_module.MAX_CHUNK_SECONDS < 60.0
        assert notes

    def test_the_default_chunk_length_is_within_the_ceiling(self):
        assert (
            Settings().transcription.chunk_max_seconds
            <= settings_module.MAX_CHUNK_SECONDS
        )

    def test_the_billing_fit_is_gone(self):
        """Google v2 bills per second — measured — so there was nothing to fit."""
        speed = Settings().speed
        for removed in (
            "quantum_fit_enabled", "quantum_seconds",
            "quantum_tolerance", "max_extra_speed",
        ):
            assert not hasattr(speed, removed)

    def test_a_stale_billing_key_is_dropped_from_the_file(self):
        loaded, notes = self._load({
            "schema_version": 4,
            "speed": {"speed": 2.0, "quantum_fit_enabled": True,
                      "quantum_seconds": 15.0},
        })
        # 2.0 was the default the old build wrote, so it advances with the
        # default rather than being read as a choice the user made.
        assert loaded.speed.speed == 1.5
        assert any("no longer used" in note for note in notes)

        # And the keys are gone from disk, not merely ignored.
        stored = json.loads(paths.settings_file().read_text(encoding="utf-8"))
        assert "quantum_fit_enabled" not in stored["speed"]
        assert "quantum_seconds" not in stored["speed"]

    def test_a_chosen_speed_survives_the_new_default(self):
        """1.4 is not the old default, so it was a decision, so it stays."""
        loaded, _notes = self._load({
            "schema_version": 5, "speed": {"speed": 1.4},
        })
        assert loaded.speed.speed == 1.4

    def test_an_untouched_speed_follows_the_new_default(self):
        loaded, notes = self._load({
            "schema_version": 5, "speed": {"speed": 2.0},
        })
        assert loaded.speed.speed == 1.5
        assert any("was the old default" in note for note in notes)

    def test_the_ask_prompt_is_upgraded_when_untouched(self):
        loaded, notes = self._load({
            "schema_version": 4,
            "ask": {"system_prompt": settings_module._LEGACY_ASK_PROMPT_V4},
        })
        assert loaded.ask.system_prompt == settings_module.DEFAULT_ASK_PROMPT
        assert any("old default" in note for note in notes)

    def test_a_hand_written_ask_prompt_survives(self):
        mine = "Answer only in haiku."
        loaded, _ = self._load({
            "schema_version": 4, "ask": {"system_prompt": mine},
        })
        assert loaded.ask.system_prompt == mine

    def test_the_new_prompt_asks_for_brevity_and_no_markdown(self):
        prompt = settings_module.DEFAULT_ASK_PROMPT.lower()
        assert "one to three sentences" in prompt
        assert "no bullet" in prompt
        assert "markdown" in prompt

    def _load(self, document):
        path = paths.settings_file()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(document), encoding="utf-8")
        settings_module.reset_for_tests()
        return settings_module.load()


class TestNumberHygiene:
    def test_float_accumulation_is_rounded_away(self):
        """A spin button stepping by 0.05 produces values like
        1.3999999999999995; the file should not record that."""
        current, notes = Settings.from_dict(
            {"speed": {"speed": 1.3999999999999995}}
        )
        assert current.speed.speed == 1.4
        assert notes == []

    def test_a_rounded_value_survives_a_round_trip(self):
        first, _ = Settings.from_dict({"speed": {"speed": 1.3999999999999995}})
        second, notes = Settings.from_dict(first.to_dict())
        assert second.speed.speed == first.speed.speed
        assert notes == []

    def test_integers_are_untouched(self):
        current, _ = Settings.from_dict({"audio": {"sample_rate": 48000}})
        assert current.audio.sample_rate == 48000
        assert isinstance(current.audio.sample_rate, int)


class TestConcurrencyDefault:
    """Raised from 4 to 10 on measured evidence, not preference."""

    def _load(self, document):
        path = paths.settings_file()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(document), encoding="utf-8")
        settings_module.reset_for_tests()
        return settings_module.load()

    def test_an_untouched_value_follows_the_new_default(self):
        loaded, notes = self._load({
            "schema_version": 7,
            "transcription": {"max_concurrent_chunks": 4},
        })
        assert loaded.transcription.max_concurrent_chunks == 10
        assert any("was the old default" in note for note in notes)

    def test_a_chosen_value_survives(self):
        loaded, _notes = self._load({
            "schema_version": 7,
            "transcription": {"max_concurrent_chunks": 6},
        })
        assert loaded.transcription.max_concurrent_chunks == 6

    def test_the_key_is_not_dropped_by_the_migration(self):
        """It briefly lived in _REMOVED_KEYS, which would have deleted it."""
        loaded, _notes = self._load({
            "schema_version": 7,
            "transcription": {"max_concurrent_chunks": 12},
        })
        stored = json.loads(
            paths.settings_file().read_text(encoding="utf-8")
        )
        assert "max_concurrent_chunks" in stored["transcription"]
        assert loaded.transcription.max_concurrent_chunks == 12
