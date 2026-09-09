"""Taking over from a running instance, without shooting the wrong process.

`--replace` signals whatever PID the lock file names. Two ways that goes wrong:
it kills something unrelated after PID reuse, or it fails to recognise a live
instance and refuses to take over. The second one shipped: the check compared a
*path* against the lowercase app id, so a checkout directory spelled
`PushToTalk` was declared stale, its PID file deleted, and the service dropped
into a restart loop that could not recover.
"""

from __future__ import annotations

import os
import pytest

from pushtotalk import main


@pytest.fixture
def fake_proc(monkeypatch):
    """Stand in for the /proc entries `_is_our_process` reads.

    A fake Path class rather than a patched method: patching read_bytes on the
    real Path makes its own fallback call itself.
    """
    files: dict[str, bytes] = {}
    links: dict[str, str] = {}
    uids: dict[str, int] = {}

    class FakePath:
        def __init__(self, path):
            self._path = str(path)

        def read_bytes(self):
            try:
                return files[self._path]
            except KeyError:
                raise OSError(f"no such file: {self._path}") from None

    def fake_stat(path, *_a, **_kw):
        key = str(path)
        if key not in uids:
            raise OSError(f"no such process: {key}")
        return os.stat_result((0, 0, 0, 0, uids[key], 0, 0, 0, 0, 0))

    def fake_readlink(path, *_a, **_kw):
        key = str(path)
        if key not in links:
            raise OSError(f"no such link: {key}")
        return links[key]

    monkeypatch.setattr(main.pathlib, "Path", FakePath)
    monkeypatch.setattr(main.os, "stat", fake_stat)
    monkeypatch.setattr(main.os, "readlink", fake_readlink)
    monkeypatch.setattr(main.os, "getuid", lambda: 1000)

    def build(pid: int, cmdline: str, *, uid: int = 1000, exe: str = "python3.14"):
        files[f"/proc/{pid}/cmdline"] = cmdline.replace(" ", "\0").encode()
        links[f"/proc/{pid}/exe"] = f"/usr/bin/{exe}"
        uids[f"/proc/{pid}"] = uid
        return pid

    return build


class TestProcessIdentity:
    def test_a_camelcase_checkout_is_still_recognised(self, fake_proc):
        """The regression: the directory is spelled PushToTalk, not pushtotalk."""
        pid = fake_proc(
            4242,
            "/home/u/PycharmProjects/PushToTalk/.venv/bin/python "
            "/home/u/PycharmProjects/PushToTalk/run.py",
        )
        assert main._is_our_process(pid) is True

    def test_a_camelcase_path_alone_is_enough(self, fake_proc):
        """Isolates the casing: no run.py, no lowercase id anywhere else.

        Without a case-insensitive compare this is the exact shape that got a
        live instance declared stale.
        """
        pid = fake_proc(4250, "/usr/bin/python3 /opt/PushToTalk/service.py")
        assert main._is_our_process(pid) is True

    def test_the_module_form_is_recognised(self, fake_proc):
        pid = fake_proc(4243, "/usr/bin/python3 -m pushtotalk run --replace")
        assert main._is_our_process(pid) is True

    def test_a_console_script_is_recognised(self, fake_proc):
        pid = fake_proc(4244, "/home/u/.local/bin/pushtotalk run")
        assert main._is_our_process(pid) is True

    def test_another_projects_run_py_is_not_ours(self, fake_proc):
        """This machine really does run a second app's run.py.

        Matching on the filename would have made it a SIGTERM target the moment
        a stale PID file happened to name its pid.
        """
        pid = fake_proc(
            4251, "/usr/bin/python3 /home/u/PycharmProjects/AutoTyper/run.py"
        )
        assert main._is_our_process(pid) is False

    def test_an_unrelated_python_process_is_not(self, fake_proc):
        pid = fake_proc(4245, "/usr/bin/python3 /home/u/other/server.py")
        assert main._is_our_process(pid) is False

    def test_a_non_python_process_is_not(self, fake_proc):
        """An editor with a project file open must never be signalled."""
        pid = fake_proc(
            4246, "nvim /home/u/PycharmProjects/PushToTalk/app.py", exe="nvim"
        )
        assert main._is_our_process(pid) is False

    def test_another_users_process_is_not(self, fake_proc):
        pid = fake_proc(4247, "/usr/bin/python3 -m pushtotalk run", uid=999999)
        assert main._is_our_process(pid) is False


class TestReplaceDoesNotDestroyTheRecord:
    def test_an_unconfirmed_pid_keeps_its_lock_file(self, tmp_path, monkeypatch):
        """Deleting it left a live instance with nothing to signal, ever again."""
        lock = tmp_path / "instance.lock"
        lock.write_text("4242")
        monkeypatch.setattr(main.paths, "lock_file", lambda: lock)
        monkeypatch.setattr(main, "acquire_lock", lambda: False)
        monkeypatch.setattr(main, "_running_pid", lambda: 4242)
        monkeypatch.setattr(main, "_is_our_process", lambda pid: False)
        monkeypatch.setattr(main.time, "sleep", lambda _s: None)

        assert main.replace_running(timeout=0.01) is False
        assert lock.exists(), "the live instance's PID file was deleted"
        assert lock.read_text() == "4242"

    def test_nothing_is_signalled_when_identity_is_unconfirmed(
        self, tmp_path, monkeypatch
    ):
        signalled = []
        monkeypatch.setattr(main.paths, "lock_file", lambda: tmp_path / "l")
        (tmp_path / "l").write_text("4242")
        monkeypatch.setattr(main, "acquire_lock", lambda: False)
        monkeypatch.setattr(main, "_running_pid", lambda: 4242)
        monkeypatch.setattr(main, "_is_our_process", lambda pid: False)
        monkeypatch.setattr(main.os, "kill", lambda p, s: signalled.append(p))
        monkeypatch.setattr(main.time, "sleep", lambda _s: None)

        main.replace_running(timeout=0.01)
        assert signalled == []

    def test_a_free_lock_short_circuits(self, monkeypatch):
        """Nothing to take over from, whatever a leftover PID file claims."""
        monkeypatch.setattr(main, "acquire_lock", lambda: True)
        killed = []
        monkeypatch.setattr(main.os, "kill", lambda p, s: killed.append(p))
        assert main.replace_running() is True
        assert killed == []
