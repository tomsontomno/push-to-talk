"""
Global hotkeys read straight from the kernel, so Wayland cannot take them away.

Under a Wayland compositor an ordinary client cannot observe keys pressed while
another window has focus — that restriction is the whole point of the design,
and it is why the usual X11 grab libraries silently do nothing on GNOME. The
one mechanism that still works for a *held* key is reading the evdev character
devices directly, which is what this module does. It requires membership of the
``input`` group and no compositor cooperation whatsoever.

Two independent bindings are supported: one that dictates and one that asks a
question. They share the listener and the device set, so the second binding
costs nothing.

Two long-standing bugs are fixed here. The old listener re-opened every input
device every five seconds and logged one line per device per scan, which by
itself filled the 5 MB log file roughly once a day and pushed real history out
of rotation; scanning now opens only genuinely new devices and logs only
changes. And a key release missed while another application held a grab used to
leave a modifier stuck down forever, silently breaking the hotkey until
restart; modifier state is now re-synchronised from the kernel on every scan.

Design contract:
- {P} ``start()`` is called once with at least one binding; the user can read
  ``/dev/input/event*``.
- {Q} ``on_trigger(action)`` is invoked from the listener thread exactly once
  per matching key press. ``stop()`` ends the thread and closes every device.
  A device disappearing or appearing is handled without interruption.
"""

from __future__ import annotations

import contextlib
import errno
import logging
import re
import select
import subprocess
import threading
import time
from dataclasses import dataclass, field
from collections.abc import Callable

import evdev
from evdev import InputDevice, ecodes

logger = logging.getLogger(__name__)

# How often to look for newly plugged keyboards.
_RESCAN_SECONDS = 5.0

# Modifier names accepted in a hotkey string, mapped to the key codes that
# satisfy them (either side of the keyboard counts).
_MODIFIERS: dict[str, set[int]] = {
    "ctrl": {ecodes.KEY_LEFTCTRL, ecodes.KEY_RIGHTCTRL},
    "shift": {ecodes.KEY_LEFTSHIFT, ecodes.KEY_RIGHTSHIFT},
    "alt": {ecodes.KEY_LEFTALT, ecodes.KEY_RIGHTALT},
    "super": {ecodes.KEY_LEFTMETA, ecodes.KEY_RIGHTMETA},
    "meta": {ecodes.KEY_LEFTMETA, ecodes.KEY_RIGHTMETA},
}

# Keys whose names do not follow the KEY_<NAME> pattern.
_KEY_ALIASES: dict[str, int] = {
    "<": ecodes.KEY_102ND,
    ">": ecodes.KEY_102ND,
    "less": ecodes.KEY_102ND,
    "greater": ecodes.KEY_102ND,
    "102nd": ecodes.KEY_102ND,
    "space": ecodes.KEY_SPACE,
    "enter": ecodes.KEY_ENTER,
    "return": ecodes.KEY_ENTER,
    "escape": ecodes.KEY_ESC,
    "esc": ecodes.KEY_ESC,
    "tab": ecodes.KEY_TAB,
}

# In "auto" mode both of these fire, so a German (ISO) and a US keyboard each
# work without the user having to know which one this build was configured for.
_AUTO_TRIGGERS = {ecodes.KEY_102ND, ecodes.KEY_Z}
_AUTO_DISPLAY = "Ctrl+Shift+< / Ctrl+Shift+Z"


class HotkeyError(RuntimeError):
    """Raised when a hotkey cannot be parsed or no keyboard can be read."""


@dataclass(frozen=True)
class Binding:
    """One resolved hotkey and the action it triggers."""

    action: str
    # Each set is one required modifier; any key in the set satisfies it.
    modifiers: list[set[int]] = field(default_factory=list)
    triggers: set[int] = field(default_factory=set)
    display: str = ""

    def matches(self, key: int, pressed: set[int]) -> bool:
        """True when ``key`` is a trigger and every modifier is held."""
        if key not in self.triggers:
            return False
        return all(pressed & group for group in self.modifiers)


def parse(spec: str, action: str) -> Binding:
    """Parse a hotkey string such as ``"<ctrl>+<shift>+a"``.

    Args:
        spec: The hotkey. ``"auto"`` resolves to Ctrl+Shift plus both the ISO
            ``<`` key and ``Z``, so either physical layout works.
        action: Name reported to the callback when this binding fires.

    Returns:
        The resolved binding.

    Raises:
        HotkeyError: If no usable trigger key could be resolved. The message
            names the offending spec so the setting can be corrected.
    """
    cleaned = spec.strip()
    if cleaned.lower() == "auto":
        return Binding(
            action=action,
            modifiers=[_MODIFIERS["ctrl"], _MODIFIERS["shift"]],
            triggers=set(_AUTO_TRIGGERS),
            display=_AUTO_DISPLAY,
        )

    modifiers: list[set[int]] = []
    triggers: set[int] = set()
    unknown: list[str] = []

    for raw in cleaned.split("+"):
        token = raw.strip()
        if not token:
            continue
        inner = token.lower().strip("<>")
        if inner in _MODIFIERS:
            group = _MODIFIERS[inner]
            if group not in modifiers:
                modifiers.append(group)
            continue
        if token in ("<", ">"):
            triggers.add(_KEY_ALIASES[token])
            continue
        if inner in _KEY_ALIASES:
            triggers.add(_KEY_ALIASES[inner])
            continue
        code = getattr(ecodes, f"KEY_{inner.upper()}", None)
        if isinstance(code, int):
            triggers.add(code)
        else:
            unknown.append(token)

    if unknown:
        logger.warning("Ignoring unknown key(s) in hotkey %r: %s", spec, unknown)
    if not triggers:
        raise HotkeyError(
            f"hotkey {spec!r} has no usable trigger key"
            + (f" (unrecognised: {', '.join(unknown)})" if unknown else "")
        )

    return Binding(
        action=action, modifiers=modifiers, triggers=triggers,
        display=_display_for(modifiers, triggers),
    )


def _display_for(modifiers: list[set[int]], triggers: set[int]) -> str:
    """Render a binding as something a person would recognise."""
    names = []
    for group in modifiers:
        for label, codes in _MODIFIERS.items():
            if codes == group and label != "meta":
                names.append(label.capitalize())
                break
    keys = sorted(_key_label(code) for code in triggers)
    return "+".join([*names, "/".join(keys)])


def _key_label(code: int) -> str:
    """Human-readable label for a key code."""
    if code == ecodes.KEY_102ND:
        return "<"
    name = ecodes.KEY.get(code)
    if isinstance(name, list):
        name = name[0]
    if isinstance(name, str) and name.startswith("KEY_"):
        return name[4:].capitalize()
    return str(code)


def detect_layout() -> str:
    """Best-effort detection of the *physical* keyboard layout.

    evdev reports raw scancodes, so the layout that matters is the physical
    one, not whichever software layout happens to be active. GNOME's first
    configured input source is the most reliable signal for that; ``localectl``
    is the fallback.

    Returns:
        A two-letter layout code, or ``"us"`` when nothing could be determined.
    """
    try:
        result = subprocess.run(
            ["gsettings", "get", "org.gnome.desktop.input-sources", "sources"],
            capture_output=True, text=True, timeout=3,
        )
        if result.returncode == 0:
            matches = re.findall(r"'xkb',\s*'([\w+]+)'", result.stdout)
            if matches:
                return matches[0].split("+")[0].lower()
    except (OSError, subprocess.SubprocessError) as exc:
        logger.debug("gsettings layout probe failed: %s", exc)

    try:
        result = subprocess.run(
            ["localectl", "status"], capture_output=True, text=True, timeout=3
        )
        if result.returncode == 0:
            for line in result.stdout.splitlines():
                if "X11 Layout" in line:
                    return line.split(":", 1)[1].strip().split(",")[0].lower()
    except (OSError, subprocess.SubprocessError) as exc:
        logger.debug("localectl layout probe failed: %s", exc)

    logger.info("Could not detect the keyboard layout; assuming 'us'")
    return "us"


def find_keyboards(paths: set[str] | None = None) -> list[InputDevice]:
    """Open every readable input device that looks like a keyboard.

    A device qualifies when it reports both letter keys and at least one
    modifier, which excludes mice, touchpads and power buttons that also emit
    key events.

    Args:
        paths: Restrict the probe to these device nodes. The periodic rescan
            passes the nodes that have appeared since the last pass, so a
            quiescent system opens nothing at all — opening a device makes the
            kernel run its handlers (jack detection, USB HID wake-ups), which is
            not free.

    Returns:
        Opened devices. Devices that cannot be opened are skipped silently —
        an unreadable battery sensor is not an error worth reporting on every
        scan; the caller reports the case where *nothing* could be opened.
    """
    keyboards: list[InputDevice] = []
    if paths is None:
        try:
            candidates = set(evdev.list_devices())
        except OSError as exc:
            logger.error("Cannot list input devices: %s", exc)
            return keyboards
    else:
        candidates = set(paths)

    for path in sorted(candidates):
        try:
            device = InputDevice(path)
        except (PermissionError, OSError):
            continue
        try:
            keys = device.capabilities(verbose=False).get(ecodes.EV_KEY, ())
            is_keyboard = (
                ecodes.KEY_A in keys
                and ecodes.KEY_Z in keys
                and ecodes.KEY_LEFTSHIFT in keys
            )
        except OSError:
            device.close()
            continue
        if is_keyboard:
            keyboards.append(device)
        else:
            device.close()
    return keyboards


class HotkeyListener:
    """Watches every keyboard for the configured bindings."""

    def __init__(self, on_trigger: Callable[[str], None]) -> None:
        """
        Args:
            on_trigger: Called with a binding's ``action`` when it fires. Runs
                on the listener thread, so it must hand off rather than block.
        """
        self._on_trigger = on_trigger
        self._bindings: list[Binding] = []
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._pressed: set[int] = set()
        self._devices: dict[str, InputDevice] = {}
        # Every node the rescan has already looked at, keyboard or not. Without
        # it, non-keyboards look new on every pass and get reopened forever.
        self._examined: set[str] = set()

    @property
    def bindings(self) -> list[Binding]:
        return list(self._bindings)

    def start(self, bindings: list[Binding]) -> None:
        """Begin listening.

        Args:
            bindings: Resolved bindings. Must not be empty.

        Raises:
            HotkeyError: If ``bindings`` is empty, or no keyboard could be
                opened — the message explains the ``input`` group requirement,
                which is the cause in practice.
        """
        if not bindings:
            raise HotkeyError("no hotkeys configured")
        if self._thread is not None:
            raise HotkeyError("listener is already running")

        self._bindings = list(bindings)
        _warn_on_conflicts(self._bindings)

        devices = find_keyboards()
        if not devices:
            raise HotkeyError(
                "no readable keyboard found. PushToTalk reads key events "
                "directly from /dev/input, which needs membership of the "
                "'input' group:\n"
                "    sudo usermod -aG input $USER\n"
                "then log out and back in."
            )
        self._devices = {device.path: device for device in devices}
        try:
            self._examined = set(evdev.list_devices())
        except OSError as exc:
            logger.debug("Could not record the initial device list: %s", exc)
            self._examined = set(self._devices)

        logger.info(
            "Watching %d keyboard(s): %s",
            len(devices), ", ".join(d.name for d in devices),
        )
        for binding in self._bindings:
            logger.info("Hotkey %-10s %s", binding.action, binding.display)

        self._stop.clear()
        self._thread = threading.Thread(
            target=self._loop, name="ptt-hotkey", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        """Stop listening and close every device. Safe to call twice."""
        self._stop.set()
        thread, self._thread = self._thread, None
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)
            if thread.is_alive():
                logger.warning("Hotkey thread did not stop within 2s")
        for device in self._devices.values():
            try:
                device.close()
            except OSError as exc:
                logger.debug("Error closing %s: %s", device.path, exc)
        self._devices.clear()
        self._pressed.clear()
        logger.info("Hotkey listener stopped")

    # ── internals ────────────────────────────────────────────────────────

    def _loop(self) -> None:
        """Read key events until stopped, rescanning for new keyboards."""
        last_scan = time.monotonic()
        try:
            while not self._stop.is_set():
                now = time.monotonic()
                if now - last_scan >= _RESCAN_SECONDS:
                    last_scan = now
                    self._rescan()

                devices = list(self._devices.values())
                if not devices:
                    if self._stop.wait(timeout=1.0):
                        break
                    continue

                try:
                    ready, _, _ = select.select(devices, [], [], 0.5)
                except (OSError, ValueError):
                    # A device vanished between building the list and select().
                    self._rescan()
                    continue

                for device in ready:
                    self._drain(device)
        except Exception as exc:  # the thread must not die silently
            logger.critical(
                "Hotkey listener stopped unexpectedly: %s. Hotkeys will not "
                "work until PushToTalk is restarted.", exc, exc_info=True,
            )

    def _drain(self, device: InputDevice) -> None:
        """Read all pending events from one device."""
        try:
            for event in device.read():
                if event.type == ecodes.EV_KEY:
                    self._handle(event.code, event.value)
        except BlockingIOError:
            return
        except OSError as exc:
            if exc.errno in (errno.ENODEV, errno.EBADF, errno.EIO):
                logger.info("Keyboard disconnected: %s", device.name)
            else:
                logger.warning("Error reading %s: %s", device.name, exc)
            self._forget(device)

    def _handle(self, code: int, value: int) -> None:
        """Update pressed-key state and fire any binding this completes.

        evdev reports 1 for press, 2 for auto-repeat and 0 for release. Only a
        genuine press fires a binding, so holding the combination down does not
        toggle recording over and over.
        """
        if value == 0:
            self._pressed.discard(code)
            return
        if value == 2:
            self._pressed.add(code)
            return

        self._pressed.add(code)
        for binding in self._bindings:
            if binding.matches(code, self._pressed):
                logger.info(
                    "Hotkey fired: %s (%s)", binding.action, binding.display
                )
                try:
                    self._on_trigger(binding.action)
                except Exception as exc:
                    logger.error(
                        "Hotkey handler for %r failed: %s",
                        binding.action, exc, exc_info=True,
                    )
                return

    def _rescan(self) -> None:
        """Pick up new keyboards, drop dead ones, resynchronise modifiers.

        Only genuinely new devices are opened and only changes are logged, so a
        long-running session does not fill the log with identical scan results.
        """
        try:
            current = set(evdev.list_devices())
        except OSError as exc:
            logger.debug("Device scan failed: %s", exc)
            return

        for path in list(self._devices):
            if path not in current:
                self._forget(self._devices[path])

        # Compare against every node already examined, not just the keyboards
        # being watched. A mouse or a video-bus node is not a keyboard and never
        # enters self._devices, so comparing against that set alone left it
        # permanently "new" — and the rescan reopened all of them every 5s.
        self._examined &= current
        new_paths = current - self._examined
        if new_paths:
            self._examined |= new_paths
            for device in find_keyboards(paths=new_paths):
                if device.path not in self._devices:
                    self._devices[device.path] = device
                    logger.info(
                        "Keyboard connected: %s (%s)", device.name, device.path
                    )
                else:
                    device.close()

        self._resync_modifiers()

    def _resync_modifiers(self) -> None:
        """Rebuild pressed-modifier state from what the kernel actually reports.

        A release that arrives while another client holds an exclusive grab is
        never delivered here, which used to leave a modifier latched down and
        the hotkey permanently dead. Asking the devices what is really held
        repairs that within one scan interval.
        """
        actual: set[int] = set()
        for device in list(self._devices.values()):
            try:
                actual.update(device.active_keys())
            except OSError:
                continue

        tracked_modifiers = {code for group in _MODIFIERS.values() for code in group}
        stale = (self._pressed & tracked_modifiers) - actual
        if stale:
            logger.info(
                "Clearing %d modifier key(s) that were never released: %s",
                len(stale), ", ".join(_key_label(code) for code in sorted(stale)),
            )
            self._pressed -= stale

    def _forget(self, device: InputDevice) -> None:
        """Remove a device from the watch set and close it.

        A close that fails on an already-unplugged device is expected and
        carries no information worth logging — the descriptor is gone either
        way, which is the outcome this method exists to guarantee.
        """
        self._devices.pop(device.path, None)
        with contextlib.suppress(OSError):
            device.close()


def _warn_on_conflicts(bindings: list[Binding]) -> None:
    """Log a warning when two bindings would fire on the same key press.

    Only the first match fires, so a clash silently disables the later action —
    worth saying out loud rather than leaving the user to discover it.
    """
    for i, first in enumerate(bindings):
        for second in bindings[i + 1:]:
            if first.triggers & second.triggers and first.modifiers == second.modifiers:
                logger.warning(
                    "Hotkeys %r and %r overlap (%s); only %r will fire.",
                    first.action, second.action, first.display, first.action,
                )
