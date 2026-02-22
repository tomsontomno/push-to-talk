"""
Global hotkey listener using evdev, works on both X11 and Wayland.

Reads keyboard events directly from /dev/input/ devices, bypassing
Wayland's security restrictions that prevent pynput from working.

Requires the user to be in the 'input' group:
    sudo usermod -aG input $USER
"""

import logging
import subprocess
import threading
from pathlib import Path
from typing import Callable, Optional, Set

import evdev
from evdev import InputDevice, categorize, ecodes

from .config import get_config

logger = logging.getLogger(__name__)

# Key code mapping for modifier keys
_MODIFIER_KEYS = {
    ecodes.KEY_LEFTCTRL, ecodes.KEY_RIGHTCTRL,
    ecodes.KEY_LEFTSHIFT, ecodes.KEY_RIGHTSHIFT,
    ecodes.KEY_LEFTALT, ecodes.KEY_RIGHTALT,
    ecodes.KEY_LEFTMETA, ecodes.KEY_RIGHTMETA,
}

# Parse hotkey string like "<ctrl>+<shift>+<" into evdev key codes
_HOTKEY_MAP = {
    "ctrl": {ecodes.KEY_LEFTCTRL, ecodes.KEY_RIGHTCTRL},
    "shift": {ecodes.KEY_LEFTSHIFT, ecodes.KEY_RIGHTSHIFT},
    "alt": {ecodes.KEY_LEFTALT, ecodes.KEY_RIGHTALT},
    "super": {ecodes.KEY_LEFTMETA, ecodes.KEY_RIGHTMETA},
    "meta": {ecodes.KEY_LEFTMETA, ecodes.KEY_RIGHTMETA},
}

# Alias map for special keys that don't follow the KEY_{NAME} pattern
_KEY_ALIAS_MAP = {
    "<": ecodes.KEY_102ND,
    ">": ecodes.KEY_102ND,
    "less": ecodes.KEY_102ND,
    "greater": ecodes.KEY_102ND,
    "102nd": ecodes.KEY_102ND,
}

# Hotkey presets per layout family
_HOTKEY_GERMAN = "<ctrl>+<shift>+<"   # ISO key (KEY_102ND)
_HOTKEY_ENGLISH = "<ctrl>+<shift>+z"  # Z key

# Both trigger keys for auto mode
_AUTO_TRIGGER_KEYS = {ecodes.KEY_102ND, ecodes.KEY_Z}

# Layouts that use the ISO < key
_ISO_LAYOUTS = {"de", "at", "ch"}


def _detect_keyboard_layout() -> str:
    """
    Detect the physical keyboard layout.

    Since evdev reads raw scancodes, we need the *physical* layout,
    not the currently active software layout. Priority:
    1. GNOME gsettings (first layout = physical keyboard)
    2. localectl X11 Layout
    3. setxkbmap -query (unreliable on Wayland/Xwayland)
    """
    # 1. GNOME gsettings — most reliable on GNOME/Wayland
    #    First entry in input-sources = primary/physical layout
    try:
        result = subprocess.run(
            ["gsettings", "get", "org.gnome.desktop.input-sources", "sources"],
            capture_output=True, text=True, timeout=3,
        )
        if result.returncode == 0 and result.stdout.strip():
            # Output like: [('xkb', 'de'), ('xkb', 'us')]
            import re
            matches = re.findall(r"'xkb',\s*'(\w+)'", result.stdout)
            if matches:
                layout = matches[0].lower()
                logger.info(f"gsettings primary layout: {layout}")
                return layout
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass

    # 2. localectl X11 Layout
    try:
        result = subprocess.run(
            ["localectl", "status"],
            capture_output=True, text=True, timeout=3,
        )
        if result.returncode == 0:
            for line in result.stdout.splitlines():
                if "X11 Layout" in line:
                    layout = line.split(":", 1)[1].strip().split(",")[0]
                    logger.info(f"localectl X11 layout: {layout}")
                    return layout.lower()
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass

    # 3. setxkbmap — fallback, unreliable on Wayland
    try:
        result = subprocess.run(
            ["setxkbmap", "-query"],
            capture_output=True, text=True, timeout=3,
        )
        if result.returncode == 0:
            for line in result.stdout.splitlines():
                if line.strip().startswith("layout:"):
                    layout = line.split(":", 1)[1].strip().split(",")[0]
                    logger.info(f"setxkbmap layout: {layout}")
                    return layout.lower()
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass

    logger.warning("Could not detect keyboard layout, defaulting to 'us'")
    return "us"


def _resolve_hotkey(hotkey_str: str) -> tuple[list[set[int]], set[int], str]:
    """
    Resolve hotkey config into (modifiers, trigger_keys, display_string).

    For 'auto': registers BOTH KEY_102ND (German <) and KEY_Z (English Z)
    so either physical keyboard works without switching.

    For explicit hotkey strings: parses normally.
    """
    if hotkey_str.strip().lower() != "auto":
        modifiers, trigger_keys = _parse_hotkey(hotkey_str)
        return modifiers, trigger_keys, hotkey_str

    # Auto mode: use Ctrl+Shift as modifiers, both < and Z as triggers
    modifiers = [
        _HOTKEY_MAP["ctrl"],   # {KEY_LEFTCTRL, KEY_RIGHTCTRL}
        _HOTKEY_MAP["shift"],  # {KEY_LEFTSHIFT, KEY_RIGHTSHIFT}
    ]
    trigger_keys = _AUTO_TRIGGER_KEYS.copy()
    display = "<ctrl>+<shift>+z / <"
    logger.info(
        f"Auto mode → listening for both triggers: "
        f"{', '.join(ecodes.KEY[k] for k in trigger_keys)}"
    )
    return modifiers, trigger_keys, display


def _parse_hotkey(hotkey_str: str) -> tuple[list[set[int]], set[int]]:
    """
    Parse hotkey string like "<ctrl>+<shift>+<" into:
    - list of modifier key sets (any key in the set satisfies the modifier)
    - set of trigger key codes (any one of them fires the hotkey)

    Returns (modifier_sets, trigger_keys)
    """
    # Split on '+' but preserve angle-bracket tokens as-is
    # e.g. "<ctrl>+<shift>+<" -> ["<ctrl>", "<shift>", "<"]
    raw_parts = hotkey_str.split("+")
    parts = []
    for raw in raw_parts:
        stripped = raw.strip()
        if not stripped:
            continue
        # Check if this is a modifier in angle brackets like <ctrl>
        inner = stripped.lower().strip("<>")
        if inner and inner in _HOTKEY_MAP:
            parts.append(("modifier", inner))
        elif stripped in ("<", ">"):
            # Literal < or > character — the ISO key
            parts.append(("trigger", stripped))
        else:
            # Regular key name, strip any remaining angle brackets
            clean = stripped.lower().strip("<>")
            if clean:
                parts.append(("trigger", clean))

    modifiers = []
    trigger_keys: set[int] = set()

    for kind, part in parts:
        if kind == "modifier":
            modifiers.append(_HOTKEY_MAP[part])
        else:
            # Check alias map first (for special keys like <, >, 102nd)
            if part in _KEY_ALIAS_MAP:
                trigger_keys.add(_KEY_ALIAS_MAP[part])
            else:
                # Regular key — look up evdev keycode
                key_name = f"KEY_{part.upper()}"
                code = getattr(ecodes, key_name, None)
                if code is not None:
                    trigger_keys.add(code)
                else:
                    logger.warning(f"Unknown key: {part}")

    if not trigger_keys:
        raise ValueError(f"No trigger key found in hotkey: {hotkey_str}")

    return modifiers, trigger_keys


def _find_keyboards() -> list[InputDevice]:
    """Find all keyboard input devices."""
    keyboards = []
    for path in sorted(Path("/dev/input/").glob("event*")):
        try:
            device = InputDevice(str(path))
            caps = device.capabilities(verbose=False)
            # Check if device has EV_KEY capability with common keyboard keys
            if ecodes.EV_KEY in caps:
                keys = caps[ecodes.EV_KEY]
                # Must have at least basic letter keys to be a keyboard
                if ecodes.KEY_A in keys and ecodes.KEY_Z in keys:
                    keyboards.append(device)
                    logger.debug(f"Found keyboard: {device.name} at {device.path}")
                else:
                    device.close()
            else:
                device.close()
        except (PermissionError, OSError) as e:
            logger.debug(f"Cannot access {path}: {e}")

    return keyboards


class HotkeyListener:
    """
    Global hotkey listener using evdev.

    Monitors /dev/input devices for keyboard events and triggers
    callback when the configured hotkey combination is pressed.
    """

    def __init__(self, on_trigger: Callable[[], None]):
        self._on_trigger = on_trigger
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._pressed_keys: Set[int] = set()
        self._modifiers: list[set[int]] = []
        self._trigger_keys: Set[int] = set()

    def start(self) -> None:
        """Start listening for the hotkey in a background thread."""
        config = get_config()

        try:
            self._modifiers, self._trigger_keys, display = _resolve_hotkey(
                config.hotkey
            )
            # Store resolved display string so the UI can show it
            config.hotkey = display
            logger.info(
                f"Registering global hotkey: {display} "
                f"(triggers={[ecodes.KEY[k] for k in self._trigger_keys]}, "
                f"{len(self._modifiers)} modifiers)"
            )
        except ValueError as e:
            logger.error(f"Invalid hotkey: {e}")
            return

        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._listen_loop,
            daemon=True,
            name="hotkey-evdev",
        )
        self._thread.start()
        logger.info("Hotkey listener started (evdev)")

    def stop(self) -> None:
        """Stop the hotkey listener."""
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        logger.info("Hotkey listener stopped")

    def _listen_loop(self) -> None:
        """Main loop: read events from all keyboards."""
        keyboards = _find_keyboards()

        if not keyboards:
            logger.error(
                "No keyboard devices found! "
                "Make sure you are in the 'input' group: "
                "sudo usermod -aG input $USER"
            )
            return

        logger.info(
            f"Monitoring {len(keyboards)} keyboard(s): "
            + ", ".join(kb.name for kb in keyboards)
        )

        try:
            while not self._stop_event.is_set():
                # Use select with timeout for clean shutdown
                import select
                r, _, _ = select.select(keyboards, [], [], 0.5)

                for device in r:
                    try:
                        for event in device.read():
                            if event.type == ecodes.EV_KEY:
                                self._handle_key_event(event)
                    except OSError:
                        # Device disconnected
                        logger.warning(f"Device disconnected: {device.name}")
                        keyboards.remove(device)

        except Exception as e:
            logger.error(f"Hotkey listener error: {e}", exc_info=True)
        finally:
            for kb in keyboards:
                try:
                    kb.close()
                except Exception:
                    pass

    def _handle_key_event(self, event) -> None:
        """Process a key event, check if hotkey combination is pressed."""
        key_code = event.code

        if event.value == 1:  # Key press
            self._pressed_keys.add(key_code)

            # Check if hotkey combo is active (any trigger key works)
            if key_code in self._trigger_keys:
                if self._check_modifiers():
                    logger.info(f"Hotkey triggered! (key={ecodes.KEY[key_code]})")
                    self._on_trigger()

        elif event.value == 0:  # Key release
            self._pressed_keys.discard(key_code)

    def _check_modifiers(self) -> bool:
        """Check if all required modifier keys are currently pressed."""
        for modifier_set in self._modifiers:
            # At least one key from this modifier group must be pressed
            if not self._pressed_keys.intersection(modifier_set):
                return False
        return True
