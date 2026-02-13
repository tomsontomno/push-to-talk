"""
Global hotkey listener using evdev, works on both X11 and Wayland.

Reads keyboard events directly from /dev/input/ devices, bypassing
Wayland's security restrictions that prevent pynput from working.

Requires the user to be in the 'input' group:
    sudo usermod -aG input $USER
"""

import logging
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

# Parse hotkey string like "<ctrl>+<shift>+z" into evdev key codes
_HOTKEY_MAP = {
    "ctrl": {ecodes.KEY_LEFTCTRL, ecodes.KEY_RIGHTCTRL},
    "shift": {ecodes.KEY_LEFTSHIFT, ecodes.KEY_RIGHTSHIFT},
    "alt": {ecodes.KEY_LEFTALT, ecodes.KEY_RIGHTALT},
    "super": {ecodes.KEY_LEFTMETA, ecodes.KEY_RIGHTMETA},
    "meta": {ecodes.KEY_LEFTMETA, ecodes.KEY_RIGHTMETA},
}


def _parse_hotkey(hotkey_str: str) -> tuple[list[set[int]], int]:
    """
    Parse hotkey string like "<ctrl>+<shift>+z" into:
    - list of modifier key sets (any key in the set satisfies the modifier)
    - the trigger key code

    Returns (modifier_sets, trigger_key)
    """
    parts = hotkey_str.lower().replace("<", "").replace(">", "").split("+")
    parts = [p.strip() for p in parts if p.strip()]

    modifiers = []
    trigger_key = None

    for part in parts:
        if part in _HOTKEY_MAP:
            modifiers.append(_HOTKEY_MAP[part])
        else:
            # Regular key — look up evdev keycode
            key_name = f"KEY_{part.upper()}"
            code = getattr(ecodes, key_name, None)
            if code is not None:
                trigger_key = code
            else:
                logger.warning(f"Unknown key: {part}")

    if trigger_key is None:
        raise ValueError(f"No trigger key found in hotkey: {hotkey_str}")

    return modifiers, trigger_key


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

    def start(self) -> None:
        """Start listening for the hotkey in a background thread."""
        config = get_config()
        hotkey_str = config.hotkey

        try:
            self._modifiers, self._trigger_key = _parse_hotkey(hotkey_str)
            logger.info(
                f"Registering global hotkey: {hotkey_str} "
                f"(trigger={ecodes.KEY[self._trigger_key]}, "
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

            # Check if hotkey combo is active
            if key_code == self._trigger_key:
                if self._check_modifiers():
                    logger.info("Hotkey triggered!")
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
