#!/usr/bin/env python3
"""
PushToTalk: voice-to-clipboard using Google Chirp 3.

Entry point. Sets up logging, loads config, initializes the application,
and starts the GTK main loop.
"""

import logging
import os
import signal
import sys
import traceback
from pathlib import Path

# Force X11 (XWayland) backend for reliable overlay window management.
# Wayland compositors don't reliably support always-on-top, skip-taskbar,
# and NOTIFICATION type hints that the overlay requires.
# Must be set before GTK is imported.
os.environ.setdefault("GDK_BACKEND", "x11")

import gi

gi.require_version("Gtk", "3.0")

from gi.repository import GLib, Gtk  # noqa: E402

# Set program identity so GNOME doesn't show "run.py" in the dock
GLib.set_prgname("pushtotalk")
GLib.set_application_name("PushToTalk")


def setup_logging() -> None:
    """Configure logging to both console and file."""
    log_dir = Path.home() / ".pushtotalk"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "pushtotalk.log"

    # Root logger
    root = logging.getLogger()
    root.setLevel(logging.DEBUG)

    # Console handler (INFO level)
    console = logging.StreamHandler(sys.stdout)
    console.setLevel(logging.DEBUG)
    console.setFormatter(
        logging.Formatter(
            "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            datefmt="%H:%M:%S",
        )
    )
    root.addHandler(console)

    # Flush stdout after each log (critical for systemd journal capture)
    sys.stdout.reconfigure(line_buffering=True)

    # File handler (DEBUG level, rotating)
    try:
        from logging.handlers import RotatingFileHandler

        file_handler = RotatingFileHandler(
            log_file, maxBytes=5 * 1024 * 1024, backupCount=3
        )
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(
            logging.Formatter(
                "%(asctime)s [%(levelname)-8s] %(name)s:%(lineno)d: %(message)s"
            )
        )
        root.addHandler(file_handler)
    except Exception as e:
        logging.warning(f"Could not set up file logging: {e}")


def main() -> int:
    """Application entry point."""
    setup_logging()
    logger = logging.getLogger("pushtotalk")

    logger.info("=" * 60)
    logger.info("PushToTalk starting...")
    logger.info("=" * 60)

    # Load config
    from .config import load_config

    try:
        config = load_config()
        errors = config.validate()
        if errors:
            for err in errors:
                logger.error(f"  - {err}")
            logger.error(
                "\nPlease create a .env file based on .env.example\n"
                "See README.md for setup instructions."
            )
            return 1

        logger.info(f"Project: {config.google_cloud_project}")
        logger.info(f"Region: {config.region}")
        logger.info(f"Speed: {config.speed}x")
        logger.info(f"Hotkey: {config.hotkey}")
        logger.info(f"Languages: {config.language_codes}")
        logger.info(f"Recordings: {config.recordings_dir}")

    except Exception as e:
        logger.error(f"Failed to load config: {e}", exc_info=True)
        return 1

    # Create and initialize the app
    logger.info("Creating App instance...")
    from .app import App

    app = App()

    logger.info("Calling app.initialize()...")
    try:
        app.initialize()
    except Exception as e:
        logger.error(f"Failed to initialize: {e}", exc_info=True)
        return 1

    # Handle SIGINT/SIGTERM gracefully
    def signal_handler(sig, frame):
        logger.info(f"Signal {sig} received, shutting down...")
        GLib.idle_add(app.shutdown)

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    # Also handle SIGINT via GLib for better GTK integration
    GLib.unix_signal_add(GLib.PRIORITY_HIGH, signal.SIGINT, app.shutdown)

    logger.info("PushToTalk is running. Press the hotkey to start recording.")
    logger.info(f"Hotkey: {config.hotkey}")

    # Run GTK main loop
    try:
        Gtk.main()
    except KeyboardInterrupt:
        logger.info("KeyboardInterrupt, shutting down...")
        app.shutdown()

    logger.info("PushToTalk exited.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
