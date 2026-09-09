#!/usr/bin/env python3
"""Launcher kept for the pre-2.0 desktop entry and systemd unit.

The supported entry points are the ``pushtotalk`` console script and
``python -m pushtotalk``; run ``pushtotalk install`` to regenerate the desktop
entry and service to use them. This shim stays so an existing installation
keeps working across the upgrade instead of silently failing to start.
"""

import sys

from pushtotalk.cli import dispatch

if __name__ == "__main__":
    sys.exit(dispatch(sys.argv[1:]))
