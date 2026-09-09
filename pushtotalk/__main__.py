"""Entry point for ``python -m pushtotalk``."""

import sys

from .cli import dispatch

sys.exit(dispatch(sys.argv[1:]))
