"""Allow execution via `python -m ttftstat`."""

from __future__ import annotations

import sys

from ttftstat.cli import main

if __name__ == "__main__":
    sys.exit(main())
