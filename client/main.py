#!/usr/bin/env python3
"""兼容旧用法：python client/main.py。"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _main():
    from client.app.main import main

    return main()


if __name__ == "__main__":
    sys.exit(_main())
