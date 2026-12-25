"""Allow running the project with: python -m ar_wordsearch ..."""

import sys
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent

if str(PACKAGE_DIR) not in sys.path:
    sys.path.insert(0, str(PACKAGE_DIR))

from main import main


if __name__ == "__main__":
    main()
