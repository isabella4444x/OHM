"""Vid2Dex-style script entry point for OHM DP3 distillation."""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ohm.distill.dp3.train import main


if __name__ == "__main__":
    main()
