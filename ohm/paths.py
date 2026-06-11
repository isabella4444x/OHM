"""Repository resource paths shared across OHM packages."""

from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_ROOT.parent
ASSETS_ROOT = PROJECT_ROOT / "assets"
ROBOT_ASSETS_ROOT = ASSETS_ROOT / "robots"
DATA_ROOT = PROJECT_ROOT / "data"
RETARGET_DATA_ROOT = DATA_ROOT / "retarget_data"
