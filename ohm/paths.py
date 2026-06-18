"""Repository resource paths shared across OHM packages."""

from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_ROOT.parent
ASSETS_ROOT = PROJECT_ROOT / "assets"
ROBOT_ASSETS_ROOT = ASSETS_ROOT / "robots"
DATA_ROOT = PROJECT_ROOT / "data"
RETARGETING_ROOT = DATA_ROOT / "retargeting"
RETARGETING_DEMO_DATA_ROOT = RETARGETING_ROOT / "demo_data"
RETARGETING_DEMO_RESULTS_ROOT = RETARGETING_ROOT / "demo_results"
RETARGETING_CONVERTED_RES_ROOT = RETARGETING_ROOT / "converted_res"
COLLECT_DATA_ROOT = DATA_ROOT / "collect"
COLLECT_RAW_ROOT = COLLECT_DATA_ROOT / "raw"
COLLECT_PROCESSED_ROOT = COLLECT_DATA_ROOT / "processed"
LOGS_ROOT = PROJECT_ROOT / "logs"
RL_LOGS_ROOT = LOGS_ROOT / "rl"
DISTILL_LOGS_ROOT = LOGS_ROOT / "distill"
DATASETS_ROOT = PROJECT_ROOT / "datasets"

# Backward-compatible name used by older retarget scripts.
RETARGET_DATA_ROOT = DATA_ROOT / "retarget_data"
