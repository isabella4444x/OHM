from ohm.paths import ASSETS_ROOT


def get_assets_root() -> str:
    """Return the repository-level assets directory."""
    return str(ASSETS_ROOT)


def get_asset_root() -> str:
    """Backward-compatible alias for older RL simulator code."""
    return get_assets_root()
