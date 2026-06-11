from ohm.paths import ASSETS_ROOT


def get_assets_root() -> str:
    """Return the repository-level assets directory."""
    return str(ASSETS_ROOT)
