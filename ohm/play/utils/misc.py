import os
import subprocess


def get_play_root() -> str:
    """Get the root directory of the ohm.play package."""
    import ohm.play

    return os.path.dirname(ohm.play.__file__)


def resolve_play_path(path: str) -> str:
    """Resolve @ohm.play/ path prefix to absolute path.

    Args:
        path: Path that may contain @ohm.play/ prefix

    Returns:
        Resolved absolute path
    """
    if path.startswith("@ohm.play/"):
        return path.replace("@ohm.play", get_play_root())
    return path


def restore_terminal_settings() -> None:
    """Restore terminal settings to sane defaults.

    This is needed because sshkeyboard.listen_keyboard() puts the terminal
    into raw mode to capture keystrokes directly. This function restores
    the terminal to normal mode before closing the process.
    """
    subprocess.run(["stty", "sane"], check=False)
