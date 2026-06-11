"""Path resolution utilities for package data files."""

from __future__ import annotations

from pathlib import Path

from ohm.rl.utils.module_utils import get_assets_root


def resolve_data_file_path(file_path: str) -> str:
    """
    Resolve a data file path.

    Handles multiple path formats:
    1. S3 paths: "s3://bucket/path/to/file.npz" -> return as-is
    2. Package data paths: "assets/.../file.npz" -> resolved via importlib.resources
    3. Absolute paths: "/path/to/file.npz" -> returned as-is
    4. Relative paths: "./data/file.npz" or "../data/file.npz" -> resolved relative to CWD

    Args:
        file_path: The path to resolve

    Returns:
        The resolved absolute path as a string

    Examples:
        >>> # Package data
        >>> path = resolve_data_file_path("assets/robots/g1/g1_29dof.urdf")
        >>> print(path)
        /path/to/project/assets/robots/g1/g1_29dof.urdf

        >>> # User's custom file (absolute)
        >>> path = resolve_data_file_path("/home/user/my_motions/custom.npz")
        >>> print(path)
        /home/user/my_motions/custom.npz

        >>> # User's custom file (relative)
        >>> path = resolve_data_file_path("./my_data/custom.npz")
        >>> print(path)
        /current/working/dir/my_data/custom.npz
    """
    # 1. If it's an S3 path, return as-is
    if file_path.startswith("s3://"):
        return file_path
    # 2. Resolve repository-level assets.
    if file_path == "assets" or file_path.startswith("assets/"):
        suffix = file_path[len("assets") :].lstrip("/")
        return str(Path(get_assets_root()) / suffix)

    # 3. If it's an absolute path, return as-is
    path_obj = Path(file_path)
    if path_obj.is_absolute():
        return file_path

    # 4. Otherwise, resolve relative path to absolute (relative to CWD)
    resolved = path_obj.resolve()
    return str(resolved)
