#!/usr/bin/env python3
"""Export the latest policy checkpoints and config from an RL run."""

from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Copy the latest .pt/.onnx checkpoints and config into logs/expert/<motion_name>."
    )
    parser.add_argument("run_dir", type=Path, help="RL run directory under logs/rl (or any absolute path).")
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("logs/experts"),
        help="Expert output root (default: logs/expert).",
    )
    parser.add_argument("--force", action="store_true", help="Replace an existing expert directory.")
    parser.add_argument("--dry-run", action="store_true", help="Print what would be copied without writing files.")
    return parser.parse_args()


def find_config(run_dir: Path) -> Path:
    preferred = run_dir / "ohm_config.yaml"
    if preferred.is_file():
        return preferred

    configs = sorted(
        path
        for pattern in ("*config*.yaml", "*config*.yml")
        for path in run_dir.rglob(pattern)
        if path.is_file()
    )
    if not configs:
        raise FileNotFoundError(f"No YAML config found in {run_dir}")
    return max(configs, key=lambda path: path.stat().st_mtime_ns)


def checkpoint_step(path: Path) -> int:
    numbers = re.findall(r"\d+", path.stem)
    return int(numbers[-1]) if numbers else -1


def latest_checkpoints(run_dir: Path) -> list[Path]:
    by_suffix = {
        suffix: sorted(run_dir.rglob(f"*{suffix}"), key=lambda path: (checkpoint_step(path), path.stat().st_mtime_ns))
        for suffix in (".pt", ".onnx")
    }
    if not any(by_suffix.values()):
        raise FileNotFoundError(f"No .pt or .onnx checkpoint found in {run_dir}")

    # Prefer a matching .pt/.onnx pair from the greatest training step.
    pt_by_stem = {path.stem: path for path in by_suffix[".pt"]}
    onnx_by_stem = {path.stem: path for path in by_suffix[".onnx"]}
    common_stems = pt_by_stem.keys() & onnx_by_stem.keys()
    if common_stems:
        stem = max(common_stems, key=lambda item: (checkpoint_step(Path(item)), item))
        return [pt_by_stem[stem], onnx_by_stem[stem]]

    # Some runs export only one format. In that case, keep the newest of each available format.
    return [paths[-1] for paths in by_suffix.values() if paths]


def config_values(config_text: str, key: str) -> list[str]:
    pattern = re.compile(rf"^\s*{re.escape(key)}:\s*([^#\n]*?)\s*$", re.MULTILINE)
    return [match.strip().strip("'\"") for match in pattern.findall(config_text)]


def expert_name(config_text: str) -> str:
    motion_files = [value for value in config_values(config_text, "motion_file") if value]
    if not motion_files:
        raise ValueError("Config does not contain a non-empty motion_file")

    name = Path(motion_files[0]).stem
    has_contact = any(config_values(config_text, "contact_file"))
    has_random = any(
        value.lower() == "true" for value in config_values(config_text, "randomize_robot_initial_pose")
    )

    if has_contact:
        name += "_w_c"
    if has_random:
        name += "_random"
    return name


def main() -> None:
    args = parse_args()
    run_dir = args.run_dir.expanduser().resolve()
    if not run_dir.is_dir():
        raise NotADirectoryError(run_dir)

    config_path = find_config(run_dir)
    config_text = config_path.read_text(encoding="utf-8")

    checkpoints = latest_checkpoints(run_dir)
    output_dir = args.output_root.expanduser().resolve() / expert_name(config_text)
    sources = [*checkpoints, config_path]

    print(f"Run:    {run_dir}")
    print(f"Export: {output_dir}")
    for source in sources:
        print(f"  {source.name}")

    if args.dry_run:
        return
    if output_dir.exists():
        if not args.force:
            raise FileExistsError(f"{output_dir} already exists; pass --force to replace it")
        shutil.rmtree(output_dir)

    output_dir.mkdir(parents=True)
    for source in sources:
        shutil.copy2(source, output_dir / source.name)


if __name__ == "__main__":
    main()
