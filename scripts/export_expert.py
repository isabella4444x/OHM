#!/usr/bin/env python3
"""Export the latest policy checkpoints and config from one RL run or a tree of runs."""

from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path
from collections import Counter
import os


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Copy the latest .pt/.onnx checkpoints and config into logs/experts/<expert_name>."
    )
    parser.add_argument("run_dir", type=Path, help="A single RL run or a parent directory containing multiple runs.")
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("logs/experts"),
        help="Expert output root (default: logs/experts).",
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
        suffix: sorted((path for path in run_dir.rglob(f"*{suffix}") if path.is_file()), key=lambda path: (checkpoint_step(path), path.stat().st_mtime_ns))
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


def expert_name(config_text: str, run_dir: Path | None = None) -> str:
    # Multi-sequence policies represent an entire object/task collection, not
    # the first motion listed in their config. Keep that collection's run name.
    if run_dir is not None:
        match = re.search(r"g1_29dof_wbt_(.+?_multi_\d+seq)(?=_|-|$)", run_dir.name)
        if match:
            return match.group(1)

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


def discover_runs(root: Path, output_root: Path) -> list[Path]:
    """Stop at run boundaries so configs/checkpoints never span sibling runs."""
    runs = []
    for directory, children, files in os.walk(root):
        current = Path(directory)
        children[:] = sorted(
            name for name in children
            if not name.startswith(".") and (current / name).resolve() != output_root
        )
        if "ohm_config.yaml" in files or any(
            Path(name).suffix in (".pt", ".onnx") for name in files
        ):
            runs.append(current)
            children[:] = []
    return runs


def main() -> None:
    args = parse_args()
    root = args.run_dir.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    if not root.is_dir():
        raise NotADirectoryError(root)
    if root == output_root or output_root in root.parents:
        raise ValueError("Input directory must not be inside the expert output root")

    runs = discover_runs(root, output_root)
    if not runs:
        raise FileNotFoundError(f"No RL runs found in {root}")

    plans = []
    skipped = 0
    for run_dir in runs:
        try:
            config_path = find_config(run_dir)
            name = expert_name(config_path.read_text(encoding="utf-8"), run_dir)
            checkpoints = latest_checkpoints(run_dir)
            plans.append((run_dir, name, [*checkpoints, config_path]))
        except (OSError, ValueError) as exc:
            print(f"SKIP {run_dir}: {exc}")
            skipped += 1

    # Preserve the old motion-based name unless multiple runs would overwrite it.
    counts = Counter(name for _, name, _ in plans)
    destinations = set()
    resolved_plans = []
    for run_dir, name, sources in plans:
        if counts[name] > 1:
            name += "__" + "__".join(run_dir.relative_to(root).parts)
        output_dir = output_root / name
        if output_dir in destinations:
            raise ValueError(f"Ambiguous expert output name: {output_dir}")
        if output_dir == run_dir or output_dir in run_dir.parents or run_dir in output_dir.parents:
            raise ValueError(f"Expert destination overlaps its source run: {output_dir}")
        destinations.add(output_dir)
        resolved_plans.append((run_dir, output_dir, sources))

    exported = 0
    for run_dir, output_dir, sources in resolved_plans:
        print(f"Run:    {run_dir}")
        print(f"Export: {output_dir}")
        for source in sources:
            print(f"  {source.relative_to(run_dir)}")
        if output_dir.exists() and not args.force:
            print("  SKIP: destination exists; pass --force to replace it")
            skipped += 1
            continue
        if not args.dry_run:
            if output_dir.exists():
                shutil.rmtree(output_dir)
            output_dir.mkdir(parents=True)
            for source in sources:
                shutil.copy2(source, output_dir / source.name)
        exported += 1

    action = "Would export" if args.dry_run else "Exported"
    print(f"{action} {exported}/{len(runs)} runs; skipped {skipped}.")
    if not plans:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
