#!/usr/bin/env python3
"""Precompute object and per-link robot point-cloud templates from mesh/URDF assets."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import trimesh

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ohm.distill.dp3.pointcloud_utils import (  # noqa: E402
    _load_robot_templates,
    farthest_point_sample,
)


def _load_mesh(path: Path) -> trimesh.Trimesh:
    loaded = trimesh.load(path, force="mesh", process=False)
    if isinstance(loaded, trimesh.Scene):
        meshes = [geometry for geometry in loaded.geometry.values() if isinstance(geometry, trimesh.Trimesh)]
        if not meshes:
            raise ValueError(f"No mesh geometry found in {path}")
        return trimesh.util.concatenate(meshes)
    if not isinstance(loaded, trimesh.Trimesh):
        raise ValueError(f"Unsupported mesh type for {path}: {type(loaded)}")
    return loaded


def _sample_mesh(path: Path, count: int, seed: int) -> np.ndarray:
    mesh = _load_mesh(path)
    if mesh.is_empty:
        raise ValueError(f"Mesh is empty: {path}")
    np.random.seed(seed)
    if mesh.area > 1.0e-8:
        oversample_count = max(count * 4, count)
        points, _ = trimesh.sample.sample_surface(mesh, oversample_count)
    elif len(mesh.vertices):
        points = np.asarray(mesh.vertices, dtype=np.float32)
    else:
        raise ValueError(f"Mesh has no sampleable surface or vertices: {path}")
    return farthest_point_sample(np.asarray(points, dtype=np.float32), count)


def _sample_object_urdf(path: Path, count: int, seed: int) -> np.ndarray:
    np.random.seed(seed)
    link_templates = _load_robot_templates(path, sample_count_per_visual=count)
    if not link_templates:
        raise ValueError(f"No visual geometry found in object URDF: {path}")
    points = np.concatenate(list(link_templates.values()), axis=0)
    return farthest_point_sample(points, count)


def convert_object(input_path: Path, output_path: Path, count: int, seed: int) -> None:
    if input_path.suffix.lower() == ".urdf":
        points = _sample_object_urdf(input_path, count, seed)
    else:
        points = _sample_mesh(input_path, count, seed)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, points=points.astype(np.float32))
    metadata = {
        "format": "ohm.object_pointcloud.v1",
        "source": str(input_path.resolve()),
        "point_count": int(len(points)),
        "coordinate_frame": "object_local",
        "seed": seed,
    }
    output_path.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"[INFO] Object point cloud: {output_path} ({len(points)} points)")


def convert_robot(input_path: Path, output_path: Path, points_per_link: int, seed: int) -> None:
    if input_path.suffix.lower() != ".urdf":
        raise ValueError("Robot conversion currently expects a URDF with per-link visual geometry.")
    np.random.seed(seed)
    raw_templates = _load_robot_templates(
        input_path,
        sample_count_per_visual=points_per_link,
    )
    if not raw_templates:
        raise ValueError(f"No visual link geometry found in robot URDF: {input_path}")
    sampled = {
        link_name: farthest_point_sample(points, points_per_link)
        for link_name, points in raw_templates.items()
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, **sampled)
    metadata = {
        "format": "ohm.robot_link_pointcloud.v1",
        "source": str(input_path.resolve()),
        "link_count": len(sampled),
        "points_per_link": points_per_link,
        "coordinate_frame": "link_local",
        "seed": seed,
        "links": {name: int(len(points)) for name, points in sampled.items()},
    }
    output_path.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(
        f"[INFO] Robot link point clouds: {output_path} "
        f"({len(sampled)} links, {points_per_link} points/link)"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--object-input", type=Path, default=None, help="Object mesh or URDF.")
    parser.add_argument("--object-output", type=Path, default=None, help="Output object .npz with key 'points'.")
    parser.add_argument("--object-points", type=int, default=16384)
    parser.add_argument("--robot-urdf", type=Path, default=None)
    parser.add_argument("--robot-output", type=Path, default=None, help="Output robot .npz keyed by link name.")
    parser.add_argument("--robot-points-per-link", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def _require_writable_output(path: Path, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(f"Output exists; pass --overwrite to replace it: {path}")


def main() -> None:
    args = parse_args()
    if args.object_input is None and args.robot_urdf is None:
        raise SystemExit("Pass --object-input and/or --robot-urdf.")

    if args.object_input is not None:
        object_input = args.object_input.expanduser().resolve()
        if not object_input.is_file():
            raise FileNotFoundError(object_input)
        object_output = (
            args.object_output.expanduser()
            if args.object_output is not None
            else object_input.with_name(f"{object_input.stem}_pc.npz")
        )
        _require_writable_output(object_output, args.overwrite)
        convert_object(object_input, object_output, args.object_points, args.seed)

    if args.robot_urdf is not None:
        robot_input = args.robot_urdf.expanduser().resolve()
        if not robot_input.is_file():
            raise FileNotFoundError(robot_input)
        robot_output = (
            args.robot_output.expanduser()
            if args.robot_output is not None
            else robot_input.parent / "pointclouds" / f"{robot_input.stem}_links_pc.npz"
        )
        _require_writable_output(robot_output, args.overwrite)
        convert_robot(robot_input, robot_output, args.robot_points_per_link, args.seed)


if __name__ == "__main__":
    main()
