#!/usr/bin/env python3
"""Validate and query motion routing in raw or processed OHM multi datasets."""

from __future__ import annotations

import argparse
import io
import json
import re
import tarfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np


_MEMBER_PATTERN = re.compile(
    r"^(trajectory_(?P<index>[0-9]+))(?:/|\.)(?P<field>motion_id|motion_timestep)\.npy$"
)
_ANONYMOUS_MEMBER_PATTERN = re.compile(
    r"^(trajectory_(?P<index>[0-9]+))(?:/|\.)(?P<field>[^/]+)\.(?P<suffix>npy|json)$"
)
_FORBIDDEN_ANONYMOUS_FIELDS = frozenset({"motion_id", "motion_timestep"})
_FORBIDDEN_ANONYMOUS_METADATA = frozenset(
    {
        "motion_id",
        "trajectory_id",
        "source_env_id",
        "episode_index",
        "episode_motion_start_timestep",
        "remaining_motion_length",
        "reference_motion_length",
        "reference_motion_end_timestep",
        "source_key",
        "__key__",
    }
)


def _find_forbidden_source_labels(value: object, path: str = "metadata") -> list[str]:
    found: list[str] = []
    if isinstance(value, dict):
        for key, child in value.items():
            normalized = str(key).lower()
            child_path = f"{path}.{key}"
            if normalized in {"motion_id", "motion_timestep"} or "motion_file" in normalized:
                found.append(child_path)
            found.extend(_find_forbidden_source_labels(child, child_path))
    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            child_path = f"{path}[{index}]"
            if isinstance(child, str) and child in {"motion_id", "motion_timestep"}:
                found.append(child_path)
            found.extend(_find_forbidden_source_labels(child, child_path))
    return found


@dataclass(frozen=True)
class TrajectoryRouting:
    index: int
    key: str
    motion_id: int
    frames: int
    timestep_start: int
    timestep_end: int

    def as_dict(self) -> dict[str, int | str]:
        return {
            "trajectory_index": self.index,
            "trajectory_key": self.key,
            "motion_id": self.motion_id,
            "frames": self.frames,
            "timestep_start": self.timestep_start,
            "timestep_end": self.timestep_end,
        }


@dataclass(frozen=True)
class AnonymousTrajectory:
    index: int
    key: str
    frames: int

    def as_dict(self) -> dict[str, int | str]:
        return {
            "traj_id": self.index,
            "frames": self.frames,
        }


def _tar_path(value: str) -> Path:
    path = Path(value).expanduser()
    if path.is_dir():
        path = path / "data.tar"
    if not path.is_file():
        raise FileNotFoundError(f"Dataset tar not found: {path}")
    return path


def _load_npy(archive: tarfile.TarFile, member: tarfile.TarInfo) -> np.ndarray:
    source = archive.extractfile(member)
    if source is None:
        raise FileNotFoundError(f"Cannot read {member.name}")
    return np.load(io.BytesIO(source.read()), allow_pickle=False)


def _npy_shape(archive: tarfile.TarFile, member: tarfile.TarInfo) -> tuple[int, ...]:
    source = archive.extractfile(member)
    if source is None:
        raise FileNotFoundError(f"Cannot read {member.name}")
    version = np.lib.format.read_magic(source)
    if version == (1, 0):
        shape, _, _ = np.lib.format.read_array_header_1_0(source)
    elif version in {(2, 0), (3, 0)}:
        shape, _, _ = np.lib.format.read_array_header_2_0(source)
    else:
        raise ValueError(f"Unsupported npy version {version} in {member.name}")
    return tuple(int(value) for value in shape)


def _integer_vector(value: np.ndarray, *, name: str, key: str) -> np.ndarray:
    array = np.asarray(value).reshape(-1)
    if array.size == 0:
        raise ValueError(f"{key}: {name} is empty")
    if not np.issubdtype(array.dtype, np.number) or not np.isfinite(array).all():
        raise ValueError(f"{key}: {name} must be finite numeric values")
    rounded = np.rint(array).astype(np.int64)
    if not np.allclose(array, rounded, rtol=0.0, atol=0.0):
        raise ValueError(f"{key}: {name} contains non-integer values")
    return rounded


def load_anonymous_trajectories(path: Path) -> list[AnonymousTrajectory]:
    grouped: dict[int, dict[str, tarfile.TarInfo]] = defaultdict(dict)
    keys: dict[int, str] = {}
    with tarfile.open(path, "r:*") as archive:
        for member in archive.getmembers():
            if not member.isfile():
                continue
            name = member.name.removeprefix("./")
            match = _ANONYMOUS_MEMBER_PATTERN.match(name)
            if match is None:
                continue
            index = int(match.group("index"))
            field = match.group("field")
            if field in _FORBIDDEN_ANONYMOUS_FIELDS:
                raise ValueError(f"{match.group(1)}: forbidden source-routing field {field!r}")
            grouped[index][f"{field}.{match.group('suffix')}"] = member
            keys[index] = match.group(1)

        if not grouped:
            raise FileNotFoundError(f"No trajectory samples found in {path}")

        rows: list[AnonymousTrajectory] = []
        expected_indices = list(range(len(grouped)))
        if sorted(grouped) != expected_indices:
            raise ValueError(
                f"traj_id values must be contiguous from zero, got {sorted(grouped)[:16]}"
            )
        for index in expected_indices:
            members = grouped[index]
            key = keys[index]
            metadata_member = members.get("metadata.json")
            if metadata_member is None:
                raise KeyError(f"{key}: missing metadata.json")
            metadata_source = archive.extractfile(metadata_member)
            if metadata_source is None:
                raise FileNotFoundError(f"Cannot read {metadata_member.name}")
            metadata = json.loads(metadata_source.read().decode("utf-8"))
            forbidden = sorted(_FORBIDDEN_ANONYMOUS_METADATA & set(metadata))
            forbidden.extend(
                name
                for name in metadata
                if "motion_file" in name.lower() or name.lower().endswith("motion_id")
            )
            forbidden.extend(_find_forbidden_source_labels(metadata))
            if forbidden:
                raise ValueError(f"{key}: forbidden source-routing metadata {sorted(set(forbidden))}")
            if int(metadata.get("traj_id", -1)) != index:
                raise ValueError(
                    f"{key}: metadata traj_id={metadata.get('traj_id')!r}, expected {index}"
                )
            arrays = [member for name, member in members.items() if name.endswith(".npy")]
            if not arrays:
                raise ValueError(f"{key}: no array channels")
            lengths = {
                int(_npy_shape(archive, member)[0])
                for member in arrays
            }
            if len(lengths) != 1:
                raise ValueError(f"{key}: inconsistent channel lengths {sorted(lengths)}")
            rows.append(
                AnonymousTrajectory(
                    index=index,
                    key=key,
                    frames=lengths.pop(),
                )
            )
    return rows


def load_routing(path: Path) -> list[TrajectoryRouting]:
    grouped: dict[int, dict[str, tarfile.TarInfo]] = defaultdict(dict)
    keys: dict[int, str] = {}
    with tarfile.open(path, "r:*") as archive:
        for member in archive.getmembers():
            if not member.isfile():
                continue
            name = member.name.removeprefix("./")
            match = _MEMBER_PATTERN.match(name)
            if match is None:
                continue
            index = int(match.group("index"))
            grouped[index][match.group("field")] = member
            keys[index] = name.split("/", 1)[0].split(".", 1)[0]

        if not grouped:
            raise FileNotFoundError(f"No motion_id/motion_timestep channels found in {path}")

        routing: list[TrajectoryRouting] = []
        for index in sorted(grouped):
            members = grouped[index]
            missing = sorted({"motion_id", "motion_timestep"} - set(members))
            key = keys[index]
            if missing:
                raise KeyError(f"{key}: missing routing channels {missing}")
            motion_ids = _integer_vector(
                _load_npy(archive, members["motion_id"]), name="motion_id", key=key
            )
            timesteps = _integer_vector(
                _load_npy(archive, members["motion_timestep"]),
                name="motion_timestep",
                key=key,
            )
            if len(motion_ids) != len(timesteps):
                raise ValueError(
                    f"{key}: motion_id has {len(motion_ids)} frames but "
                    f"motion_timestep has {len(timesteps)}"
                )
            unique_ids = np.unique(motion_ids)
            if len(unique_ids) != 1:
                raise ValueError(
                    f"{key}: one trajectory must have exactly one motion_id, got "
                    f"{unique_ids.tolist()}"
                )
            if len(timesteps) > 1 and not np.all(np.diff(timesteps) == 1):
                raise ValueError(f"{key}: motion_timestep is not contiguous")
            routing.append(
                TrajectoryRouting(
                    index=index,
                    key=key,
                    motion_id=int(unique_ids[0]),
                    frames=len(timesteps),
                    timestep_start=int(timesteps[0]),
                    timestep_end=int(timesteps[-1]),
                )
            )
    return routing


def _motion_length(path: Path) -> int:
    if not path.is_file():
        raise FileNotFoundError(f"Motion file not found: {path}")
    with np.load(path, allow_pickle=False) as motion:
        for key in ("joint_pos", "body_pos_w", "root_pos_w"):
            if key in motion:
                return int(motion[key].shape[0])
        if not motion.files:
            raise ValueError(f"Motion file has no arrays: {path}")
        return int(motion[motion.files[0]].shape[0])


def validate_routing(
    routing: list[TrajectoryRouting],
    motion_files: list[Path],
    contact_files: list[Path],
    *,
    require_all_motions: bool,
) -> tuple[list[int], dict[int, list[TrajectoryRouting]]]:
    by_motion: dict[int, list[TrajectoryRouting]] = defaultdict(list)
    for row in routing:
        by_motion[row.motion_id].append(row)

    if motion_files:
        lengths = [_motion_length(path) for path in motion_files]
        starts = np.cumsum([0, *lengths[:-1]]).astype(np.int64).tolist()
        for row in routing:
            if row.motion_id < 0 or row.motion_id >= len(lengths):
                raise ValueError(
                    f"{row.key}: motion_id={row.motion_id} is outside "
                    f"[0,{len(lengths)})"
                )
            start = starts[row.motion_id]
            end = start + lengths[row.motion_id]
            if row.timestep_start < start or row.timestep_end >= end:
                raise ValueError(
                    f"{row.key}: timesteps [{row.timestep_start},{row.timestep_end}] "
                    f"are outside motion {row.motion_id} range [{start},{end})"
                )
        if require_all_motions:
            missing = sorted(set(range(len(lengths))) - set(by_motion))
            if missing:
                raise ValueError(f"Dataset does not contain trajectories for motion IDs {missing}")
    else:
        lengths = []

    if contact_files:
        if not motion_files:
            raise ValueError("--contact-file requires matching --motion-file entries")
        if len(contact_files) != len(motion_files):
            raise ValueError("Motion and contact file counts must match")
        for motion_id, (contact_path, expected_length) in enumerate(
            zip(contact_files, lengths, strict=True)
        ):
            if not contact_path.is_file():
                raise FileNotFoundError(f"Contact file not found: {contact_path}")
            with np.load(contact_path, allow_pickle=False) as contact:
                if "contact" not in contact:
                    raise KeyError(f"Contact file has no contact array: {contact_path}")
                shape = contact["contact"].shape
                if shape[0] != expected_length or shape[1:] != (15, 2):
                    raise ValueError(
                        f"Motion {motion_id} contact shape must be "
                        f"[{expected_length},15,2], got {shape}"
                    )
    return lengths, by_motion


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate/query per-trajectory motion routing in an OHM multi dataset"
    )
    parser.add_argument("data", help="Raw/processed data.tar or containing directory")
    parser.add_argument("--motion-file", action="append", default=[])
    parser.add_argument("--contact-file", action="append", default=[])
    parser.add_argument("--require-all-motions", action="store_true")
    parser.add_argument(
        "--anonymous",
        action="store_true",
        help="Validate a traj_id-only raw or processed dataset with no source routing labels",
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--resolve-motion-id", type=int)
    selection.add_argument("--trajectory-index", type=int)
    parser.add_argument("--occurrence", type=int, default=0)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    if args.occurrence < 0:
        raise ValueError(f"occurrence must be non-negative, got {args.occurrence}")
    path = _tar_path(args.data)
    if args.anonymous:
        if args.motion_file or args.contact_file or args.require_all_motions:
            raise ValueError("--anonymous does not accept source motion/contact arguments")
        rows = load_anonymous_trajectories(path)
        if args.resolve_motion_id is not None:
            raise ValueError("--resolve-motion-id is unavailable for a traj_id-only dataset")
        if args.trajectory_index is not None:
            selected = next(
                (row for row in rows if row.index == args.trajectory_index), None
            )
            if selected is None:
                raise IndexError(
                    f"traj_id={args.trajectory_index} was not found in {path}"
                )
            print(json.dumps(selected.as_dict(), sort_keys=True))
            return
        if not args.quiet:
            print(
                f"Validated {len(rows)} trajectories / "
                f"{sum(row.frames for row in rows)} frames: {path}"
            )
        return

    routing = load_routing(path)
    lengths, by_motion = validate_routing(
        routing,
        [Path(value).expanduser() for value in args.motion_file],
        [Path(value).expanduser() for value in args.contact_file],
        require_all_motions=args.require_all_motions,
    )

    if args.resolve_motion_id is not None:
        candidates = by_motion.get(args.resolve_motion_id, [])
        if args.occurrence >= len(candidates):
            raise IndexError(
                f"motion_id={args.resolve_motion_id} has {len(candidates)} trajectories; "
                f"occurrence={args.occurrence} is out of range"
            )
        print(candidates[args.occurrence].index)
        return

    if args.trajectory_index is not None:
        selected = next(
            (row for row in routing if row.index == args.trajectory_index), None
        )
        if selected is None:
            raise IndexError(
                f"trajectory_index={args.trajectory_index} was not found in {path}"
            )
        print(json.dumps(selected.as_dict(), sort_keys=True))
        return

    if args.quiet:
        return
    print(f"Validated {len(routing)} trajectories / {sum(row.frames for row in routing)} frames: {path}")
    for motion_id in sorted(by_motion):
        rows = by_motion[motion_id]
        motion_suffix = f" source_frames={lengths[motion_id]}" if lengths else ""
        first_indices = ",".join(str(row.index) for row in rows[:8])
        print(
            f"motion_id={motion_id} trajectories={len(rows)} "
            f"timestep_range=[{min(row.timestep_start for row in rows)},"
            f"{max(row.timestep_end for row in rows)}]{motion_suffix} "
            f"first_indices={first_indices}"
        )


if __name__ == "__main__":
    main()
