"""Portable raw rollout format shared by OHM and ohm expert evaluators."""

from __future__ import annotations

import json
import io
import os
import tarfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import numpy as np


@dataclass
class RawRolloutEpisode:
    """One expert rollout containing aligned, named time-series channels."""

    channels: dict[str, np.ndarray]
    metadata: dict[str, object] = field(default_factory=dict)

    def validate(self) -> None:
        if not self.channels:
            raise ValueError("A raw rollout episode must contain at least one channel")
        lengths = {value.shape[0] for value in self.channels.values()}
        if len(lengths) != 1:
            shapes = {name: list(value.shape) for name, value in self.channels.items()}
            raise ValueError(f"Raw rollout channels have inconsistent lengths: {shapes}")

    def save(self, path: str | Path) -> Path:
        self.validate()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {name: np.asarray(value) for name, value in self.channels.items()}
        arrays["_metadata_json"] = np.asarray(json.dumps(self.metadata))
        np.savez_compressed(path, **arrays)
        return path

    @classmethod
    def load(cls, path: str | Path) -> "RawRolloutEpisode":
        with np.load(path, allow_pickle=False) as data:
            channels = {name: data[name] for name in data.files if name != "_metadata_json"}
            metadata = json.loads(str(data["_metadata_json"])) if "_metadata_json" in data else {}
        episode = cls(channels=channels, metadata=metadata)
        episode.validate()
        return episode


@dataclass
class ProcessedDistillEpisode:
    """Compact model-ready observation, condition, and expert action episode."""

    observation: np.ndarray
    condition: np.ndarray
    action: np.ndarray
    metadata: dict[str, object] = field(default_factory=dict)

    def validate(self) -> None:
        lengths = {value.shape[0] for value in (self.observation, self.condition, self.action)}
        if len(lengths) != 1:
            raise ValueError(f"Processed episode fields have inconsistent lengths: {lengths}")

    def save(self, path: str | Path) -> Path:
        self.validate()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            observation=self.observation.astype(np.float32),
            condition=self.condition.astype(np.float32),
            action=self.action.astype(np.float32),
            metadata=np.asarray(json.dumps(self.metadata)),
        )
        return path

    @classmethod
    def load(cls, path: str | Path) -> "ProcessedDistillEpisode":
        with np.load(path, allow_pickle=False) as data:
            episode = cls(
                observation=data["observation"],
                condition=data["condition"],
                action=data["action"],
                metadata=json.loads(str(data["metadata"])),
            )
        episode.validate()
        return episode


class RolloutTarWriter:
    """Atomically write multiple rollout episodes into one uncompressed data.tar."""

    def __init__(self, output_dir: str | Path, *, traj_id_only: bool = False):
        self.output_dir = Path(output_dir)
        self.traj_id_only = bool(traj_id_only)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.tar_path = self.output_dir / "data.tar"
        self.incomplete_tar_path = self.output_dir / "data.tar.incomplete"
        self.tar_path.unlink(missing_ok=True)
        (self.output_dir / "metadata.json").unlink(missing_ok=True)
        self.incomplete_tar_path.unlink(missing_ok=True)
        self._tar = tarfile.open(self.incomplete_tar_path, mode="w")
        self._committed = False
        self.episode_lengths: list[int] = []
        self.channel_specs: dict[str, dict[str, object]] = {}

    def write(self, episode: RawRolloutEpisode) -> None:
        episode.validate()
        episode_index = len(self.episode_lengths)
        key = f"trajectory_{episode_index:06d}"
        length = next(iter(episode.channels.values())).shape[0]
        self.episode_lengths.append(length)
        for name, value in episode.channels.items():
            array = np.asarray(value)
            buffer = io.BytesIO()
            np.save(buffer, array, allow_pickle=False)
            self._add_bytes(f"{key}/{name}.npy", buffer.getvalue())
            self.channel_specs.setdefault(
                name,
                {"shape": ["T", *array.shape[1:]], "dtype": str(array.dtype)},
            )
        episode_metadata = {**episode.metadata, "length": length}
        if self.traj_id_only:
            episode_metadata.pop("trajectory_id", None)
            episode_metadata["traj_id"] = episode_index
        else:
            episode_metadata["trajectory_id"] = episode_index
        self._add_bytes(
            f"{key}/metadata.json",
            json.dumps(episode_metadata, indent=2).encode("utf-8"),
        )

    def close(self, metadata: dict[str, object] | None = None) -> Path:
        if self._committed:
            return self.tar_path
        self._tar.close()
        with self.incomplete_tar_path.open("rb") as archive_file:
            os.fsync(archive_file.fileno())
        os.replace(self.incomplete_tar_path, self.tar_path)
        self._committed = True
        summary = {
            "format": "ohm.rollout_tar.v2",
            "data_file": "data.tar",
            "num_trajectories": len(self.episode_lengths),
            "total_steps": sum(self.episode_lengths),
            "episode_lengths": self.episode_lengths,
            "channels": self.channel_specs,
            **(metadata or {}),
        }
        metadata_path = self.output_dir / "metadata.json"
        incomplete_metadata_path = self.output_dir / "metadata.json.incomplete"
        incomplete_metadata_path.write_text(json.dumps(summary, indent=2))
        os.replace(incomplete_metadata_path, metadata_path)
        return self.tar_path

    def abort(self) -> None:
        """Close and discard an archive that was not committed successfully."""
        if self._committed:
            return
        try:
            self._tar.close()
        finally:
            self.incomplete_tar_path.unlink(missing_ok=True)
            (self.output_dir / "metadata.json.incomplete").unlink(missing_ok=True)

    def _add_bytes(self, name: str, value: bytes) -> None:
        info = tarfile.TarInfo(name=name)
        info.size = len(value)
        self._tar.addfile(info, io.BytesIO(value))


def iter_rollout_tar(path: str | Path) -> Iterator[RawRolloutEpisode]:
    """Iterate raw directory-style or processed WebDataset-style tar samples."""
    with tarfile.open(path, mode="r") as archive:
        grouped: dict[str, dict[str, tarfile.TarInfo]] = {}
        for member in archive.getmembers():
            if not member.isfile():
                continue
            if "/" in member.name:
                key, name = member.name.split("/", 1)
            elif "." in member.name and not member.name.startswith("_"):
                key, name = member.name.split(".", 1)
            else:
                continue
            grouped.setdefault(key, {})[name] = member
        for key in sorted(grouped):
            members = grouped[key]
            channels: dict[str, np.ndarray] = {}
            metadata: dict[str, object] = {}
            for name, member in members.items():
                fileobj = archive.extractfile(member)
                if fileobj is None:
                    continue
                if name == "metadata.json":
                    metadata = json.loads(fileobj.read().decode("utf-8"))
                elif name.endswith(".npy"):
                    channels[name.removesuffix(".npy")] = np.load(io.BytesIO(fileobj.read()))
            yield RawRolloutEpisode(channels=channels, metadata=metadata)
