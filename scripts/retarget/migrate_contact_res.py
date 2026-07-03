#!/usr/bin/env python3
"""Move embedded contact arrays out of converted motions into contact_res."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np


def is_contact_key(name: str) -> bool:
    return (
        name in {"contact", "contact_source", "source_motion_file"}
        or name.startswith("contact_")
        or name.startswith("human_contact")
        or name.startswith("robot_contact")
    )


def atomic_save(path: Path, payload: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.stem}.tmp_{os.getpid()}.npz")
    try:
        np.savez_compressed(temporary, **payload)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--converted-root", type=Path, default=Path("data/retargeting/converted_res"))
    parser.add_argument("--contact-root", type=Path, default=Path("data/retargeting/contact_res"))
    args = parser.parse_args()

    converted_root = args.converted_root.resolve()
    contact_root = args.contact_root.resolve()
    migrated = 0
    for motion_path in sorted(converted_root.rglob("*.npz")):
        with np.load(motion_path, allow_pickle=False) as source:
            payload = {name: np.asarray(source[name]) for name in source.files}
        contact_payload = {name: value for name, value in payload.items() if is_contact_key(name)}
        if "contact" not in contact_payload:
            continue
        motion_payload = {name: value for name, value in payload.items() if not is_contact_key(name)}
        relative_path = motion_path.relative_to(converted_root)
        contact_path = contact_root / relative_path
        contact_payload["source_motion_file"] = np.asarray(str(motion_path))

        atomic_save(contact_path, contact_payload)
        atomic_save(motion_path, motion_payload)

        with np.load(motion_path, allow_pickle=False) as clean_motion:
            if any(is_contact_key(name) for name in clean_motion.files):
                raise RuntimeError(f"Contact keys remain in {motion_path}")
        with np.load(contact_path, allow_pickle=False) as contact_result:
            if "contact" not in contact_result:
                raise RuntimeError(f"Missing contact array in {contact_path}")
        print(f"{motion_path} -> {contact_path}")
        migrated += 1
    print(f"Migrated {migrated} converted motion(s)")


if __name__ == "__main__":
    main()
