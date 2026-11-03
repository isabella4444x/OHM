"""Episode-local object root XYZ scales (before rigid pose transforms)."""
from __future__ import annotations

import re
import warnings
import numpy as np


def simulator_object_scales(env) -> np.ndarray:
    """Return [env, object, xyz], preserving explicit USD environment routing.

    Current condition-PC supports rigid interaction objects. Independently
    scaled articulated terrain links must not be mistaken for one rigid object.
    """
    sim = env.simulator
    factors = getattr(sim, "object_scale_factors", None)
    randomized = bool(getattr(getattr(sim, "simulator_config", None), "randomize_object_scale", False))
    if factors is None:
        if randomized:
            raise ValueError("Object scale DR enabled but realized object_scale_factors are missing")
        return np.ones((env.num_envs, 1, 3), dtype=np.float32)
    if hasattr(factors, "detach"):
        factors = factors.detach().cpu().numpy()
    factors = np.asarray(factors, dtype=np.float32)
    paths = getattr(sim, "object_scale_paths", None)
    if paths is None:
        raise ValueError("Missing object_scale_paths; restart the simulator with the scale-recording fix")
    if len(paths) != len(factors):
        raise ValueError("Object scale path/value count mismatch")
    result = np.ones((env.num_envs, 1, 3), dtype=np.float32)
    seen = set()
    for path, scale in zip(paths, factors, strict=True):
        match = re.search(r"/env_(\d+)(?:/|$)", path)
        if match is None:
            raise ValueError(f"Cannot route object scale to environment: {path}")
        env_id = int(match.group(1))
        if env_id in seen or not 0 <= env_id < env.num_envs:
            raise ValueError("Condition-PC scale export requires one rigid object per environment; got multiple scaled links")
        seen.add(env_id)
        result[env_id, 0] = scale
    if len(seen) != env.num_envs or not np.isfinite(result).all() or (result <= 0).any():
        raise ValueError("Incomplete or invalid realized object scales")
    return result


def episode_object_scales(metadata: dict, object_count: int) -> np.ndarray:
    # Climbing terrain has no tracked object pose. The collector can still
    # record a unit placeholder scale, which is irrelevant to its condition.
    if object_count == 0:
        return np.ones((0, 3), dtype=np.float32)
    value = metadata.get("object_scale")
    if value is None:
        if metadata.get("randomize_object_scale"):
            raise ValueError("Raw episode has object scale DR but no object_scale; recollect it with scale recording enabled")
        warnings.warn(
            "Legacy raw episode has no object_scale: assuming unit scale. "
            "If collected with object scale DR, recollection is required.",
            UserWarning, stacklevel=2,
        )
        value = np.ones((object_count, 3), dtype=np.float32)
    scales = np.asarray(value, dtype=np.float32)
    if scales.shape == (3,):
        scales = scales[None]
    if scales.shape != (object_count, 3) or not np.isfinite(scales).all() or (scales <= 0).any():
        raise ValueError(f"object_scale must be positive finite ({object_count},3), got {scales}")
    return scales
