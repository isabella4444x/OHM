#!/usr/bin/env python3
"""CPU-only contract smoke test for the OHM DAgger replay path."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ohm.distill.dagger import DAggerConfig, DAggerReplayBuffer
from ohm.distill.dagger.state import align_online_actual_object_condition


def main() -> None:
    cfg = DAggerConfig(
        num_epochs=2,
        steps_per_epoch=16,
        rollout_mode="teacher_mix",
        expert_prob_start=1.0,
        expert_prob_end=0.1,
        expert_prob_decay=0.9,
        buffer_capacity=64,
        bc_prefill_steps=0,
        min_buffer_size_before_training=0,
        batch_size=4,
    )
    cfg.validate()
    assert cfg.expert_probability(0) == 1.0
    assert cfg.expert_probability(100) == cfg.expert_prob_end
    pure_cfg = DAggerConfig()
    pure_cfg.validate()
    assert pure_cfg.rollout_mode == "pure_student"
    assert pure_cfg.expert_probability(0) == 0.0
    half_cfg = DAggerConfig(rollout_mode="half_half", bc_prefill_steps=0)
    half_cfg.validate()
    assert half_cfg.needs_expert_execution(0)
    assert half_cfg.min_episode_len_to_save == 10
    assert not half_cfg.use_actual_object_condition
    hindsight_cfg = DAggerConfig(
        rollout_mode="half_half",
        bc_prefill_steps=0,
        use_actual_object_condition=True,
    )
    hindsight_cfg.validate()
    assert hindsight_cfg.use_actual_object_condition

    alignment_source = {
        "proprio": np.arange(4, dtype=np.float32)[:, None],
        "condition_pointcloud": np.arange(4, dtype=np.float32)[:, None, None],
        "expert_action": (10 + np.arange(4, dtype=np.float32))[:, None],
    }
    aligned = align_online_actual_object_condition(
        alignment_source, timestep_offset=1
    )
    np.testing.assert_array_equal(aligned["proprio"][:, 0], [0, 1, 2])
    np.testing.assert_array_equal(
        aligned["condition_pointcloud"][:, 0, 0], [1, 2, 3]
    )
    np.testing.assert_array_equal(aligned["expert_action"][:, 0], [10, 11, 12])

    length = 12
    rng = np.random.default_rng(42)
    episode = {
        "proprio": rng.normal(size=(length, 57)).astype(np.float32),
        "observation_pointcloud": rng.normal(size=(length, 16, 3)).astype(np.float32),
        "synthetic_robot_pointcloud": rng.normal(size=(length, 8, 3)).astype(np.float32),
        "motion_condition": rng.normal(size=(length, 58)).astype(np.float32),
        "condition_pointcloud": rng.normal(size=(length, 8, 3)).astype(np.float32),
        "expert_action": rng.normal(size=(length, 29)).astype(np.float32),
        "action_loss_mask": np.ones((length, 29), dtype=np.float32),
    }
    replay = DAggerReplayBuffer(capacity=64, seed=42)
    assert replay.add_episode(
        episode, rollout_controller="student"
    ) == length
    batch = replay.sample_batch(
        4,
        horizon=8,
        n_obs_steps=2,
        n_action_steps=1,
        future_cond_offsets=(10, 20),
        action_clip=(-1.0, 1.0),
        return_rollout_controller=True,
    )
    assert batch["obs"]["proprio"].shape == (4, 2, 57)
    assert batch["cond"]["motion_condition"].shape == (4, 8, 58)
    assert batch["action"].shape == (4, 8, 29)
    assert batch["future_cond"]["motion_condition"].shape == (4, 2, 58)
    assert batch["action"].abs().max().item() <= 1.0
    assert batch["_rollout_controller"] == ["student"] * 4
    assert replay.summary()["student_rollout_steps"] == length

    candidates = replay.window_candidates(
        horizon=8,
        n_obs_steps=2,
        n_action_steps=1,
        future_cond_offsets=(10, 20),
    )
    exact_batch = replay.sample_batch(
        len(candidates),
        horizon=8,
        n_obs_steps=2,
        n_action_steps=1,
        future_cond_offsets=(10, 20),
        windows=candidates,
    )
    assert exact_batch["action"].shape[0] == len(candidates)

    assert replay.add_episode(
        episode, rollout_controller="expert"
    ) == length
    record_controllers = [record[2] for record in replay.episode_records]
    assert record_controllers == ["student", "expert"]
    mixed_batch = replay.sample_batch(
        64,
        horizon=8,
        n_obs_steps=2,
        n_action_steps=1,
        return_rollout_controller=True,
    )
    assert set(mixed_batch["_rollout_controller"]) == {"expert", "student"}
    replay.clear()
    assert len(replay) == 0
    assert replay.num_episodes == 0
    print("OHM DAgger CPU smoke test passed", replay.summary())


if __name__ == "__main__":
    main()
