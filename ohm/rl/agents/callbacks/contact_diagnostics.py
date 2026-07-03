"""Contact-force threshold diagnostics for policy evaluation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger

from ohm.rl.agents.callbacks.base_callback import RLEvalCallback
from ohm.rl.config_types.eval_callback import ContactDiagnosticsConfig


class EvalContactDiagnosticsCallback(RLEvalCallback):
    def __init__(self, config: ContactDiagnosticsConfig, training_loop: Any = None):
        super().__init__(config, training_loop)
        self._forces: list[np.ndarray] = []
        self._force_vectors: list[np.ndarray] = []
        self._link_forces: list[np.ndarray] = []
        self._link_force_vectors: list[np.ndarray] = []
        self._desired: list[np.ndarray] = []
        self._phases: list[np.ndarray] = []
        self._env_ids: list[np.ndarray] = []
        self._eval_steps: list[np.ndarray] = []
        self._motion_ids: list[np.ndarray] = []
        self._motion_steps: list[np.ndarray] = []
        self._rewards: list[np.ndarray] = []
        self._dones: list[np.ndarray] = []

    def _get_env(self):
        return self.training_loop._unwrap_env()

    def on_pre_evaluate_policy(self) -> None:
        sim = self._get_env().simulator
        if not getattr(sim, "use_contact_match", False):
            raise RuntimeError("Contact diagnostics requires simulator.config.use_contact_match=True")
        logger.info(
            "Contact diagnostics enabled: phase=[{:.2f}, {:.2f}], thresholds={}",
            self.config.phase_start,
            self.config.phase_end,
            list(self.config.thresholds),
        )

    def on_post_eval_env_step(self, actor_state: dict) -> dict:
        env = self._get_env()
        sim = env.simulator
        motion = env.command_manager.get_state("motion_command")
        if motion is None or motion.contact.numel() == 0:
            return actor_state

        motion_ids = motion.motion_ids
        starts = motion.motion.motion_start_idx[motion_ids]
        ends = motion.motion.motion_end_idx[motion_ids]
        phases = (motion.time_steps - starts).float() / (ends - starts).clamp(min=1).float()
        env_mask = (phases >= self.config.phase_start) & (phases <= self.config.phase_end)
        if env_mask.any():
            env_ids = env_mask.nonzero(as_tuple=False).flatten()
            self._forces.append(
                sim.contact_part_force_magnitude[env_mask].detach().cpu().numpy().copy()
            )
            self._force_vectors.append(
                sim.contact_part_force_matrix_w[env_mask].detach().cpu().numpy().copy()
            )
            self._link_forces.append(
                sim.contact_link_force_magnitude[env_mask].detach().cpu().numpy().copy()
            )
            self._link_force_vectors.append(
                sim.contact_link_force_matrix_w[env_mask].detach().cpu().numpy().copy()
            )
            self._desired.append(motion.contact[env_mask].detach().cpu().numpy().copy())
            self._phases.append(phases[env_mask].detach().cpu().numpy().copy())
            self._env_ids.append(env_ids.detach().cpu().numpy().copy())
            self._eval_steps.append(
                np.full(env_ids.numel(), int(actor_state.get("step", -1)), dtype=np.int64)
            )
            self._motion_ids.append(motion_ids[env_mask].detach().cpu().numpy().copy())
            self._motion_steps.append(motion.time_steps[env_mask].detach().cpu().numpy().copy())
            self._rewards.append(
                actor_state["rewards"].view(-1)[env_mask].detach().cpu().numpy().copy()
            )
            self._dones.append(
                actor_state["dones"].view(-1)[env_mask].detach().cpu().numpy().copy()
            )
        return actor_state

    @staticmethod
    def _quantiles(values: np.ndarray) -> str:
        if values.size == 0:
            return "n=0"
        levels = (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1.0)
        quantiles = np.quantile(values, levels)
        return "n={} ".format(values.size) + " ".join(
            f"p{int(level * 100):02d}={value:.3f}" for level, value in zip(levels, quantiles)
        )

    def on_post_evaluate_policy(self) -> None:
        if not self._forces:
            logger.warning("Contact diagnostics collected no samples")
            return

        sim = self._get_env().simulator
        forces = np.concatenate(self._forces, axis=0).astype(np.float32)
        force_vectors = np.concatenate(self._force_vectors, axis=0).astype(np.float32)
        link_forces = np.concatenate(self._link_forces, axis=0).astype(np.float32)
        link_force_vectors = np.concatenate(self._link_force_vectors, axis=0).astype(np.float32)
        desired = np.concatenate(self._desired, axis=0).astype(bool)
        phases = np.concatenate(self._phases, axis=0).astype(np.float32)
        env_ids = np.concatenate(self._env_ids, axis=0).astype(np.int64)
        eval_steps = np.concatenate(self._eval_steps, axis=0).astype(np.int64)
        motion_ids = np.concatenate(self._motion_ids, axis=0).astype(np.int64)
        motion_steps = np.concatenate(self._motion_steps, axis=0).astype(np.int64)
        rewards = np.concatenate(self._rewards, axis=0).astype(np.float32)
        dones = np.concatenate(self._dones, axis=0).astype(bool)
        logger.info("Contact force | desired=1: {}", self._quantiles(forces[desired]))
        logger.info("Contact force | desired=0: {}", self._quantiles(forces[~desired]))

        rows = []
        for threshold in self.config.thresholds:
            actual = forces > threshold
            tp = int(np.logical_and(desired, actual).sum())
            fn = int(np.logical_and(desired, ~actual).sum())
            fp = int(np.logical_and(~desired, actual).sum())
            tn = int(np.logical_and(~desired, ~actual).sum())
            precision = tp / max(tp + fp, 1)
            recall = tp / max(tp + fn, 1)
            f1 = 2.0 * precision * recall / max(precision + recall, 1e-12)
            mismatch = (fp + fn) / max(tp + fn + fp + tn, 1)
            rows.append((threshold, tp, fn, fp, tn, precision, recall, f1, mismatch))
            logger.info(
                "Contact threshold {:6.2f}N: TP={} FN={} FP={} TN={} "
                "precision={:.3f} recall={:.3f} F1={:.3f} mismatch={:.3f}",
                threshold,
                tp,
                fn,
                fp,
                tn,
                precision,
                recall,
                f1,
                mismatch,
            )

        best = max(rows, key=lambda row: row[7])
        logger.info("Best contact threshold by F1: {:.2f}N (F1={:.3f})", best[0], best[7])
        part_names = list(sim.contact_part_names)
        target_names = list(sim.contact_target_names)
        for part_index, part_name in enumerate(part_names):
            for target_index, target_name in enumerate(target_names):
                mask = desired[:, part_index, target_index]
                if mask.any():
                    logger.info(
                        "Desired-positive force {} / {}: {}",
                        part_name,
                        target_name,
                        self._quantiles(forces[:, part_index, target_index][mask]),
                    )

        output_path = Path(self.config.output_path)
        if not output_path.is_absolute():
            output_path = Path(self.training_loop.log_dir) / output_path
        output_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            output_path,
            force_magnitude=forces,
            force_vector_w=force_vectors,
            link_force_magnitude=link_forces,
            link_force_vector_w=link_force_vectors,
            desired_contact=desired,
            motion_phase=phases,
            env_id=env_ids,
            eval_step=eval_steps,
            motion_id=motion_ids,
            motion_step=motion_steps,
            base_reward=rewards,
            done=dones,
            dt=np.asarray(float(self._get_env().dt), dtype=np.float32),
            part_names=np.asarray(part_names),
            link_names=np.asarray(sim.contact_link_names),
            link_region_mapping=sim._contact_link_to_part_ids.detach().cpu().numpy(),
            target_names=np.asarray(target_names),
            thresholds=np.asarray(self.config.thresholds, dtype=np.float32),
            threshold_metrics=np.asarray(rows, dtype=np.float64),
        )
        logger.info("Saved contact diagnostics to {}", output_path)
