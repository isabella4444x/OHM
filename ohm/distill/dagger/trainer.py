"""Synchronous online DAgger loop for the OHM DP3 student."""

from __future__ import annotations

from collections import defaultdict
import copy
import json
import os
from pathlib import Path
import random
import shutil
import time
from typing import Any, Callable

import hydra
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from ohm.distill.dagger.buffer import DAggerReplayBuffer
from ohm.distill.dagger.config import DAggerConfig
from ohm.distill.dagger.logging import DAggerLogger
from ohm.distill.dagger.policy import save_student_checkpoint
from ohm.distill.dagger.state import (
    PolicyStateBuilder,
    align_online_actual_object_condition,
    refresh_observations_after_manual_reset,
)
from ohm.distill.dp3.dataset.base_dataset import BaseDataset
from ohm.rl.utils.rotations import quat_error_magnitude


def _closed_loop_checkpoint_rank(
    evaluation: dict[str, Any],
) -> tuple[float, float, float] | None:
    """Rank a successful pure-student eval for best-checkpoint selection."""

    if float(evaluation.get("eval/failed", 0.0) or 0.0) != 0.0:
        return None
    keys = (
        "eval/success_rate",
        "eval/completion_ratio",
        "eval/mean_return",
    )
    if any(key not in evaluation for key in keys):
        return None
    values = tuple(float(evaluation[key]) for key in keys)
    if not all(np.isfinite(value) for value in values):
        return None
    return values


class DAggerTrainer:
    """Collect mixture-policy states and train a goal-conditioned student.

    The default path is synchronous; the launcher can replace collection with
    isolated subprocesses when fresh simulator randomization is required.

    With hindsight actual-object conditions, the saved action target is the
    action that actually produced that next object state. With reference
    conditions, the saved target remains the expert action queried at the
    current state (standard DAgger relabeling).
    """

    def __init__(
        self,
        *,
        env: Any | None,
        expert_policy: Callable[[dict[str, torch.Tensor]], torch.Tensor] | None,
        expert_actor_obs_keys: list[str],
        student_model: torch.nn.Module,
        student_cfg: Any,
        optimizer: torch.optim.Optimizer,
        replay: DAggerReplayBuffer,
        state_builder: PolicyStateBuilder | None,
        cfg: DAggerConfig,
        output_dir: str | Path,
        logger: DAggerLogger | None = None,
        collection_round: Callable[[int, Any], dict[str, Any]] | None = None,
        evaluation_round: Callable[[int], dict[str, Any]] | None = None,
        resume_epoch_from: int = 0,
        initial_best_eval_rank: tuple[float, float, float] | None = None,
    ) -> None:
        cfg.validate()
        if not 0 <= int(resume_epoch_from) < int(cfg.num_epochs):
            raise ValueError("resume_epoch_from must be in [0, num_epochs).")
        self.resume_epoch_from = int(resume_epoch_from)
        self.initial_best_eval_rank = initial_best_eval_rank
        self.env = env
        self.expert_policy = expert_policy
        self.expert_actor_obs_keys = list(expert_actor_obs_keys)
        self.student_model = student_model
        # Request per-sample diffusion loss only for DAgger controller-split
        # diagnostics. Regular offline DP3 training keeps its original output.
        setattr(self.student_model, "_return_bc_loss_per_sample", True)
        self.student_cfg = student_cfg
        self.optimizer = optimizer
        self.replay = replay
        self.state_builder = state_builder
        self.cfg = cfg
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.logger = logger
        self.collection_round = collection_round
        self.evaluation_round = evaluation_round
        try:
            model_device = next(student_model.parameters()).device
        except StopIteration:
            model_device = torch.device("cpu")
        self.device = torch.device(env.device if env is not None else model_device)
        self.global_step = 0

        self.horizon = int(student_cfg.horizon)
        self.n_obs_steps = int(student_cfg.n_obs_steps)
        self.n_prio_steps = int(student_cfg.get("n_prio_steps", self.n_obs_steps))
        self.n_action_steps = int(student_cfg.n_action_steps)
        self.future_cond_offsets = tuple(
            int(value) for value in (student_cfg.get("future_cond_offsets", []) or [])
        )
        self.action_dim = int(student_cfg.policy.shape_meta.action.shape[0])
        self.action_clip = tuple(float(value) for value in student_cfg.task.dataset.action_clip)
        if env is not None and int(env.dim_actions) != self.action_dim:
            raise ValueError(
                f"Student action_dim={self.action_dim} does not match env.dim_actions={env.dim_actions}"
            )
        if (
            cfg.require_expert_labels
            and expert_policy is None
            and collection_round is None
            and env is not None
        ):
            raise ValueError(
                "require_expert_labels=true requires an in-process expert policy "
                "or an external collection_round"
            )

        self.ema_model = None
        self.ema = None
        if bool(student_cfg.training.get("use_ema", False)):
            self.ema_model = copy.deepcopy(student_model).to(self.device)
            self.ema = hydra.utils.instantiate(student_cfg.ema, model=self.ema_model)

        self.prefill_stats: dict[str, int] = {
            "offline_dataset_train_episodes": 0,
            "offline_dataset_train_steps": 0,
            "bc_prefill_target_steps": 0,
            "bc_prefill_episodes": 0,
            "bc_prefill_added_steps": 0,
        }

        random.seed(cfg.seed)
        np.random.seed(cfg.seed)
        torch.manual_seed(cfg.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(cfg.seed)

    def _maybe_start_video(self, epoch: int, *, eval_video: bool = False) -> bool:
        interval = int(
            self.cfg.eval_video_interval_epochs if eval_video else self.cfg.video_interval_epochs
        )
        if interval <= 0 or (int(epoch) + 1) % interval != 0:
            return False
        recorder = getattr(getattr(self.env, "simulator", None), "video_recorder", None)
        if recorder is None:
            return False
        # Keep train and eval clip names distinct even though they share the
        # simulator recorder/output directory.
        episode_id = int(epoch) + (1_000_000 if eval_video else 0)
        self._video_started_at = time.time()
        recorder.start_recording(episode_id=episode_id)
        return True

    def _finish_video(self, epoch: int, started: bool, *, eval_video: bool = False) -> str | None:
        del epoch, eval_video
        if not started:
            return None
        recorder = getattr(getattr(self.env, "simulator", None), "video_recorder", None)
        if recorder is None:
            return None
        if recorder.is_recording:
            recorder.stop_recording()
        video_dir = self.output_dir / "videos"
        candidates = list(video_dir.glob("*.mp4")) if video_dir.is_dir() else []
        if not candidates:
            return None
        started_at = float(getattr(self, "_video_started_at", 0.0)) - 2.0
        fresh = [path for path in candidates if path.stat().st_mtime >= started_at]
        return str(max(fresh or candidates, key=lambda path: path.stat().st_mtime))

    def prefill_from_bc(self) -> int:
        target = min(int(self.cfg.bc_prefill_steps), int(self.cfg.buffer_capacity))
        self.prefill_stats["bc_prefill_target_steps"] = target
        if target <= 0:
            return 0
        dataset = hydra.utils.instantiate(self.student_cfg.task.dataset)
        if not isinstance(dataset, BaseDataset):
            raise TypeError(f"Expected BaseDataset for BC prefill, got {type(dataset)}")

        candidate_ids = sorted(
            getattr(dataset, "_train_episode_ids", range(len(dataset.episodes)))
        )
        self.prefill_stats["offline_dataset_train_episodes"] = len(candidate_ids)
        self.prefill_stats["offline_dataset_train_steps"] = sum(
            int(dataset.episodes[int(episode_id)]["actions"].shape[0])
            for episode_id in candidate_ids
        )
        random.Random(self.cfg.seed).shuffle(candidate_ids)
        added = 0
        added_episodes = 0
        for episode_id in candidate_ids:
            if added >= target:
                break
            source = dataset.episodes[int(episode_id)]
            actions = np.asarray(source["actions"], dtype=np.float32)
            mask = np.asarray(
                source.get("action_loss_mask", np.ones_like(actions)), dtype=np.float32
            )
            episode = {
                "proprio": source["proprio"],
                "observation_pointcloud": source["observation_pointcloud"],
                "synthetic_robot_pointcloud": source["synthetic_robot_pointcloud"],
                "motion_condition": source["motion_condition"],
                "condition_pointcloud": source["condition_pointcloud"],
                "expert_action": np.clip(actions, *self.action_clip),
                "action_loss_mask": mask,
            }
            if bool(getattr(self.student_cfg.policy, "use_depth", False)):
                if "depth_image" not in source:
                    raise ValueError("Depth student requires depth_image in BC prefill data")
                episode["depth_image"] = source["depth_image"]
            added += self.replay.add_episode(episode, provenance="offline")
            added_episodes += 1
        del dataset
        self.prefill_stats["bc_prefill_episodes"] = added_episodes
        self.prefill_stats["bc_prefill_added_steps"] = added
        return added

    def _expert_action(self, obs: dict[str, torch.Tensor]) -> torch.Tensor | None:
        if self.expert_policy is None:
            return None
        missing = [key for key in self.expert_actor_obs_keys if key not in obs]
        if missing:
            raise KeyError(f"Environment observation is missing expert actor keys: {missing}")
        actor_obs = torch.cat([obs[key] for key in self.expert_actor_obs_keys], dim=1)
        return self.expert_policy({"actor_obs": actor_obs}).detach()

    def _sample_takeover_steps(self, env_ids: torch.Tensor) -> torch.Tensor:
        current, _, ends = self.state_builder.motion_bounds()
        remaining = (ends - current).clamp(min=0)
        max_prefix = (remaining - int(self.cfg.takeover_expert_margin_steps)).clamp(min=0)
        if self.cfg.takeover_max_prefix_steps is not None:
            max_prefix = torch.minimum(
                max_prefix,
                torch.full_like(max_prefix, int(self.cfg.takeover_max_prefix_steps)),
            )
        values = torch.zeros_like(max_prefix)
        selected_max = max_prefix[env_ids]
        uniform = torch.rand(env_ids.numel(), device=self.device)
        values[env_ids] = (uniform * (selected_max.float() + 1.0)).long()
        return values

    def _reset_round(self, *, evaluating: bool) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
        """Reset the complete vector for one collection/evaluation round.

        Collection rounds invalidate the command's cached trajectory batch
        before reset so the configured augmentation (and optional validation)
        is rerun for every epoch. Evaluation also gets a fresh reset. Whether
        that reset uses original or randomized/validated references is governed
        only by the motion config; ``is_evaluating`` controls deterministic
        phase/runtime-randomizer behavior and must not override that choice.
        Configured reset-state noise remains an independent axis.
        """
        env = self.env
        env.set_is_evaluating(evaluating)
        motion = env.command_manager.get_state("motion_command")
        if motion is not None and hasattr(motion, "prepare_new_trajectory_batch"):
            motion.prepare_new_trajectory_batch()

        # WholeBodyTrackingManager.reset_all() performs the full trajectory
        # validation pass when collecting. Rebuild observations without its
        # bootstrap action, matching the standalone collection contract.
        env.reset_all()
        all_env_ids = torch.arange(env.num_envs, device=self.device, dtype=torch.long)
        obs = refresh_observations_after_manual_reset(env, all_env_ids)
        stats = dict(getattr(motion, "trajectory_validation_stats", {})) if motion is not None else {}
        return obs, stats

    def collect_epoch(self, epoch: int) -> dict[str, Any]:
        """Collect to a transition target, then finish all in-flight episodes.

        Controller assignment follows GR00T: ``half_half`` uses a fixed env
        split, while ``teacher_mix`` keeps a fixed expert anchor and samples
        the remaining envs at every policy decision. Storage follows the
        temporal requirement of DP3/Vid2Dex: every env owns an independent
        contiguous segment, a finished env is flushed immediately, and the
        budget sets full_fill before env.step; completed envs then stop resetting
        and collecting while the remaining episodes finish. Whole episodes may
        exceed the target. No temporal window can cross an environment reset.
        """
        self.student_model.eval()
        env = self.env
        env.full_fill = False
        num_envs = int(env.num_envs)
        all_env_ids = torch.arange(num_envs, device=self.device, dtype=torch.long)

        half_half_expert_mask = torch.zeros(
            num_envs, device=self.device, dtype=torch.bool
        )
        teacher_mix_clean_mask = torch.zeros_like(half_half_expert_mask)
        if self.cfg.rollout_mode == "half_half":
            expert_count = min(
                max(int(num_envs * float(self.cfg.keep_ratio)), 0), num_envs
            )
            half_half_expert_mask[:expert_count] = True
        elif self.cfg.rollout_mode == "teacher_mix":
            clean_count = min(
                max(int(num_envs * float(self.cfg.keep_ratio)), 0), num_envs
            )
            teacher_mix_clean_mask[:clean_count] = True

        half_half_student_count = int((~half_half_expert_mask).sum().item())
        clean_expert_mask = half_half_expert_mask | teacher_mix_clean_mask
        teacher_mix_clean_env_count = int(teacher_mix_clean_mask.sum().item())
        schedule_epoch = max(int(epoch), 0)
        expert_probability = (
            float(half_half_expert_mask.float().mean().item())
            if self.cfg.rollout_mode == "half_half"
            else self.cfg.expert_probability(schedule_epoch)
        )
        target_steps = int(
            self.cfg.collect_steps_before_training
            if epoch < 0 and self.cfg.collect_steps_before_training is not None
            else self.cfg.steps_per_epoch
        )

        if self.cfg.rollout_mode == "half_half":
            expert_target_steps = (
                target_steps * int(half_half_expert_mask.sum().item())
                // max(num_envs, 1)
            )
            student_target_steps = target_steps - expert_target_steps
            controller_targets = {
                "expert": expert_target_steps,
                "student": student_target_steps,
            }
        elif self.cfg.rollout_mode == "teacher_mix":
            clean_target_steps = (
                target_steps * teacher_mix_clean_env_count // max(num_envs, 1)
            )
            mixed_target_steps = target_steps - clean_target_steps
            controller_targets = {
                "expert": clean_target_steps,
                "mixed": mixed_target_steps,
            }
            expert_target_steps = 0
            student_target_steps = 0
        else:
            controller_targets = {"student": target_steps}
            expert_target_steps = 0
            student_target_steps = target_steps
            clean_target_steps = 0
            mixed_target_steps = 0

        if self.cfg.rollout_mode != "teacher_mix":
            clean_target_steps = 0
            mixed_target_steps = 0

        def controller_for_env(env_id: int) -> str:
            if self.cfg.rollout_mode == "half_half":
                return (
                    "expert"
                    if bool(half_half_expert_mask[env_id].item())
                    else "student"
                )
            if self.cfg.rollout_mode == "teacher_mix":
                return (
                    "expert"
                    if bool(teacher_mix_clean_mask[env_id].item())
                    else "mixed"
                )
            return "student"

        def uses_actual_condition(env_id: int) -> bool:
            return bool(self.cfg.use_actual_condition) and not bool(
                clean_expert_mask[env_id].item()
            )

        saved_steps = 0
        saved_episodes = 0
        saved_controller_steps: dict[str, int] = defaultdict(int)
        saved_controller_episodes: dict[str, int] = defaultdict(int)
        discarded_episodes = 0
        discarded_steps = 0
        expert_exec_count = 0
        executed_count = 0
        sim_steps = 0

        obs, trajectory_validation_stats = self._reset_round(evaluating=False)
        episode_start_steps, initial_motion_starts, initial_motion_ends = (
            self.state_builder.motion_bounds()
        )
        initial_obs, _, _ = self.state_builder.build(
            episode_start_steps=episode_start_steps,
            build_conditions=False,
        )
        obs_history = {
            key: value.unsqueeze(1)
            .expand(-1, self.n_prio_steps if key in {"proprio", "sequence_onehot"} else self.n_obs_steps, *value.shape[1:])
            .clone()
            for key, value in initial_obs.items()
        }
        episode_buffers = [defaultdict(list) for _ in range(num_envs)]
        episode_steps = torch.zeros(num_envs, device=self.device, dtype=torch.long)
        active_envs = torch.ones(num_envs, device=self.device, dtype=torch.bool)
        # A single wave never restarts an environment after its first episode.
        env.full_fill = bool(self.cfg.single_episode_per_env)
        full_fill_step = 0 if self.cfg.single_episode_per_env else None
        takeover_steps = torch.zeros_like(episode_steps)
        if self.cfg.use_student_prefix_expert_takeover:
            takeover_steps = self._sample_takeover_steps(all_env_ids)

        actual_offset = int(
            self.state_builder.contract.object_condition_timestep_offset
        )
        min_segment_len = max(int(self.cfg.min_episode_len_to_save), 0)

        def pending_aligned_length(env_id: int) -> int:
            raw_length = len(episode_buffers[env_id].get("expert_action", []))
            if uses_actual_condition(env_id):
                raw_length = max(raw_length - actual_offset, 0)
            return raw_length

        def pending_usable_steps() -> int:
            total = 0
            for env_id in range(num_envs):
                length = pending_aligned_length(env_id)
                if length >= min_segment_len:
                    total += length
            return total

        def collection_is_saved() -> bool:
            return saved_steps >= target_steps

        def flush_env_segment(env_id: int) -> None:
            nonlocal saved_steps, saved_episodes
            nonlocal discarded_episodes, discarded_steps

            buffer = episode_buffers[env_id]
            raw_length = len(buffer.get("expert_action", []))
            if raw_length <= 0:
                episode_buffers[env_id] = defaultdict(list)
                return
            raw_episode = {
                field: np.stack(values) for field, values in buffer.items()
            }
            episode_buffers[env_id] = defaultdict(list)
            episode = (
                align_online_actual_object_condition(
                    raw_episode,
                    timestep_offset=actual_offset,
                )
                if uses_actual_condition(env_id)
                else raw_episode
            )
            length = int(len(episode["expert_action"]))
            if length < min_segment_len or length <= 0:
                discarded_episodes += 1
                discarded_steps += raw_length
                return

            controller = controller_for_env(env_id)
            added_steps = self.replay.add_episode(
                episode,
                provenance="online",
                rollout_controller=controller,
            )
            saved_steps += added_steps
            saved_controller_steps[controller] += added_steps
            saved_controller_episodes[controller] += 1
            saved_episodes += 1

        max_motion_length = int(
            (initial_motion_ends - initial_motion_starts).max().item()
        )
        explicit_max_sim_steps = self.cfg.max_sim_steps_per_epoch
        max_steps_limit = (
            int(explicit_max_sim_steps)
            if explicit_max_sim_steps is not None
            else max(
                max_motion_length,
                3 * int(np.ceil(target_steps / max(num_envs, 1))) + actual_offset,
            )
        )
        video_started = self._maybe_start_video(epoch)
        if video_started:
            max_steps_limit = max(max_steps_limit, int(self.cfg.video_steps))
        pbar = tqdm(
            total=max_steps_limit,
            desc=f"DAgger collect epoch {epoch}",
            leave=False,
        )

        while bool(active_envs.any()) and (env.full_fill or sim_steps < max_steps_limit):
            pre_motion_steps, _, pre_motion_ends = self.state_builder.motion_bounds()
            current_obs, policy_cond, future_cond = self.state_builder.build(
                episode_start_steps=episode_start_steps,
            )
            actual_condition_pc = (
                self.state_builder.build_actual_object_condition_pointcloud()
                if self.cfg.use_actual_condition
                else None
            )
            actual_motion_condition = (
                self.state_builder.build_actual_motion_condition()
                if self.cfg.use_actual_condition and self.state_builder.use_joints_condition else None
            )
            for key, value in current_obs.items():
                obs_history[key] = torch.cat(
                    [obs_history[key][:, 1:], value.unsqueeze(1)], dim=1
                )

            with torch.inference_mode():
                expert_action = self._expert_action(obs)
                student_result = self.student_model.predict_action(
                    obs_history, policy_cond, future_cond
                )
                student_action = student_result["action"][:, 0].detach()

            if self.cfg.use_student_prefix_expert_takeover:
                use_expert = (episode_steps >= takeover_steps) | clean_expert_mask
            elif self.cfg.rollout_mode == "half_half":
                use_expert = half_half_expert_mask
            elif self.cfg.rollout_mode == "pure_student":
                use_expert = torch.zeros(
                    num_envs, device=self.device, dtype=torch.bool
                )
            elif expert_action is not None:
                use_expert = (
                    torch.rand(num_envs, device=self.device) < expert_probability
                )
                use_expert |= teacher_mix_clean_mask
            else:
                use_expert = torch.zeros(
                    num_envs, device=self.device, dtype=torch.bool
                )

            if expert_action is None:
                executed_action = student_action
            else:
                executed_action = torch.where(
                    use_expert.unsqueeze(-1), expert_action, student_action
                )
            label_action = (
                executed_action
                if self.cfg.use_actual_condition
                else expert_action
                if expert_action is not None
                else executed_action
            )

            record_mask = active_envs.clone()
            if expert_action is not None:
                label_action = torch.where(clean_expert_mask.unsqueeze(-1), expert_action, label_action)
            condition_index = self.n_obs_steps - 1
            for env_id in record_mask.nonzero(
                as_tuple=False
            ).flatten().detach().cpu().tolist():
                buffer = episode_buffers[env_id]
                for key, value in current_obs.items():
                    buffer[key].append(value[env_id].detach().cpu().numpy())
                for key, value in policy_cond.items():
                    condition_value = value
                    if key == "motion_condition" and actual_motion_condition is not None and uses_actual_condition(env_id):
                        condition_value = actual_motion_condition.unsqueeze(1).expand(-1, value.shape[1], -1)
                    if (
                        key == "condition_pointcloud"
                        and actual_condition_pc is not None
                        and uses_actual_condition(env_id)
                    ):
                        condition_value = actual_condition_pc.unsqueeze(1).expand(
                            -1, policy_cond[key].shape[1], -1, -1
                        )
                    buffer[key].append(
                        condition_value[env_id, condition_index]
                        .detach()
                        .cpu()
                        .numpy()
                    )
                buffer["expert_action"].append(
                    label_action[env_id].detach().cpu().numpy()
                )
                buffer["action_loss_mask"].append(
                    np.ones((self.action_dim,), dtype=np.float32)
                )

            if not env.full_fill and saved_steps + pending_usable_steps() >= target_steps:
                env.full_fill = True
                full_fill_step = sim_steps
                # Reserve enough steps to finish the currently running motions.
                max_steps_limit = max(
                    max_steps_limit,
                    sim_steps + int((pre_motion_ends - pre_motion_steps).max().item()) + 1,
                )
                pbar.total = max_steps_limit

            obs, _, dones, extras = env.step({"actions": executed_action})
            del extras, future_cond
            episode_steps += 1
            expert_exec_count += int((use_expert & record_mask).sum().item())
            executed_count += int(record_mask.sum().item())
            motion_ended = pre_motion_steps + 1 >= pre_motion_ends
            finished = (dones.bool() | motion_ended.bool()) & active_envs
            finished_ids = finished.nonzero(as_tuple=False).flatten()

            for env_id in finished_ids.detach().cpu().tolist():
                flush_env_segment(env_id)

            if env.full_fill:
                active_envs[finished_ids] = False

            manual_reset_ids = (motion_ended.bool() & ~dones.bool()).nonzero(
                as_tuple=False
            ).flatten()
            if manual_reset_ids.numel() > 0 and not env.full_fill:
                obs = refresh_observations_after_manual_reset(env, manual_reset_ids)

            if finished_ids.numel() > 0 and not env.full_fill:
                episode_steps[finished_ids] = 0
                current_steps, _, _ = self.state_builder.motion_bounds()
                episode_start_steps[finished_ids] = current_steps[finished_ids]
                if self.cfg.use_student_prefix_expert_takeover:
                    sampled = self._sample_takeover_steps(finished_ids)
                    takeover_steps[finished_ids] = sampled[finished_ids]
                reset_obs, _, _ = self.state_builder.build(
                    episode_start_steps=episode_start_steps,
                    build_conditions=False,
                )
                for key, value in reset_obs.items():
                    obs_history[key][finished_ids] = value[finished_ids].unsqueeze(
                        1
                    ).expand(-1, self.n_prio_steps if key in {"proprio", "sequence_onehot"} else self.n_obs_steps, *value.shape[1:])

            sim_steps += 1
            pbar.update(1)

            pbar.set_postfix(
                saved=saved_steps,
                pending=sum(pending_aligned_length(i) for i in range(num_envs)),
                full_fill=env.full_fill,
                active=int(active_envs.sum().item()),
            )

        pbar.close()
        env.full_fill = False

        if not collection_is_saved() and (not self.cfg.single_episode_per_env or saved_steps == 0):
            raise RuntimeError(
                "DAgger step-based collection hit max_sim_steps_per_epoch before "
                "filling its transition budget: "
                f"target={target_steps}, saved={saved_steps}, "
                f"controller_steps={dict(saved_controller_steps)}, "
                f"controller_targets={controller_targets}, "
                f"max_sim_steps={max_steps_limit}."
            )

        video_path = self._finish_video(epoch, video_started)
        validation_scalars = {
            f"trajectory_validation_{key}": value
            for key, value in trajectory_validation_stats.items()
            if isinstance(value, (int, float))
            and key
            in {
                "initial_valid",
                "initial_invalid",
                "replaced",
                "recovered_by_resampling",
                "final_valid",
            }
        }
        return {
            "collected_steps": saved_steps,
            "saved_episodes": saved_episodes,
            "discarded_episodes": discarded_episodes,
            "discarded_steps": discarded_steps,
            "collection_rounds_completed": 1,
            "collection_round_summaries": [
                {
                    "round": 0,
                    "saved_episodes": saved_episodes,
                    "saved_steps": saved_steps,
                    "discarded_episodes": discarded_episodes,
                    "sim_step_end": sim_steps,
                    "trajectory_validation_stats": trajectory_validation_stats,
                }
            ],
            "collection_sim_steps": sim_steps,
            "collection_full_fill_step": full_fill_step,
            "collection_drain_steps": sim_steps - full_fill_step if full_fill_step is not None else 0,
            "min_episode_len_to_save": min_segment_len,
            "trajectory_validation_stats": trajectory_validation_stats,
            **validation_scalars,
            "expert_probability": expert_probability,
            "keep_ratio": float(self.cfg.keep_ratio),
            "teacher_mix_clean_reference_envs": teacher_mix_clean_env_count,
            "teacher_mix_mixed_envs": (
                num_envs - teacher_mix_clean_env_count
                if self.cfg.rollout_mode == "teacher_mix"
                else 0
            ),
            "training_action_target": (
                "executed_action"
                if self.cfg.use_actual_condition
                else "expert_action"
            ),
            "training_condition_source": (
                "reference_anchor_plus_actual_hindsight_condition"
                if (
                    self.cfg.use_actual_condition
                    and bool(clean_expert_mask.any())
                )
                else "actual_hindsight_condition"
                if self.cfg.use_actual_condition
                else "reference_motion_condition"
            ),
            "controller_assignment": (
                "env_split" if self.cfg.rollout_mode == "half_half" else None
            ),
            "expert_execution_fraction": (
                expert_exec_count / executed_count if executed_count else 0.0
            ),
            "teacher_mix_expected_expert_execution_fraction": (
                float(self.cfg.keep_ratio)
                + (1.0 - float(self.cfg.keep_ratio)) * float(expert_probability)
                if self.cfg.rollout_mode == "teacher_mix"
                else float("nan")
            ),
            "expert_rollout_envs": int(half_half_expert_mask.sum().item()),
            "student_rollout_envs": half_half_student_count,
            "collection_expert_rollout_steps": int(
                saved_controller_steps["expert"]
            ),
            "collection_student_rollout_steps": int(
                saved_controller_steps["student"]
            ),
            "collection_mixed_rollout_steps": int(
                saved_controller_steps["mixed"]
            ),
            "collection_expert_rollout_episodes": int(
                saved_controller_episodes["expert"]
            ),
            "collection_student_rollout_episodes": int(
                saved_controller_episodes["student"]
            ),
            "collection_mixed_rollout_episodes": int(
                saved_controller_episodes["mixed"]
            ),
            "replay_source": (
                "fresh_current_collection_only"
                if self.cfg.data_mode == "fresh"
                else "cumulative_buffer"
            ),
            "executed_actions": executed_count,
            "video_path": video_path,
        }

    def _collect_epoch_synchronized_legacy(self, epoch: int) -> dict[str, Any]:
        """Collect synchronized vector rounds like play_collect_data_with_pc.py.

        Every environment contributes at most one completed rollout per round.
        If the transition quota is still short, the complete vector receives a
        newly sampled trajectory batch and starts another round.  Rollout
        inference always uses the randomized reference condition. Saved
        supervision follows the configured condition contract: hindsight
        actual conditions use the action that was actually executed, whereas
        reference conditions use the RL expert action queried at that state.
        """
        self.student_model.eval()
        env = self.env
        all_env_ids = torch.arange(env.num_envs, device=self.device, dtype=torch.long)

        half_half_expert_mask = torch.zeros(
            env.num_envs, device=self.device, dtype=torch.bool
        )
        if self.cfg.rollout_mode == "half_half":
            expert_count = int(env.num_envs * float(self.cfg.keep_ratio))
            expert_count = min(max(expert_count, 0), env.num_envs)
            half_half_expert_mask[:expert_count] = True
        half_half_student_count = int((~half_half_expert_mask).sum().item())
        expert_env_count = int(half_half_expert_mask.sum().item())

        # teacher_mix reserves a deterministic fraction of the vector as a
        # clean anchor. These envs never switch controller within the rollout
        # and never replace their saved reference condition with hindsight.
        teacher_mix_clean_mask = torch.zeros(
            env.num_envs, device=self.device, dtype=torch.bool
        )
        if self.cfg.rollout_mode == "teacher_mix":
            clean_count = int(
                env.num_envs * float(self.cfg.keep_ratio)
            )
            clean_count = min(max(clean_count, 0), env.num_envs)
            teacher_mix_clean_mask[:clean_count] = True
        teacher_mix_clean_env_count = int(teacher_mix_clean_mask.sum().item())

        schedule_epoch = max(int(epoch), 0)
        clean_expert_mask = half_half_expert_mask | teacher_mix_clean_mask
        expert_probability = (
            float(half_half_expert_mask.float().mean().item())
            if self.cfg.rollout_mode == "half_half"
            else self.cfg.expert_probability(schedule_epoch)
        )
        target_steps = int(
            self.cfg.collect_steps_before_training
            if epoch < 0 and self.cfg.collect_steps_before_training is not None
            else self.cfg.steps_per_epoch
        )
        if self.cfg.rollout_mode == "half_half":
            expert_target_steps = (
                target_steps * expert_env_count // max(env.num_envs, 1)
            )
            student_target_steps = target_steps - expert_target_steps
            clean_target_steps = 0
            mixed_target_steps = 0
        elif self.cfg.rollout_mode == "teacher_mix":
            clean_target_steps = (
                target_steps * teacher_mix_clean_env_count // max(env.num_envs, 1)
            )
            mixed_target_steps = target_steps - clean_target_steps
            expert_target_steps = 0
            student_target_steps = 0
        else:
            expert_target_steps = 0
            student_target_steps = 0
            clean_target_steps = 0
            mixed_target_steps = 0

        saved_steps = 0
        saved_episodes = 0
        saved_controller_steps: dict[str, int] = defaultdict(int)
        saved_controller_episodes: dict[str, int] = defaultdict(int)
        discarded_episodes = 0
        discarded_steps = 0
        expert_exec_count = 0
        executed_count = 0
        completed_rounds = 0
        round_summaries: list[dict[str, Any]] = []
        trajectory_validation_stats: dict[str, Any] = {}
        sim_steps = 0

        # Match the standalone collector's implicit estimate. When no explicit
        # limit is supplied, this display/safety estimate is extended by one
        # complete motion wave whenever another synchronized round is needed.
        obs, trajectory_validation_stats = self._reset_round(evaluating=False)
        _, initial_motion_starts, initial_motion_ends = self.state_builder.motion_bounds()
        initial_lengths = initial_motion_ends - initial_motion_starts
        max_motion_length = int(initial_lengths.max().item())
        steps_per_round_estimate = 0.5 * float(initial_lengths.sum().item())
        estimated_rounds = max(
            1,
            int(np.ceil(target_steps / steps_per_round_estimate))
            if steps_per_round_estimate > 0
            else 1,
        )
        explicit_max_sim_steps = self.cfg.max_sim_steps_per_epoch
        max_steps_limit = (
            int(explicit_max_sim_steps)
            if explicit_max_sim_steps is not None
            else estimated_rounds * max_motion_length
        )
        video_started = self._maybe_start_video(epoch)
        if video_started:
            max_steps_limit = max(max_steps_limit, int(self.cfg.video_steps))
        pbar = tqdm(
            total=max_steps_limit,
            desc=f"DAgger collect epoch {epoch}",
            leave=False,
        )

        collection_complete = False
        while not collection_complete:
            episode_start_steps, _, _ = self.state_builder.motion_bounds()
            initial_obs, _, _ = self.state_builder.build(
                episode_start_steps=episode_start_steps,
                build_conditions=False,
            )
            obs_history = {
                key: value.unsqueeze(1)
                .expand(-1, self.n_prio_steps if key in {"proprio", "sequence_onehot"} else self.n_obs_steps, *value.shape[1:])
                .clone()
                for key, value in initial_obs.items()
            }
            episode_buffers = [defaultdict(list) for _ in range(env.num_envs)]
            episode_steps = torch.zeros(
                env.num_envs, device=self.device, dtype=torch.long
            )
            round_finished = torch.zeros(
                env.num_envs, device=self.device, dtype=torch.bool
            )
            takeover_steps = torch.zeros_like(episode_steps)
            if self.cfg.use_student_prefix_expert_takeover:
                takeover_steps = self._sample_takeover_steps(all_env_ids)

            while not bool(torch.all(round_finished).item()):
                if (
                    explicit_max_sim_steps is not None
                    and sim_steps >= int(explicit_max_sim_steps)
                ):
                    break
                pre_motion_steps, _, pre_motion_ends = self.state_builder.motion_bounds()
                current_obs, policy_cond, future_cond = self.state_builder.build(
                    episode_start_steps=episode_start_steps,
                )
                actual_condition_pc = (
                    self.state_builder.build_actual_object_condition_pointcloud()
                    if self.cfg.use_actual_condition
                    else None
                )
                actual_motion_condition = (
                    self.state_builder.build_actual_motion_condition()
                    if self.cfg.use_actual_condition and self.state_builder.use_joints_condition else None
                )
                for key, value in current_obs.items():
                    obs_history[key] = torch.cat(
                        [obs_history[key][:, 1:], value.unsqueeze(1)], dim=1
                    )

                with torch.inference_mode():
                    expert_action = self._expert_action(obs)
                    student_result = self.student_model.predict_action(
                        obs_history, policy_cond, future_cond
                    )
                    student_action = student_result["action"][:, 0].detach()

                if self.cfg.use_student_prefix_expert_takeover:
                    use_expert = (episode_steps >= takeover_steps) | clean_expert_mask
                elif self.cfg.rollout_mode == "half_half":
                    use_expert = half_half_expert_mask
                elif self.cfg.rollout_mode == "pure_student":
                    use_expert = torch.zeros(
                        env.num_envs, device=self.device, dtype=torch.bool
                    )
                elif expert_action is not None:
                    use_expert = (
                        torch.rand(env.num_envs, device=self.device)
                        < expert_probability
                    )
                    use_expert |= teacher_mix_clean_mask
                else:
                    use_expert = torch.zeros(
                        env.num_envs, device=self.device, dtype=torch.bool
                    )
                if expert_action is None:
                    executed_action = student_action
                else:
                    executed_action = torch.where(
                        use_expert.unsqueeze(-1), expert_action, student_action
                    )
                # Keep the action target consistent with the saved condition.
                #
                # Standard DAgger (reference condition) queries the expert at
                # the visited state. Vid2Dex-style hindsight relabeling pairs
                # the post-step actual object condition with the action that
                # actually produced that post-state. Rollout inference still
                # always consumes the reference condition in both modes.
                if self.cfg.use_actual_condition:
                    label_action = executed_action
                else:
                    label_action = (
                        expert_action
                        if expert_action is not None
                        else executed_action
                    )

                active_before_step = ~round_finished
                if expert_action is not None:
                    label_action = torch.where(clean_expert_mask.unsqueeze(-1), expert_action, label_action)
                condition_index = self.n_obs_steps - 1
                for env_id in active_before_step.nonzero(
                    as_tuple=False
                ).flatten().detach().cpu().tolist():
                    buffer = episode_buffers[env_id]
                    for key, value in current_obs.items():
                        buffer[key].append(value[env_id].detach().cpu().numpy())
                    for key, value in policy_cond.items():
                        if key == "motion_condition" and actual_motion_condition is not None and not bool(clean_expert_mask[env_id].item()):
                            value = actual_motion_condition.unsqueeze(1).expand(-1, value.shape[1], -1)
                        if (
                            key == "condition_pointcloud"
                            and actual_condition_pc is not None
                            and not bool(clean_expert_mask[env_id].item())
                        ):
                            value = actual_condition_pc.unsqueeze(1).expand(
                                -1, policy_cond[key].shape[1], -1, -1
                            )
                        buffer[key].append(
                            value[env_id, condition_index].detach().cpu().numpy()
                        )
                    buffer["expert_action"].append(
                        label_action[env_id].detach().cpu().numpy()
                    )
                    buffer["action_loss_mask"].append(
                        np.ones((self.action_dim,), dtype=np.float32)
                    )

                obs, _, dones, extras = env.step({"actions": executed_action})
                del extras, future_cond
                episode_steps[active_before_step] += 1
                expert_exec_count += int(
                    (use_expert & active_before_step).sum().item()
                )
                executed_count += int(active_before_step.sum().item())
                motion_ended = pre_motion_steps + 1 >= pre_motion_ends
                round_finished |= (dones.bool() | motion_ended.bool())
                sim_steps += 1
                pbar.update(1)
                pbar.set_postfix(
                    round=completed_rounds,
                    saved=saved_steps,
                    active=int((~round_finished).sum().item()),
                )

            if not bool(torch.all(round_finished).item()):
                break

            round_saved_steps = 0
            round_saved_episodes = 0
            round_discarded_episodes = 0
            # Evaluate a complete vector round together, preferring longer
            # candidates near the quota. Unlike the offline collector, DAgger
            # intentionally keeps early failures: only a fixed sanity minimum
            # is applied after actual-condition/action time alignment.
            candidate_order = sorted(
                range(env.num_envs),
                key=lambda env_id: -len(
                    episode_buffers[env_id].get("expert_action", [])
                ),
            )
            for env_id in candidate_order:
                raw_length = len(episode_buffers[env_id].get("expert_action", []))
                raw_episode = {
                    field: np.stack(values)
                    for field, values in episode_buffers[env_id].items()
                }
                use_actual_for_episode = (
                    self.cfg.use_actual_condition
                    and not bool(clean_expert_mask[env_id].item())
                )
                episode = (
                    align_online_actual_object_condition(
                        raw_episode,
                        timestep_offset=(
                            self.state_builder.contract.object_condition_timestep_offset
                        ),
                    )
                    if use_actual_for_episode
                    else raw_episode
                )
                length = len(episode["expert_action"])
                if length < int(self.cfg.min_episode_len_to_save):
                    discarded_episodes += 1
                    discarded_steps += raw_length
                    round_discarded_episodes += 1
                    continue

                if self.cfg.rollout_mode == "half_half":
                    rollout_controller = (
                        "expert"
                        if bool(half_half_expert_mask[env_id].item())
                        else "student"
                    )
                    controller_target = (
                        expert_target_steps
                        if rollout_controller == "expert"
                        else student_target_steps
                    )
                    remaining_controller_steps = max(
                        controller_target
                        - saved_controller_steps[rollout_controller],
                        0,
                    )
                    if remaining_controller_steps <= 0:
                        continue
                    if length > remaining_controller_steps:
                        # Never create a sub-sanity fragment only to hit the
                        # scalar quota exactly. Keep at least one valid
                        # 10-step segment; this can overshoot by at most 9.
                        keep_steps = max(
                            remaining_controller_steps,
                            int(self.cfg.min_episode_len_to_save),
                        )
                        episode = {
                            field: values[:keep_steps].copy()
                            for field, values in episode.items()
                        }
                        length = min(length, keep_steps)
                elif self.cfg.rollout_mode == "pure_student":
                    rollout_controller = "student"
                    remaining_steps = max(target_steps - saved_steps, 0)
                    if remaining_steps <= 0:
                        continue
                    if length > remaining_steps:
                        keep_steps = max(
                            remaining_steps,
                            int(self.cfg.min_episode_len_to_save),
                        )
                        episode = {
                            field: values[:keep_steps].copy()
                            for field, values in episode.items()
                        }
                        length = min(length, keep_steps)
                else:
                    rollout_controller = (
                        "expert"
                        if bool(teacher_mix_clean_mask[env_id].item())
                        else "mixed"
                    )
                    controller_target = (
                        clean_target_steps
                        if rollout_controller == "expert"
                        else mixed_target_steps
                    )
                    remaining_steps = max(
                        controller_target
                        - saved_controller_steps[rollout_controller],
                        0,
                    )
                    if remaining_steps <= 0:
                        continue
                    if length > remaining_steps:
                        keep_steps = max(
                            remaining_steps,
                            int(self.cfg.min_episode_len_to_save),
                        )
                        episode = {
                            field: values[:keep_steps].copy()
                            for field, values in episode.items()
                        }
                        length = min(length, keep_steps)

                added_steps = self.replay.add_episode(
                    episode,
                    provenance="online",
                    rollout_controller=rollout_controller,
                )
                saved_steps += added_steps
                round_saved_steps += added_steps
                saved_controller_steps[rollout_controller] += added_steps
                saved_controller_episodes[rollout_controller] += 1
                saved_episodes += 1
                round_saved_episodes += 1

            completed_rounds += 1
            round_summaries.append(
                {
                    "round": completed_rounds - 1,
                    "saved_episodes": round_saved_episodes,
                    "saved_steps": round_saved_steps,
                    "discarded_episodes": round_discarded_episodes,
                    "sim_step_end": sim_steps,
                    "trajectory_validation_stats": trajectory_validation_stats,
                }
            )
            if round_saved_episodes == 0:
                raise RuntimeError(
                    "DAgger synchronized collection round produced no rollout "
                    "meeting min_episode_len_to_save="
                    f"{self.cfg.min_episode_len_to_save}"
                )

            if self.cfg.rollout_mode == "half_half":
                collection_complete = (
                    saved_controller_steps["expert"] >= expert_target_steps
                    and saved_controller_steps["student"] >= student_target_steps
                )
            elif self.cfg.rollout_mode == "teacher_mix":
                collection_complete = (
                    saved_controller_steps["expert"] >= clean_target_steps
                    and saved_controller_steps["mixed"] >= mixed_target_steps
                )
            else:
                collection_complete = saved_steps >= target_steps
            if collection_complete:
                break
            if (
                explicit_max_sim_steps is not None
                and sim_steps >= int(explicit_max_sim_steps)
            ):
                break

            # Exact run_collect_with_pc_box behavior between rounds: invalidate
            # the cached reference batch, reset the complete vector, and obtain
            # new trajectory augmentation/reset-state samples.
            obs, trajectory_validation_stats = self._reset_round(evaluating=False)
            if explicit_max_sim_steps is None:
                max_steps_limit = sim_steps + max_motion_length
                pbar.total = max_steps_limit
                pbar.refresh()

        pbar.close()
        if self.cfg.rollout_mode == "half_half":
            collection_complete = (
                saved_controller_steps["expert"] >= expert_target_steps
                and saved_controller_steps["student"] >= student_target_steps
            )
        elif self.cfg.rollout_mode == "teacher_mix":
            collection_complete = (
                saved_controller_steps["expert"] >= clean_target_steps
                and saved_controller_steps["mixed"] >= mixed_target_steps
            )
        else:
            collection_complete = saved_steps >= target_steps
        if not collection_complete:
            raise RuntimeError(
                "DAgger collection hit max_sim_steps_per_epoch before filling "
                "its transition budget: "
                f"target={target_steps}, saved={saved_steps}, "
                f"expert={saved_controller_steps['expert']}/{expert_target_steps}, "
                f"student={saved_controller_steps['student']}/{student_target_steps}, "
                f"clean={saved_controller_steps['expert']}/{clean_target_steps}, "
                f"mixed={saved_controller_steps['mixed']}/{mixed_target_steps}, "
                f"max_sim_steps={explicit_max_sim_steps}. Increase "
                "MAX_SIM_STEPS_PER_EPOCH or inspect short/failed episodes."
            )
        video_path = self._finish_video(epoch, video_started)
        validation_scalars = {
            f"trajectory_validation_{key}": value
            for key, value in trajectory_validation_stats.items()
            if isinstance(value, (int, float))
            and key in {
                "initial_valid",
                "initial_invalid",
                "replaced",
                "recovered_by_resampling",
                "final_valid",
            }
        }
        return {
            "collected_steps": saved_steps,
            "saved_episodes": saved_episodes,
            "discarded_episodes": discarded_episodes,
            "discarded_steps": discarded_steps,
            "collection_rounds_completed": completed_rounds,
            "collection_round_summaries": round_summaries,
            "collection_sim_steps": sim_steps,
            "min_episode_len_to_save": int(self.cfg.min_episode_len_to_save),
            "trajectory_validation_stats": trajectory_validation_stats,
            **validation_scalars,
            "expert_probability": expert_probability,
            "keep_ratio": float(self.cfg.keep_ratio),
            "teacher_mix_clean_reference_envs": teacher_mix_clean_env_count,
            "teacher_mix_mixed_envs": (
                env.num_envs - teacher_mix_clean_env_count
                if self.cfg.rollout_mode == "teacher_mix"
                else 0
            ),
            "training_action_target": (
                "executed_action"
                if self.cfg.use_actual_condition
                else "expert_action"
            ),
            "training_condition_source": (
                "reference_anchor_plus_actual_hindsight_condition"
                if (
                    self.cfg.use_actual_condition
                    and self.cfg.rollout_mode == "teacher_mix"
                    and teacher_mix_clean_env_count > 0
                )
                else "actual_hindsight_condition"
                if self.cfg.use_actual_condition
                else "reference_motion_condition"
            ),
            "controller_assignment": (
                "env_split" if self.cfg.rollout_mode == "half_half" else None
            ),
            "expert_execution_fraction": (
                expert_exec_count / executed_count if executed_count else 0.0
            ),
            "teacher_mix_expected_expert_execution_fraction": (
                float(self.cfg.keep_ratio)
                + (1.0 - float(self.cfg.keep_ratio))
                * float(expert_probability)
                if self.cfg.rollout_mode == "teacher_mix"
                else float("nan")
            ),
            "expert_rollout_envs": int(half_half_expert_mask.sum().item()),
            "student_rollout_envs": half_half_student_count,
            "collection_expert_rollout_steps": int(
                saved_controller_steps["expert"]
            ),
            "collection_student_rollout_steps": int(
                saved_controller_steps["student"]
            ),
            "collection_mixed_rollout_steps": int(
                saved_controller_steps["mixed"]
            ),
            "collection_expert_rollout_episodes": int(
                saved_controller_episodes["expert"]
            ),
            "collection_student_rollout_episodes": int(
                saved_controller_episodes["student"]
            ),
            "collection_mixed_rollout_episodes": int(
                saved_controller_episodes["mixed"]
            ),
            "replay_source": (
                "fresh_current_round_only"
                if self.cfg.data_mode == "fresh"
                else "cumulative_buffer"
            ),
            "executed_actions": executed_count,
            "video_path": video_path,
        }

    def update_student(
        self,
        new_steps: int,
        *,
        current_replay: DAggerReplayBuffer | None = None,
        target_steps: int = 0,
    ) -> dict[str, float | int]:
        available_steps = len(self.replay) + (len(current_replay) if current_replay is not None else 0)
        if available_steps < max(self.cfg.batch_size, self.cfg.min_buffer_size_before_training):
            return {
                "num_update_batches": 0,
                "num_train_samples": 0,
            }
        if current_replay is not None:
            current = current_replay.window_candidates(
                horizon=self.horizon,
                n_obs_steps=self.n_obs_steps,
                n_action_steps=self.n_action_steps,
                future_cond_offsets=self.future_cond_offsets,
            )
            rng = random.Random(int(self.cfg.seed) + 1_000_003 * int(self.global_step + 1))
            rng.shuffle(current)
            current_available_windows = len(current)
            # A single completed vector wave may greatly exceed the requested
            # transition budget. Update on new windows up to that budget and
            # retain every collected episode in replay for later epochs.
            if int(target_steps) > 0:
                current = current[: int(target_steps)]
            batch_windows = [
                (current_replay, current[start : start + int(self.cfg.batch_size)])
                for start in range(0, len(current), int(self.cfg.batch_size))
            ]
            historical_count = 0
            shortfall = max(0, int(target_steps) - len(current))
            if shortfall > 0 and len(self.replay) > 0:
                historical = self.replay.window_candidates(
                    horizon=self.horizon,
                    n_obs_steps=self.n_obs_steps,
                    n_action_steps=self.n_action_steps,
                    future_cond_offsets=self.future_cond_offsets,
                )
                if historical:
                    groups = getattr(self.replay, "_episode_groups", None)
                    by_group: dict[str, list[tuple[int, int]]] = {}
                    for window in historical:
                        eid = window[0]
                        group = groups[eid] if groups is not None else "all"
                        by_group.setdefault(group, []).append(window)
                    selected_history = []
                    for _ in range(shortfall):
                        group = rng.choice(list(by_group))
                        selected_history.append(rng.choice(by_group[group]))
                    historical_count = len(selected_history)
                    batch_windows.extend(
                        (self.replay, selected_history[start : start + int(self.cfg.batch_size)])
                        for start in range(0, historical_count, int(self.cfg.batch_size))
                    )
            num_batches = len(batch_windows)
            train_sampling = "current_round_once_then_historical_shortfall"
        elif self.cfg.data_mode == "fresh":
            candidates = self.replay.window_candidates(
                horizon=self.horizon,
                n_obs_steps=self.n_obs_steps,
                n_action_steps=self.n_action_steps,
                future_cond_offsets=self.future_cond_offsets,
            )
            if not candidates:
                raise RuntimeError("Fresh collection has no trainable windows")
            batch_windows: list[list[tuple[int, int]]] = []
            window_rng = random.Random(
                int(self.cfg.seed) + 1_000_003 * int(self.global_step + 1)
            )
            for _ in range(int(self.cfg.train_passes_per_collection)):
                shuffled = list(candidates)
                window_rng.shuffle(shuffled)
                batch_windows.extend(
                    shuffled[start : start + int(self.cfg.batch_size)]
                    for start in range(0, len(shuffled), int(self.cfg.batch_size))
                )
            num_batches = len(batch_windows)
            train_sampling = "fresh_collection_no_replacement"
        else:
            # Compatibility path for the older cumulative replay modes.
            num_batches = max(
                1,
                int(
                    (int(new_steps) / int(self.cfg.batch_size))
                    * float(self.cfg.update_batches_ratio)
                ),
            )
            batch_windows = [None] * num_batches
            train_sampling = "cumulative_replay_with_replacement"
        # Isolated Isaac workers may leave a resumed policy with parameters on
        # a different device from the replay batches. Reconcile before updates.
        misplaced = [name for name, parameter in self.student_model.named_parameters()
                     if parameter.device != self.device]
        if misplaced:
            print(f"[DAgger] moving {len(misplaced)} student parameters to {self.device}; "
                  f"first misplaced: {misplaced[0]}", flush=True)
            self.student_model.to(self.device)
        self.student_model.train()
        losses: list[float] = []
        action_mses: list[float] = []
        controller_bc_loss_sums: dict[str, float] = defaultdict(float)
        controller_action_mse_sums: dict[str, float] = defaultdict(float)
        controller_sample_counts: dict[str, int] = defaultdict(int)
        sampled_offline_windows = 0
        sampled_online_windows = 0
        for selected in tqdm(
            batch_windows, desc="DAgger update", leave=False
        ):
            if current_replay is not None:
                source_replay, selected_windows = selected
            else:
                source_replay, selected_windows = self.replay, selected
            this_batch_size = (
                len(selected_windows)
                if selected_windows is not None
                else int(self.cfg.batch_size)
            )
            batch = source_replay.sample_batch(
                this_batch_size,
                horizon=self.horizon,
                n_obs_steps=self.n_obs_steps,
                n_prio_steps=self.n_prio_steps,
                n_action_steps=self.n_action_steps,
                future_cond_offsets=self.future_cond_offsets,
                action_clip=self.action_clip,
                device=self.device,
                return_provenance=True,
                return_rollout_controller=True,
                windows=selected_windows,
            )
            provenance = batch.pop("_provenance")
            rollout_controllers = batch.pop("_rollout_controller")
            sampled_offline_windows += sum(source == "offline" for source in provenance)
            sampled_online_windows += sum(source == "online" for source in provenance)
            loss, loss_info = self.student_model.compute_loss(batch)
            loss_per_sample = loss_info.get("bc_loss_per_sample")
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.optimizer.step()
            if self.ema is not None:
                self.ema.step(self.student_model)
            losses.append(float(loss.detach().item()))

            # Match the regular DP3 distillation logger: this is the action
            # prediction MSE in the original action space, distinct from the
            # diffusion/noise BC loss above.
            was_training = self.student_model.training
            self.student_model.eval()
            with torch.inference_mode():
                predicted = self.student_model.predict_action(
                    batch["obs"], batch["cond"], batch.get("future_cond")
                )["action_pred"]
                target = self.student_model.action_target(batch["action"])
                action_mses.append(float(F.mse_loss(predicted, target).item()))
                action_mse_per_sample = F.mse_loss(
                    predicted, target, reduction="none"
                ).reshape(predicted.shape[0], -1).mean(dim=1)
                for controller in ("expert", "student", "mixed", "offline"):
                    indices = [
                        index
                        for index, value in enumerate(rollout_controllers)
                        if value == controller
                    ]
                    if not indices:
                        continue
                    index_tensor = torch.as_tensor(
                        indices, device=self.device, dtype=torch.long
                    )
                    controller_sample_counts[controller] += len(indices)
                    controller_action_mse_sums[controller] += float(
                        action_mse_per_sample.index_select(
                            0, index_tensor
                        ).sum().item()
                    )

                    if isinstance(loss_per_sample, torch.Tensor):
                        controller_bc_loss_sums[controller] += float(
                            loss_per_sample.index_select(
                                0, index_tensor
                            ).sum().item()
                        )
            if was_training:
                self.student_model.train()

            self.global_step += 1
        mean_loss = float(np.mean(losses))
        mean_action_mse = float(np.mean(action_mses))
        metrics = {
            "num_update_batches": num_batches,
            "train_sampling": train_sampling,
            "train_passes_per_collection": (
                int(self.cfg.train_passes_per_collection)
                if self.cfg.data_mode == "fresh"
                else float("nan")
            ),
            "fresh_trainable_windows": (
                len(candidates)
                if self.cfg.data_mode == "fresh"
                else float("nan")
            ),
            "data_mode": self.cfg.data_mode,
            "num_train_samples": sampled_offline_windows + sampled_online_windows,
            "train_online_fraction": sampled_online_windows
            / max(sampled_offline_windows + sampled_online_windows, 1),
            # Keep the existing OHM/DP3 names and expose short aliases for a
            # dashboard that compares DAgGER directly with GR00T BC curves.
            "train_loss": mean_loss,
            "train_action_mse_error": mean_action_mse,
            "bc_loss": mean_loss,
            "action_mse": mean_action_mse,
        }
        if current_replay is not None:
            metrics["train_current_windows"] = len(current)
            metrics["train_current_available_windows"] = current_available_windows
            metrics["train_historical_windows"] = historical_count
            metrics["train_target_steps"] = int(target_steps)
        if sampled_offline_windows > 0:
            metrics["train_offline_windows"] = sampled_offline_windows
        if sampled_online_windows > 0:
            metrics["train_online_windows"] = sampled_online_windows
        # Only emit controller-specific metrics for sources that actually
        # participated in this update.  In half_half, mixed is structurally
        # absent; with BC_PREFILL_STEPS=0, offline is absent. Logging NaN for
        # those inactive categories pollutes TensorBoard/WandB and suggests a
        # numerical failure even though no denominator exists.
        for controller in ("expert", "student", "mixed", "offline"):
            count = int(controller_sample_counts.get(controller, 0))
            if count <= 0:
                continue
            metrics[f"train_{controller}_rollout_windows"] = count
            metrics[f"bc_loss/{controller}_rollout"] = (
                controller_bc_loss_sums[controller] / count
            )
            metrics[f"action_mse/{controller}_rollout"] = (
                controller_action_mse_sums[controller] / count
            )
        return metrics

    def evaluate_student(self, epoch: int) -> dict[str, float | int | str | None]:
        """Run an independent closed-loop rollout with the student only.

        This path intentionally does not query the expert and never writes to
        the DAgGER replay. It mirrors the RL evaluator's completion taxonomy:
        motion_end is success, non-timeout termination is bad tracking, and a
        timeout is counted separately.
        """
        env = self.env
        was_training = self.student_model.training
        self.student_model.eval()
        _, _ = self._reset_round(evaluating=True)
        all_env_ids = torch.arange(env.num_envs, device=self.device, dtype=torch.long)
        episode_start_steps, _, motion_ends = self.state_builder.motion_bounds()
        initial_obs, _, _ = self.state_builder.build(
            episode_start_steps=episode_start_steps,
            build_conditions=False,
        )
        obs_history = {
            key: value.unsqueeze(1).expand(-1, self.n_prio_steps if key in {"proprio", "sequence_onehot"} else self.n_obs_steps, *value.shape[1:]).clone()
            for key, value in initial_obs.items()
        }

        # Evaluate every source motion with the same episode quota.  The old
        # implementation stopped after the first ``eval_num_episodes``
        # termination events across the whole vector, so environments that
        # failed quickly could reset and be counted repeatedly while slower
        # sequences were under-represented.  MultiMotion keeps source ownership
        # fixed through ``fixed_motion_ids``; freeze that routing for the whole
        # eval and derive one equal quota per source sequence.
        motion_command = env.command_manager.get_state("motion_command")
        eval_sequence_ids = getattr(motion_command, "fixed_motion_ids", None)
        if not isinstance(eval_sequence_ids, torch.Tensor):
            eval_sequence_ids = getattr(motion_command, "motion_ids", None)
        if not isinstance(eval_sequence_ids, torch.Tensor):
            raise RuntimeError(
                "Balanced DAgGER eval requires per-environment motion_ids"
            )
        eval_sequence_ids = eval_sequence_ids.to(
            device=self.device, dtype=torch.long
        ).clone()
        if eval_sequence_ids.shape != (env.num_envs,):
            raise RuntimeError(
                "Balanced DAgGER eval expected motion_ids with shape "
                f"[{env.num_envs}], got {tuple(eval_sequence_ids.shape)}"
            )
        motion_library = getattr(motion_command, "motion", None)
        num_sequences = int(
            getattr(
                motion_library,
                "num_motions",
                int(eval_sequence_ids.max().item()) + 1,
            )
        )
        if num_sequences <= 0:
            raise RuntimeError("Balanced DAgGER eval found no motion sequences")
        sequence_env_counts = torch.bincount(
            eval_sequence_ids, minlength=num_sequences
        )
        missing_sequences = (sequence_env_counts == 0).nonzero(
            as_tuple=False
        ).flatten()
        if missing_sequences.numel() > 0:
            raise RuntimeError(
                "Balanced DAgGER eval requires at least one environment per "
                "sequence; missing sequence ids "
                f"{missing_sequences.detach().cpu().tolist()}"
            )
        requested_episodes = int(self.cfg.eval_num_episodes)
        episodes_per_sequence = max(
            1, int(np.ceil(requested_episodes / num_sequences))
        )
        target_episodes = episodes_per_sequence * num_sequences
        sequence_episode_counts = [0 for _ in range(num_sequences)]

        current_rewards = torch.zeros(env.num_envs, device=self.device)
        current_lengths = torch.zeros(env.num_envs, dtype=torch.long, device=self.device)
        reference_lengths = (motion_ends - episode_start_steps).clamp_min(1)
        metric_sums: dict[str, torch.Tensor] = {}
        episode_metric_values: dict[str, list[float]] = defaultdict(list)
        episode_rewards: list[float] = []
        episode_lengths: list[int] = []
        episode_reference_lengths: list[int] = []
        episode_success: list[float] = []
        reason_counts = {"bad_tracking": 0, "timeout": 0, "motion_end": 0}
        sequence_rewards: list[list[float]] = [
            [] for _ in range(num_sequences)
        ]
        sequence_lengths: list[list[int]] = [
            [] for _ in range(num_sequences)
        ]
        sequence_reference_lengths: list[list[int]] = [
            [] for _ in range(num_sequences)
        ]
        sequence_success: list[list[float]] = [
            [] for _ in range(num_sequences)
        ]
        sequence_reason_counts = [
            {"bad_tracking": 0, "timeout": 0, "motion_end": 0}
            for _ in range(num_sequences)
        ]
        video_started = self._maybe_start_video(epoch, eval_video=True)
        max_motion_length = int((motion_ends - episode_start_steps).max().item())
        required_waves = max(
            int(np.ceil(episodes_per_sequence / int(env_count.item())))
            for env_count in sequence_env_counts
        )
        max_steps = max_motion_length * max(2, required_waves + 1)

        error_name_map = {
            "motion/error_object_pos": "object_translation_error",
            "motion/error_object_rot": "object_rotation_error",
            "motion/error_ref_pos": "ref_pos_error",
            "motion/error_ref_rot": "ref_rot_error",
            "motion/error_ref_lin_vel": "ref_lin_vel_error",
            "motion/error_ref_ang_vel": "ref_ang_vel_error",
            "motion/error_body_pos": "body_pos_error",
            "motion/error_body_rot": "body_rot_error",
            "motion/error_body_lin_vel": "body_lin_vel_error",
            "motion/error_body_ang_vel": "body_ang_vel_error",
            "motion/error_joint_pos": "joint_pos_error",
            "motion/error_joint_vel": "joint_vel_error",


        }

        for _ in tqdm(range(max_steps), desc="DAgger student eval", leave=False):
            pre_motion_steps, _, pre_motion_ends = self.state_builder.motion_bounds()
            current_obs, policy_cond, future_cond = self.state_builder.build(
                episode_start_steps=episode_start_steps,
                use_actual_condition=False,
            )
            for key, value in current_obs.items():
                obs_history[key] = torch.cat(
                    [obs_history[key][:, 1:], value.unsqueeze(1)], dim=1
                )

            motion_command.update_metrics()
            step_metrics: dict[str, torch.Tensor] = {}
            if all(
                hasattr(motion_command, name)
                for name in (
                    "object_pos_w",
                    "object_quat_w",
                    "simulator_object_pos_w",
                    "simulator_object_quat_w",
                )
            ):
                object_pos_error = torch.norm(
                    motion_command.object_pos_w
                    - motion_command.simulator_object_pos_w,
                    dim=-1,
                ).reshape(env.num_envs, -1).mean(dim=1)
                object_rot_error = quat_error_magnitude(
                    motion_command.object_quat_w,
                    motion_command.simulator_object_quat_w,
                ).reshape(env.num_envs, -1).mean(dim=1)
                step_metrics["motion/error_object_pos"] = object_pos_error
                step_metrics["motion/error_object_rot"] = object_rot_error
            for key, value in getattr(motion_command, "metrics", {}).items():
                if not isinstance(value, torch.Tensor) or value.ndim == 0:
                    continue
                if value.shape[0] != env.num_envs:
                    continue
                step_metrics[key] = value.reshape(env.num_envs, -1).mean(dim=1)
            for key, value in step_metrics.items():
                if key not in metric_sums:
                    metric_sums[key] = torch.zeros(env.num_envs, device=self.device)
                metric_sums[key] += value

            with torch.inference_mode():
                student_result = self.student_model.predict_action(
                    obs_history, policy_cond, future_cond
                )
            student_action = student_result["action"][:, 0].detach()
            obs, rewards, dones, extras = env.step({"actions": student_action})
            del obs
            rewards = rewards.reshape(-1)
            dones = dones.reshape(-1).bool()
            current_rewards += rewards
            current_lengths += 1

            motion_ended = pre_motion_steps + 1 >= pre_motion_ends
            completed = dones | motion_ended.bool()
            completed_ids = completed.nonzero(as_tuple=False).flatten()
            if completed_ids.numel() > 0:
                timeouts = extras.get("time_outs")
                for env_id_tensor in completed_ids:
                    env_id = int(env_id_tensor.item())
                    sequence_id = int(eval_sequence_ids[env_id].item())
                    # Accept exactly the same number of episodes from every
                    # source sequence.  Once a fast-failing sequence fills its
                    # quota, its later resets continue normally but do not
                    # displace episodes from slower sequences in the score.
                    if sequence_episode_counts[sequence_id] < episodes_per_sequence:
                        if bool(dones[env_id].item()):
                            is_timeout = (
                                isinstance(timeouts, torch.Tensor)
                                and bool(timeouts[env_id].item())
                            )
                            reason = "timeout" if is_timeout else "bad_tracking"
                        else:
                            reason = "motion_end"
                        reason_counts[reason] += 1
                        sequence_reason_counts[sequence_id][reason] += 1
                        length = int(current_lengths[env_id].item())
                        reference_length = int(reference_lengths[env_id].item())
                        reward = float(current_rewards[env_id].item())
                        success = float(reason == "motion_end")
                        episode_rewards.append(reward)
                        episode_lengths.append(length)
                        episode_reference_lengths.append(reference_length)
                        episode_success.append(success)
                        sequence_rewards[sequence_id].append(reward)
                        sequence_lengths[sequence_id].append(length)
                        sequence_reference_lengths[sequence_id].append(
                            reference_length
                        )
                        sequence_success[sequence_id].append(success)
                        sequence_episode_counts[sequence_id] += 1
                        for key, values in metric_sums.items():
                            values_for_episode = float(values[env_id].item()) / max(length, 1)
                            episode_metric_values[key].append(values_for_episode)
                    current_rewards[env_id] = 0.0
                    current_lengths[env_id] = 0
                    for values in metric_sums.values():
                        values[env_id] = 0.0

                manual_reset_ids = (motion_ended & ~dones).nonzero(as_tuple=False).flatten()
                if manual_reset_ids.numel() > 0:
                    refresh_observations_after_manual_reset(env, manual_reset_ids)

                current_steps, current_starts, current_ends = self.state_builder.motion_bounds()
                episode_start_steps[completed_ids] = current_steps[completed_ids]
                reference_lengths[completed_ids] = (
                    current_ends[completed_ids] - current_starts[completed_ids]
                ).clamp_min(1)
                reset_obs, _, _ = self.state_builder.build(
                    episode_start_steps=episode_start_steps,
                    build_conditions=False,
                )
                for key, value in reset_obs.items():
                    obs_history[key][completed_ids] = value[completed_ids].unsqueeze(1).expand(
                        -1, self.n_prio_steps if key in {"proprio", "sequence_onehot"} else self.n_obs_steps, *value.shape[1:]
                    )

                recorder = getattr(getattr(env, "simulator", None), "video_recorder", None)
                recording_for_video = (
                    video_started
                    and recorder is not None
                    and recorder.is_recording
                )
                quotas_filled = all(
                    count >= episodes_per_sequence
                    for count in sequence_episode_counts
                )
                if quotas_filled and not recording_for_video:
                    break

        video_path = self._finish_video(epoch, video_started, eval_video=True)
        if any(
            count < episodes_per_sequence
            for count in sequence_episode_counts
        ):
            raise RuntimeError(
                "Balanced DAgGER eval exhausted its simulation-step budget "
                "before every sequence reached its quota: "
                f"quota={episodes_per_sequence}, "
                f"counts={sequence_episode_counts}, max_steps={max_steps}"
            )
        num_episodes = len(episode_rewards)
        result: dict[str, float | int | str | None] = {
            "eval/episodes": num_episodes,
            "eval/success_rate": float(np.mean(episode_success)) if episode_success else 0.0,
            "eval/completion_ratio": (
                float(np.mean([l / max(r, 1) for l, r in zip(episode_lengths, episode_reference_lengths)]))
                if episode_lengths else 0.0
            ),
            "eval/mean_return": float(np.mean(episode_rewards)) if episode_rewards else 0.0,
            "eval/mean_episode_length": float(np.mean(episode_lengths)) if episode_lengths else 0.0,
            "eval/bad_tracking_rate": reason_counts["bad_tracking"] / max(num_episodes, 1),
            "eval/timeout_rate": reason_counts["timeout"] / max(num_episodes, 1),
            "eval/motion_end_rate": reason_counts["motion_end"] / max(num_episodes, 1),
            "eval/epoch": int(epoch),
            "eval/trajectory_randomization": 0.0,
            "eval/trajectory_validation": 0.0,
            "eval/sequence_balanced": 1.0,
            "eval/num_sequences": num_sequences,
            "eval/requested_episodes": requested_episodes,
            "eval/episodes_per_sequence": episodes_per_sequence,
            "eval/target_episodes": target_episodes,
        }
        for key, values in episode_metric_values.items():
            if not values or key not in error_name_map:
                continue
            name = error_name_map[key]
            result[f"eval/{name}_mean"] = float(np.mean(values))
            result[f"eval/{name}_p95"] = float(np.percentile(values, 95))
        sequence_summaries: list[dict[str, float | int]] = []
        for sequence_id in range(num_sequences):
            count = sequence_episode_counts[sequence_id]
            lengths = sequence_lengths[sequence_id]
            reference = sequence_reference_lengths[sequence_id]
            rewards = sequence_rewards[sequence_id]
            successes = sequence_success[sequence_id]
            reasons = sequence_reason_counts[sequence_id]
            completion_ratio = (
                float(
                    np.mean(
                        [
                            length / max(reference_length, 1)
                            for length, reference_length in zip(
                                lengths, reference, strict=True
                            )
                        ]
                    )
                )
                if lengths
                else 0.0
            )
            sequence_summaries.append(
                {
                    "sequence_id": sequence_id,
                    "episodes": count,
                    "success_rate": (
                        float(np.mean(successes)) if successes else 0.0
                    ),
                    "completion_ratio": completion_ratio,
                    "mean_return": (
                        float(np.mean(rewards)) if rewards else 0.0
                    ),
                    "mean_episode_length": (
                        float(np.mean(lengths)) if lengths else 0.0
                    ),
                    "bad_tracking_rate": (
                        reasons["bad_tracking"] / max(count, 1)
                    ),
                    "timeout_rate": reasons["timeout"] / max(count, 1),
                    "motion_end_rate": (
                        reasons["motion_end"] / max(count, 1)
                    ),
                }
            )
        sequence_summaries.sort(
            key=lambda summary: (
                float(summary["completion_ratio"]),
                float(summary["success_rate"]),
                float(summary["mean_episode_length"]),
                float(summary["mean_return"]),
                int(summary["sequence_id"]),
            )
        )
        for rank, summary in enumerate(sequence_summaries[:3], start=1):
            prefix = f"eval/worst_sequence_{rank}"
            for name, value in summary.items():
                result[f"{prefix}/{name}"] = value
        if video_path:
            result["eval/video_path"] = video_path

        eval_log_path = self.output_dir / "eval_metrics.jsonl"
        with eval_log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(result) + "\n")
        print(json.dumps(result, indent=2))
        if was_training:
            self.student_model.train()
        return result

    def _save(self, epoch: int, name: str) -> Path:
        return save_student_checkpoint(
            self.output_dir / "checkpoints" / name,
            model=self.student_model,
            ema_model=self.ema_model,
            optimizer=self.optimizer,
            student_cfg=self.student_cfg,
            dagger_cfg=self.cfg.to_dict(),
            epoch=epoch,
            global_step=self.global_step,
            replay_summary=self.replay.summary(),
        )

    def train(self) -> None:
        epoch_budget = int(self.cfg.num_epochs)
        start_epoch = self.resume_epoch_from
        best_eval_rank = self.initial_best_eval_rank
        best_train_action_mse: float | None = None
        print(f"[DAgger] training epochs: {start_epoch + 1}..{epoch_budget}", flush=True)
        try:
            prefilled = self.prefill_from_bc()
            log_path = self.output_dir / "dagger_log.jsonl"
            # A resumed run must preserve the source latest.ckpt until it has
            # completed and saved its first new epoch.
            if start_epoch == 0:
                self._save(epoch=-1, name="latest.ckpt")

            def finish_round(
                *,
                phase: str,
                epoch: int,
                collection: dict[str, Any],
                update: dict[str, Any],
                evaluation: dict[str, Any] | None = None,
            ) -> None:
                evaluation = evaluation or {}
                video_path = collection.get("video_path")
                record = {
                    "phase": phase,
                    "epoch": epoch,
                    "global_step": self.global_step,
                    **self.replay.summary(),
                    **collection,
                    **update,
                    **evaluation,
                }
                if prefilled > 0:
                    record["bc_prefilled_steps"] = prefilled
                    record.update(self.prefill_stats)
                with log_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(record) + "\n")
                print(json.dumps(record, indent=2))
                if self.logger is not None:
                    log_step = max(self.global_step, epoch + 1)
                    self.logger.log(record, step=log_step)
                    if video_path:
                        self.logger.log_video(
                            video_path, step=log_step, key="rollout_video"
                        )
                    eval_video_path = evaluation.get("eval/video_path")
                    if isinstance(eval_video_path, str):
                        self.logger.log_video(
                            eval_video_path, step=log_step, key="eval_video"
                        )

            # COLLECT_STEPS_BEFORE_TRAINING is a one-time online bootstrap,
            # before epoch 0. It is not a per-epoch override for STEPS_PER_EPOCH.
            bootstrap_steps = self.cfg.collect_steps_before_training
            if start_epoch == 0 and bootstrap_steps is not None and int(bootstrap_steps) > 0:
                print(
                    f"[DAgger] bootstrap collection before epoch 0: "
                    f"{int(bootstrap_steps)} transitions",
                    flush=True,
                )
                if self.cfg.data_mode == "fresh":
                    self.replay.clear()
                bootstrap_collection = (
                    self.collection_round(-1, self.replay)
                    if self.collection_round is not None
                    else self.collect_epoch(-1)
                )
                bootstrap_update = self.update_student(
                    int(bootstrap_collection["collected_steps"]) + prefilled
                )
                finish_round(
                    phase="bootstrap",
                    epoch=-1,
                    collection=bootstrap_collection,
                    update=bootstrap_update,
                )
                self._save(epoch=-1, name="latest.ckpt")
                if self.cfg.data_mode == "fresh":
                    self.replay.clear()

            for epoch in range(start_epoch, epoch_budget):
                print(
                    f"[DAgger] starting epoch {epoch + 1}/{epoch_budget}",
                    flush=True,
                )
                if self.cfg.data_mode == "fresh":
                    # Fresh-data semantics: train only this round's rollout.
                    # No episode/window survives from prior epochs.
                    self.replay.clear()
                current_replay = (
                    self.replay.empty_like()
                    if self.cfg.data_mode == "buffer_sample" and self.cfg.buffer_new_first
                    else None
                )
                collection = (
                    self.collection_round(
                        epoch, current_replay if current_replay is not None else self.replay
                    )
                    if self.collection_round is not None
                    else self.collect_epoch(epoch)
                )
                update_steps = int(collection["collected_steps"])
                if epoch == start_epoch and bootstrap_steps is None:
                    update_steps += prefilled
                update = self.update_student(
                    update_steps,
                    current_replay=current_replay,
                    target_steps=int(collection.get("collection_target_steps", 0)),
                )
                if current_replay is not None:
                    update.update(self.replay.retain_fraction_from(
                        current_replay,
                        float(self.cfg.buffer_retention_ratio),
                        int(self.cfg.seed) + epoch,
                    ))
                evaluation: dict[str, float | int | str | None] = {}
                eval_interval = int(self.cfg.eval_interval_epochs)
                saved_latest_for_eval = False
                if eval_interval > 0 and (epoch + 1) % eval_interval == 0:
                    if self.env is None and self.evaluation_round is None:
                        raise RuntimeError(
                            "eval_interval_epochs > 0 requires a dedicated evaluation worker"
                        )
                    # The isolated evaluator must see the just-updated model,
                    # not the previous epoch's latest.ckpt.
                    self._save(epoch=epoch, name="latest.ckpt")
                    saved_latest_for_eval = True
                    try:
                        evaluation = (
                            self.evaluation_round(epoch)
                            if self.evaluation_round is not None
                            else self.evaluate_student(epoch)
                        )
                        evaluation.setdefault("eval/failed", 0.0)
                    except Exception as eval_exc:
                        # Evaluation is diagnostic and runs after the updated
                        # checkpoint has already been saved. A transient eval
                        # worker/renderer failure must not discard an expensive
                        # collection-and-update round or terminate training.
                        error = f"{type(eval_exc).__name__}: {eval_exc}"
                        print(
                            f"[DAgger] evaluation failed at epoch {epoch + 1}; "
                            f"continuing training: {error}",
                            flush=True,
                        )
                        evaluation = {
                            "eval/failed": 1.0,
                            "eval/error": error,
                        }

                # Prefer independent closed-loop student performance. Training
                # action MSE is used only before the first successful eval, or
                # as the permanent fallback when periodic eval is disabled.
                best_checkpoint_updated = False
                if eval_interval > 0:
                    current_rank = _closed_loop_checkpoint_rank(evaluation)
                    if current_rank is not None and (
                        best_eval_rank is None or current_rank > best_eval_rank
                    ):
                        best_eval_rank = current_rank
                        self._save(epoch=epoch, name="best.ckpt")
                        best_checkpoint_updated = True
                    if best_eval_rank is not None:
                        evaluation.update(
                            {
                                "best_checkpoint/metric": (
                                    "eval_success_rate,completion_ratio,mean_return"
                                ),
                                "best_checkpoint/success_rate": best_eval_rank[0],
                                "best_checkpoint/completion_ratio": best_eval_rank[1],
                                "best_checkpoint/mean_return": best_eval_rank[2],
                            }
                        )
                    else:
                        # Guarantee best.ckpt exists before the first periodic
                        # eval (or while eval is transiently failing). The first
                        # successful closed-loop eval always supersedes this
                        # provisional training-loss selection.
                        action_mse_value = update.get(
                            "train_action_mse_error", update.get("action_mse")
                        )
                        if action_mse_value is not None:
                            action_mse = float(action_mse_value)
                            if np.isfinite(action_mse) and (
                                best_train_action_mse is None
                                or action_mse < best_train_action_mse
                            ):
                                best_train_action_mse = action_mse
                                self._save(epoch=epoch, name="best.ckpt")
                                best_checkpoint_updated = True
                            if best_train_action_mse is not None:
                                evaluation.update(
                                    {
                                        "best_checkpoint/metric": (
                                            "train_action_mse_error_provisional"
                                        ),
                                        "best_checkpoint/value": (
                                            best_train_action_mse
                                        ),
                                    }
                                )
                else:
                    action_mse_value = update.get(
                        "train_action_mse_error", update.get("action_mse")
                    )
                    if action_mse_value is not None:
                        action_mse = float(action_mse_value)
                        if np.isfinite(action_mse) and (
                            best_train_action_mse is None
                            or action_mse < best_train_action_mse
                        ):
                            best_train_action_mse = action_mse
                            self._save(epoch=epoch, name="best.ckpt")
                            best_checkpoint_updated = True
                        if best_train_action_mse is not None:
                            update.update(
                                {
                                    "best_checkpoint/metric": "train_action_mse_error",
                                    "best_checkpoint/value": best_train_action_mse,
                                }
                            )
                (evaluation if eval_interval > 0 else update)[
                    "best_checkpoint/updated"
                ] = float(best_checkpoint_updated)
                finish_round(
                    phase="epoch",
                    epoch=epoch,
                    collection=collection,
                    update=update,
                    evaluation=evaluation,
                )
                if not saved_latest_for_eval:
                    self._save(epoch=epoch, name="latest.ckpt")
                if (epoch + 1) % int(self.cfg.checkpoint_every_epochs) == 0:
                    # latest.ckpt was saved just above. Link it into a durable
                    # epoch snapshot without writing another ~1 GB model.
                    latest = self.output_dir / "checkpoints" / "latest.ckpt"
                    snapshot = self.output_dir / "checkpoints" / f"epoch={epoch + 1:04d}.ckpt"
                    temporary = snapshot.with_suffix(snapshot.suffix + ".tmp")
                    temporary.unlink(missing_ok=True)
                    try:
                        os.link(latest, temporary)
                    except OSError:
                        shutil.copy2(latest, temporary)
                    temporary.replace(snapshot)
                if self.cfg.data_mode == "fresh":
                    self.replay.clear()
        except BaseException as exc:
            print(
                f"[DAgger] training exited during epoch loop with "
                f"{type(exc).__name__}: {exc!r}",
                flush=True,
            )
            raise
        finally:
            if self.logger is not None:
                self.logger.close()
