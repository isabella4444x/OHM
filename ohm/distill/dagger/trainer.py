"""Synchronous online DAgger loop for the OHM DP3 student."""

from __future__ import annotations

from collections import defaultdict
import copy
import json
from pathlib import Path
import random
from typing import Any, Callable

import hydra
import numpy as np
import torch
from tqdm import tqdm

from ohm.distill.dagger.buffer import DAggerReplayBuffer
from ohm.distill.dagger.config import DAggerConfig
from ohm.distill.dagger.policy import save_student_checkpoint
from ohm.distill.dagger.state import PolicyStateBuilder, refresh_observations_after_manual_reset
from ohm.distill.dp3.dataset.base_dataset import BaseDataset


class DAggerTrainer:
    """Collect mixture-policy states and supervise every state with the expert.

    The initial implementation is deliberately synchronous: one simulator
    process alternates collection and updates. This keeps GPU usage predictable
    while the BC run is active and isolates the OHM state/action adaptation from
    future multiprocessing work.
    """

    def __init__(
        self,
        *,
        env: Any,
        expert_policy: Callable[[dict[str, torch.Tensor]], torch.Tensor] | None,
        expert_actor_obs_keys: list[str],
        student_model: torch.nn.Module,
        student_cfg: Any,
        optimizer: torch.optim.Optimizer,
        replay: DAggerReplayBuffer,
        state_builder: PolicyStateBuilder,
        cfg: DAggerConfig,
        output_dir: str | Path,
    ) -> None:
        cfg.validate()
        self.env = env
        self.expert_policy = expert_policy
        self.expert_actor_obs_keys = list(expert_actor_obs_keys)
        self.student_model = student_model
        self.student_cfg = student_cfg
        self.optimizer = optimizer
        self.replay = replay
        self.state_builder = state_builder
        self.cfg = cfg
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.device = torch.device(env.device)
        self.global_step = 0

        self.horizon = int(student_cfg.horizon)
        self.n_obs_steps = int(student_cfg.n_obs_steps)
        self.n_action_steps = int(student_cfg.n_action_steps)
        self.future_cond_offsets = tuple(
            int(value) for value in (student_cfg.get("future_cond_offsets", []) or [])
        )
        self.action_dim = int(student_cfg.policy.shape_meta.action.shape[0])
        self.action_clip = tuple(float(value) for value in student_cfg.task.dataset.action_clip)
        if int(env.dim_actions) != self.action_dim:
            raise ValueError(
                f"Student action_dim={self.action_dim} does not match env.dim_actions={env.dim_actions}"
            )
        if cfg.require_expert_labels and expert_policy is None:
            raise ValueError("require_expert_labels=true requires an expert checkpoint/policy")

        self.ema_model = None
        self.ema = None
        if bool(student_cfg.training.get("use_ema", False)):
            self.ema_model = copy.deepcopy(student_model).to(self.device)
            self.ema = hydra.utils.instantiate(student_cfg.ema, model=self.ema_model)

        random.seed(cfg.seed)
        np.random.seed(cfg.seed)
        torch.manual_seed(cfg.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(cfg.seed)

    def prefill_from_bc(self) -> int:
        target = min(int(self.cfg.bc_prefill_steps), int(self.cfg.buffer_capacity))
        if target <= 0:
            return 0
        dataset = hydra.utils.instantiate(self.student_cfg.task.dataset)
        if not isinstance(dataset, BaseDataset):
            raise TypeError(f"Expected BaseDataset for BC prefill, got {type(dataset)}")

        candidate_ids = sorted(
            getattr(dataset, "_train_episode_ids", range(len(dataset.episodes)))
        )
        random.Random(self.cfg.seed).shuffle(candidate_ids)
        added = 0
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
            added += self.replay.add_episode(episode)
        del dataset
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

    def collect_epoch(self, epoch: int) -> dict[str, float | int]:
        self.student_model.eval()
        env = self.env
        env.set_is_evaluating()
        all_env_ids = torch.arange(env.num_envs, device=self.device, dtype=torch.long)
        obs = refresh_observations_after_manual_reset(env, all_env_ids)
        episode_start_steps, _, motion_ends = self.state_builder.motion_bounds()

        initial_obs, _, _ = self.state_builder.build(
            episode_start_steps=episode_start_steps,
            build_conditions=False,
        )
        obs_history = {
            key: value.unsqueeze(1).expand(-1, self.n_obs_steps, *value.shape[1:]).clone()
            for key, value in initial_obs.items()
        }
        episode_buffers = [defaultdict(list) for _ in range(env.num_envs)]
        episode_steps = torch.zeros(env.num_envs, device=self.device, dtype=torch.long)
        takeover_steps = torch.zeros_like(episode_steps)
        if self.cfg.use_student_prefix_expert_takeover:
            takeover_steps = self._sample_takeover_steps(all_env_ids)

        expert_probability = self.cfg.expert_probability(epoch)
        target_steps = int(self.cfg.steps_per_epoch)
        max_motion_length = int((motion_ends - episode_start_steps).max().item())
        max_sim_steps = self.cfg.max_sim_steps_per_epoch
        if max_sim_steps is None:
            max_sim_steps = max(max_motion_length, 3 * max(1, target_steps // env.num_envs))

        saved_steps = 0
        saved_episodes = 0
        discarded_episodes = 0
        expert_exec_count = 0
        executed_count = 0
        pbar = tqdm(total=max_sim_steps, desc=f"DAgger collect epoch {epoch}", leave=False)
        for _ in range(max_sim_steps):
            if saved_steps >= target_steps:
                break
            pbar.update(1)
            pre_motion_steps, _, pre_motion_ends = self.state_builder.motion_bounds()
            current_obs, policy_cond, future_cond = self.state_builder.build(
                episode_start_steps=episode_start_steps,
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
                use_expert = episode_steps >= takeover_steps
            elif expert_action is not None:
                use_expert = torch.rand(env.num_envs, device=self.device) < expert_probability
            else:
                use_expert = torch.zeros(env.num_envs, device=self.device, dtype=torch.bool)
            if expert_action is None:
                executed_action = student_action
                label_action = student_action
            else:
                executed_action = torch.where(
                    use_expert.unsqueeze(-1), expert_action, student_action
                )
                # Standard DAgger invariant: every visited state keeps the expert
                # action as its label, regardless of which policy was executed.
                label_action = expert_action

            # Store the condition corresponding to the current action index.
            condition_index = self.n_obs_steps - 1
            for env_id in range(env.num_envs):
                buffer = episode_buffers[env_id]
                for key, value in current_obs.items():
                    buffer[key].append(value[env_id].detach().cpu().numpy())
                for key, value in policy_cond.items():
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
            episode_steps += 1
            expert_exec_count += int(use_expert.sum().item())
            executed_count += int(env.num_envs)

            motion_ended = pre_motion_steps + 1 >= pre_motion_ends
            rollout_done = dones.bool() | motion_ended.bool()
            done_ids = rollout_done.nonzero(as_tuple=False).flatten()
            for env_id in done_ids.detach().cpu().tolist():
                buffer = episode_buffers[env_id]
                length = len(buffer["expert_action"])
                if length >= int(self.cfg.min_episode_len_to_save):
                    episode = {
                        field: np.stack(values)
                        for field, values in buffer.items()
                    }
                    saved_steps += self.replay.add_episode(episode)
                    saved_episodes += 1
                else:
                    discarded_episodes += 1
                episode_buffers[env_id] = defaultdict(list)

            manual_reset_ids = (motion_ended.bool() & ~dones.bool()).nonzero(
                as_tuple=False
            ).flatten()
            if manual_reset_ids.numel() > 0:
                obs = refresh_observations_after_manual_reset(env, manual_reset_ids)

            if done_ids.numel() > 0:
                episode_steps[done_ids] = 0
                current_steps, _, _ = self.state_builder.motion_bounds()
                episode_start_steps[done_ids] = current_steps[done_ids]
                if self.cfg.use_student_prefix_expert_takeover:
                    sampled = self._sample_takeover_steps(done_ids)
                    takeover_steps[done_ids] = sampled[done_ids]
                reset_obs, _, _ = self.state_builder.build(
                    episode_start_steps=episode_start_steps,
                    build_conditions=False,
                )
                for key, value in reset_obs.items():
                    obs_history[key][done_ids] = value[done_ids].unsqueeze(1).expand(
                        -1, self.n_obs_steps, *value.shape[1:]
                    )
            pbar.set_postfix(saved=saved_steps, buffer=len(self.replay))
        pbar.close()
        return {
            "collected_steps": saved_steps,
            "saved_episodes": saved_episodes,
            "discarded_episodes": discarded_episodes,
            "expert_probability": expert_probability,
            "expert_execution_fraction": (
                expert_exec_count / executed_count if executed_count else 0.0
            ),
        }

    def update_student(self, new_steps: int) -> dict[str, float | int]:
        if len(self.replay) < max(self.cfg.batch_size, self.cfg.min_buffer_size_before_training):
            return {"num_update_batches": 0, "train_loss": float("nan")}
        # ``update_batches_ratio`` is an update-to-new-data ratio, not a full
        # replay pass. A full pass would make every epoch progressively more
        # expensive as the online buffer grows.
        num_batches = max(
            1,
            int(
                (int(new_steps) / int(self.cfg.batch_size))
                * float(self.cfg.update_batches_ratio)
            ),
        )
        self.student_model.train()
        losses: list[float] = []
        for _ in tqdm(range(num_batches), desc="DAgger update", leave=False):
            batch = self.replay.sample_batch(
                int(self.cfg.batch_size),
                horizon=self.horizon,
                n_obs_steps=self.n_obs_steps,
                n_action_steps=self.n_action_steps,
                future_cond_offsets=self.future_cond_offsets,
                action_clip=self.action_clip,
                device=self.device,
            )
            loss, _ = self.student_model.compute_loss(batch)
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.optimizer.step()
            if self.ema is not None:
                self.ema.step(self.student_model)
            losses.append(float(loss.detach().item()))
            self.global_step += 1
        return {
            "num_update_batches": num_batches,
            "train_loss": float(np.mean(losses)),
        }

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
        prefilled = self.prefill_from_bc()
        log_path = self.output_dir / "dagger_log.jsonl"
        self._save(epoch=-1, name="latest.ckpt")
        for epoch in range(int(self.cfg.num_epochs)):
            collection = self.collect_epoch(epoch)
            update_steps = int(collection["collected_steps"])
            if epoch == 0:
                update_steps += prefilled
            update = self.update_student(update_steps)
            record = {
                "epoch": epoch,
                "global_step": self.global_step,
                "bc_prefilled_steps": prefilled,
                **self.replay.summary(),
                **collection,
                **update,
            }
            with log_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record) + "\n")
            print(json.dumps(record, indent=2))
            self._save(epoch=epoch, name="latest.ckpt")
            if (epoch + 1) % int(self.cfg.checkpoint_every_epochs) == 0:
                self._save(epoch=epoch, name=f"epoch={epoch + 1:04d}.ckpt")
