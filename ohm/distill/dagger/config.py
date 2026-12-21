"""Configuration for the first OHM DAgger implementation."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass
class DAggerConfig:
    """Algorithm settings independent of the OHM experiment/environment config."""

    num_epochs: int = 20
    steps_per_epoch: int = 5_000
    # One bootstrap online collection before epoch 0. This is independent of
    # optional offline BC prefill; subsequent epochs collect steps_per_epoch.
    collect_steps_before_training: int | None = None
    max_sim_steps_per_epoch: int | None = None
    # End each environment after its first episode in a collection round.
    single_episode_per_env: bool = False

    # Collection workers are isolated processes. Each process creates a fresh
    # IsaacSim instance, so startup domain randomization is sampled again for
    # every collection round (and independently for every worker).
    num_workers: int = 1
    worker_devices: tuple[str, ...] = ()
    recreate_simulator_each_collection: bool = True
    # Shuffle the paired motion/contact template order once per collection
    # round before env_id % num_sequences assignment. All workers in a round
    # receive the same order; the core default stays deterministic/off.
    shuffle_seqs: bool = False
    # Match Vid2Dex collection semantics: augmentation is allowed, but the
    # expensive trajectory validation/replacement pass is not run online.
    collection_trajectory_validation: bool = False
    # Hindsight condition replacement for saved online transitions. This never
    # changes the condition used by the rollout/eval student, which is always
    # the reference object trajectory. When enabled, the saved actual
    # object(t+1) condition is paired with the action actually executed at t.
    # When disabled, the reference condition is paired with the expert action
    # queried at t.
    # Stage 1 defaults to standard DAgger: the condition saved for training is
    # exactly the same reference-motion condition consumed during rollout and
    # evaluation, and every visited state is supervised by the RL expert.
    # Stage 2 is enabled manually after loading a trained student checkpoint;
    # it stores actual/hindsight object conditions with executed-action labels.
    use_actual_condition: bool = False
    # In joint-layout students this same switch also saves actual base/q/qvel
    # as the robot condition. Proprio is always actual. Reference-only clean
    # teacher anchors are preserved. Online inference never sees future actuals.

    # ``pure_student`` visits student-policy states. It receives expert targets
    # with reference conditions and its own executed targets with hindsight
    # actual conditions.
    # ``teacher_mix`` visits per-step mixture-policy states. ``half_half``
    # follows GR00T's vectorized rollout: a fixed leading fraction of every
    # worker's environments executes the expert for the whole episode, while
    # the remaining environments execute the student for the whole episode.
    # The target follows the condition contract above.
    rollout_mode: str = "pure_student"
    expert_prob_start: float = 0.0
    expert_prob_end: float = 0.0
    expert_prob_decay: float = 1.0
    # Deterministic GR00T-style leading expert partition in every worker.
    # half_half: first floor(num_envs * keep_ratio) envs are expert and all
    # remaining envs are student. teacher_mix: the same leading partition is a
    # fixed clean expert anchor and the remaining envs use the per-step
    # scheduled mixture.
    keep_ratio: float = 0.5
    require_expert_labels: bool = True

    # Alternative episode-level mixing: student prefix followed by a permanent
    # expert suffix. OHM has no object_motion_start_step equivalent, so the
    # takeover time is bounded by the remaining reference-motion length.
    use_student_prefix_expert_takeover: bool = False
    takeover_max_prefix_steps: int | None = None
    takeover_expert_margin_steps: int = 20

    buffer_capacity: int = 200_000
    bc_prefill_steps: int = 10_000
    min_buffer_size_before_training: int = 1_000
    # Preserve every non-empty contiguous segment. This is deliberately
    # independent of reference-motion length so early failures remain useful.
    min_episode_len_to_save: int = 3
    batch_size: int = 32
    # GR00T-style current-rollout training: shuffle all windows from the fresh
    # collection and consume each exactly once per pass, then discard them.
    train_passes_per_collection: int = 1
    # Training-data retention/sampling is independent of rollout_mode:
    # fresh consumes the current collection without replacement and clears it;
    # buffer_sample retains episodes up to buffer_capacity and samples windows
    # with replacement from the cumulative buffer.
    data_mode: str = "buffer_sample"
    # Number of sampled batches relative to newly collected transitions in
    # buffer_sample mode. Ignored in fresh mode.
    update_batches_ratio: float = 1.0
    # Use every current-round window once; only fill a short round from older
    # replay, then retain a fraction of student/mixed episodes for future epochs.
    buffer_new_first: bool = False
    buffer_retention_ratio: float = 1.0
    student_lr: float | None = 8.0e-5

    checkpoint_every_epochs: int = 1
    seed: int = 42

    # Logging is local TensorBoard by default; WandB can be enabled with
    # logging_backend=wandb or both. Video is deliberately disabled unless an
    # epoch interval is set, because camera rendering is expensive.
    logging_backend: str = "tensorboard"
    wandb_project: str = "ohm-dagger"
    wandb_name: str | None = None
    wandb_entity: str | None = None
    wandb_group: str | None = None
    wandb_mode: str = "online"
    video_interval_epochs: int = 0
    video_steps: int = 500
    video_width: int = 1280
    video_height: int = 720
    video_camera_mode: str = "fixed"

    # Independent closed-loop evaluation. Eval always executes the student
    # policy only, never inserts transitions into the DAgGER replay, and may
    # optionally record one simulator video.
    eval_interval_epochs: int = 5
    eval_num_episodes: int = 64
    eval_video_interval_epochs: int = 5

    def validate(self) -> None:
        if self.logging_backend not in {"none", "tensorboard", "wandb", "both"}:
            raise ValueError(
                "logging_backend must be one of none/tensorboard/wandb/both, "
                f"got {self.logging_backend!r}"
            )
        if self.wandb_mode not in {"online", "offline", "disabled"}:
            raise ValueError("wandb_mode must be online, offline, or disabled")
        if self.video_interval_epochs < 0:
            raise ValueError("video_interval_epochs must be non-negative")
        for name in ("video_steps", "video_width", "video_height"):
            if int(getattr(self, name)) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.video_camera_mode not in {"cartesian", "fixed"}:
            raise ValueError("video_camera_mode must be cartesian or fixed")
        for name in ("eval_interval_epochs", "eval_video_interval_epochs"):
            if int(getattr(self, name)) < 0:
                raise ValueError(f"{name} must be non-negative")
        if int(self.eval_num_episodes) <= 0:
            raise ValueError("eval_num_episodes must be positive")
        if self.rollout_mode not in {"pure_student", "teacher_mix", "half_half"}:
            raise ValueError(
                "rollout_mode must be pure_student, teacher_mix, or half_half, "
                f"got {self.rollout_mode!r}"
            )
        if self.data_mode not in {"fresh", "buffer_sample"}:
            raise ValueError(
                "data_mode must be fresh or buffer_sample, "
                f"got {self.data_mode!r}"
            )
        if self.num_epochs <= 0:
            raise ValueError("num_epochs must be positive")
        if self.steps_per_epoch <= 0:
            raise ValueError("steps_per_epoch must be positive")
        if (
            self.collect_steps_before_training is not None
            and self.collect_steps_before_training <= 0
        ):
            raise ValueError("collect_steps_before_training must be positive when set")
        if self.max_sim_steps_per_epoch is not None and self.max_sim_steps_per_epoch <= 0:
            raise ValueError("max_sim_steps_per_epoch must be positive when set")
        if int(self.num_workers) <= 0:
            raise ValueError("num_workers must be positive")
        if self.worker_devices and len(self.worker_devices) != int(self.num_workers):
            raise ValueError("worker_devices must be empty or have one entry per worker")
        for name in ("expert_prob_start", "expert_prob_end"):
            value = float(getattr(self, name))
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1], got {value}")
        if not 0.0 <= float(self.keep_ratio) <= 1.0:
            raise ValueError(
                "keep_ratio must be in [0, 1], got "
                f"{self.keep_ratio}"
            )
        if not 0.0 < self.expert_prob_decay <= 1.0:
            raise ValueError("expert_prob_decay must be in (0, 1]")
        if self.takeover_max_prefix_steps is not None and self.takeover_max_prefix_steps < 0:
            raise ValueError("takeover_max_prefix_steps must be non-negative")
        if self.takeover_expert_margin_steps < 0:
            raise ValueError("takeover_expert_margin_steps must be non-negative")
        for name in (
            "buffer_capacity",
            "batch_size",
            "train_passes_per_collection",
            "checkpoint_every_epochs",
        ):
            if int(getattr(self, name)) <= 0:
                raise ValueError(f"{name} must be positive")
        for name in (
            "bc_prefill_steps",
            "min_buffer_size_before_training",
        ):
            if int(getattr(self, name)) < 0:
                raise ValueError(f"{name} must be non-negative")
        if int(self.min_episode_len_to_save) <= 0:
            raise ValueError("min_episode_len_to_save must be positive")
        if self.update_batches_ratio <= 0:
            raise ValueError("update_batches_ratio must be positive")
        if not 0.0 <= self.buffer_retention_ratio <= 1.0:
            raise ValueError("buffer_retention_ratio must be in [0, 1]")
        if self.buffer_new_first and self.data_mode != "buffer_sample":
            raise ValueError("buffer_new_first requires data_mode=buffer_sample")
        if self.data_mode == "fresh" and self.bc_prefill_steps != 0:
            raise ValueError(
                "data_mode=fresh uses only the current online collection; "
                "bc_prefill_steps must be 0"
            )
        if self.data_mode == "fresh":
            largest_fresh_collection = max(
                int(self.steps_per_epoch),
                int(self.collect_steps_before_training or 0),
            )
            if int(self.buffer_capacity) < largest_fresh_collection:
                raise ValueError(
                    "data_mode=fresh buffer_capacity must fit one complete fresh "
                    "collection: "
                    f"capacity={self.buffer_capacity}, "
                    f"required={largest_fresh_collection}"
                )

    def expert_probability(self, epoch: int) -> float:
        return max(
            float(self.expert_prob_end),
            float(self.expert_prob_start) * float(self.expert_prob_decay) ** int(epoch),
        )

    def needs_expert_execution(self, epoch: int) -> bool:
        return (
            self.use_student_prefix_expert_takeover
            or self.rollout_mode == "half_half"
            or (
                self.rollout_mode == "teacher_mix"
                and float(self.keep_ratio) > 0.0
            )
            or self.expert_probability(epoch) > 0.0
        )

    def to_dict(self) -> dict[str, object]:
        return asdict(self)
