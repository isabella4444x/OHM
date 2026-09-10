"""Student/expert loading and checkpoint helpers for OHM DAgger."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Sequence

import dill
import hydra
from hydra import compose, initialize_config_module
from omegaconf import DictConfig, OmegaConf
import torch

from ohm.distill.dp3.dataset.base_dataset import BaseDataset


OmegaConf.register_new_resolver("eval", eval, replace=True)


def compose_student_config(
    config_name: str = "train_ohm_dp3",
    overrides: Sequence[str] = (),
) -> DictConfig:
    """Compose the regular OHM DP3 config without launching its training workspace."""
    with initialize_config_module(config_module="ohm.distill.dp3.config", version_base=None):
        return compose(config_name=config_name, overrides=list(overrides))


def _effective_shape_meta(cfg: DictConfig) -> dict[str, Any]:
    """Return only inputs enabled by this policy's runtime contract.

    Task shape metadata declares optional modalities so Hydra can enable them
    without replacing the whole mapping.  Disabled entries must not make an
    otherwise compatible checkpoint fail the DAgger augmentation check.
    """
    shape_meta = copy.deepcopy(
        OmegaConf.to_container(cfg.policy.shape_meta, resolve=True)
    )
    if not isinstance(shape_meta, dict):
        raise TypeError("policy.shape_meta must resolve to a mapping")
    obs_meta = shape_meta.get("obs")
    if isinstance(obs_meta, dict):
        use_depth = bool(OmegaConf.select(cfg, "policy.use_depth", default=False))
        if not use_depth:
            obs_meta.pop("depth_image", None)
        use_robot_pc = bool(
            OmegaConf.select(
                cfg,
                "policy.use_synthetic_robot_pointcloud",
                default=True,
            )
        )
        if not use_robot_pc:
            obs_meta.pop("synthetic_robot_pointcloud", None)
    return shape_meta


def _apply_requested_training_augmentation(
    checkpoint_cfg: DictConfig,
    requested_cfg: DictConfig,
    *,
    config_name: str,
) -> DictConfig:
    """Use a requested config's train-only augmentation with checkpoint weights.

    DAgGER historically treated the checkpoint config as authoritative and
    silently ignored ``--student-config-name``.  That made it impossible to
    start condition-augmented DAgGER from a compatible clean BC/DAgGER model.
    Keep the checkpoint architecture and data contract, but replace its
    augmentation block after verifying that the requested shape contract is
    identical.
    """
    checkpoint_shapes = _effective_shape_meta(checkpoint_cfg)
    requested_shapes = _effective_shape_meta(requested_cfg)
    if checkpoint_shapes != requested_shapes:
        raise ValueError(
            "Requested student config cannot be applied to this checkpoint: "
            f"shape_meta mismatch for {config_name!r}. "
            f"checkpoint={checkpoint_shapes}, requested={requested_shapes}"
        )

    requested_augmentation = OmegaConf.select(
        requested_cfg, "policy.augmentation", default={}
    )
    OmegaConf.update(
        checkpoint_cfg,
        "policy.augmentation",
        copy.deepcopy(requested_augmentation),
        force_add=True,
    )
    top_level_augmentation = OmegaConf.select(
        requested_cfg, "augmentation", default=None
    )
    if top_level_augmentation is not None:
        OmegaConf.update(
            checkpoint_cfg,
            "augmentation",
            copy.deepcopy(top_level_augmentation),
            force_add=True,
        )
    print(
        "[DAgger] policy augmentation loaded from requested student config: "
        f"{config_name}",
        flush=True,
    )
    return checkpoint_cfg


def load_student(
    *,
    checkpoint: str | Path | None,
    device: str | torch.device,
    config_name: str = "train_ohm_dp3",
    config_overrides: Sequence[str] = (),
) -> tuple[torch.nn.Module, DictConfig, dict[str, Any] | None]:
    """Load a BC student or initialize a new DP3 model plus dataset normalizer."""
    payload: dict[str, Any] | None = None
    if checkpoint is not None:
        checkpoint_path = Path(checkpoint).expanduser().resolve()
        payload = torch.load(
            checkpoint_path.open("rb"), pickle_module=dill, map_location="cpu"
        )
        cfg = payload.get("cfg", payload.get("config"))
        if cfg is None:
            raise KeyError(f"Student checkpoint has no cfg/config: {checkpoint_path}")
        if isinstance(cfg, dict):
            cfg = OmegaConf.create(cfg)
        # A non-default requested config (or explicit overrides) is meaningful
        # even when model weights come from a checkpoint.  Only the train-time
        # augmentation block is replaced; architecture remains checkpoint-owned.
        if config_name != "train_ohm_dp3" or config_overrides:
            requested_cfg = compose_student_config(config_name, config_overrides)
            cfg = _apply_requested_training_augmentation(
                cfg,
                requested_cfg,
                config_name=config_name,
            )
    else:
        cfg = compose_student_config(config_name, config_overrides)

    OmegaConf.set_struct(cfg, False)
    from ohm.distill.dp3.base_frame import validate_student_base_frame
    validate_student_base_frame(cfg)
    model = hydra.utils.instantiate(cfg.policy)
    if payload is not None:
        state_dicts = payload.get("state_dicts", {})
        # Start DAgger from the deployable EMA policy when available, matching
        # the existing eval_distill.py behavior.
        state_key = "ema_model" if "ema_model" in state_dicts else "model"
        if state_key not in state_dicts:
            raise KeyError(f"Student checkpoint has no model state: {checkpoint}")
        model.load_state_dict(state_dicts[state_key])
    else:
        if cfg.get("dagger_normalizer", "dataset") == "fixed":
            from ohm.distill.dp3.model.common.normalizer import LinearNormalizer, SingleFieldLinearNormalizer
            normalizer = LinearNormalizer()
            keys = set(cfg.shape_meta.obs) | set(cfg.shape_meta.cond) | {"action"}
            for key in keys:
                normalizer[key] = SingleFieldLinearNormalizer.create_identity()
            # Diffusion clips normalized predictions to [-1,1]. Cover the
            # configured executable label range rather than clipping actions
            # accidentally to [-1,1] in physical policy-output units.
            bounds = torch.tensor(list(cfg.task.dataset.action_clip), dtype=torch.float32)
            normalizer.fit({"action": bounds[:, None].expand(-1, model.action_dim)}, mode="limits")
            model.set_normalizer(normalizer)
        else:
            dataset = hydra.utils.instantiate(cfg.task.dataset)
            if not isinstance(dataset, BaseDataset):
                raise TypeError(f"Expected BaseDataset, got {type(dataset)}")
            model.set_normalizer(dataset.get_normalizer())
            del dataset

    model.to(device)
    return model, cfg, payload


def make_optimizer(model: torch.nn.Module, cfg: DictConfig, lr: float | None):
    optimizer_cfg = copy.deepcopy(cfg.optimizer)
    if lr is not None:
        optimizer_cfg.lr = float(lr)
    return hydra.utils.instantiate(optimizer_cfg, params=model.parameters())


def save_student_checkpoint(
    path: str | Path,
    *,
    model: torch.nn.Module,
    ema_model: torch.nn.Module | None,
    optimizer: torch.optim.Optimizer,
    student_cfg: DictConfig,
    dagger_cfg: dict[str, object],
    epoch: int,
    global_step: int,
    replay_summary: dict[str, int | float],
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state_dicts = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
    }
    if ema_model is not None:
        state_dicts["ema_model"] = ema_model.state_dict()
    payload = {
        "cfg": student_cfg,
        "dagger_cfg": dagger_cfg,
        "state_dicts": state_dicts,
        "epoch": int(epoch),
        "global_step": int(global_step),
        "replay_summary": replay_summary,
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary.open("wb"), pickle_module=dill)
    temporary.replace(path)
    return path
