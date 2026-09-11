import copy
import logging
from typing import Dict, Sequence

import torch
import torch.nn.functional as F
from typing import Any
from einops import reduce

from ohm.distill.dp3.model.common.normalizer import LinearNormalizer
from ohm.distill.dp3.policy.base_policy import BasePolicy
from ohm.distill.dp3.model.diffusion.conditional_unet1d import ConditionalUnet1D
from ohm.distill.dp3.model.diffusion.mask_generator import LowdimMaskGenerator
from ohm.distill.dp3.common.pytorch_util import dict_apply
from ohm.distill.dp3.common.model_util import print_params
from ohm.distill.dp3.model.vision.pointnet_extractor import create_obs_cond_encoders
from ohm.distill.dp3.augmentation import augment_rotation
from ohm.distill.dp3.action_layout import get_action_layout

logger = logging.getLogger(__name__)


class DP3(BasePolicy):

    def __init__(
            self,
            shape_meta: dict,
            noise_scheduler: Any,
            horizon,
            n_action_steps,
            n_obs_steps,
            num_inference_steps=None,
            diffusion_step_embed_dim=256,
            down_dims=(256, 512, 1024),
            kernel_size=5,
            n_groups=8,
            condition_type="film",
            use_down_condition=True,
            use_mid_condition=True,
            use_up_condition=True,
            encoder_output_dim=256,
            use_pc_color=False,
            encoder_type="dp3",
            pointcloud_encoder_cfg=None,
            obs_pointcloud_encoder_cfg=None,
            cond_pointcloud_encoder_cfg=None,
            share_encoder: bool = False,
            use_pointcloud_source_mask: bool = True,
            use_synthetic_robot_pointcloud: bool = True,
            use_observation_pointcloud: bool = True,
            use_depth: bool = False,
            depth_encoder_cfg: dict | None = None,
            future_cond_offsets: Sequence[int] | None = None,
            temporal_stride: int = 1,
            n_prio_steps: int | None = None,
            apply_action_loss_mask: bool = False,
            augmentation: dict | None = None,
            use_joints_condition: bool = False,
            joints_relative_base: bool = False,
            joints_condition_mode: str = "q_qvel",
            condition_rotation_anchor: str = "actual",
            mask_vis_cond: bool = False,
            with_key_pose: bool = False,
            # parameters passed to step
            **kwargs):
        super().__init__()
        self.use_joints_condition = bool(use_joints_condition)
        self.joints_relative_base = bool(joints_relative_base)
        self.joints_condition_mode = joints_condition_mode
        self.condition_rotation_anchor = condition_rotation_anchor
        self.mask_vis_cond = bool(mask_vis_cond)
        self.with_key_pose = bool(with_key_pose)
        if self.joints_relative_base and not self.use_joints_condition:
            raise ValueError("joints_relative_base requires use_joints_condition")
        if self.use_joints_condition:
            dims = (93, 38 if joints_condition_mode == "q_only" else 67) if self.joints_relative_base else (100, 65)
            dims = (dims[0], dims[1] + (28 if self.with_key_pose else 0))
            if tuple(shape_meta['obs']['proprio']['shape']) != (dims[0],) or tuple(shape_meta['cond']['motion_condition']['shape']) != (dims[1],):
                raise ValueError(f"Joint layout requires proprio/motion_condition={dims}")
            unsafe = ("augment_proprio", "augment_left_right_mirror",
                      "mask_motion_condition_fingers", "mask_inactive_hand")
            if any((augmentation or {}).get(key, False) for key in unsafe):
                raise ValueError("Joint layout cannot use legacy body/hand slice augmentation; disable it")

        self.condition_type = condition_type

        # Parse shape_meta
        action_shape = shape_meta['action']['shape']
        self.action_shape = action_shape
        if len(action_shape) == 1:
            action_dim = action_shape[0]
        elif len(action_shape) == 2:  # use multiple hands
            action_dim = action_shape[0] * action_shape[1]
        else:
            raise NotImplementedError(
                f"Unsupported action shape {action_shape}")

        # Extract obs and cond shapes
        obs_shape_meta = shape_meta['obs']
        cond_shape_meta = shape_meta['cond']
        obs_dict = dict_apply(obs_shape_meta, lambda x: x['shape'])
        cond_dict = dict_apply(cond_shape_meta, lambda x: x['shape'])

        # Create obs and cond encoders
        obs_encoder, cond_encoder = create_obs_cond_encoders(
            obs_space=obs_dict,
            cond_space=cond_dict,
            mask_vis_cond=self.mask_vis_cond,
            out_channel=encoder_output_dim,
            pointcloud_encoder_cfg=pointcloud_encoder_cfg,
            obs_pointcloud_encoder_cfg=obs_pointcloud_encoder_cfg,
            cond_pointcloud_encoder_cfg=cond_pointcloud_encoder_cfg,
            encoder_type=encoder_type,
            share_encoder=share_encoder,
            use_pointcloud_source_mask=use_pointcloud_source_mask,
            use_synthetic_robot_pointcloud=use_synthetic_robot_pointcloud,
            use_observation_pointcloud=use_observation_pointcloud,
            use_depth=use_depth,
            depth_encoder_cfg=depth_encoder_cfg,
        )

        # Compute dimensions
        obs_feature_dim = obs_encoder.output_shape()
        cond_feature_dim = cond_encoder.output_shape()
        n_prio_steps = int(n_obs_steps if n_prio_steps is None else n_prio_steps)
        if n_prio_steps < 1 or int(n_obs_steps) < 1:
            raise ValueError("n_prio_steps and n_obs_steps must be positive")
        if n_prio_steps != n_obs_steps and "cross_attention" in self.condition_type:
            raise NotImplementedError("Unequal proprio/visual histories currently require FiLM conditioning")
        
        offsets = tuple(sorted({int(offset) for offset in (future_cond_offsets or [])}))
        temporal_stride = int(temporal_stride)
        if temporal_stride < 1:
            raise ValueError("temporal_stride must be positive.")
        if any(offset < 0 for offset in offsets):
            raise ValueError("future_cond_offsets must be non-negative integers.")
        if offsets and "cross_attention" in self.condition_type:
            raise NotImplementedError(
                "future_cond_offsets is not supported with cross_attention condition types."
            )

        # obs -> global_cond, cond -> local_cond
        input_dim = action_dim
        local_cond_dim = cond_feature_dim
        if "cross_attention" in self.condition_type:
            global_cond_dim = obs_feature_dim
        else:
            global_cond_dim = (obs_feature_dim * n_obs_steps
                               + obs_encoder.state_output_dim * (n_prio_steps - n_obs_steps))
        if offsets:
            global_cond_dim += cond_feature_dim * len(offsets)

        self.use_pc_color = use_pc_color
        self.encoder_type = encoder_type
        logger.info(f"[DP3] use_pc_color: {self.use_pc_color}")
        logger.info(f"[DP3] encoder_type: {self.encoder_type}")
        logger.info(f"[DP3] share_encoder: {share_encoder}")
        logger.info(f"[DP3] use_pointcloud_source_mask: {use_pointcloud_source_mask}")
        logger.info(f"[DP3] use_synthetic_robot_pointcloud: {use_synthetic_robot_pointcloud}")
        logger.info(f"[DP3] use_observation_pointcloud: {use_observation_pointcloud}")
        logger.info(f"[DP3] use_depth: {use_depth}")
        logger.info(f"[DP3] obs_feature_dim: {obs_feature_dim}, cond_feature_dim: {cond_feature_dim}")
        logger.info(f"[DP3] history frames: proprio={n_prio_steps}, visual={n_obs_steps}; global_cond_dim={global_cond_dim}")

        model = self._create_action_model(
            input_dim=input_dim,
            local_cond_dim=local_cond_dim,
            global_cond_dim=global_cond_dim,
            diffusion_step_embed_dim=diffusion_step_embed_dim,
            down_dims=down_dims,
            kernel_size=kernel_size,
            n_groups=n_groups,
            condition_type=condition_type,
            use_down_condition=use_down_condition,
            use_mid_condition=use_mid_condition,
            use_up_condition=use_up_condition,
        )

        self.obs_encoder = obs_encoder
        self.cond_encoder = cond_encoder
        self.model = model
        self.noise_scheduler = noise_scheduler
        self.future_cond_offsets = offsets
        self.future_cond_dim = cond_feature_dim * len(offsets)
        if offsets:
            self.future_offset_encoder = torch.nn.Sequential(
                torch.nn.Linear(1, cond_feature_dim),
                torch.nn.Mish(),
                torch.nn.Linear(cond_feature_dim, cond_feature_dim),
            )
            self.register_buffer(
                "future_cond_offset_tensor",
                (
                    torch.tensor(offsets, dtype=torch.float32) / float(temporal_stride)
                ).view(1, len(offsets), 1),
                persistent=False,
            )
        else:
            self.future_offset_encoder = None
            self.register_buffer(
                "future_cond_offset_tensor",
                torch.zeros((1, 0, 1), dtype=torch.float32),
                persistent=False,
            )
        
        self.noise_scheduler_pc = copy.deepcopy(noise_scheduler)
        self.mask_generator = LowdimMaskGenerator(action_dim=action_dim,
                                                  obs_dim=0,
                                                  max_n_obs_steps=n_obs_steps,
                                                  fix_obs_steps=True,
                                                  action_visible=False)

        self.normalizer = LinearNormalizer()
        self.horizon = horizon
        self.obs_feature_dim = obs_feature_dim
        self.cond_feature_dim = cond_feature_dim
        self.action_dim = action_dim
        self.n_action_steps = n_action_steps
        self.n_obs_steps = n_obs_steps
        self.n_prio_steps = n_prio_steps
        self.temporal_stride = temporal_stride
        self.apply_action_loss_mask = bool(apply_action_loss_mask)
        self.action_start_index = (self.n_obs_steps - 1) * self.temporal_stride
        self.prediction_start_index = self.action_start_index
        if self.action_start_index + self.n_action_steps > self.horizon:
            raise ValueError(
                "Dense action horizon is too short for the strided observation history and "
                "execution chunk: "
                f"action_start_index={self.action_start_index}, "
                f"n_action_steps={self.n_action_steps}, horizon={self.horizon}"
            )
        self.kwargs = kwargs
        self.aug_cfg = augmentation or {}

        if num_inference_steps is None:
            num_inference_steps = noise_scheduler.config.num_train_timesteps
        self.num_inference_steps = num_inference_steps

        print_params(self)

    def _create_action_model(self, **kwargs):
        return ConditionalUnet1D(**kwargs)

    def action_target(self, actions):
        return actions

    def forward(self, batch: Dict[str, torch.Tensor]):
        """DDP-visible training forward; delegates to the diffusion objective."""
        return self.compute_loss(batch)

    # ========= inference  ============
    def conditional_sample(
            self,
            condition_data,
            condition_mask,
            condition_data_pc=None,
            condition_mask_pc=None,
            local_cond=None,
            global_cond=None,
            generator=None,
            # keyword arguments to scheduler.step
            **kwargs):
        model = self.model
        scheduler = self.noise_scheduler

        trajectory = torch.randn(size=condition_data.shape,
                                 dtype=condition_data.dtype,
                                 device=condition_data.device)

        # set step values
        scheduler.set_timesteps(self.num_inference_steps)

        for t in scheduler.timesteps:
            # 1. apply conditioning
            trajectory[condition_mask] = condition_data[condition_mask]

            model_output = model(sample=trajectory,
                                 timestep=t,
                                 local_cond=local_cond,
                                 global_cond=global_cond)

            # 3. compute previous image: x_t -> x_t-1
            trajectory = scheduler.step(
                model_output,
                t,
                trajectory,
            ).prev_sample

        # finally make sure conditioning is enforced
        trajectory[condition_mask] = condition_data[condition_mask]

        return trajectory


    def _normalize_observations(
        self, obs_dict: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        """Normalize only enabled observation sources, before encoding.

        Online adapters can provide a superset of the offline dataset fields.
        Disabled sources need no checkpoint normalizer and must not be looked
        up there. Keep enabled sources strict: missing data/stats are errors.
        """
        enabled = {
            "observation_pointcloud": self.obs_encoder.use_observation_pointcloud,
            "synthetic_robot_pointcloud": self.obs_encoder.use_robot_pc,
            "depth_image": self.obs_encoder.use_depth,
        }
        required = {"proprio"} | {key for key, active in enabled.items() if active}
        if self.obs_encoder.sequence_onehot_dim > 0:
            required.add("sequence_onehot")
        missing = required.difference(obs_dict)
        if missing:
            raise KeyError(f"Missing enabled DP3 observation inputs: {sorted(missing)}")
        selected = {
            key: value for key, value in obs_dict.items()
            if enabled.get(key, True)
        }
        return self.normalizer.normalize(selected)

    def _encode_obs_history(self, nobs: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Encode each source only for its own history, ending at current t."""
        batch_size = nobs["proprio"].shape[0]
        lowdim_keys = {"proprio", "sequence_onehot"}
        for key, value in nobs.items():
            expected = self.n_prio_steps if key in lowdim_keys else self.n_obs_steps
            if value.shape[1] != expected:
                raise ValueError(f"{key} history has {value.shape[1]} frames; expected {expected}")
        flattened = dict_apply(nobs, lambda x: x.reshape(-1, *x.shape[2:]))
        if self.n_prio_steps == self.n_obs_steps:
            # Old checkpoints retain identical parameter shapes and ordering.
            features = self.obs_encoder(flattened)
            if "cross_attention" in self.condition_type:
                return features.reshape(batch_size, self.n_obs_steps, -1)
            return features.reshape(batch_size, -1)
        features = []
        pc = self.obs_encoder.encode_pointcloud(flattened)
        if pc is not None:
            features.append(pc.reshape(batch_size, -1))
        features.append(self.obs_encoder.encode_proprio(flattened).reshape(batch_size, -1))
        if self.obs_encoder.depth_encoder is not None:
            features.append(self.obs_encoder.depth_encoder(flattened["depth_image"]).reshape(batch_size, -1))
        return torch.cat(features, dim=-1)

    def predict_action(
        self,
        obs_dict: Dict[str, torch.Tensor],
        cond_dict: Dict[str, torch.Tensor],
        future_cond_dict: Dict[str, torch.Tensor] | None = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            obs_dict: observation dict (proprio, observation_pointcloud, synthetic_robot_pointcloud)
            cond_dict: condition dict (motion_condition, condition_pointcloud)
        Returns:
            result dict with "action" key
        """
        if self.joints_relative_base:
            from ohm.distill.dp3.joints_condition import relative_joint_inputs
            obs_dict, cond_dict, future_cond_dict = relative_joint_inputs(
                obs_dict, cond_dict, future_cond_dict,
                reference_anchor_index=0,
                joints_condition_mode=self.joints_condition_mode,
                condition_rotation_anchor=self.condition_rotation_anchor,
                with_key_pose=self.with_key_pose, n_obs_steps=self.n_obs_steps,
            )
        # Normalize inputs
        nobs = self._normalize_observations(obs_dict)
        ncond = self._normalize_conditions(cond_dict)
        nfuture = self._normalize_conditions(future_cond_dict) if future_cond_dict is not None else None
        
        value = next(iter(nobs.values()))
        B = value.shape[0]
        T = self.horizon
        To = self.n_obs_steps
        Da = self.action_dim

        device = self.device
        dtype = self.dtype

        global_cond = self._encode_obs_history(nobs)
        if "cross_attention" not in self.condition_type:
            future_global_cond = self._encode_future_cond(nfuture, B)
            if future_global_cond is not None:
                global_cond = torch.cat([global_cond, future_global_cond], dim=-1)
        
        # Encode cond -> local_cond (horizon frames)
        # EXPERIMENT: Disable local_cond
        this_ncond = dict_apply(ncond, lambda x: x[:, :T, ...].reshape(-1, *x.shape[2:]))
        ncond_features = self.cond_encoder(this_ncond)  # (B*T, cond_feature_dim)
        local_cond = ncond_features.reshape(B, T, -1)  # (B, T, cond_feature_dim)
        # local_cond = None  # EXPERIMENT: No local cond

        # Setup diffusion conditioning
        cond_data = torch.zeros(size=(B, T, Da), device=device, dtype=dtype)
        cond_mask = torch.zeros_like(cond_data, dtype=torch.bool)

        # Run sampling
        nsample = self.conditional_sample(cond_data,
                                          cond_mask,
                                          local_cond=local_cond,
                                          global_cond=global_cond,
                                          **self.kwargs)

        # Unnormalize prediction
        naction_pred = nsample[..., :Da]
        action_pred = self.normalizer['action'].unnormalize(naction_pred)

        # Observation samples are separated by temporal_stride dense control
        # steps. The newest observation therefore aligns with this dense action
        # index rather than n_obs_steps - 1.
        start = self.action_start_index
        end = start + self.n_action_steps
        action = action_pred[:, start:end]

        return {
            'action': action,
            'action_pred': action_pred,
        }

    # ========= training  ============
    def set_normalizer(self, normalizer: LinearNormalizer):
        self.normalizer.load_state_dict(normalizer.state_dict())

    def _normalize_conditions(self, condition):
        # Mask all visual goals, in both dense and extra-future windows.
        if self.mask_vis_cond:
            condition = {"motion_condition": condition["motion_condition"]}
        return self.normalizer.normalize(condition)

    def compute_loss(self, batch):
        """Compute diffusion loss with obs as global_cond and cond as local_cond."""
        if self.joints_relative_base:
            from ohm.distill.dp3.joints_condition import relative_joint_inputs
            obs, cond, future = relative_joint_inputs(
                batch['obs'], batch['cond'], batch.get('future_cond'),
                reference_anchor_index=0,
                joints_condition_mode=self.joints_condition_mode,
                condition_rotation_anchor=self.condition_rotation_anchor,
                with_key_pose=self.with_key_pose, n_obs_steps=self.n_obs_steps,
            )
            batch = dict(batch, obs=obs, cond=cond)
            if future is not None:
                batch['future_cond'] = future
        batch = self._augment_batch(batch)
        # Normalize inputs
        nobs = self._normalize_observations(batch['obs'])
        ncond = self._normalize_conditions(batch['cond'])
        nfuture = self._normalize_conditions(batch['future_cond']) if 'future_cond' in batch else None
        nactions = self.normalizer['action'].normalize(batch['action'])
        
        # Apply masking on normalized data (set to 0)
        nobs, ncond, nfuture, inactive_hand_loss_mask = self._apply_mask(
            nobs,
            ncond,
            future_cond=nfuture,
            batch_action_loss_mask=batch.get('action_loss_mask'),
        )
        
        batch_size = nactions.shape[0]
        horizon = nactions.shape[1]

        global_cond = self._encode_obs_history(nobs)
        if "cross_attention" not in self.condition_type:
            future_global_cond = self._encode_future_cond(nfuture, batch_size)
            if future_global_cond is not None:
                global_cond = torch.cat([global_cond, future_global_cond], dim=-1)
        
        # Encode cond -> local_cond (horizon frames)
        # EXPERIMENT: Disable local_cond
        this_ncond = dict_apply(ncond, lambda x: x.reshape(-1, *x.shape[2:]))
        ncond_features = self.cond_encoder(this_ncond)  # (B*horizon, cond_feature_dim)
        local_cond = ncond_features.reshape(batch_size, horizon, -1)  # (B, horizon, cond_feature_dim)
        # local_cond = None  # EXPERIMENT: No local cond

        # Setup trajectory and conditioning
        trajectory = nactions
        cond_data = trajectory

        # Generate inpainting mask
        condition_mask = self.mask_generator(trajectory.shape)

        # Sample noise
        noise = torch.randn(trajectory.shape, device=trajectory.device)

        # Sample random timesteps
        timesteps = torch.randint(
            0,
            self.noise_scheduler.config.num_train_timesteps, (batch_size, ),
            device=trajectory.device).long()

        # Forward diffusion: add noise
        noisy_trajectory = self.noise_scheduler.add_noise(
            trajectory, noise, timesteps)

        # Compute loss mask
        loss_mask = (~condition_mask).type(nactions.dtype)
        batch_action_loss_mask = batch.get("action_loss_mask")
        if self.apply_action_loss_mask and batch_action_loss_mask is not None:
            batch_action_loss_mask = batch_action_loss_mask.to(
                device=nactions.device,
                dtype=nactions.dtype,
            )
            if batch_action_loss_mask.shape != nactions.shape:
                raise ValueError(
                    "action_loss_mask shape "
                    f"{batch_action_loss_mask.shape} must match action shape {nactions.shape}"
                )
            loss_mask = loss_mask * batch_action_loss_mask
        if inactive_hand_loss_mask is not None:
            inactive_hand_loss_mask = inactive_hand_loss_mask.to(
                device=nactions.device,
                dtype=nactions.dtype,
            )
            if inactive_hand_loss_mask.shape != nactions.shape:
                raise ValueError(
                    "inactive_hand_loss_mask shape "
                    f"{inactive_hand_loss_mask.shape} must match action shape {nactions.shape}"
                )
            loss_mask = loss_mask * inactive_hand_loss_mask

        # Apply conditioning
        noisy_trajectory[condition_mask] = cond_data[condition_mask]

        # Predict noise residual
        pred = self.model(
            sample=noisy_trajectory, 
            timestep=timesteps, 
            local_cond=local_cond,
            global_cond=global_cond
        )

        # Compute target based on prediction type
        pred_type = self.noise_scheduler.config.prediction_type
        if pred_type == 'epsilon':
            target = noise
        elif pred_type == 'sample':
            target = trajectory
        elif pred_type == 'v_prediction':
            self.noise_scheduler.alpha_t = self.noise_scheduler.alpha_t.to(
                self.device)
            self.noise_scheduler.sigma_t = self.noise_scheduler.sigma_t.to(
                self.device)
            alpha_t, sigma_t = self.noise_scheduler.alpha_t[
                timesteps], self.noise_scheduler.sigma_t[timesteps]
            alpha_t = alpha_t.unsqueeze(-1).unsqueeze(-1)
            sigma_t = sigma_t.unsqueeze(-1).unsqueeze(-1)
            target = alpha_t * noise - sigma_t * trajectory
        else:
            raise ValueError(f"Unsupported prediction type {pred_type}")

        loss = F.mse_loss(pred, target, reduction='none')
        loss = loss * loss_mask
        loss_sum = reduce(loss, 'b ... -> b', 'sum')
        loss_denom = reduce(loss_mask, 'b ... -> b', 'sum').clamp_min(1.0)
        loss_per_sample = loss_sum / loss_denom
        loss = loss_per_sample.mean()

        loss_info = {'bc_loss': loss.item()}
        if getattr(self, '_return_bc_loss_per_sample', False):
            # Detached diagnostics let DAgger report expert/student rollout
            # losses from this exact diffusion draw without extra forwards.
            loss_info['bc_loss_per_sample'] = loss_per_sample.detach()
        return loss, loss_info

    # ========= augmentation (train only) ============
    def _encode_future_cond(
        self,
        future_cond: Dict[str, torch.Tensor] | None,
        batch_size: int,
    ) -> torch.Tensor | None:
        if not self.future_cond_offsets:
            return None
        if future_cond is None:
            raise ValueError("future_cond is required when future_cond_offsets is configured.")

        this_nfuture = dict_apply(
            future_cond,
            lambda x: x.reshape(-1, *x.shape[2:]),
        )
        nfuture_features = self.cond_encoder(this_nfuture).reshape(
            batch_size, len(self.future_cond_offsets), -1
        )
        offset_embed = self.future_offset_encoder(
            self.future_cond_offset_tensor.to(
                device=nfuture_features.device,
                dtype=nfuture_features.dtype,
            ).expand(batch_size, -1, -1)
        )
        return (nfuture_features + offset_embed).reshape(batch_size, -1)

    def _apply_mask(
        self,
        obs: Dict[str, torch.Tensor],
        cond: Dict[str, torch.Tensor],
        future_cond: Dict[str, torch.Tensor] | None = None,
        batch_action_loss_mask: torch.Tensor | None = None,
    ) -> tuple[
        Dict[str, torch.Tensor],
        Dict[str, torch.Tensor],
        Dict[str, torch.Tensor] | None,
        torch.Tensor | None,
    ]:
        """Apply masking to normalized observations and conditions (set to 0)."""
        cfg = self.aug_cfg
        if not self.training or not cfg:
            return obs, cond, future_cond, None

        # Mask proprio entirely with probability (per sample, after normalization)
        if cfg.get('mask_proprio', False):
            prob = cfg.get('mask_proprio_prob', 0.5)
            if prob > 0:
                p = obs['proprio']
                B = p.shape[0]
                mask = (torch.rand(B, 1, 1, device=p.device, dtype=p.dtype) < prob).expand_as(p)
                obs['proprio'] = torch.where(mask.bool(), torch.zeros_like(p), p)

        # Mask motion_condition finger parts (all fingers per sample) with probability
        if cfg.get('mask_motion_condition_fingers', False):
            prob = cfg.get('mask_motion_condition_fingers_prob', 0.5)
            if prob > 0:
                cond['motion_condition'] = self._mask_motion_condition_fingers(
                    cond['motion_condition'], prob, cfg
                )
                if future_cond is not None:
                    future_cond['motion_condition'] = self._mask_motion_condition_fingers(
                        future_cond['motion_condition'], prob, cfg
                    )

        # Mask inactive hand inferred from action_loss_mask (per sample).
        if cfg.get('mask_inactive_hand', False):
            prob = cfg.get('mask_inactive_hand_prob', 1.0)
            if prob > 0:
                if batch_action_loss_mask is None:
                    raise ValueError(
                        "`mask_inactive_hand` requires `action_loss_mask` in batch to infer inactive hand."
                    )
                obs, cond, future_cond, inactive_hand_loss_mask = self._mask_inactive_hand_from_action_loss_mask(
                    obs=obs,
                    cond=cond,
                    future_cond=future_cond,
                    action_loss_mask=batch_action_loss_mask,
                    prob=prob,
                )
                return obs, cond, future_cond, inactive_hand_loss_mask
        
        return obs, cond, future_cond, None

    def _mask_inactive_hand_from_action_loss_mask(
        self,
        obs: Dict[str, torch.Tensor],
        cond: Dict[str, torch.Tensor],
        future_cond: Dict[str, torch.Tensor] | None,
        action_loss_mask: torch.Tensor,
        prob: float,
    ) -> tuple[
        Dict[str, torch.Tensor],
        Dict[str, torch.Tensor],
        Dict[str, torch.Tensor] | None,
        torch.Tensor | None,
    ]:
        """Mask inactive hand states and sync action loss mask per sample."""
        if action_loss_mask.numel() == 0:
            return obs, cond, future_cond, None
        layout = get_action_layout(self.action_dim)
        # Aggregate over horizon and per-hand action dims.
        left_active = action_loss_mask[..., layout.left_wrist].sum(dim=(-1, -2))
        left_active = left_active + action_loss_mask[..., layout.left_hand].sum(dim=(-1, -2))
        right_active = action_loss_mask[..., layout.right_wrist].sum(dim=(-1, -2))
        right_active = right_active + action_loss_mask[..., layout.right_hand].sum(dim=(-1, -2))
        left_inactive = left_active <= 0
        right_inactive = right_active <= 0

        batch_size = action_loss_mask.shape[0]
        apply_sample = torch.rand(batch_size, device=action_loss_mask.device) < prob
        mask_left = apply_sample & left_inactive
        mask_right = apply_sample & right_inactive
        if not torch.any(mask_left | mask_right):
            return obs, cond, future_cond, None

        # Build a synchronized action loss mask:
        # if one hand is masked in obs/cond, its action dims are also removed from loss.
        synced_loss_mask = torch.ones_like(action_loss_mask)
        keep_left = (~mask_left).to(dtype=synced_loss_mask.dtype).view(batch_size, 1, 1)
        keep_right = (~mask_right).to(dtype=synced_loss_mask.dtype).view(batch_size, 1, 1)
        synced_loss_mask[..., layout.left_wrist] = synced_loss_mask[..., layout.left_wrist] * keep_left
        synced_loss_mask[..., layout.left_hand] = synced_loss_mask[..., layout.left_hand] * keep_left
        synced_loss_mask[..., layout.right_wrist] = synced_loss_mask[..., layout.right_wrist] * keep_right
        synced_loss_mask[..., layout.right_hand] = synced_loss_mask[..., layout.right_hand] * keep_right

        # Mask proprio half.
        proprio = obs.get('proprio')
        if proprio is not None and proprio.shape[-1] % 2 == 0:
            half = proprio.shape[-1] // 2
            sample_mask = mask_left.view(batch_size, *([1] * (proprio.dim() - 1)))
            proprio[..., :half] = torch.where(sample_mask, torch.zeros_like(proprio[..., :half]), proprio[..., :half])
            sample_mask = mask_right.view(batch_size, *([1] * (proprio.dim() - 1)))
            proprio[..., half:] = torch.where(sample_mask, torch.zeros_like(proprio[..., half:]), proprio[..., half:])

        # Mask motion_condition half.
        motion_condition = cond.get('motion_condition')
        if motion_condition is not None and motion_condition.shape[-1] % 2 == 0:
            half = motion_condition.shape[-1] // 2
            sample_mask = mask_left.view(batch_size, *([1] * (motion_condition.dim() - 1)))
            motion_condition[..., :half] = torch.where(
                sample_mask,
                torch.zeros_like(motion_condition[..., :half]),
                motion_condition[..., :half],
            )
            sample_mask = mask_right.view(batch_size, *([1] * (motion_condition.dim() - 1)))
            motion_condition[..., half:] = torch.where(
                sample_mask,
                torch.zeros_like(motion_condition[..., half:]),
                motion_condition[..., half:],
            )
        future_motion_condition = None if future_cond is None else future_cond.get('motion_condition')
        if future_motion_condition is not None and future_motion_condition.shape[-1] % 2 == 0:
            half = future_motion_condition.shape[-1] // 2
            sample_mask = mask_left.view(batch_size, *([1] * (future_motion_condition.dim() - 1)))
            future_motion_condition[..., :half] = torch.where(
                sample_mask,
                torch.zeros_like(future_motion_condition[..., :half]),
                future_motion_condition[..., :half],
            )
            sample_mask = mask_right.view(batch_size, *([1] * (future_motion_condition.dim() - 1)))
            future_motion_condition[..., half:] = torch.where(
                sample_mask,
                torch.zeros_like(future_motion_condition[..., half:]),
                future_motion_condition[..., half:],
            )
        return obs, cond, future_cond, synced_loss_mask

    def _augment_batch(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Apply data augmentations on-the-fly before normalization."""
        cfg = self.aug_cfg
        if not self.training or not cfg:
            return batch

        # Augmentation must not replace caller-owned clean condition tensors
        # used by subsequent action-MSE evaluation or replay bookkeeping.
        batch = dict(batch, obs=dict(batch['obs']), cond=dict(batch['cond']))
        if batch.get('future_cond') is not None:
            batch['future_cond'] = dict(batch['future_cond'])

        if cfg.get('augment_left_right_mirror', False):
            prob = cfg.get('left_right_mirror_prob', 0.5)
            if prob > 0:
                batch = self._augment_left_right_mirror(batch, prob)
        
        obs = batch['obs']
        cond = batch['cond']
        future_cond = batch.get('future_cond')

        obs_aug_prob = cfg.get('obs_aug_prob', 0.75)
        cond_aug_prob = cfg.get('cond_aug_prob', 0.75)
        condition_apply_mask = None
        if cfg.get('augment_condition_pointcloud', False) or cfg.get(
            'augment_motion_condition', False
        ):
            condition_apply_mask = (
                torch.rand(
                    cond['motion_condition'].shape[0],
                    device=cond['motion_condition'].device,
                )
                < cond_aug_prob
            )

        # Proprio
        if cfg.get('augment_proprio', False):
            obs['proprio'] = self._augment_proprio(
                obs['proprio'],
                obs_aug_prob,
                cfg,
            )

        # Observation point clouds (shared switch for obs + synthetic robot)
        if cfg.get('augment_obs_pointcloud', False) and 'observation_pointcloud' in obs:
            obs['observation_pointcloud'] = self._augment_pointcloud(
                obs['observation_pointcloud'],
                obs_aug_prob,
                cfg,
            )
            if 'synthetic_robot_pointcloud' in obs:
                obs['synthetic_robot_pointcloud'] = self._augment_pointcloud(
                    obs['synthetic_robot_pointcloud'],
                    obs_aug_prob,
                    cfg,
                )

        # Joint motion augmentation includes the object/reference PC. The
        # separate PC switch remains available for PC-only ablations.
        if not self.mask_vis_cond and (cfg.get('augment_condition_pointcloud', False) or (
            self.use_joints_condition and cfg.get('augment_motion_condition', False)
        )):
            cond_pc = cond['condition_pointcloud']
            future_steps = 0
            if future_cond is not None:
                future_pc = future_cond['condition_pointcloud']
                future_steps = future_pc.shape[1]
                cond_pc = torch.cat((cond_pc, future_pc), dim=1)
            cond_pc = self._augment_pointcloud(
                cond_pc,
                cond_aug_prob,
                cfg,
                apply_sample_mask=condition_apply_mask,
                temporally_consistent=cfg.get('condition_temporally_consistent', True),
            )
            if future_steps:
                cond_steps = cond['condition_pointcloud'].shape[1]
                cond['condition_pointcloud'] = cond_pc[:, :cond_steps]
                future_cond['condition_pointcloud'] = cond_pc[:, cond_steps:]
            else:
                cond['condition_pointcloud'] = cond_pc

        # Motion condition
        if cfg.get('augment_motion_condition', False):
            motion_cond = cond['motion_condition']
            future_steps = 0
            if future_cond is not None:
                future_motion = future_cond['motion_condition']
                future_steps = future_motion.shape[1]
                motion_cond = torch.cat((motion_cond, future_motion), dim=1)
            motion_cond = self._augment_motion_condition(
                motion_cond,
                cond_aug_prob,
                cfg,
                apply_sample_mask=condition_apply_mask,
            )
            if future_steps:
                cond_steps = cond['motion_condition'].shape[1]
                cond['motion_condition'] = motion_cond[:, :cond_steps]
                future_cond['motion_condition'] = motion_cond[:, cond_steps:]
            else:
                cond['motion_condition'] = motion_cond

        batch['obs'] = obs
        batch['cond'] = cond
        if future_cond is not None:
            batch['future_cond'] = future_cond
        return batch

    def _augment_pointcloud(
        self,
        pc: torch.Tensor,
        prob: float,
        cfg: dict,
        *,
        apply_sample_mask: torch.Tensor | None = None,
        temporally_consistent: bool = False,
    ) -> torch.Tensor:
        """Apply scale/translate/jitter/drop to point clouds shaped (B, T, N, 3)."""
        if pc.numel() == 0:
            return pc
        device = pc.device
        dtype = pc.dtype
        scale_min, scale_max = cfg.get('point_cloud_scale_range', (1.0, 1.0))
        trans_std = cfg.get('point_cloud_translation_std', 0.0)
        jitter_std = cfg.get('point_cloud_jitter_std', 0.0)
        drop_rate = cfg.get('point_cloud_drop_rate', 0.0)

        pc_aug = pc.clone()
        B, T, N, _ = pc_aug.shape

        transform_steps = 1 if temporally_consistent else T
        scale = torch.empty(
            (B, transform_steps, 1, 1), device=device, dtype=dtype
        ).uniform_(scale_min, scale_max)
        coords = pc_aug * scale

        if trans_std > 0:
            translation = (
                torch.randn((B, transform_steps, 1, 3), device=device, dtype=dtype)
                * trans_std
            )
            coords = coords + translation

        if jitter_std > 0:
            coords = coords + torch.randn_like(coords) * jitter_std

        pc_aug = coords

        if drop_rate > 0:
            keep = (torch.rand((B, T, N, 1), device=device, dtype=dtype) > drop_rate).to(dtype)
            pc_aug = pc_aug * keep

        if apply_sample_mask is None:
            mask_steps = 1 if temporally_consistent else T
            apply_mask = torch.rand((B, mask_steps, 1, 1), device=device) < prob
        else:
            if apply_sample_mask.shape != (B,):
                raise ValueError(
                    f"apply_sample_mask must have shape {(B,)}, got {apply_sample_mask.shape}"
                )
            apply_mask = apply_sample_mask[:, None, None, None]
        return torch.where(apply_mask.bool(), pc_aug, pc)

    def _augment_proprio(self, proprio: torch.Tensor, prob: float, cfg: dict) -> torch.Tensor:
        """Apply jitter to hand pose/quats and joints; splits left/right halves."""
        proprio_dim = proprio.shape[-1]
        if proprio_dim % 2 != 0:
            return proprio  # Skip if shape unexpected
        hand_dim = proprio_dim // 2
        aug = proprio.clone()

        def _jitter_hand(block: torch.Tensor) -> None:
            pos_slice = slice(0, 3)
            quat_slice = slice(3, 7)
            joints_slice = slice(7, hand_dim)
            pos_std = cfg.get('hand_pos_jitter_std', 0.0)
            quat_std = cfg.get('hand_quat_jitter_std', 0.0)
            joint_std = cfg.get('robot_qpos_jitter_std', 0.0)
            if pos_std > 0:
                block[..., pos_slice] = block[..., pos_slice] + torch.randn_like(block[..., pos_slice]) * pos_std
            if quat_std > 0:
                block[..., quat_slice] = augment_rotation(block[..., quat_slice].contiguous(), quat_std)
            if joint_std > 0 and joints_slice.start < joints_slice.stop:
                block[..., joints_slice] = block[..., joints_slice] + torch.randn_like(block[..., joints_slice]) * joint_std

        _jitter_hand(aug[..., :hand_dim])
        _jitter_hand(aug[..., hand_dim:])

        apply_mask = (torch.rand_like(proprio[..., 0:1]) < prob).to(proprio.dtype)
        return torch.where(apply_mask.bool(), aug, proprio)

    def _mask_motion_condition_fingers(
        self, hand_cond: torch.Tensor, prob: float, cfg: dict
    ) -> torch.Tensor:
        """Zero out all finger parts (left + right) with per-sample probability."""
        cond_dim = hand_cond.shape[-1]
        if cond_dim % 2 != 0 or cond_dim // 2 < 7:
            return hand_cond
        per_hand = cond_dim // 2
        B = hand_cond.shape[0]
        ndim = hand_cond.dim()
        mask = (
            torch.rand(B, *([1] * (ndim - 1)), device=hand_cond.device, dtype=hand_cond.dtype)
            < prob
        )
        out = hand_cond.clone()
        out[..., 7:per_hand] = torch.where(
            mask.expand_as(out[..., 7:per_hand]),
            torch.zeros_like(out[..., 7:per_hand]),
            out[..., 7:per_hand],
        )
        out[..., per_hand + 7 :] = torch.where(
            mask.expand_as(out[..., per_hand + 7 :]),
            torch.zeros_like(out[..., per_hand + 7 :]),
            out[..., per_hand + 7 :],
        )
        return out

    def _augment_motion_condition(
        self,
        motion_cond: torch.Tensor,
        prob: float,
        cfg: dict,
        *,
        apply_sample_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Jitter OHM whole-body reference targets without corrupting their layout.

        The four endpoint targets are pose7 values in pelvis-heading coordinates.
        Remaining tracked bodies are xyz positions in the same frame.  When
        ``with_base`` is enabled, the leading pose7 is env-local and receives
        separate (zero by default) noise magnitudes.
        """
        if motion_cond.ndim < 3:
            raise ValueError(
                f"motion_condition must be shaped (B,T,D), got {motion_cond.shape}"
            )
        if self.use_joints_condition:
            return self._augment_joint_motion_condition(
                motion_cond,
                prob,
                cfg,
                apply_sample_mask=apply_sample_mask,
            )
        cond_dim = motion_cond.shape[-1]
        with_base = bool(cfg.get('motion_condition_with_base', cond_dim == 62))
        expected_dim = 62 if with_base else 58
        if cond_dim != expected_dim:
            raise ValueError(
                "OHM motion_condition augmentation expects the WBT layout "
                f"D={expected_dim} for with_base={with_base}, got D={cond_dim}."
            )

        aug = motion_cond.clone()
        batch_size = aug.shape[0]
        noise_shape = (batch_size, 1)
        cursor = 0

        def _jitter_pose(
            pose: torch.Tensor,
            pos_std: float,
            quat_std: float,
        ) -> None:
            if pos_std > 0.0:
                pose[..., :3] += (
                    torch.randn(
                        *noise_shape,
                        3,
                        device=pose.device,
                        dtype=pose.dtype,
                    )
                    * pos_std
                )
            if quat_std > 0.0:
                quat_noise = torch.randn(
                    *noise_shape,
                    3,
                    device=pose.device,
                    dtype=pose.dtype,
                )
                quat_noise = quat_noise.expand(*pose.shape[:-1], 3)
                # One small rotation bias per sample, shared over condition time.
                angle = quat_noise.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                axis = quat_noise / angle
                half = angle * (quat_std * 0.5)
                noise_quat = torch.cat((torch.cos(half), torch.sin(half) * axis), dim=-1)
                quat_xyzw = pose[..., 3:7]
                quat_wxyz = quat_xyzw[..., [3, 0, 1, 2]]
                w1, xyz1 = noise_quat[..., :1], noise_quat[..., 1:]
                w2, xyz2 = quat_wxyz[..., :1], quat_wxyz[..., 1:]
                rotated = torch.cat(
                    (
                        w1 * w2 - (xyz1 * xyz2).sum(-1, keepdim=True),
                        w1 * xyz2
                        + w2 * xyz1
                        + torch.cross(xyz1, xyz2, dim=-1),
                    ),
                    dim=-1,
                )
                rotated = rotated / rotated.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                pose[..., 3:7] = rotated[..., [1, 2, 3, 0]]

        if with_base:
            _jitter_pose(
                aug[..., cursor : cursor + 7],
                float(cfg.get('motion_condition_base_pos_jitter_std', 0.0)),
                float(cfg.get('motion_condition_base_quat_jitter_std', 0.0)),
            )
            cursor += 7

        endpoint_pos_std = float(cfg.get('motion_condition_pos_jitter_std', 0.0))
        endpoint_quat_std = float(cfg.get('motion_condition_quat_jitter_std', 0.0))
        for _ in range(4):
            _jitter_pose(
                aug[..., cursor : cursor + 7],
                endpoint_pos_std,
                endpoint_quat_std,
            )
            cursor += 7

        remaining = aug[..., cursor:]
        if remaining.shape[-1] % 3 != 0:
            raise ValueError(
                "Remaining OHM motion_condition positions must be packed as xyz triplets, "
                f"got {remaining.shape[-1]} values."
            )
        remaining_std = float(
            cfg.get('motion_condition_remaining_pos_jitter_std', endpoint_pos_std)
        )
        if remaining_std > 0.0:
            remaining += (
                torch.randn(
                    batch_size,
                    1,
                    remaining.shape[-1],
                    device=remaining.device,
                    dtype=remaining.dtype,
                )
                * remaining_std
            )

        if apply_sample_mask is None:
            apply_sample_mask = torch.rand(batch_size, device=motion_cond.device) < prob
        elif apply_sample_mask.shape != (batch_size,):
            raise ValueError(
                "apply_sample_mask must have shape "
                f"{(batch_size,)}, got {apply_sample_mask.shape}"
            )
        apply_mask = apply_sample_mask.view(
            batch_size, *([1] * (motion_cond.dim() - 1))
        )
        return torch.where(apply_mask, aug, motion_cond)

    def _augment_joint_motion_condition(
        self,
        motion_cond: torch.Tensor,
        prob: float,
        cfg: dict,
        *,
        apply_sample_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Jitter q/qdot in the legacy65D or relative67D joint condition.

        A single q/qdot bias is sampled per batch item and shared across dense
        and extra-future frames, preserving differences within each channel.
        Base targets remain unchanged. Independent qdot noise does not enforce
        exact derivative consistency between the augmented q and qdot channels.
        """
        if motion_cond.shape[-1] not in (38, 65, 67, 66, 93, 95):
            raise ValueError(
                "Joint motion-condition augmentation expects D=38,65 or67, "
                f"got {motion_cond.shape[-1]}"
            )
        batch_size = motion_cond.shape[0]
        joint_start = 9 if self.joints_relative_base else 7
        if apply_sample_mask is None:
            apply_sample_mask = (
                torch.rand(batch_size, device=motion_cond.device) < prob
            )
        elif apply_sample_mask.shape != (batch_size,):
            raise ValueError(
                "apply_sample_mask must have shape "
                f"{(batch_size,)}, got {apply_sample_mask.shape}"
            )

        augmented = motion_cond.clone()
        joint_pos_std = float(
            cfg.get("motion_condition_joint_pos_jitter_std", 0.0)
        )
        joint_vel_std = float(
            cfg.get("motion_condition_joint_vel_jitter_std", 0.0)
        )
        if joint_pos_std < 0.0 or joint_vel_std < 0.0:
            raise ValueError("Joint position/velocity jitter std must be non-negative")
        if joint_pos_std > 0.0:
            augmented[..., joint_start:joint_start + 29] += (
                torch.randn(
                    batch_size,
                    1,
                    29,
                    device=motion_cond.device,
                    dtype=motion_cond.dtype,
                )
                * joint_pos_std
            )
        if joint_vel_std > 0.0 and self.joints_condition_mode != "q_only":
            augmented[..., joint_start + 29:joint_start + 58] += (
                torch.randn(
                    batch_size,
                    1,
                    29,
                    device=motion_cond.device,
                    dtype=motion_cond.dtype,
                )
                * joint_vel_std
            )
        apply_mask = apply_sample_mask.view(
            batch_size, *([1] * (motion_cond.dim() - 1))
        )
        return torch.where(apply_mask, augmented, motion_cond)

    def _augment_left_right_mirror(
        self, batch: Dict[str, torch.Tensor], prob: float
    ) -> Dict[str, torch.Tensor]:
        """Apply eval_dp3-aligned left-right mirror augmentation per sample."""
        action = batch["action"]
        batch_size = action.shape[0]
        mirror_mask = torch.rand(batch_size, device=action.device) < prob
        if not torch.any(mirror_mask):
            return batch

        def _apply_mirror(base: torch.Tensor, mirrored: torch.Tensor) -> torch.Tensor:
            mask = mirror_mask.view(batch_size, *([1] * (base.dim() - 1)))
            return torch.where(mask, mirrored, base)

        obs = batch["obs"]
        cond = batch["cond"]
        future_cond = batch.get("future_cond")

        def _mirror_motion_condition_tensor(hand_cond: torch.Tensor) -> torch.Tensor:
            if hand_cond.shape[-1] % 2 != 0:
                return hand_cond
            hand_dim = hand_cond.shape[-1] // 2
            left = hand_cond[..., :hand_dim].clone()
            right = hand_cond[..., hand_dim:].clone()
            for hand_block in (left, right):
                hand_block[..., 0] = -hand_block[..., 0]
                if hand_dim >= 7:
                    hand_block[..., 3:7] = torch.stack(
                        [
                            hand_block[..., 6],
                            -hand_block[..., 5],
                            -hand_block[..., 4],
                            hand_block[..., 3],
                        ],
                        dim=-1,
                    )
                if hand_dim > 7:
                    fingertips = hand_block[..., 7:hand_dim].reshape(
                        *hand_block.shape[:-1], -1, 3
                    )
                    fingertips[..., 0] = -fingertips[..., 0]
                    hand_block[..., 7:hand_dim] = fingertips.reshape(
                        *hand_block.shape[:-1], hand_dim - 7
                    )
            return torch.cat([right, left], dim=-1)

        # proprio: [left, right] -> [right', left'].
        proprio = obs["proprio"]
        if proprio.shape[-1] % 2 == 0:
            hand_dim = proprio.shape[-1] // 2
            left = proprio[..., :hand_dim].clone()
            right = proprio[..., hand_dim:].clone()
            for hand_block in (left, right):
                hand_block[..., 0] = -hand_block[..., 0]
                if hand_dim >= 7:
                    hand_block[..., 3:7] = torch.stack(
                        [
                            hand_block[..., 6],
                            -hand_block[..., 5],
                            -hand_block[..., 4],
                            hand_block[..., 3],
                        ],
                        dim=-1,
                    )
                if hand_dim >= 13:
                    hand_block[..., 7] = -hand_block[..., 7]
                    hand_block[..., 10] = -hand_block[..., 10]
                    hand_block[..., 12] = -hand_block[..., 12]
            mirrored_proprio = torch.cat([right, left], dim=-1)
            obs["proprio"] = _apply_mirror(proprio, mirrored_proprio)

        # motion_condition: [left, right] -> [right', left'].
        hand_cond = cond["motion_condition"]
        if hand_cond.shape[-1] % 2 == 0:
            cond["motion_condition"] = _apply_mirror(
                hand_cond,
                _mirror_motion_condition_tensor(hand_cond),
            )
        if future_cond is not None and "motion_condition" in future_cond:
            hand_cond = future_cond["motion_condition"]
            if hand_cond.shape[-1] % 2 == 0:
                future_cond["motion_condition"] = _apply_mirror(
                    hand_cond,
                    _mirror_motion_condition_tensor(hand_cond),
                )

        # Point clouds: negate cam_x.
        for key in ("observation_pointcloud", "synthetic_robot_pointcloud"):
            if key in obs:
                pointcloud = obs[key]
                mirrored_pointcloud = pointcloud.clone()
                mirrored_pointcloud[..., 0] = -mirrored_pointcloud[..., 0]
                obs[key] = _apply_mirror(pointcloud, mirrored_pointcloud)
        if "condition_pointcloud" in cond:
            pointcloud = cond["condition_pointcloud"]
            mirrored_pointcloud = pointcloud.clone()
            mirrored_pointcloud[..., 0] = -mirrored_pointcloud[..., 0]
            cond["condition_pointcloud"] = _apply_mirror(pointcloud, mirrored_pointcloud)
        if future_cond is not None and "condition_pointcloud" in future_cond:
            pointcloud = future_cond["condition_pointcloud"]
            mirrored_pointcloud = pointcloud.clone()
            mirrored_pointcloud[..., 0] = -mirrored_pointcloud[..., 0]
            future_cond["condition_pointcloud"] = _apply_mirror(pointcloud, mirrored_pointcloud)

        # action: [lw, rw, lh, rh] -> [rw', lw', rh, lh]
        layout = get_action_layout(self.action_dim)
        left_wrist = action[..., layout.left_wrist].clone()
        right_wrist = action[..., layout.right_wrist].clone()
        left_hand = action[..., layout.left_hand]
        right_hand = action[..., layout.right_hand]
        for wrist in (left_wrist, right_wrist):
            wrist[..., 0] = -wrist[..., 0]
            wrist[..., 4] = -wrist[..., 4]
            wrist[..., 5] = -wrist[..., 5]
        mirrored_action = torch.cat([right_wrist, left_wrist, right_hand, left_hand], dim=-1)
        batch["action"] = _apply_mirror(action, mirrored_action)

        if "action_loss_mask" in batch:
            action_loss_mask = batch["action_loss_mask"]
            mirrored_action_loss_mask = torch.cat(
                [
                    action_loss_mask[..., layout.right_wrist],
                    action_loss_mask[..., layout.left_wrist],
                    action_loss_mask[..., layout.right_hand],
                    action_loss_mask[..., layout.left_hand],
                ],
                dim=-1,
            )
            batch["action_loss_mask"] = _apply_mirror(
                action_loss_mask, mirrored_action_loss_mask
            )

        batch["obs"] = obs
        batch["cond"] = cond
        if future_cond is not None:
            batch["future_cond"] = future_cond
        return batch
