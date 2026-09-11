"""Single-step regression actor using DP3's observation/condition encoders."""

import torch
from torch import nn

from ohm.distill.dp3.policy.dp3 import DP3
from ohm.distill.dp3.joints_condition import relative_joint_inputs
from ohm.distill.dp3.common.pytorch_util import dict_apply


class DP3MLP(DP3):
    def __init__(self, *, horizon, n_action_steps=1, hidden_dims=(512, 256, 128), **kwargs):
        if n_action_steps != 1:
            raise ValueError("DP3MLP predicts and executes exactly one action.")
        self._mlp_horizon = int(horizon)
        self._mlp_hidden_dims = tuple(hidden_dims)
        super().__init__(horizon=horizon, n_action_steps=1, **kwargs)
        self.prediction_start_index = 0

    def _create_action_model(self, **kwargs):
        dims = [kwargs['global_cond_dim'] + self._mlp_horizon * kwargs['local_cond_dim'],
                *self._mlp_hidden_dims, kwargs['input_dim']]
        layers = []
        for index, (din, dout) in enumerate(zip(dims[:-1], dims[1:])):
            layers.append(nn.Linear(din, dout))
            if index < len(dims) - 2:
                layers.append(nn.ELU())
        return nn.Sequential(*layers)

    def action_target(self, actions):
        return actions[:, self.action_start_index:self.action_start_index + 1]

    def _relative_batch(self, batch):
        if not self.joints_relative_base:
            return batch
        obs, cond, future = relative_joint_inputs(
            batch['obs'], batch['cond'], batch.get('future_cond'),
            reference_anchor_index=0, joints_condition_mode=self.joints_condition_mode,
            condition_rotation_anchor=self.condition_rotation_anchor,
            with_key_pose=self.with_key_pose, n_obs_steps=self.n_obs_steps,
        )
        result = dict(batch, obs=obs, cond=cond)
        if future is not None:
            result['future_cond'] = future
        return result

    def _predict_normalized(self, obs, cond, future):
        batch_size = next(iter(obs.values())).shape[0]
        features = [self._encode_obs_history(obs)]
        future_features = self._encode_future_cond(future, batch_size)
        if future_features is not None:
            features.append(future_features)
        flat = dict_apply(cond, lambda x: x[:, :self.horizon].reshape(-1, *x.shape[2:]))
        features.append(self.cond_encoder(flat).reshape(batch_size, -1))
        return self.model(torch.cat(features, dim=-1)).unsqueeze(1)

    def predict_action(self, obs_dict, cond_dict, future_cond_dict=None):
        batch = self._relative_batch(dict(obs=obs_dict, cond=cond_dict, future_cond=future_cond_dict))
        future = batch.get('future_cond')
        prediction = self._predict_normalized(
            self._normalize_observations(batch['obs']), self._normalize_conditions(batch['cond']),
            self._normalize_conditions(future) if future is not None else None,
        )
        action = self.normalizer['action'].unnormalize(prediction)
        return {'action': action, 'action_pred': action}

    def compute_loss(self, batch):
        batch = self._augment_batch(self._relative_batch(batch))
        future = batch.get('future_cond')
        obs, cond, future, hand_mask = self._apply_mask(
            self._normalize_observations(batch['obs']), self._normalize_conditions(batch['cond']),
            future_cond=self._normalize_conditions(future) if future is not None else None,
            batch_action_loss_mask=batch.get('action_loss_mask'),
        )
        prediction = self._predict_normalized(obs, cond, future)
        target = self.normalizer['action'].normalize(self.action_target(batch['action']))
        mask = torch.ones_like(target)
        if self.apply_action_loss_mask and batch.get('action_loss_mask') is not None:
            mask = mask * self.action_target(batch['action_loss_mask']).to(target)
        if hand_mask is not None:
            mask = mask * self.action_target(hand_mask).to(target)
        per_sample = ((prediction - target).square() * mask).sum((1, 2)) / mask.sum((1, 2)).clamp_min(1)
        loss = per_sample.mean()
        info = {'bc_loss': loss.item()}
        if getattr(self, '_return_bc_loss_per_sample', False):
            info['bc_loss_per_sample'] = per_sample.detach()
        return loss, info
