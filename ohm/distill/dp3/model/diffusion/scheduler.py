from __future__ import annotations

import math
from types import SimpleNamespace

import torch


class SimpleDDIMScheduler:
    """Small dependency-free DDIM scheduler with the API used by OHM DP3."""

    def __init__(
        self,
        num_train_timesteps: int = 100,
        beta_start: float = 1e-4,
        beta_end: float = 2e-2,
        beta_schedule: str = "squaredcos_cap_v2",
        clip_sample: bool = True,
        set_alpha_to_one: bool = True,
        steps_offset: int = 0,
        prediction_type: str = "sample",
    ) -> None:
        del set_alpha_to_one, steps_offset
        if beta_schedule == "squaredcos_cap_v2":
            steps = torch.arange(num_train_timesteps + 1, dtype=torch.float64)
            alpha_bar = torch.cos(((steps / num_train_timesteps + 0.008) / 1.008) * math.pi / 2) ** 2
            alpha_bar = alpha_bar / alpha_bar[0]
            betas = (1 - alpha_bar[1:] / alpha_bar[:-1]).clamp(0.0001, 0.999)
        else:
            betas = torch.linspace(beta_start, beta_end, num_train_timesteps, dtype=torch.float64)
        self.betas = betas.float()
        self.alphas_cumprod = torch.cumprod(1.0 - self.betas, dim=0)
        self.config = SimpleNamespace(
            num_train_timesteps=num_train_timesteps,
            prediction_type=prediction_type,
            clip_sample=clip_sample,
        )
        self.timesteps = torch.arange(num_train_timesteps - 1, -1, -1)

    def add_noise(self, original: torch.Tensor, noise: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        alpha = self.alphas_cumprod.to(original.device)[timesteps]
        alpha = alpha.view(-1, *([1] * (original.ndim - 1)))
        return alpha.sqrt() * original + (1.0 - alpha).sqrt() * noise

    def set_timesteps(self, num_inference_steps: int) -> None:
        self.timesteps = torch.linspace(
            self.config.num_train_timesteps - 1, 0, num_inference_steps
        ).round().long()

    def step(self, model_output: torch.Tensor, timestep: int | torch.Tensor, sample: torch.Tensor):
        t = int(timestep)
        alpha_t = self.alphas_cumprod[t].to(sample.device, sample.dtype)
        prev_t_candidates = self.timesteps[self.timesteps < t]
        prev_t = int(prev_t_candidates[0]) if len(prev_t_candidates) else -1
        alpha_prev = (
            self.alphas_cumprod[prev_t].to(sample.device, sample.dtype)
            if prev_t >= 0 else torch.ones((), device=sample.device, dtype=sample.dtype)
        )
        if self.config.prediction_type == "sample":
            pred_x0 = model_output.clamp(-1, 1) if self.config.clip_sample else model_output
            pred_eps = (sample - alpha_t.sqrt() * pred_x0) / (1.0 - alpha_t).sqrt().clamp_min(1e-8)
        elif self.config.prediction_type == "epsilon":
            pred_eps = model_output
            pred_x0 = (sample - (1.0 - alpha_t).sqrt() * pred_eps) / alpha_t.sqrt().clamp_min(1e-8)
        else:
            raise ValueError(f"Unsupported prediction_type={self.config.prediction_type}")
        prev_sample = alpha_prev.sqrt() * pred_x0 + (1.0 - alpha_prev).sqrt() * pred_eps
        return SimpleNamespace(prev_sample=prev_sample)
