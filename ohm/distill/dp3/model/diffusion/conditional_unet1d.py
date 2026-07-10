from typing import Union
import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
import einops
from einops.layers.torch import Rearrange
from termcolor import cprint
from ohm.distill.dp3.model.diffusion.conv1d_components import (
    Downsample1d, Upsample1d, Conv1dBlock)
from ohm.distill.dp3.model.diffusion.positional_embedding import SinusoidalPosEmb



logger = logging.getLogger(__name__)

class CrossAttention(nn.Module):
    def __init__(self, in_dim, cond_dim, out_dim):
        super().__init__()
        self.query_proj = nn.Linear(in_dim, out_dim)
        self.key_proj = nn.Linear(cond_dim, out_dim)
        self.value_proj = nn.Linear(cond_dim, out_dim)

    def forward(self, x, cond):
        # x: [batch_size, t_act, in_dim]
        # cond: [batch_size, t_obs, cond_dim]

        # Project x and cond to query, key, and value
        query = self.query_proj(x)  # [batch_size, horizon, out_dim]
        key = self.key_proj(cond)   # [batch_size, horizon, out_dim]
        value = self.value_proj(cond)  # [batch_size, horizon, out_dim]


        # Compute attention
        attn_weights = torch.matmul(query, key.transpose(-2, -1))  # [batch_size, horizon, horizon]
        attn_weights = F.softmax(attn_weights, dim=-1)

        # Apply attention
        attn_output = torch.matmul(attn_weights, value)  # [batch_size, horizon, out_dim]
        
        return attn_output
    

class ConditionalResidualBlock1D(nn.Module):

    def __init__(self,
                 in_channels,
                 out_channels,
                 cond_dim,
                 kernel_size=3,
                 n_groups=8,
                 condition_type='film'):
        super().__init__()

        self.blocks = nn.ModuleList([
            Conv1dBlock(in_channels,
                        out_channels,
                        kernel_size,
                        n_groups=n_groups),
            Conv1dBlock(out_channels,
                        out_channels,
                        kernel_size,
                        n_groups=n_groups),
        ])

        
        self.condition_type = condition_type

        cond_channels = out_channels
        if condition_type == 'film': # FiLM modulation https://arxiv.org/abs/1709.07871
            # predicts per-channel scale and bias
            cond_channels = out_channels * 2
            self.cond_encoder = nn.Sequential(
                nn.Mish(),
                nn.Linear(cond_dim, cond_channels),
                # Rearrange('batch t -> batch t 1'),
            )
        elif condition_type == 'add':
            self.cond_encoder = nn.Sequential(
                nn.Mish(),
                nn.Linear(cond_dim, out_channels),
                # Rearrange('batch t -> batch t 1'),
            )
        elif condition_type == 'cross_attention_add':
            self.cond_encoder = CrossAttention(in_channels, cond_dim, out_channels)
        elif condition_type == 'cross_attention_film':
            cond_channels = out_channels * 2
            self.cond_encoder = CrossAttention(in_channels, cond_dim, cond_channels)
        elif condition_type == 'mlp_film':
            cond_channels = out_channels * 2
            self.cond_encoder = nn.Sequential(
                nn.Mish(),
                nn.Linear(cond_dim, cond_dim),
                nn.Mish(),
                nn.Linear(cond_dim, cond_channels),
                # Rearrange('batch t -> batch t 1'),
            )
        else:
            raise NotImplementedError(f"condition_type {condition_type} not implemented")
        
        self.out_channels = out_channels
        # make sure dimensions compatible
        self.residual_conv = nn.Conv1d(in_channels, out_channels, 1) \
            if in_channels != out_channels else nn.Identity()

    def forward(self, x, cond=None, cond_time=None):
        '''
            x : [ batch_size x in_channels x horizon ]
            cond : [ batch_size x cond_dim] (original, broadcast to all time steps)
            cond_time: [ batch_size x horizon x cond_dim] (time-aligned, per-timestep conditioning)

            returns:
            out : [ batch_size x out_channels x horizon ]
        '''
        out = self.blocks[0](x)
        
        # Priority: use cond_time if available, otherwise use cond (broadcast)
        if cond_time is not None:
            # cond_time: (B, T, cond_dim)
            if self.condition_type == 'film':
                embed = self.cond_encoder(cond_time)  # (B, T, out_channels*2)
                embed = embed.permute(0, 2, 1)        # (B, out_channels*2, T)
                embed = embed.reshape(embed.shape[0], 2, self.out_channels, -1)
                scale = embed[:, 0, ...]
                bias = embed[:, 1, ...]
                out = scale * out + bias
            elif self.condition_type == 'add':
                embed = self.cond_encoder(cond_time)  # (B, T, out_channels)
                embed = embed.permute(0, 2, 1)        # (B, out_channels, T)
                out = out + embed
            elif self.condition_type == 'mlp_film':
                embed = self.cond_encoder(cond_time)  # (B, T, out_channels*2)
                embed = embed.permute(0, 2, 1)        # (B, out_channels*2, T)
                embed = embed.reshape(embed.shape[0], 2, self.out_channels, -1)
                scale = embed[:, 0, ...]
                bias = embed[:, 1, ...]
                out = scale * out + bias
            else:
                raise NotImplementedError(f"cond_time not supported for condition_type {self.condition_type}")
        elif cond is not None:
            # Original conditioning: broadcast to all time steps      
            if self.condition_type == 'film':
                embed = self.cond_encoder(cond).unsqueeze(-1) # (B, cond_dim, 1)
                embed = embed.reshape(embed.shape[0], 2, self.out_channels, 1)
                scale = embed[:, 0, ...]
                bias = embed[:, 1, ...]
                out = scale * out + bias
            elif self.condition_type == 'add':
                embed = self.cond_encoder(cond).unsqueeze(-1)
                out = out + embed
            elif self.condition_type == 'cross_attention_add':
                embed = self.cond_encoder(x.permute(0, 2, 1), cond)
                embed = embed.permute(0, 2, 1) # [batch_size, out_channels, horizon]
                out = out + embed
            elif self.condition_type == 'cross_attention_film':
                embed = self.cond_encoder(x.permute(0, 2, 1), cond).unsqueeze(-1)
                embed = embed.permute(0, 2, 1)
                embed = embed.reshape(embed.shape[0], 2, self.out_channels, -1)
                scale = embed[:, 0, ...]
                bias = embed[:, 1, ...]
                out = scale * out + bias
            elif self.condition_type == 'mlp_film':
                embed = self.cond_encoder(cond).unsqueeze(-1)
                embed = embed.reshape(embed.shape[0], 2, self.out_channels, -1)
                scale = embed[:, 0, ...]
                bias = embed[:, 1, ...]
                out = scale * out + bias
            else:
                raise NotImplementedError(f"condition_type {self.condition_type} not implemented")
        out = self.blocks[1](out)
        out = out + self.residual_conv(x)
        return out


class ConditionalUnet1D(nn.Module):
    def __init__(self, 
        input_dim,
        local_cond_dim=None,
        global_cond_dim=None,
        diffusion_step_embed_dim=256,
        down_dims=[256,512,1024],
        kernel_size=3,
        n_groups=8,
        condition_type='film',
        use_down_condition=True,
        use_mid_condition=True,
        use_up_condition=True,
        ):
        super().__init__()
        self.condition_type = condition_type
        
        self.use_down_condition = use_down_condition
        self.use_mid_condition = use_mid_condition
        self.use_up_condition = use_up_condition
        
        all_dims = [input_dim] + list(down_dims)
        start_dim = down_dims[0]

        dsed = diffusion_step_embed_dim
        diffusion_step_encoder = nn.Sequential(
            SinusoidalPosEmb(dsed),
            nn.Linear(dsed, dsed * 4),
            nn.Mish(),
            nn.Linear(dsed * 4, dsed),
        )
        cond_dim = dsed
        if global_cond_dim is not None:
            cond_dim += global_cond_dim

        in_out = list(zip(all_dims[:-1], all_dims[1:]))

        # Local conditioning: one-time projection to unified dimension
        local_cond_encoder = None
        if local_cond_dim is not None:
            # Project local_cond to a fixed dimension (same as diffusion_step_embed_dim for simplicity)
            local_proj_dim = dsed
            local_cond_encoder = nn.ModuleDict({
                'proj': nn.Linear(local_cond_dim, local_proj_dim),  # (B, T, local_cond_dim) -> (B, T, local_proj_dim)
                'down': nn.ModuleList([Downsample1d(local_proj_dim) for _ in range(len(in_out) - 1)]),
                'up': nn.ModuleList([Upsample1d(local_proj_dim) for _ in range(len(in_out) - 1)]),
            })
            # Update cond_dim to include local_proj_dim when using time-aligned conditioning
            cond_dim += local_proj_dim

        mid_dim = all_dims[-1]
        self.mid_modules = nn.ModuleList([
            ConditionalResidualBlock1D(
                mid_dim, mid_dim, cond_dim=cond_dim,
                kernel_size=kernel_size, n_groups=n_groups,
                condition_type=condition_type
            ),
            ConditionalResidualBlock1D(
                mid_dim, mid_dim, cond_dim=cond_dim,
                kernel_size=kernel_size, n_groups=n_groups,
                condition_type=condition_type
            ),
        ])

        down_modules = nn.ModuleList([])
        for ind, (dim_in, dim_out) in enumerate(in_out):
            is_last = ind >= (len(in_out) - 1)
            down_modules.append(nn.ModuleList([
                ConditionalResidualBlock1D(
                    dim_in, dim_out, cond_dim=cond_dim, 
                    kernel_size=kernel_size, n_groups=n_groups,
                    condition_type=condition_type),
                ConditionalResidualBlock1D(
                    dim_out, dim_out, cond_dim=cond_dim, 
                    kernel_size=kernel_size, n_groups=n_groups,
                    condition_type=condition_type),
                Downsample1d(dim_out) if not is_last else nn.Identity()
            ]))

        up_modules = nn.ModuleList([])
        for ind, (dim_in, dim_out) in enumerate(reversed(in_out[1:])):
            is_last = ind >= (len(in_out) - 1)
            up_modules.append(nn.ModuleList([
                ConditionalResidualBlock1D(
                    dim_out*2, dim_in, cond_dim=cond_dim,
                    kernel_size=kernel_size, n_groups=n_groups,
                    condition_type=condition_type),
                ConditionalResidualBlock1D(
                    dim_in, dim_in, cond_dim=cond_dim,
                    kernel_size=kernel_size, n_groups=n_groups,
                    condition_type=condition_type),
                Upsample1d(dim_in) if not is_last else nn.Identity()
            ]))
        
        final_conv = nn.Sequential(
            Conv1dBlock(start_dim, start_dim, kernel_size=kernel_size),
            nn.Conv1d(start_dim, input_dim, 1),
        )
        

        self.diffusion_step_encoder = diffusion_step_encoder
        self.local_cond_encoder = local_cond_encoder
        self.up_modules = up_modules
        self.down_modules = down_modules
        self.final_conv = final_conv
        self.down_dims = down_dims

        logger.info(
            "number of parameters: %e", sum(p.numel() for p in self.parameters())
        )

    def forward(self, 
            sample: torch.Tensor, 
            timestep: Union[torch.Tensor, float, int], 
            local_cond=None, global_cond=None, **kwargs):
        """
        x: (B,T,input_dim)
        timestep: (B,) or int, diffusion step
        local_cond: (B,T,local_cond_dim)
        global_cond: (B,global_cond_dim)
        output: (B,T,input_dim)
        """
        sample = einops.rearrange(sample, 'b h t -> b t h')

        # 1. time
        timesteps = timestep
        if not torch.is_tensor(timesteps):
            # TODO: this requires sync between CPU and GPU. So try to pass timesteps as tensors if you can
            timesteps = torch.tensor([timesteps], dtype=torch.long, device=sample.device)
        elif torch.is_tensor(timesteps) and len(timesteps.shape) == 0:
            timesteps = timesteps[None].to(sample.device)
        # broadcast to batch dimension in a way that's compatible with ONNX/Core ML
        timesteps = timesteps.expand(sample.shape[0])

        timestep_embed = self.diffusion_step_encoder(timesteps)  # (B, dsed)
        global_feature = timestep_embed
        if global_cond is not None:
            global_feature = torch.cat([timestep_embed, global_cond], axis=-1)  # (B, dsed + global_cond_dim)

        # Encode local_cond and build multi-scale pyramid
        local_pyr_down = None
        local_pyr_up = None
        if local_cond is not None and self.local_cond_encoder is not None:
            # Keep as (B, T, C) so Linear sees feature dim = local_cond_dim
            h_local = self.local_cond_encoder['proj'](local_cond)  # (B, T, local_proj_dim)
            h_local_bct = h_local.permute(0, 2, 1)  # (B, local_proj_dim, T) for downsample/upsample
            
            # Build downsampling pyramid: store as (B, T, C) for easy concat
            local_pyr_down = [h_local]
            for down_module in self.local_cond_encoder['down']:
                h_local_bct = down_module(h_local_bct)
                local_pyr_down.append(h_local_bct.permute(0, 2, 1))  # (B, T, C)
            
            # Build upsampling pyramid: (B, T, C) aligned per up block BEFORE its upsample
            local_pyr_up = [h_local_bct.permute(0, 2, 1)]  # base (minimal resolution)
            # Need len(up_modules) entries: base + first (len(up_modules)-1) upsampled
            for up_module in self.local_cond_encoder['up']:
                h_local_bct = up_module(h_local_bct)
                local_pyr_up.append(h_local_bct.permute(0, 2, 1))  # (B, T, C)
        
        x = sample
        h = []
        
        # Down path
        for idx, (resnet, resnet2, downsample) in enumerate(self.down_modules):
            if self.use_down_condition:
                if local_pyr_down is not None:
                    T = x.shape[-1]
                    cond_time = torch.cat([
                        global_feature.unsqueeze(1).expand(-1, T, -1),
                        local_pyr_down[idx]
                    ], dim=-1)
                    x = resnet(x, cond_time=cond_time)
                    x = resnet2(x, cond_time=cond_time)
                else:
                    x = resnet(x, cond=global_feature)
                    x = resnet2(x, cond=global_feature)
            else:
                x = resnet(x)
                x = resnet2(x)
            h.append(x)
            x = downsample(x)

        # Mid path
        mid_resnet1, mid_resnet2 = self.mid_modules
        if self.use_mid_condition:
            if local_pyr_down is not None:
                T = x.shape[-1]
                cond_time = torch.cat([
                    global_feature.unsqueeze(1).expand(-1, T, -1),
                    local_pyr_down[-1]
                ], dim=-1)
                x = mid_resnet1(x, cond_time=cond_time)
                x = mid_resnet2(x, cond_time=cond_time)
            else:
                x = mid_resnet1(x, cond=global_feature)
                x = mid_resnet2(x, cond=global_feature)
        else:
            x = mid_resnet1(x)
            x = mid_resnet2(x)

        # Up path
        for idx, (resnet, resnet2, upsample) in enumerate(self.up_modules):
            x = torch.cat((x, h.pop()), dim=1)
            if self.use_up_condition:
                if local_pyr_up is not None:
                    T = x.shape[-1]
                    cond_time = torch.cat([
                        global_feature.unsqueeze(1).expand(-1, T, -1),
                        local_pyr_up[idx]
                    ], dim=-1)
                    x = resnet(x, cond_time=cond_time)
                    x = resnet2(x, cond_time=cond_time)
                else:
                    x = resnet(x, cond=global_feature)
                    x = resnet2(x, cond=global_feature)
            else:
                x = resnet(x)
                x = resnet2(x)
            x = upsample(x)

        x = self.final_conv(x)

        x = einops.rearrange(x, 'b t h -> b h t')

        return x

