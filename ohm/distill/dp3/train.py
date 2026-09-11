if __name__ == "__main__":
    import sys
    import os
    import pathlib

    ROOT_DIR = str(pathlib.Path(__file__).resolve().parents[3])
    sys.path.append(ROOT_DIR)
    os.chdir(ROOT_DIR)

import os
import json
import hydra
import torch
import dill
from omegaconf import OmegaConf
import pathlib
from torch.utils.data import DataLoader
import copy
import random
import wandb
import tqdm
import numpy as np
from termcolor import cprint
import shutil
import time
import threading
from hydra.core.hydra_config import HydraConfig
from accelerate import Accelerator
from accelerate.utils import DistributedType
import ohm.distill.dp3
from ohm.distill.dp3.policy.dp3 import DP3
from ohm.distill.dp3.dataset.base_dataset import BaseDataset
from ohm.distill.dp3.common.checkpoint_util import TopKCheckpointManager
from ohm.distill.dp3.common.pytorch_util import dict_apply, optimizer_to
from ohm.distill.dp3.model.diffusion.ema_model import EMAModel
from ohm.distill.dp3.model.common.lr_scheduler import get_scheduler

OmegaConf.register_new_resolver("eval", eval, replace=True)

def _copy_to_cpu(x):
    return {k: v.cpu() for k, v in x.items()}


def _to_log_scalar(value):
    """Convert torch/numpy scalar values into wandb/json friendly Python values."""
    if isinstance(value, torch.Tensor):
        if value.numel() == 1:
            return value.detach().item()
        return value.detach().float().mean().item()
    if isinstance(value, np.ndarray):
        if value.size == 1:
            return value.item()
        return float(np.asarray(value, dtype=np.float32).mean())
    if isinstance(value, (np.generic,)):
        return value.item()
    return value


def _sanitize_log(log: dict) -> dict:
    return {key: _to_log_scalar(value) for key, value in log.items()}


class TrainDP3Workspace:
    include_keys = ['global_step', 'epoch', 'best_checkpoint_value']
    exclude_keys = tuple()

    def __init__(self, cfg: OmegaConf, output_dir=None):
        from ohm.distill.dp3.base_frame import validate_student_base_frame
        validate_student_base_frame(cfg)
        self.cfg = cfg
        self._output_dir = output_dir
        self._saving_thread = None
        
        # Initialize Accelerator for distributed training
        mixed_precision = getattr(cfg.training, 'mixed_precision', 'no')
        if mixed_precision not in ['no', 'fp16', 'bf16']:
            mixed_precision = 'no'
        
        self.accelerator = Accelerator(
            gradient_accumulation_steps=cfg.training.gradient_accumulate_every,
            mixed_precision=mixed_precision,
        )
        
        # set seed (ensure same seed across all processes)
        seed = cfg.training.seed
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        # configure model
        self.model: DP3 = hydra.utils.instantiate(cfg.policy)

        self.ema_model: DP3 = None
        if cfg.training.use_ema:
            try:
                self.ema_model = copy.deepcopy(self.model)
            except:  # minkowski engine could not be copied. recreate it
                self.ema_model = hydra.utils.instantiate(cfg.policy)

        # configure training state
        self.optimizer = hydra.utils.instantiate(
            cfg.optimizer, params=self.model.parameters())

        # configure training state
        self.global_step = 0
        self.epoch = 0
        # Persisted in latest/best checkpoints so resumed training keeps the
        # same validation criterion instead of accepting a worse first epoch.
        self.best_checkpoint_value = None

    def run(self):
        cfg = copy.deepcopy(self.cfg)
        
        if cfg.training.debug:
            cfg.training.num_epochs = 100
            cfg.training.max_train_steps = 10
            cfg.training.max_val_steps = 3
            cfg.training.rollout_every = 20
            cfg.training.checkpoint_every = 1
            cfg.training.val_every = 1
            cfg.training.sample_every = 1
            RUN_ROLLOUT = False
            RUN_CKPT = False
            verbose = True
        else:
            RUN_ROLLOUT = False
            RUN_CKPT = True
            verbose = False
        
        RUN_VALIDATION = True
        
        # resume training
        if cfg.training.resume:
            lastest_ckpt_path = self.get_checkpoint_path()
            if lastest_ckpt_path.is_file():
                print(f"Resuming from checkpoint {lastest_ckpt_path}")
                # Older checkpoints also serialized this post-Accelerator alias of model.
                self.load_checkpoint(path=lastest_ckpt_path, exclude_keys=('unwrapped_model',))
                # Epoch checkpoints are written before the end-of-epoch counters advance.
                self.epoch += 1
                self.global_step += 1

        # configure dataset
        dataset: BaseDataset
        dataset = hydra.utils.instantiate(cfg.task.dataset)

        assert isinstance(dataset, BaseDataset), print(f"dataset must be BaseDataset, got {type(dataset)}")
        train_dataloader = DataLoader(dataset, **cfg.dataloader)
        normalizer = dataset.get_normalizer()

        # configure validation dataset
        val_dataset = dataset.get_validation_dataset()
        val_dataloader = DataLoader(val_dataset, **cfg.val_dataloader)

        self.model.set_normalizer(normalizer)
        if cfg.training.use_ema:
            self.ema_model.set_normalizer(normalizer)
        
        # Prepare model, optimizer, and dataloaders with Accelerator
        # This will automatically handle DDP wrapping and DistributedSampler
        self.model, self.optimizer, train_dataloader, val_dataloader = self.accelerator.prepare(
            self.model, self.optimizer, train_dataloader, val_dataloader
        )
        # Cache unwrapped model once to avoid repeated unwraps in the training loop
        self.unwrapped_model = self.accelerator.unwrap_model(self.model)
        
        # EMA model should not be wrapped by DDP, but we still need to move it to the right device
        if cfg.training.use_ema and self.ema_model is not None:
            self.ema_model = self.ema_model.to(self.accelerator.device)

        # configure lr scheduler
        lr_scheduler = get_scheduler(
            cfg.training.lr_scheduler,
            optimizer=self.optimizer,
            num_warmup_steps=cfg.training.lr_warmup_steps,
            num_training_steps=(
                len(train_dataloader) * cfg.training.num_epochs) \
                    // cfg.training.gradient_accumulate_every,
            last_epoch=self.global_step-1
        )

        # configure ema
        ema: EMAModel = None
        if cfg.training.use_ema:
            ema = hydra.utils.instantiate(
                cfg.ema,
                model=self.ema_model)
            if cfg.training.resume:
                ema.optimization_step = max(
                    (int(state['step']) for state in self.optimizer.state.values() if 'step' in state),
                    default=0,
                ) * cfg.training.gradient_accumulate_every

        cfg.logging.name = str(cfg.logging.name)
        # Only initialize wandb on main process
        wandb_run = None
        wandb_step_offset = 0
        if self.accelerator.is_main_process and cfg.logging.mode != "disabled":
            cprint("-----------------------------", "yellow")
            cprint(f"[WandB] group: {cfg.logging.group}", "yellow")
            cprint(f"[WandB] name: {cfg.logging.name}", "yellow")
            cprint("-----------------------------", "yellow")
            # configure logging
            wandb_run = wandb.init(
                dir=str(self.output_dir),
                config=OmegaConf.to_container(cfg, resolve=True),
                **cfg.logging
            )
            wandb_next_step = wandb_run.step
            if cfg.logging.resume:
                previous_run = wandb.Api().run(f"{wandb_run.entity}/{wandb_run.project}/{wandb_run.id}")
                wandb_next_step = max(wandb_next_step, previous_run.lastHistoryStep + 1)
            wandb_step_offset = max(0, wandb_next_step - self.global_step)
            wandb.config.update(
                {
                    "output_dir": self.output_dir,
                }
            )
        # configure checkpoint (only on main process)
        topk_manager = None
        if self.accelerator.is_main_process:
            topk_manager = TopKCheckpointManager(
                save_dir=os.path.join(self.output_dir, 'checkpoints'),
                **cfg.checkpoint.topk
            )
        
        # Device is handled by Accelerator, get it from accelerator
        device = self.accelerator.device

        # save batch for sampling
        train_sampling_batch = None
        
        # training loop
        log_path = os.path.join(self.output_dir, 'logs.json.txt')
        for local_epoch_idx in range(self.epoch, cfg.training.num_epochs):
            step_log = dict()
            # ========= train for this epoch ==========
            self.model.train()
            train_losses = list()
            # Only show progress bar on main process
            tepoch = tqdm.tqdm(train_dataloader, desc=f"Training epoch {self.epoch}", 
                    leave=False, mininterval=cfg.training.tqdm_interval_sec,
                    disable=not self.accelerator.is_main_process)
            with tepoch:
                for batch_idx, batch in enumerate(tepoch):
                    t1 = time.time()
                    # batch is already on the correct device from accelerator.prepare()
                    # Save a batch for sampling (only on main process to save memory)
                    if train_sampling_batch is None and self.accelerator.is_main_process:
                        train_sampling_batch = dict_apply(batch, lambda x: x.cpu())
                
                    # compute loss
                    t1_1 = time.time()
                    raw_loss, loss_dict = self.model(batch)
                    loss = raw_loss / cfg.training.gradient_accumulate_every
                    # Use accelerator.backward() instead of loss.backward()
                    self.accelerator.backward(loss)
                    
                    t1_2 = time.time()

                    # step optimizer
                    if self.global_step % cfg.training.gradient_accumulate_every == 0:
                        self.optimizer.step()
                        self.optimizer.zero_grad()
                        lr_scheduler.step()
                    t1_3 = time.time()
                    # update ema
                    if cfg.training.use_ema:
                        ema.step(self.unwrapped_model)
                    t1_4 = time.time()
                    # logging
                    raw_loss_cpu = raw_loss.item()
                    if self.accelerator.is_main_process:
                        tepoch.set_postfix(loss=raw_loss_cpu, refresh=False)
                    train_losses.append(raw_loss_cpu)
                    step_log = {
                        'train_loss': raw_loss_cpu,
                        'global_step': self.global_step,
                        'epoch': self.epoch,
                        'lr': lr_scheduler.get_last_lr()[0]
                    }
                    t1_5 = time.time()
                    step_log.update(loss_dict)
                    step_log = _sanitize_log(step_log)
                    t2 = time.time()
                    
                    if verbose:
                        print(f"total one step time: {t2-t1:.3f}")
                        print(f" compute loss time: {t1_2-t1_1:.3f}")
                        print(f" step optimizer time: {t1_3-t1_2:.3f}")
                        print(f" update ema time: {t1_4-t1_3:.3f}")
                        print(f" logging time: {t1_5-t1_4:.3f}")

                    is_last_batch = (batch_idx == (len(train_dataloader)-1))
                    if not is_last_batch:
                        # log of last step is combined with validation and rollout
                        # Only log on main process
                        if self.accelerator.is_main_process and wandb_run is not None:
                            wandb_run.log(step_log, step=self.global_step + wandb_step_offset)
                        self.global_step += 1

                    if (cfg.training.max_train_steps is not None) \
                        and batch_idx >= (cfg.training.max_train_steps-1):
                        break

            # at the end of each epoch
            # replace train_loss with epoch average
            train_loss = np.mean(train_losses)
            step_log['train_loss'] = train_loss

            # ========= eval for this epoch ==========
            policy = self.ema_model if cfg.training.use_ema else self.unwrapped_model
            policy.eval()
                
            # run validation
            if (self.epoch % cfg.training.val_every) == 0 and RUN_VALIDATION:
                self.model.eval()
                with torch.no_grad():
                    val_losses = list()
                    # Only show progress bar on main process
                    tepoch = tqdm.tqdm(val_dataloader, desc=f"Validation epoch {self.epoch}", 
                            leave=False, mininterval=cfg.training.tqdm_interval_sec,
                            disable=not self.accelerator.is_main_process)
                    for batch_idx, batch in enumerate(tepoch):
                        loss, loss_dict = self.model(batch)
                        val_losses.append(loss.item())
                        if (cfg.training.max_val_steps is not None) \
                            and batch_idx >= (cfg.training.max_val_steps-1):
                            break
                    if len(val_losses) > 0:
                        # Gather losses from all processes
                        val_losses_tensor = torch.tensor(val_losses, device=device)
                        gathered_losses = self.accelerator.gather(val_losses_tensor)
                        val_loss = torch.mean(gathered_losses).item()
                        # log epoch average validation loss
                        step_log['val_loss'] = val_loss

            # run diffusion sampling on a training batch (only on main process)
            if (self.epoch % cfg.training.sample_every) == 0 and self.accelerator.is_main_process:
                with torch.no_grad():
                    # sample trajectory from training set, and evaluate difference
                    batch = dict_apply(train_sampling_batch, lambda x: x.to(device, non_blocking=True))
                    obs_dict = batch['obs']
                    cond_dict = batch['cond']
                    future_cond_dict = batch.get('future_cond')
                    gt_action = policy.action_target(batch['action'])
                    
                    result = policy.predict_action(obs_dict, cond_dict, future_cond_dict)
                    pred_action = result['action_pred']
                    mse = torch.nn.functional.mse_loss(pred_action, gt_action)
                    step_log['train_action_mse_error'] = mse.item()
                    del batch
                    del obs_dict
                    del cond_dict
                    del future_cond_dict
                    del gt_action
                    del result
                    del pred_action
                    del mse

            step_log['test_mean_score'] = - train_loss

            # Keep one stable best.ckpt in addition to latest.ckpt and the
            # metric-named top-k file. The configured top-k monitor defines the
            # criterion (OHM DP3 configs use minimum validation loss).
            if cfg.checkpoint.save_ckpt and self.accelerator.is_main_process:
                monitor_key = str(cfg.checkpoint.topk.monitor_key)
                monitor_mode = str(cfg.checkpoint.topk.mode)
                monitor_value = step_log.get(monitor_key)
                if monitor_value is not None:
                    monitor_value = float(monitor_value)
                    previous_best = self.best_checkpoint_value
                    improved = np.isfinite(monitor_value) and (
                        previous_best is None
                        or (
                            monitor_value < float(previous_best)
                            if monitor_mode == 'min'
                            else monitor_value > float(previous_best)
                        )
                    )
                    if improved:
                        self.best_checkpoint_value = monitor_value
                        best_path = pathlib.Path(self.output_dir).joinpath(
                            'checkpoints', 'best.ckpt'
                        )
                        self.save_checkpoint(path=best_path)
                        print(
                            f"[Checkpoint] updated best.ckpt: "
                            f"{monitor_key}={monitor_value:.8g} ({monitor_mode})"
                        )
                    step_log['best_checkpoint_updated'] = float(improved)
                    step_log['best_checkpoint_value'] = float(
                        self.best_checkpoint_value
                    )
                    step_log['best_checkpoint_metric'] = monitor_key
                
            # checkpoint (only on main process)
            if (self.epoch % cfg.training.checkpoint_every) == 0 and cfg.checkpoint.save_ckpt and self.accelerator.is_main_process:
                # checkpointing
                if cfg.checkpoint.save_last_ckpt:
                    self.save_checkpoint()
                if cfg.checkpoint.save_last_snapshot:
                    self.save_snapshot()

                # sanitize metric names
                if topk_manager is not None:
                    metric_dict = dict()
                    for key, value in step_log.items():
                        new_key = key.replace('/', '_')
                        metric_dict[new_key] = value
                    
                    # We can't copy the last checkpoint here
                    # since save_checkpoint uses threads.
                    # therefore at this point the file might have been empty!
                    topk_ckpt_path = topk_manager.get_ckpt_path(metric_dict)

                    if topk_ckpt_path is not None:
                        self.save_checkpoint(path=topk_ckpt_path)

            periodic_ckpt_every = int(getattr(cfg.checkpoint, "save_periodic_ckpt_every", 0) or 0)
            completed_epoch = self.epoch + 1
            if (
                cfg.checkpoint.save_ckpt
                and self.accelerator.is_main_process
                and periodic_ckpt_every > 0
                and (completed_epoch % periodic_ckpt_every) == 0
            ):
                periodic_ckpt_path = pathlib.Path(self.output_dir).joinpath(
                    "checkpoints", f"epoch={completed_epoch:04d}.ckpt"
                )
                self.save_checkpoint(path=periodic_ckpt_path)
            # ========= eval end for this epoch ==========
            self.unwrapped_model.train()

            # end of epoch
            # log of last step is combined with validation and rollout
            step_log = _sanitize_log(step_log)
            if self.accelerator.is_main_process and wandb_run is not None:
                wandb_run.log(step_log, step=self.global_step + wandb_step_offset)
            if self.accelerator.is_main_process:
                with open(log_path, "a", encoding="utf-8") as log_file:
                    log_file.write(json.dumps(step_log) + "\n")
                print(f"Epoch {self.epoch}: {step_log}")
            self.global_step += 1
            self.epoch += 1
            del step_log

        if self.accelerator.is_main_process and wandb_run is not None:
            wandb_run.finish()

    @property
    def output_dir(self):
        output_dir = self._output_dir
        if output_dir is None:
            output_dir = HydraConfig.get().runtime.output_dir
        return output_dir
    

    def save_checkpoint(self, path=None, tag='latest', 
            exclude_keys=None,
            include_keys=None,
            use_thread=False):
        # Only save on main process
        if not self.accelerator.is_main_process:
            return None
            
        if path is None:
            path = pathlib.Path(self.output_dir).joinpath('checkpoints', f'{tag}.ckpt')
        else:
            path = pathlib.Path(path)
        if exclude_keys is None:
            exclude_keys = tuple(self.exclude_keys)
        if include_keys is None:
            include_keys = tuple(self.include_keys) + ('_output_dir',)

        path.parent.mkdir(parents=False, exist_ok=True)
        payload = {
            'cfg': self.cfg,
            'state_dicts': dict(),
            'pickles': dict()
        } 

        for key, value in self.__dict__.items():
            if hasattr(value, 'state_dict') and hasattr(value, 'load_state_dict'):
                if key not in exclude_keys:
                    # Use cached unwrapped model for 'model' key
                    state_dict = self.unwrapped_model.state_dict() if key == 'model' else value.state_dict()
                    payload['state_dicts'][key] = _copy_to_cpu(state_dict) if use_thread else state_dict
            elif key in include_keys:
                payload['pickles'][key] = dill.dumps(value)
        def write_checkpoint():
            temporary = path.with_name(f'{path.name}.{os.getpid()}.{threading.get_ident()}.tmp')
            with temporary.open('wb') as handle:
                torch.save(payload, handle, pickle_module=dill)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, path)

        if use_thread:
            self._saving_thread = threading.Thread(
                target=write_checkpoint)
            self._saving_thread.start()
        else:
            write_checkpoint()
        
        torch.cuda.empty_cache()
        return str(path.absolute())
    
    def get_checkpoint_path(self, tag='latest'):
        if tag=='latest':
            return pathlib.Path(self.output_dir).joinpath('checkpoints', f'{tag}.ckpt')
        elif tag=='best':
            return pathlib.Path(self.output_dir).joinpath('checkpoints', 'best.ckpt')
        else:
            raise NotImplementedError(f"tag {tag} not implemented")
            

    def load_payload(self, payload, exclude_keys=None, include_keys=None, **kwargs):
        from ohm.distill.dp3.base_frame import validate_student_base_frame
        checkpoint_cfg = payload.get("cfg", payload.get("config"))
        if checkpoint_cfg is None:
            raise ValueError("Checkpoint has no config to verify its base frame")
        validate_student_base_frame(OmegaConf.create(checkpoint_cfg) if isinstance(checkpoint_cfg, dict) else checkpoint_cfg)
        if exclude_keys is None:
            exclude_keys = tuple()
        if include_keys is None:
            include_keys = payload['pickles'].keys()

        for key, value in payload['state_dicts'].items():
            if key not in exclude_keys:
                self.__dict__[key].load_state_dict(value, **kwargs)
        for key in include_keys:
            if key in payload['pickles']:
                self.__dict__[key] = dill.loads(payload['pickles'][key])
    
    def load_checkpoint(self, path=None, tag='latest',
            exclude_keys=None, 
            include_keys=None, 
            **kwargs):
        if path is None:
            path = self.get_checkpoint_path(tag=tag)
        else:
            path = pathlib.Path(path)
        payload = torch.load(path.open('rb'), pickle_module=dill, map_location='cpu')
        self.load_payload(payload, 
            exclude_keys=exclude_keys, 
            include_keys=include_keys)
        return payload
    
    @classmethod
    def create_from_checkpoint(cls, path, 
            exclude_keys=None, 
            include_keys=None,
            **kwargs):
        payload = torch.load(open(path, 'rb'), pickle_module=dill)
        instance = cls(payload['cfg'])
        instance.load_payload(
            payload=payload, 
            exclude_keys=exclude_keys,
            include_keys=include_keys,
            **kwargs)
        return instance

    def save_snapshot(self, tag='latest'):
        """
        Quick loading and saving for research, saves full state of the workspace.

        However, loading a snapshot assumes the code stays exactly the same.
        Use save_checkpoint for long-term storage.
        """
        path = pathlib.Path(self.output_dir).joinpath('snapshots', f'{tag}.pkl')
        path.parent.mkdir(parents=False, exist_ok=True)
        torch.save(self, path.open('wb'), pickle_module=dill)
        return str(path.absolute())
    
    @classmethod
    def create_from_snapshot(cls, path):
        return torch.load(open(path, 'rb'), pickle_module=dill)
    

@hydra.main(
    version_base=None,
    config_path=str(pathlib.Path(ohm.distill.dp3.__file__).parent / 'config'),
    config_name="train_ohm_dp3"
)
def main(cfg):
    workspace = TrainDP3Workspace(cfg)
    workspace.run()

if __name__ == "__main__":
    main()
