# Distill

OHM uses one supported distillation path: the DP3 implementation in `dp3/`.

- Process collected rollouts with `scripts/collect/run_process_distill_data.sh`.
- Train with `scripts/distill/train_ddp.sh`.
- See `dp3/README.md` for the data contract and Hydra overrides.

The previous pooled-MLP behavior-cloning baseline has been removed so its
schema and launchers cannot be confused with the processed DP3 tar format.
