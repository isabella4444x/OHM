"""Online DAgger fine-tuning for the OHM DP3 student policy.

Heavy simulator dependencies are intentionally imported lazily by the script
entry point so the replay buffer and configuration can be tested on CPU-only
machines.
"""

from ohm.distill.dagger.buffer import DAggerReplayBuffer
from ohm.distill.dagger.config import DAggerConfig

__all__ = ["DAggerConfig", "DAggerReplayBuffer"]
