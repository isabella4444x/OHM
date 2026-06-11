import tyro

from ohm.rl.config_types.experiment import ExperimentConfig
from ohm.rl.utils.tyro_utils import TYRO_CONIFG


def test_experiment_config():
    assert isinstance(tyro.cli(ExperimentConfig, args=(), config=TYRO_CONIFG), ExperimentConfig)
