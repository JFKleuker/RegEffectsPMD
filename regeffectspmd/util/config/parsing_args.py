import argparse
from dataclasses import dataclass
from regeffectspmd.util.helper.helper_functions import str2bool
from typing import Literal


@dataclass
class ParsingArguments:
    """
    Arguments for parsing, contains run parameters, algorithm parameters, and environment parameters.
    """
    train_type: Literal["2D_grid", "1D_grid"] = "2D_grid"
    """Type of training. Choices are '2D_grid' for 2D grid training and '1D_grid' for 1D grid training."""
    run_name: str = "ABCDEFGH"
    """Name of the run"""
    backend: str = "cpu"
    """Backend to use."""
    actor_update_epochs: int = 2
    """Number of actor update epochs."""
    num_envs: int = 4
    """Number of environments."""
    actor_learning_rate: float = 2.5e-3
    """Learning rate for the actor."""
    update_every: int = 256
    """Number of steps to update the actor."""
    train_batch_size: int = 512
    """Batch size for training."""
    replay_buffer_size: int = 1e4
    """Size of the replay buffer."""
    normalize_rewards: str = "False"
    """Normalize rewards for training."""
    normalize_observations: str = "False"
    """Normalize observations for training."""
    handle_alpha: Literal["constant", "learned", "linear_anneal"] = "constant"
    """Handle for alpha. Choice between 'constant', 'learned', and 'linear_anneal'."""
    alpha_reg_type: Literal["entropy", "1-norm", "2-norm", "tsallis", "max_"] = "entropy"
    """Type of alpha regularizer. Choice between 'entropy', '1-norm', '2-norm', 'tsallis', and 'max_'."""
    alpha_tsallis_q: float = 0.5
    """q value for Tsallis regularization."""
    handle_learned_alpha: Literal["constant", "linear_anneal"] = "linear_anneal"
    """Handle for learned alpha. Choice between 'constant' and 'linear_anneal'."""
    handle_lambda: Literal["constant", "linear_anneal"] = "constant"
    """Handle for lambda. Choice between 'constant' and 'linear_anneal'."""
    lambda_reg_type: Literal["kl", "reverse_kl", "tsallis-bregman", "L2", "max_-bregman"] = "kl"
    """Type of lambda regularizer. Choice between 'kl', 'reverse_kl', 'tsallis-bregman', 'L2', and 'max_-bregman'."""
    lambda_tsallis_q: float = 0.0
    """q value for Tsallis regularization."""
    env_suite: str = "classic"
    """Type of environment suite. """
    num_evals_after_training: int = 10
    """Number of evaluations after training."""
    num_train_seeds: int = 5
    """Number of training seeds."""
    n: int = 4
    """Size of heatmap grid."""
    batch_nr: int = 0
    """Batch number."""
    lambda_: float = 0.0
    """Lambda parameter."""
    total_timesteps: int = 1e6
    """Total number of timesteps for training."""

    def __post_init__(self):
        """
        Post-initialization processing.
        """
        self.normalize_rewards = str2bool(self.normalize_rewards)
        self.normalize_observations = str2bool(self.normalize_observations)    

