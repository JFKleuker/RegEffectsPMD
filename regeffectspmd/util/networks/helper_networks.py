from typing import List
import jax
import equinox as eqx

from regeffectspmd.util.networks.networks import (
    QNetwork as Q_CriticNetwork,
    PolicyNetwork as ActorNetwork,
    LearnedParam,
    ConstFunc
)


def create_networks(
        key,
        in_shape: int,
        actor_features: List[int],
        critic_features: List[int],
        num_env_actions: int,
    ) -> tuple[eqx.Module, eqx.Module, eqx.Module, eqx.Module, eqx.Module]:
    """
    Create a complete set of networks for actor-critic reinforcement learning.
    
    This function implements the standard setup for actor-critic algorithms with
    double Q-learning.
    
    Args:
        key: JAX random key for network initialization
        in_shape (int): Input dimension (observation space size)
        actor_features (List[int]): List of hidden layer sizes for the actor network.
            For example, [256, 256] creates a policy network with two hidden layers.
        critic_features (List[int]): List of hidden layer sizes for critic networks.
            Both critics use the same architecture.
        num_env_actions (int): Number of discrete actions in the environment
    
    Returns:
        tuple[eqx.Module, eqx.Module, eqx.Module, eqx.Module, eqx.Module]: 
            A 5-tuple containing:
            - actor: Policy network that maps observations to action probabilities
            - critic1: First Q-network for value estimation
            - critic2: Second Q-network for double Q-learning
            - critic1_target: Target network for critic1 (slowly updated copy)
            - critic2_target: Target network for critic2 (slowly updated copy)
    
    """
    actor_key, critic1_key, critic2_key = jax.random.split(key, 3)

    actor = ActorNetwork(actor_key, in_shape, actor_features, num_env_actions)
    critic1 = Q_CriticNetwork(critic1_key, in_shape, critic_features, num_env_actions)
    critic2 = Q_CriticNetwork(critic2_key, in_shape, critic_features, num_env_actions)

    critic1_target = jax.tree_util.tree_map(lambda x: x, critic1)
    critic2_target = jax.tree_util.tree_map(lambda x: x, critic2)
    return (actor, critic1, critic2, critic1_target, critic2_target)


def create_mdp_regularization_parameter(
        config,
        alpha: float = 0.1
    ) -> eqx.Module:
    """
    Create the MDP regularization parameter based on the configuration.
    Args:
        config: Configuration object containing the regularization settings.
        alpha: Initial value for the alpha parameter, default is 0.1.
    Returns:
        An instance of LearnedParam or ConstFunc based on the handle_alpha setting in the config.
    """
    
    if config.handle_alpha == "learned":
        alpha_param = LearnedParam(ent_coef_init=-1.8)
    elif config.handle_alpha == "linear_anneal" or config.handle_alpha == "constant":
        alpha_param = ConstFunc(alpha)
    else:
        raise ValueError(f"Invalid value for handle_alpha: {config.handle_alpha}")

    return alpha_param

def create_drift_regularization_parameter(
        config,
        lambda_: float = 0.1
    ) -> eqx.Module:
    """
    Create the drift regularization parameter based on the configuration.
    Args:
        config: Configuration object containing the regularization settings.
        lambda_: Initial value for the lambda parameter, default is 0.1.
    Returns:
        An instance of LearnedParam or ConstFunc based on the handle_lambda setting in the config.
    """

    if config.handle_lambda == "linear_anneal" or config.handle_lambda == "constant":
        return ConstFunc(lambda_)
    else:
        raise ValueError(f"Invalid value for handle_lambda: {config.handle_lambda}")

