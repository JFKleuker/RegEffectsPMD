import equinox as eqx
from typing import List
import jax
import jax.numpy as jnp
import distrax



class QNetwork(eqx.Module):
    """
    Q-Network for estimating action-value functions in discrete action spaces.
    
    Attributes:
        layers (list): List of linear layers forming the feedforward network
        
    Args:
        key: JAX random key for weight initialization
        in_shape (int): Input dimension (observation space size)
        hidden_features (List[int]): List of hidden layer sizes. For example,
            [64, 32] creates a network with two hidden layers of 64 and 32 units.
        num_actions (int): Number of discrete actions (output dimension)
    """

    layers: list
    
    def __init__(self, key, in_shape, hidden_features: List[int], num_actions):
        
        keys = jax.random.split(key, len(hidden_features))

        self.layers = [
            eqx.nn.Linear(in_shape, hidden_features[0], key=keys[0])
        ]
        for i, feature in enumerate(hidden_features[:-1]):
            self.layers.append(eqx.nn.Linear(feature, hidden_features[i+1], key=keys[i]))
        self.layers.append(eqx.nn.Linear(hidden_features[-1], num_actions, key=keys[-1]))

    def __call__(self, x):
        
        for layer in self.layers[:-1]:
            x = jax.nn.tanh(layer(x))
        return self.layers[-1](x)
    

class VNetwork(eqx.Module):
    """
    Value Network for estimating state values in reinforcement learning.
    
    Attributes:
        layers (list): List of linear layers forming the feedforward network
        
    Args:
        key: JAX random key for weight initialization
        in_shape (int): Input dimension (observation space size)
        hidden_features (List[int]): List of hidden layer sizes
        num_actions (int, optional): Unused parameter kept for API compatibility
    """

    layers: list
    
    def __init__(self, key, in_shape, hidden_features: List[int], num_actions=None):
        
        keys = jax.random.split(key, len(hidden_features))

        self.layers = [
            eqx.nn.Linear(in_shape, hidden_features[0], key=keys[0])
        ]
        for i, feature in enumerate(hidden_features[:-1]):
            self.layers.append(eqx.nn.Linear(feature, hidden_features[i+1], key=keys[i]))
        self.layers.append(eqx.nn.Linear(hidden_features[-1], 1, key=keys[-1]))

    def __call__(self, x):
        for layer in self.layers[:-1]:
            x = jax.nn.tanh(layer(x))
        return jnp.squeeze(self.layers[-1](x), axis=-1)


class PolicyNetwork(eqx.Module):
    """
    Policy Network for discrete action selection in reinforcement learning.
    
    Attributes:
        layers (list): List of linear layers forming the feedforward network
        
    Args:
        key: JAX random key for weight initialization
        in_shape (int): Input dimension (observation space size)
        hidden_features (List[int]): List of hidden layer sizes
        num_actions (int): Number of discrete actions (output dimension)
    """
    layers: list

    def __init__(self, key, in_shape, hidden_features: List[int], num_actions):
        keys = jax.random.split(key, len(hidden_features))
        self.layers = [
            eqx.nn.Linear(in_shape, hidden_features[0], key=keys[0])
        ]
        for i, feature in enumerate(hidden_features[:-1]):
            self.layers.append(eqx.nn.Linear(feature, hidden_features[i+1], key=keys[i]))
        self.layers.append(eqx.nn.Linear(hidden_features[-1], num_actions, key=keys[-1]))

    def __call__(self, x):
        for layer in self.layers[:-1]:
            x = jax.nn.relu(layer(x))
        return distrax.Categorical(logits=self.layers[-1](x))


class LearnedParam(eqx.Module):
    """
    Learnable parameter module for regularization coefficients.
    
    Attributes:
        ent_coef (jnp.ndarray): The parameter value in log-space
        
    Args:
        ent_coef_init (float, optional): Initial value for the parameter in log-space.
            Defaults to 0.0, which corresponds to exp(0.0) = 1.0 in normal space.
    """
    ent_coef: jnp.ndarray

    def __init__(self, ent_coef_init: float = 0.0):
        self.ent_coef = jnp.array(ent_coef_init)

    def __call__(self) -> jnp.ndarray:
        return jnp.exp(self.ent_coef)


class ConstFunc(eqx.Module):

    value: float

    def __init__(self, value):
        self.value = value

    def __call__(self):
        return self.value
