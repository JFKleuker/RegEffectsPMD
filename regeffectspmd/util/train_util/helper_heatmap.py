import numpy as np
import jax.numpy as jnp
import jax
import itertools


def get_temperature_parameters(n: int):
    """
    Get the temperature parameters for the heatmap generation
    
    Args:
        n (int): Number of temperature parameters to generate. 
                 If n == 28, generates a range from 0.001 to 1.0 in steps of 0.001, 0.01, and 0.1.
                 Otherwise, generates a logarithmic scale from 1 to 0.001.
    """
    if n == 28:
        temp_params = np.concatenate([
            np.arange(0.001, 0.01, 0.001),
            np.arange(0.01, 0.1, 0.01),
            np.arange(0.1, 1.1, 0.1)
        ]) 
    else:
        temp_params = np.logspace(0, -3, num=n, base=10)

    temp_params = np.append(temp_params, 0.0)
    temp_params = jnp.array(temp_params)

    return temp_params



def generate_iterables(
        lambda_params, 
        alpha_params, 
        seed_anchor, 
        num_train_seeds,
        ):
    """
    Generate the iterables for the heatmap training
    Args:
        lambda_params (list): List of lambda parameters.
        alpha_params (list): List of alpha parameters.
        seed_anchor (int): Anchor seed for random number generation.
        num_train_seeds (int): Number of training seeds.
    """
    
    product = list(itertools.product(lambda_params, alpha_params))
    lambda_values, alpha_values = zip(*product)
    lambda_values, alpha_values = jnp.array(lambda_values), jnp.array(alpha_values)
    lambda_values = jnp.tile(lambda_values, num_train_seeds)
    alpha_values = jnp.tile(alpha_values, num_train_seeds)
    rngs = jax.random.split(jax.random.PRNGKey(seed_anchor), len(lambda_values))

    return lambda_values, alpha_values, rngs

