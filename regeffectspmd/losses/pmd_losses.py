"""
PMD (Policy Mirror Descent) Loss Functions for Reinforcement Learning.

This module implements loss functions for PMD-based reinforcement learning algorithms,
including entropy regularization and policy mirror descent losses. The losses support
various regularization types including Shannon and Tsallis entropy measures.
"""

import jax
import jax.numpy as jnp

from regeffectspmd.losses.helper_losses import generate_distance, generate_alpha_reg_function


def get_alpha_loss(config, num_actions):
    """
    Returns the alpha loss function for entropy regularization parameter learning.
    
    This function creates a loss function for learning the entropy regularization 
    parameter (alpha) in soft actor-critic style algorithms. The loss encourages
    the policy entropy to match a target entropy that can be constant or annealed.
    
    Args:
        config: Configuration object containing:
            - alpha_reg_type (str): Type of regularization 
            - alpha_tsallis_q (float): Tsallis q parameter (if using tsallis)
            - total_timesteps (int): Total training timesteps
            - update_every (int): Update frequency
            - target_entropy_scale_start (float): Initial target entropy scale
            - target_entropy_scale_end (float): Final target entropy scale
            - alpha (float): Base alpha value
            - handle_learned_alpha (str): How to handle alpha ('constant', 'learned')
            - handle_alpha (str): Alpha handling mode ('learned', 'constant', 'linear_anneal')
        num_actions (int): Number of actions in the action space
    
    Returns:
        callable or None: Alpha loss function that takes (params, train_state, full_batch)
                         and returns scalar loss, or None if config.handle_alpha is invalid
    """

    _, h_alpha = generate_alpha_reg_function(config.alpha_reg_type, config.alpha_tsallis_q)

    def alpha_loss_fn(params, train_state, full_batch):
        """
        Computes the alpha loss for entropy regularization parameter learning.
        
        Args:
            params: Function that returns the current alpha parameter
            train_state: Training state containing actor network and optimizer state
            full_batch: Batch of training data with 'observation' key
            
        Returns:
            jnp.ndarray: Scalar alpha loss value
        """

        def target_entropy_scale(count):
            """
            Computes the target entropy scale based on training progress.
            
            Args:
                count (int): Current training step count
                
            Returns:
                float: Interpolated target entropy scale
            """
            frac = (
                1.0
                - count / (config.total_timesteps // config.update_every)
            )
            return (config.target_entropy_scale_start * frac) + ((1-frac) * config.target_entropy_scale_end)
        
        # Get current action probabilities from the actor network
        curr_action_dist = jax.vmap(train_state.actor)(full_batch["observation"])
        action_probs = curr_action_dist.probs
        action_probs_log = jnp.log(action_probs + 1e-8)

        # Calculate reference entropy based on regularization type
        if config.alpha_reg_type == "tsallis":
            if config.alpha_tsallis_q < 1:
                minus_h_bar = - 0.25 * num_actions / (1 - config.alpha_tsallis_q)
            else:
                minus_h_bar = -1 / (config.alpha_tsallis_q - 1)
        else:
            minus_h_bar = jnp.log(1 / num_actions)
        
        # Scale reference entropy by alpha ratio
        minus_h_bar = minus_h_bar * (config.alpha/0.1)
        
        # Compute target entropy (constant or time-varying)
        target_entropy = jax.lax.cond(
            config.handle_learned_alpha == "constant",
            lambda _: -(config.target_entropy_scale_start) * minus_h_bar,
            lambda _: -(target_entropy_scale(train_state.alpha_optimizer_state[0].count)) * minus_h_bar,
            operand=None
        )

        # Alpha loss: minimize difference between actual and target entropy
        return -jnp.mean(
            jnp.log(params()) 
            * (h_alpha(action_probs, action_probs_log) 
            + target_entropy)
        )
    
    
    return {
        "learned": lambda params, train_state, full_batch: alpha_loss_fn(params, train_state, full_batch),
        "constant": lambda params, train_state, full_batch: 0.0,
        "linear_anneal": lambda params, train_state, full_batch: 0.0
    }.get(config.handle_alpha, None)


def get_policy_loss(config):
    """
    Returns the policy loss function for PMD-based reinforcement learning.
    
    This function creates a policy loss that combines:
    1. "Basic" Actor-critic objective 
    2. MDP regularization term
    3. Drift regularization term
    
    Args:
        config: Configuration object containing:
            - alpha_reg_type (str): Type of alpha regularization ('shannon', 'tsallis')
            - alpha_tsallis_q (float): Tsallis q parameter for alpha regularization
            - lambda_reg_type (str): Type of lambda regularization/distance measure
            - lambda_tsallis_q (float): Tsallis q parameter for lambda regularization
    
    Returns:
        callable: Policy loss function that takes (params, train_state, batch, 
                 new_critic1, new_critic2, **kwargs) and returns scalar loss
    """
    # Generate regularization functions
    h_func, _ = generate_alpha_reg_function(config.alpha_reg_type, config.alpha_tsallis_q)
    Drift_fn = generate_distance(name=config.lambda_reg_type, tsallis_q=config.lambda_tsallis_q)

    def policy_loss_fn(params, train_state, batch, new_critic1, new_critic2, **kwargs):
        """
        Computes the PMD policy loss combining actor-critic, entropy, and drift terms.
        
        Args:
            params (callable): Current policy parameters/network
            train_state: Training state containing actor, alpha, lambda parameters
            batch (dict): Batch of training data with 'observation' key
            new_critic1 (callable): First critic network
            new_critic2 (callable): Second critic network
            **kwargs: Additional keyword arguments (unused)
        
        Returns:
            jnp.ndarray: Scalar policy loss value
        """
        # Get current policy action probabilities
        curr_action_dist = jax.vmap(params)(batch["observation"])
        curr_action_probs = curr_action_dist.probs
        curr_action_probs_log = jnp.log(curr_action_probs + 1e-8)
        
        # Get Q-values from both critics and take minimum (double Q-learning)
        q_1_outputs_curr = jax.vmap(new_critic1)(batch["observation"])
        q_2_outputs_curr = jax.vmap(new_critic2)(batch["observation"])
        q_values_curr = jnp.minimum(q_1_outputs_curr, q_2_outputs_curr)

        # Actor-critic loss: maximize expected Q-values under current policy
        loss = -jnp.mean(
            (curr_action_probs * q_values_curr ).sum(axis=-1)
        )

        loss = loss + jnp.mean(h_func(curr_action_probs, curr_action_probs_log, train_state.alpha()))

        old_action_dist = jax.vmap(train_state.actor)(batch["observation"])
        old_action_probs = old_action_dist.probs
        old_action_probs_log = jnp.log(old_action_probs + 1e-8)

        loss = loss + train_state.lambda_() * jnp.mean(
                Drift_fn(curr_action_probs,curr_action_probs_log, old_action_probs, old_action_probs_log)
            )
        
        return loss

    return policy_loss_fn