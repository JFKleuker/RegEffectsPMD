import chex
import optax
import jax.numpy as jnp
import flashbax
from regeffectspmd.util.networks.networks import ConstFunc


@chex.dataclass(frozen=True)
class TimeStep:
    observation: chex.Array
    action: chex.Array
    discount: chex.Array
    reward: chex.Array


@chex.dataclass(frozen=True)
class Transition:
    observation: chex.Array
    action: chex.Array
    reward: chex.Array
    done: chex.Array
    next_observation: chex.Array = None
    next_action: chex.Array = None
    value: chex.Array = None
    log_prob: chex.Array = None
    info: dict = None


def create_optimisers(config, linear_schedule_actor, linear_schedule_critic):
    """
    Create optimizers for the actor and critic networks.
    Args:
        config: Configuration object containing the learning rates and other parameters.
        linear_schedule_actor: Function to linearly schedule the actor learning rate.
        linear_schedule_critic: Function to linearly schedule the critic learning rate.
    """
    actor_optimizer = optax.chain(
        optax.clip_by_global_norm(config.max_grad_norm),
        optax.adam(
            learning_rate=linear_schedule_actor if config.anneal_learning_rate else config.actor_learning_rate,
            eps=1e-5
        ),
    )

    q_optimizer = optax.chain(
        optax.clip_by_global_norm(config.max_grad_norm),
        optax.adam(
            learning_rate=linear_schedule_critic if config.anneal_learning_rate else config.critic_learning_rate,
            eps=1e-5
        ),
    )

    alpha_optimzer = optax.adam(
        learning_rate=config.learning_rate, eps=1e-5
    )

    return (actor_optimizer, q_optimizer, alpha_optimzer)


def setup_optimisers(config, actor, q_critic1, q_critic2, alpha):
    """
    
    Setup optimizers for the actor and critic networks, and optionally for the alpha parameter.
    Args:
        config: Configuration object containing the learning rates and other parameters.
        actor: The actor network.
        q_critic1: The first critic network.
        q_critic2: The second critic network.
        alpha: The alpha parameter, used for entropy regularization.
    Returns:
        Tuple containing the actor optimizer, critic optimizer, alpha optimizer, and their respective states."""

    def create_linear_schedule(lr):
        def linear_schedule(count):
            frac = (
                1.0
                - count / (config.total_timesteps // config.update_every)
            )
            return lr * frac

        return linear_schedule
    
    # create optimizers
    actor_optimizer, q_optimizer, alpha_optimizer= create_optimisers(
        config, 
        linear_schedule_actor=create_linear_schedule(config.actor_learning_rate), 
        linear_schedule_critic=create_linear_schedule(config.critic_learning_rate)
        )

    actor_optimizer_state = actor_optimizer.init(actor)
    q1_optimizer_state = q_optimizer.init(q_critic1)
    q2_optimizer_state = q_optimizer.init(q_critic2)
    
    if config.handle_alpha == "learned":
        alpha_optimizer_state = alpha_optimizer.init(alpha)
    else:
        alpha_optimizer_state = None
    
    return (
        actor_optimizer, q_optimizer, alpha_optimizer, actor_optimizer_state, q1_optimizer_state, q2_optimizer_state, alpha_optimizer_state
    )


def setup_buffer(env, config, sample_key, reset_key, buffer_init_step_key):
    """
    Setup the replay buffer for the environment.
    Args:
        env: The environment to be used.
        config: Configuration object containing the replay buffer size and batch size.
        sample_key: JAX random key for sampling actions.
        reset_key: JAX random key for resetting the environment.
        buffer_init_step_key: JAX random key for the initial step in the buffer.
    """

    obs, dummy_env_state = env.reset(reset_key)
    buffer = flashbax.make_item_buffer(
        max_length=int(config.replay_buffer_size), 
        min_length=int(config.train_batch_size), 
        sample_batch_size=int(config.train_batch_size),
        add_sequences=False,
        add_batches=config.num_envs if config.num_envs > 1 else None,
    )
    action_space = env.action_space
    dummy_action = action_space.sample(sample_key)
    (obs_dummy, reward_dummy, terminated, truncated, dummy_info), dummy_env_state = env.step(buffer_init_step_key, dummy_env_state, dummy_action)
    done_dummy = jnp.logical_or(terminated, truncated)

    dummy_transition = Transition(
        observation=obs_dummy,
        action=dummy_action,
        reward=reward_dummy,
        next_observation=obs_dummy,
        done=done_dummy,
    )
    buffer_state = buffer.init(dummy_transition)

    return buffer, buffer_state


def update_temps(config, train_state, alpha_optimizer, alpha_grads):
    """
    Update the alpha and lambda parameters based on the configuration and training state.
    Args:
        config: Configuration object containing the regularization settings.
        train_state: Current training state containing the alpha and lambda parameters.
        alpha_optimizer: Optimizer for the alpha parameter.
        alpha_grads: Gradients for the alpha parameter.
    Returns:
        Tuple containing the updated alpha, lambda, and the alpha optimizer state.
    """

    if config.handle_alpha == "learned":
        updates, alpha_optimizer_state = alpha_optimizer.update(alpha_grads, train_state.alpha_optimizer_state)
        new_alpha = optax.apply_updates(train_state.alpha, updates)
    elif config.handle_alpha == "linear_anneal":
        count_ = train_state.actor_optimizer_state[-1][0].count
        lin_annealed_alpha = (1.0 - count_ / (config.total_timesteps // config.update_every)) * config.alpha
        new_alpha = ConstFunc(lin_annealed_alpha)
        alpha_optimizer_state = train_state.alpha_optimizer_state
    else:
        new_alpha = train_state.alpha
        alpha_optimizer_state = train_state.alpha_optimizer_state
    
    if config.handle_lambda == "linear_anneal":
        count_ = train_state.actor_optimizer_state[-1][0].count
        lin_annealed_lambda = (1.0 - count_ / (config.total_timesteps // config.update_every)) * config.lambda_
        new_lambda = ConstFunc(lin_annealed_lambda)
    else:
        new_lambda = train_state.lambda_
    
    return new_alpha, new_lambda, alpha_optimizer_state 