import jax
import jax.lax as lax
import jax.numpy as jnp
import optax
import equinox as eqx
import distrax
import jymkit
from jymkit import FlattenObservationWrapper

from regeffectspmd.losses.helper_losses import generate_alpha_reg_function
from regeffectspmd.losses.pmd_losses import (
    get_alpha_loss,
    get_policy_loss
)

from regeffectspmd.util.train_util.helper_Alg import (
    Transition, 
    setup_optimisers,
    setup_buffer,
    update_temps
)
from regeffectspmd.util.networks.helper_networks import create_networks, create_drift_regularization_parameter, create_mdp_regularization_parameter
from regeffectspmd.util.train_util.trainstates import TrainState_OffPolPMD as TrainState


def create_train_object(
        env,
        config,
        seed,
        env_id: str = None,
):
    """
    Creates a training object for off-policy PMD (Policy Mirror Descent) algorithm.
    
    Args:
        env: jymkit environment for training
        config: Configuration object containing hyperparameters and training settings
        seed: Random seed for reproducibility
        env_id: Optional environment identifier string
        
    Returns:
        train_func: Callable training function that executes the PMD training loop
    """

    observation_space = env.observation_space
    action_space = env.action_space
    num_actions = action_space.n

    rng = jax.random.PRNGKey(seed)
    rng, network_key, sample_key, reset_key, buffer_init_step_key = jax.random.split(rng, 5)

    if jymkit.is_wrapped(env, FlattenObservationWrapper):
        observation_space_shape = observation_space.sample(sample_key).shape[0]
    else:
        observation_space_shape = observation_space.sample(sample_key).shape

    actor, q_critic1, q_critic2, q_critic1_target, q_critic2_target = create_networks(
        network_key, observation_space_shape, config.actor_features, config.critic_features, num_actions
    )

    alpha = create_mdp_regularization_parameter(config, alpha=config.alpha)

    actor_optimizer, q_optimizer, alpha_optimizer, actor_optimizer_state, q1_optimizer_state, q2_optimizer_state, alpha_optimizer_state = setup_optimisers(
        config, actor, q_critic1, q_critic2, alpha
    )
    
    # setup buffer
    buffer, buffer_state = setup_buffer(env, config, sample_key, reset_key, buffer_init_step_key)

    # configure loss functions for PMD
    alpha_loss_fn = get_alpha_loss(config, num_actions)
    h_reg_fn, _ = generate_alpha_reg_function(config.alpha_reg_type, config.alpha_tsallis_q)
    pol_loss_fn = get_policy_loss(config)
   
    reset_key = jax.random.split(reset_key, config.num_envs)
    obsv, env_state = jax.vmap(env.reset, in_axes=(0))(reset_key)

    def eval_func(train_state, rng):
        """
        Evaluates the current policy by running episodes and collecting rewards and entropies.
        
        Args:
            train_state: Current training state containing policy and critic networks
            rng: JAX random key for stochastic evaluation
            
        Returns:
            Tuple of (episode_rewards, entropies) from evaluation runs
        """

        def _eval_run(rng, _):

            def step_env(carry):
                rng, obs, env_state, done, episode_reward, total_entropy, episode_length = carry
                rng, action_key, step_key = jax.random.split(rng, 3)
                action_dist = train_state.actor(obs)
                if config.evaluate_deterministically:
                    action = jnp.argmax(action_dist.logits, axis=-1)
                else:
                    action = action_dist.sample(seed=action_key)

                (obs, reward, terminated, truncated, _), env_state = env.step(step_key, env_state, action)
                done = jnp.logical_or(terminated, truncated)

                episode_reward += reward
                total_entropy += distrax.Categorical(action_dist.probs).entropy()
                episode_length += 1

                return (rng, obs, env_state, done, episode_reward, total_entropy, episode_length)
            
            def cond_func(carry):
                _, _, _, done, _, _, _ = carry
                return jnp.logical_not(done)
            
            rng, reset_key = jax.random.split(rng)
            obs, env_state = env.reset(reset_key)
            done = False
            episode_reward = 0.0
            total_entropy = 0.0
            episode_length = 0

            rng, obs, env_state, done, episode_reward, total_entropy, episode_length = lax.while_loop(
                cond_func, step_env, (rng, obs, env_state, done, episode_reward, total_entropy, episode_length)
                )

            return rng, (episode_reward, total_entropy/episode_length)

        rng, (episode_rewards, entropies) = jax.lax.scan(_eval_run, rng, None, config.eval_runs)

        if config.verbose:
            jax.debug.callback(lambda x: print("Eval Episode Rewards: ", x), jnp.mean(episode_rewards))

        return (episode_rewards, entropies) 

    def train_func(rng=rng,
                   _alpha=config.alpha, 
                   _lambda_=config.lambda_
                   ):
        """
        Main training function that executes the PMD training loop.
        
        Args:
            rng: JAX random key for training
            _alpha: Alpha regularization parameter value
            _lambda_: Lambda drift regularization parameter value
            
        Returns:
            Dictionary containing final runner_state and training metrics
        """
        alpha = create_mdp_regularization_parameter(config, alpha=_alpha)
        lambda_ = create_drift_regularization_parameter(config, lambda_=_lambda_)
   
        train_state = TrainState(
            q_critic1=q_critic1,
            q_critic2=q_critic2,
            actor=actor,
            alpha=alpha,
            lambda_=lambda_,
            q_critic1_target=q_critic1_target,
            q_critic2_target=q_critic2_target,
            actor_optimizer_state=actor_optimizer_state,
            q1_optimizer_state=q1_optimizer_state,
            q2_optimizer_state=q2_optimizer_state,
            alpha_optimizer_state=alpha_optimizer_state
        )

        def _env_step(runner_state, _):
            train_state, env_state, obsv, buffer_state, rng = runner_state

            rng, action_key = jax.random.split(rng)

            action_dist = jax.vmap(train_state.actor)(obsv)
            action = action_dist.sample(seed=action_key)

            rng, key = jax.random.split(rng)
            step_key = jax.random.split(key, config.num_envs)
            
            (next_obsv, reward, terminated, truncated, info), env_state = jax.vmap(
                env.step, in_axes=(0, 0, 0)
            )(step_key, env_state, action)

            transition = Transition(
                observation=obsv,
                action=action,
                reward=reward,
                next_observation=next_obsv,
                done=jnp.logical_or(terminated, truncated)
            )

            buffer_state = buffer.add(buffer_state, transition)

            return (train_state, env_state, next_obsv, buffer_state, rng), info
        
        def _update_step(runner_state):
            
            @eqx.filter_value_and_grad
            def __qnet_loss(params, batch):
                """
                Standard ESARSA loss for soft action-value function:
                    L(Q) = E[()
                            Q(s,a) - { r + gamma * E_{a - pi}[Q(s',a')] - gamma * alpha * h(pi(.|s')) }
                        )^2]

                """ 
                next_action_dist = jax.vmap(train_state.actor)(batch["next_observation"])
                next_action_probs = next_action_dist.probs
                next_action_probs_log = jnp.log(next_action_probs + 1e-8)

                curr_action_dist = jax.vmap(train_state.actor)(batch["observation"])
                curr_action_probs = curr_action_dist.probs
                curr_action_probs_log = jnp.log(curr_action_probs + 1e-8)
                
                q_1_target_outputs = jax.vmap(train_state.q_critic1_target)(batch["next_observation"])
                q_2_target_outputs = jax.vmap(train_state.q_critic2_target)(batch["next_observation"])

                target = (next_action_probs * (jnp.minimum(q_1_target_outputs, q_2_target_outputs))).sum(axis=-1)

                target = target - h_reg_fn(next_action_probs, next_action_probs_log, train_state.alpha())
                target = batch["reward"] + ~batch["done"] * config.gamma * target
                
                q_out = jax.vmap(params)(batch["observation"])
                idx1 = jnp.arange(q_out.shape[0])
                selected_q_values = q_out[idx1, batch["action"]]
                q_loss = jnp.mean((selected_q_values - target) ** 2)

                return q_loss
            
            @eqx.filter_grad
            def __actor_loss(params, batch):
                
                return pol_loss_fn(params, train_state, batch, new_critic1, new_critic2)
            
            @eqx.filter_grad
            def __sac_alpha_loss(params):

                return alpha_loss_fn(params, train_state, full_batch)
            
            # sample minibatches
            train_state, env_state, obsv, buffer_state, rng = runner_state
            rng, sample_key = jax.random.split(rng)
            full_batch = buffer.sample(buffer_state, sample_key)  # Sample
            full_batch = full_batch.experience
            
            # Ensure batch size is divisible by num_minibatches
            batch_size = full_batch["observation"].shape[0]
            remainder = batch_size % config.num_minibatches
            if remainder != 0:
                # Trim the batch to make it evenly divisible
                trim_size = batch_size - remainder
                full_batch = jax.tree_util.tree_map(lambda x: x[:trim_size], full_batch)
            
            minibatches = jax.tree_util.tree_map(lambda x: jnp.array(jnp.split(x, config.num_minibatches)), full_batch)

            #### Policy Eval ####
            def __critic_gradient_epoch(critic_gradient_runner, _):
                """
                One Critic epoch update on all minibatches
                """

                def ___critic_sgd_step(critic_gradient_runner_, minibatch):
                    critic_params1, opt_state1, critic_params2, opt_state2 = critic_gradient_runner_

                    critic_loss1, critic_grads1 = __qnet_loss(critic_params1, batch=minibatch)
                    critic_loss2, critic_grads2 = __qnet_loss(critic_params2, batch=minibatch)

                    if config.nan_grad_to_zero:
                        critic_grads1 = jax.tree_util.tree_map(lambda x: jnp.nan_to_num(x, nan=0.0), critic_grads1)
                        critic_grads2 = jax.tree_util.tree_map(lambda x: jnp.nan_to_num(x, nan=0.0), critic_grads2)

                    updates1, critic_optimizer_state1 = q_optimizer.update(critic_grads1, opt_state1)
                    new_critic1 = optax.apply_updates(critic_params1, updates1)

                    updates2, critic_optimizer_state2 = q_optimizer.update(critic_grads2, opt_state2)
                    new_critic2 = optax.apply_updates(critic_params2, updates2)

                    return (new_critic1, critic_optimizer_state1, new_critic2, critic_optimizer_state2), _

                critic_gradient_runner, _ = lax.scan(
                    ___critic_sgd_step, critic_gradient_runner, minibatches
                )

                return critic_gradient_runner, _ 
            

            (new_critic1, q1_optimizer_state, new_critic2, q2_optimizer_state), _ = lax.scan(
                __critic_gradient_epoch, (train_state.q_critic1, train_state.q1_optimizer_state, train_state.q_critic2, train_state.q2_optimizer_state), None, config.critic_update_epochs
            )

            # update target value networks
            new_q_critic1_target = jax.tree.map(lambda x, y: config.tau * x + (1 - config.tau) * y, train_state.q_critic1_target, new_critic1)
            new_q_critic2_target = jax.tree.map(lambda x, y: config.tau * x + (1 - config.tau) * y, train_state.q_critic2_target, new_critic2)

            #
            #### Policy Improvement ####
            def __actor_gradient_step(actor_gradient_runner, _):
                """
                One Actor epoch update on batch
                """

                def ____actor_sgd_step(actor_gradient_runner_, batch):
                    actor_params, opt_state = actor_gradient_runner_
                    actor_grads = __actor_loss(actor_params, batch=batch)

                    if config.nan_grad_to_zero:
                        actor_grads = jax.tree_util.tree_map(lambda x: jnp.nan_to_num(x, nan=0.0), actor_grads)

                    updates, actor_optimizer_state = actor_optimizer.update(actor_grads, opt_state)
                    new_actor = optax.apply_updates(actor_params, updates)
                    return (new_actor, actor_optimizer_state), _

                actor_gradient_runner, _ = lax.scan(
                    ____actor_sgd_step, actor_gradient_runner, minibatches
                )

                return actor_gradient_runner, _
            
            (new_actor, actor_optimizer_state), _ = lax.scan(
                __actor_gradient_step, (train_state.actor, train_state.actor_optimizer_state), None, config.actor_update_epochs
            )

            ### Update Temperature Parameters ###
            if config.handle_alpha == "learned":
                alpha_grads = __sac_alpha_loss(train_state.alpha)
            else:
                alpha_grads = jnp.zeros_like(train_state.alpha())
            

            new_alpha, new_lambda, alpha_optimizer_state = update_temps(config, train_state, alpha_optimizer, alpha_grads)
            
            ### Metrics###
            action_dist_H = jax.vmap(train_state.actor)(full_batch["observation"])
            action_probs_H = action_dist_H.probs
            action_probs_log_H = jnp.log(action_probs_H + 1e-8)
            batch_entropy = -jnp.mean((action_probs_H * action_probs_log_H).sum(axis=-1))

            ### Update runner & train state ###
            train_state = TrainState(
                q_critic1=new_critic1,
                q_critic2=new_critic2,
                actor=new_actor,
                alpha=new_alpha,
                lambda_=new_lambda,
                q_critic1_target=new_q_critic1_target,
                q_critic2_target=new_q_critic2_target,
                actor_optimizer_state=actor_optimizer_state,
                q1_optimizer_state=q1_optimizer_state,
                q2_optimizer_state=q2_optimizer_state,
                alpha_optimizer_state=alpha_optimizer_state
            )

            runner_state = (train_state, env_state, obsv, buffer_state, rng)

            return runner_state, batch_entropy

        def train_step(runner_state, _):
            """
            Single training step combining environment interaction and network updates.
            
            Executes multiple environment steps, performs network updates, evaluates the
            current policy, and collects training metrics.
            
            Args:
                runner_state: Current training state
                _: Unused scan variable
                
            Returns:
                Tuple of (updated_runner_state, metrics)
            """

            metric = {}

            runner_state, info = lax.scan(
                _env_step, runner_state, None, config.num_env_steps
                )
            
            runner_state, batch_entropy = _update_step(
                runner_state
                )
            metric["batch_entropy"] = batch_entropy

            (eval_rewards, eval_entropies) = eval_func(
                runner_state[0], runner_state[-1]
                )
            metric["eval_rewards"] = eval_rewards
            metric["eval_entropies"] = eval_entropies

            return runner_state, metric 
        
        rng, train_key = jax.random.split(rng)
        runner_state = (train_state, env_state, obsv, buffer_state, train_key)

        runner_state, metrics = lax.scan(
            train_step, runner_state, jnp.arange(config.num_train_steps)
        )

        return {
            "runner_state": runner_state, 
            "metrics": metrics,
        }

    return train_func


def create_eval_object(
        env,
        seed: int,
        config,
        eval_deterministically: bool = False,
):
    """
    Creates an evaluation object for assessing trained policies.
    
    Args:
        env: Gymnax-style environment for evaluation
        seed: Random seed for evaluation reproducibility
        config: Configuration object (unused but kept for consistency)
        eval_deterministically: Whether to use deterministic (greedy) action selection
        
    Returns:
        eval_func: Callable evaluation function
    """
    

    def eval_func(
            train_state: TrainState, 
            num_runs: int):

        def _eval_run(rng, _):

            def step_env(carry):
                rng, obs, env_state, done, episode_reward, total_entropy, episode_length, total_Q = carry
                rng, action_key, step_key = jax.random.split(rng, 3)

                action_dist = train_state.actor(obs)

                action_probs = action_dist.probs
                q_1 = train_state.q_critic1_target(obs)
                q_2 = train_state.q_critic2_target(obs)
                Q = (action_probs * (jnp.minimum(q_1, q_2))).sum(axis=-1)

                if eval_deterministically:
                    action = jnp.argmax(action_dist.logits, axis=-1)
                else:
                    action = action_dist.sample(seed=action_key)

                # obs, env_state, reward, done, _ = env.step(step_key, env_state, action, env_params)
                (obs, reward, terminated, truncated, _), env_state = env.step(step_key, env_state, action)
                done = jnp.logical_or(terminated, truncated)

                episode_reward += reward
                total_entropy += distrax.Categorical(action_dist.probs).entropy()
                episode_length += 1
                total_Q += Q

                return (rng, obs, env_state, done, episode_reward, total_entropy, episode_length, total_Q)
            
            def cond_func(carry):
                _, _, _, done, _, _, _, _ = carry
                return jnp.logical_not(done)
            
            rng, reset_key = jax.random.split(rng)
            obs, env_state = env.reset(reset_key)
            done = False
            episode_reward = 0.0
            total_entropy = 0.0
            episode_length = 0
            total_Q = 0.0

            rng, obs, env_state, done, episode_reward, total_entropy, episode_length, total_Q = lax.while_loop(
                cond_func, step_env, (rng, obs, env_state, done, episode_reward, total_entropy, episode_length, total_Q)
                )
 
            episode_return = episode_reward
            avg_Q = total_Q / episode_length

            return rng, (episode_return, avg_Q)

        rng = jax.random.PRNGKey(seed)
        rng, (episode_returns, avg_Q) = jax.lax.scan(_eval_run, rng, None, num_runs)

        return episode_returns, avg_Q

    return eval_func


