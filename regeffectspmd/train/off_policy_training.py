from tqdm import tqdm
import equinox as eqx
import jax.numpy as jnp
import jax
import tyro
import dataclasses

from regeffectspmd.envs.env_suite import env_map
from regeffectspmd.envs.init_envs import init_env_suite

from regeffectspmd.algorithm.pmd import create_train_object, create_eval_object

from regeffectspmd.util.train_util.helper_heatmap import get_temperature_parameters, generate_iterables
from regeffectspmd.util.logging.log_util import setup_logging, get_logging_path, log_local, log_eval
from regeffectspmd.util.config.config import Args_OffPolicy as Args
from regeffectspmd.util.config.parsing_args import ParsingArguments
from regeffectspmd.util.helper.const import tqdm_bar



def run_one_dimensional_grid(logging_path: str,
            alpha_params: jnp.array,
            lambda_params: jnp.array,
            batch_nr: int,
            lambda_reg_type: str,
            env_suite,
            args_,
            config: Args,
            seed_anchor: int = 42,
            num_evals_after_training: int = 3,
            num_train_seeds: int = 1
            ) -> None:
    """
    Function to run a heatmap slice for the given environment suite and parameters.

    Args:
        logging_path (str): Path to the logging directory.
        alpha_params (jnp.array): Array of alpha parameters.
        lambda_params (jnp.array): Array of lambda parameters.
        batch_nr (int): Batch number for the current run.
        lambda_reg_type (str): Type of lambda regularization.
        env_suite (dict): Dictionary of environment suites.
        args_ (ParsingArguments): Parsed command line arguments.
        config (Args): Configuration object containing algorithm parameters.
        seed_anchor (int, optional): Anchor seed for random number generation. Defaults to 42
        num_evals_after_training (int, optional): Number of evaluations after training. Defaults to 3.
        num_train_seeds (int, optional): Number of training seeds. Defaults to 1
    """

    # generate the iterables for the heatmap
    lambda_values, alpha_values, rngs = generate_iterables(lambda_params, alpha_params, seed_anchor, num_train_seeds)

    for env_name, Env in tqdm(env_suite.items(), desc=f"Env Sweep for batch {batch_nr + 1}/{len(alpha_params)}", bar_format='{l_bar}\033[90m{bar}\033[0m{r_bar}', **tqdm_bar):

        train_vjit = eqx.filter_jit(jax.vmap(create_train_object(Env.env, config, seed=seed_anchor, env_id=Env.name), in_axes=(0, 0, 0)), backend=args_.backend)
        out = train_vjit(rngs, alpha_values, lambda_values)

        log_local(
            out=out,
            logging_path=logging_path,
            env_name=Env.name,
            batch_nr=batch_nr,
            alpha_values=alpha_values,
            lambda_values=lambda_values,
            lambda_reg_type=lambda_reg_type
            )

        eval_vjit = eqx.filter_jit(jax.vmap(create_eval_object(Env.env, config=config, seed=seed_anchor, eval_deterministically=False), in_axes=(0, None)), backend=args_.backend)
        eval_returns, avg_Qs = eval_vjit(out["runner_state"][0], num_evals_after_training)
        
        log_eval(logging_path,
            env_name,
            batch_nr,
            alpha_values,
            lambda_values,
            lambda_reg_type,
            eval_returns,
            avg_Qs,
            Env)


if __name__ == "__main__":

    args = tyro.cli(ParsingArguments)
    run_name= args.run_name

    n = args.n
    num_evals_after_training = args.num_evals_after_training
    num_train_seeds = args.num_train_seeds
    
    config = Args()
    algorihm_arguments_filtered = {k: v for k, v in args.__dict__.items() if k in config.__dict__}
    config = dataclasses.replace(config, **algorihm_arguments_filtered)

    env_suite = init_env_suite(env_list=env_map.get(args.env_suite))

    temp_params = get_temperature_parameters(n)

    logging_path = get_logging_path(logging_dir=None, run_name=run_name)
    setup_logging(logging_path, config.__dict__, args.env_suite)

    if args.train_type == "1D_grid":
        """Train run over a single dimension of parameters, e.g. alpha"""

        run_one_dimensional_grid(
            logging_path=logging_path,
            batch_nr=args.batch_nr,
            config=config,
            seed_anchor=42,
            env_suite=env_suite,
            args_=args,
            alpha_params=temp_params,
            lambda_reg_type=args.lambda_reg_type,
            lambda_params=jnp.array([args.lambda_]),
            num_evals_after_training=num_evals_after_training,
            num_train_seeds=num_train_seeds,
        )

    elif args.train_type == "2D_grid":
        """Train run over a 2D grid of parameters, e.g. alpha and lambda"""

        for batch_nr, lambda_ in enumerate(temp_params):

            run_one_dimensional_grid(
                logging_path=logging_path,
                batch_nr=batch_nr,
                config=config,
                seed_anchor=42,
                env_suite=env_suite,
                args_=args,
                alpha_params=temp_params,
                lambda_reg_type=args.lambda_reg_type,
                lambda_params=jnp.array([lambda_]),
                num_evals_after_training=num_evals_after_training,
                num_train_seeds=num_train_seeds,
            )

    else:
        raise ValueError(f"Unknown train type: {args.train_type}. Please use '2D_grid' or '1D_grid' for training.")

