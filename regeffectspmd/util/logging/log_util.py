import os
import json
from regeffectspmd.util.helper.helper_functions import convert_to_serializable


def get_logging_path(logging_dir, run_name) -> str:
    """
    Construct the logging directory path for experiment data.

    Args:
        logging_dir (str or None): Custom base directory for logging. If None,
            defaults to 'logging' in the current directory.
        run_name (str): Name of the experimental run, used as the subdirectory
            name within the logging directory.
    
    Returns:
        str: Complete path to the logging directory for this run.
            Format: '{logging_dir}/{run_name}' or 'logging/{run_name}' if logging_dir is None.
    """
    if logging_dir is None:
        logging_path = f"logging/{run_name}"
    else:
        logging_path = f"{logging_dir}/{run_name}"
    
    return logging_path


def setup_logging(
        logging_path,
        base_config,
        env_suite
):
    """
    Initialize the logging directory and save experiment configuration.

    Args:
        logging_path (str): Path to the logging directory where files will be saved
        base_config (dict): Base configuration dictionary containing experiment
            parameters such as learning rates, network architectures, etc.
        env_suite (str): Name or identifier of the environment suite being used
            (e.g., "gym", "bsuite", "atari")
    
    Side Effects:
        - Creates the logging directory if it doesn't exist
        - Saves 'base_config.json' with merged configuration and environment info
    """
    # Create logging directory if it doesn't exist
    os.makedirs(logging_path, exist_ok=True)
    
    # Save base configuration with environment suite information
    with open(f'{logging_path}/base_config.json', 'w+') as json_file:
        logging_config = base_config.copy()
        logging_config.update(
            {"env_suite": env_suite}
        )
        json.dump(logging_config, json_file)
    

def log_local(
        out,
        logging_path,
        env_name,
        batch_nr,
        alpha_values,
        lambda_values,
        lambda_reg_type,
):
    """
    Log training metrics and intermediate results for local analysis.
    
    Args:
        out (dict): Training output dictionary containing:
            - 'metrics': Dict with 'batch_entropy' and 'eval_rewards' lists
        logging_path (str): Directory path where log files will be saved
        env_name (str): Name of the environment being trained on
        batch_nr (int): Batch/iteration number for this logging event
        alpha_values (list): List of alpha (entropy regularization) parameter values
        lambda_values (list): List of lambda (drift regularization) parameter values
        lambda_reg_type (str): Type of lambda regularization being used
            (e.g., "kl_divergence", "wasserstein")
    
    Side Effects:
        - Saves 'logging_{env_name}_{batch_nr}.json' with structured training data
    """
    # Structure data for each parameter combination
    logging_data = {n: {
        "alpha": alp,
        "lambda_": lamb,
        "lambda_reg": lamb_reg_type,
        "batch_entropy": batch_entropy,
        "eval_rewards": eval_rewards
        } for n, (alp, lamb, lamb_reg_type, batch_entropy, eval_rewards) in enumerate(zip(
            alpha_values, lambda_values, [lambda_reg_type for _ in range(len(lambda_values))], out['metrics']['batch_entropy'], out['metrics']['eval_rewards']
        ))}
    
    # Save structured logging data to JSON file
    with open(f'{logging_path}/logging_{env_name}_{batch_nr}.json', 'w+') as json_file:
        json.dump(convert_to_serializable(logging_data), json_file)

def log_eval(
        logging_path,
        env_name,
        batch_nr,
        alpha_values,
        lambda_values,
        lambda_reg_type,
        eval_returns,
        avg_Qs,
        Env
):
    """
    Log evaluation results and Q-value statistics for performance analysis.
    
    Args:
        logging_path (str): Directory path where log files will be saved
        env_name (str): Name of the environment being evaluated
        batch_nr (int): Batch/iteration number for this evaluation
        alpha_values (list): List of alpha (entropy regularization) parameter values
        lambda_values (list): List of lambda (drift regularization) parameter values  
        lambda_reg_type (str): Type of lambda regularization being used
        eval_returns (array-like): Raw evaluation returns for each parameter combination
        avg_Qs (list): Average Q-values for each parameter combination
        Env: Environment object with normalization parameters:
            - norm_b (float): Normalization bias/offset
            - norm_m (float): Normalization multiplier/scale
    
    Side Effects:
        - Saves 'evals_{env_name}_{batch_nr}.json' with normalized evaluation data
    
    Note:
        Returns are normalized using: (eval_returns + Env.norm_b) / Env.norm_m
    """
    
    # Structure evaluation data with environment normalization
    eval_data = {n: {
        "alpha": alp,
        "lambda_": lamb, 
        "lambda_reg": lamb_reg_type,
        "returns": returns,  # Normalized returns
        "avg_Q": avg_Q
        } for n, (alp, lamb, lamb_reg_type, returns, avg_Q) in enumerate(zip(
            alpha_values, lambda_values, [lambda_reg_type for _ in range(len(lambda_values))], 
            (eval_returns + Env.norm_b)/Env.norm_m, avg_Qs
        ))}

    # Save evaluation data to JSON file
    with open(f'{logging_path}/evals_{env_name}_{batch_nr}.json', 'w+') as json_file:
        json.dump(convert_to_serializable(eval_data), json_file)

