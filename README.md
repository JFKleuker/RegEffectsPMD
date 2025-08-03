# RegEffectsPMD: Regularization Effects in Policy Mirror Descent

This repository contains the implementation for studying regularization effects in Policy Mirror Descent (PMD) algorithms for reinforcement learning. For detailed theoretical background and experimental results, please refer to our paper:

**https://arxiv.org/abs/2507.08718**

## Installation

Clone the repository and install in development mode:

```bash
git clone https://github.com/your-username/RegEffectsPMD.git
cd RegEffectsPMD
pip install -e .
```

## Quick Start

### Basic Training Example

Run a hyperparameter sweep (heatmap) experiment:

```bash
python regeffectspmd/train/off_policy_training.py \
    --run_name "MyExperiment_v1" \
    --num_train_seeds 10 \
    --num_evals_after_training 25 \
    --backend gpu \
```

## Command Line Arguments

The main training script supports numerous configuration options. Key arguments include:

### Training Configuration

- `--run_name`: Experiment identifier for logging
- `--train_type`: Training mode (1D or 2D parameter grid)
- `--num_train_seeds`: Number of random seeds for training
- `--num_evals_after_training`: Evaluation episodes after training
- `--backend`: Compute backend (`cpu`, `gpu`, `cuda`)

### Regularization Parameters

- `--handle_alpha`: Alpha parameter handling (`constant`, `learned`, `linear_anneal`)
- `--alpha_reg_type`: MDP regularization type
- `--handle_lambda`: Lambda parameter handling (`constant`, `linear_anneal`)
- `--lambda_reg_type`: Drift regularization type

### Environment and Network

- `--env_suite`: Environment suite
- `--actor_features`: Actor network architecture (e.g., `[256, 256]`)
- `--critic_features`: Critic network architecture (e.g., `[256, 256]`)

For a complete list of all available arguments and their descriptions, see:

```bash
python regeffectspmd/train/off_policy_training.py --help
```
