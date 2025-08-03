import chex


@chex.dataclass(frozen=True)
class Args:
    algo_name: str = "dummy"
    """Name of the algorithm, used for logging and saving"""
    seed: int = 4
    """Random seed for reproducibility"""
    debug: bool = False
    """Whether to run in debug mode, which will print more information"""
    verbose: bool = False
    """Whether to print debug information during training"""
    env_id: str = None
    """Environment ID to use, if None, will use the default environment"""
    total_timesteps: int = 1e6
    """Total number of timesteps to train the agent for"""
    gamma: float = 0.99
    """Discount factor for future rewards"""
    max_grad_norm: float = 1.0
    """Maximum gradient norm for clipping"""
    critic_learning_rate: float = 2.5e-3
    """Learning rate for the critic networks"""
    actor_learning_rate: float = 2.5e-3
    """Learning rate for the actor network"""
    anneal_learning_rate: bool = False
    """Whether to anneal the learning rate during training"""
    actor_features: tuple = (64, 64)
    """Network architecture for the actor network"""
    critic_features: tuple = (64, 64)
    """Network architecture for the critic networks"""
    evaluate_deterministically: bool = False
    """Whether to evaluate the policy deterministically or stochastically"""
    eval_runs: int = 1
    """Number of evaluation runs to perform during training"""
    num_envs: int = 4
    """Number of parallel environments to run"""
    update_every: int = 256
    """Number of steps to update the actor and critic networks"""
    actor_update_epochs: int = 2
    """Number of epochs to update the actor network"""
    critic_update_epochs: int = 1
    """Number of epochs to update the critic networks"""
    num_minibatches: int = 1
    """Number of minibatches to use for training"""
    tau: float = 0.95
    """Soft update rate for target networks"""
    handle_alpha: str = "constant"
    """how to handle alpha, either "learned", "constant" or "linear_anneal" """
    handle_learned_alpha: str = None
    """how to handle learned alpha, either "constant" or "linear_anneal" """
    handle_lambda: str = "constant"
    """how to handle lambda, either "learned" (Not implemented yet), "constant" or "linear_anneal" """
    alpha: float = 0.0 
    """If constant, then alpha value // if learned, then alpha is target entropy start scale // if lin anneal then alpha start"""
    alpha_reg_type: str = "entropy"
    """Type of outer regularization, either "entropy", "tsallis", "2-norm" or "1-norm" """
    alpha_tsallis_q: float = None
    """q value for Tsallis regularization"""
    target_entropy_scale_end: float = 0.02
    """target entropy for learning alpha"""
    lambda_: float = 0.0
    """If constant, then lambda value // if learned, then lambda init // if lin anneal then lambda start"""
    lambda_reg_type: str = "kl"
    """Type of inner regularization, either "kl", "reverse_kl", "tsallis-bregman" """
    lambda_tsallis_q: float = None
    """q value for Tsallis regularization"""
    nan_grad_to_zero: bool = False
    """Whether to set NaN gradients to zero"""

    @property
    def num_env_steps(self):
        """number of steps per environment"""
        return int(self.update_every // self.num_envs)
    
    @property
    def num_train_steps(self):
        """number of training steps"""
        return int(self.total_timesteps // self.update_every)

    @property
    def alpha_reg(self):
        """whether to use outer regularization"""
        return (self.handle_alpha == "learned") or (self.alpha > 0.0)
    
    @property
    def lambda_reg(self):
        """whether to use inner KL reverse regularization"""
        return (self.handle_lambda == "learned") or (self.lambda_ > 0.0)
    
    @property
    def target_entropy_scale_start(self):
        """starting target entropy for learning alpha""" 
        if self.alpha == 0.0:
            return 0.5
        return self.alpha
    
    @property
    def target_entropy_scale_start_beta(self):
        """starting target entropy for learning alpha""" 
        if self.beta == 0.0:
            return 0.5
        return self.beta

    @property
    def learning_rate(self):
        """generic learning rate will be set to critic"""
        return self.critic_learning_rate


@chex.dataclass(frozen=True)
class Args_OffPolicy(Args):
    """
    Args class for off-policy PMD;
        adds configurations for the replay buffer  
    """
    train_batch_size: int = 512
    """Batch size for training"""
    replay_buffer_size: int = 1e4
    """Size of the replay buffer"""

