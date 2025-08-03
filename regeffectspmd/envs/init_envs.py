import chex
import gymnax
from typing import Union

from jymkit import (
    VecEnvWrapper,
    LogWrapper,
    FlattenObservationWrapper,
    NormalizeVecObsWrapper,
    NormalizeVecRewardWrapper,
    GymnaxWrapper as Gymnax2JymWrapper,
    JumanjiWrapper as Jumanji2JymWrapper,
    ScaleRewardWrapper as RewardWrapper,
)

@chex.dataclass(frozen=True)
class EnvSuiteParams:
    """
    Configuration parameters for reinforcement learning environments.

    The normalization is designed to transform rewards from their original range
    [R_min, R_max] to a standardized range, typically [0, 1], using the formula:
    normalized_reward = (reward + norm_b) / norm_m
    
    Attributes:
        name (str): Human-readable name identifier for the environment
            (e.g., "CartPole-v1", "MountainCar-v0")
        env (Union[gymnax.environments.environment.Environment]): The wrapped
            environment instance, ready for training. Can be from Gymnax, Jumanji,
            or other compatible environment libraries.
        R_max (float, optional): Maximum expected return/reward for this environment.
            Used for reward normalization. Defaults to 1.0.
        R_min (float, optional): Minimum expected return/reward for this environment.
            Used for reward normalization. Defaults to 0.0.
    
    Properties:
        norm_b: Bias term for normalization (computed as -R_min)
        norm_m: Scale term for normalization (computed as R_max - R_min)
    """

    name: str
    env: Union[gymnax.environments.environment.Environment]

    R_max: float = 1.0  # max return, used for normalization
    R_min: float = 0.0  # min return, used for normalization

    @property
    def norm_b(self):
        """
        Bias for normalization, to convert returns x -> (x+b)/m
        where x = -R_min and b = R_max - R_min
        """
        return (-1) * self.R_min
    
    @property
    def norm_m(self):
        """
        Multiplier (Scaling) for normalization, to convert returns x -> (x+b)/m
        where x = -R_min and b = R_max - R_min
        """
        return self.R_max - self.R_min


def init_env_suite(
        env_list: list, 
        normalize_rewards: bool = False, 
        normalize_obs: bool = False
        ) -> dict:
    
    """
    Initializes a suite of environments based on the provided list.

    Args:
        env_list (list): List of environment names to initialize.
        normalize_rewards (bool): Whether to normalize rewards. Defaults to False.
        normalize_obs (bool): Whether to normalize observations. Defaults to False.
    """

    if env_list is None:
        raise ValueError(f"Invalid environment suite selected")

    env_suite = {}

    # CartPole
    if "CartPole-v1" in env_list:
        env, _ = gymnax.make("CartPole-v1")
        env = Gymnax2JymWrapper(env)
        env = FlattenObservationWrapper(env)
        env = LogWrapper(env)
        # env = VecEnvWrapper(env)
        if normalize_rewards == True:
            env = NormalizeVecRewardWrapper(env)
        if normalize_obs == True:
            env = NormalizeVecObsWrapper(env)

        env_suite["CartPole-v1"] = EnvSuiteParams(
                name="CartPole-v1",
                env=env,
                R_min=0.0,
                R_max=500.0
            )
        
    # rescaled CartPoles
    for reward_scale in [
        100, 200, 300, 400, 500, 750, 1000, 333, 143, 50, 5, 1
    ]:  
        if f"CartPole-v1-{reward_scale}" in env_list:

            scaling_factor = reward_scale / 500.0
            env, _ = gymnax.make("CartPole-v1")
            env = Gymnax2JymWrapper(env)
            env = FlattenObservationWrapper(env)
            env = LogWrapper(env)
            # env = VecEnvWrapper(env)
            env = RewardWrapper(env, scaling_factor)
            env_suite[f"CartPole-v1-{reward_scale}"] = EnvSuiteParams(
                name="CartPole-v1",
                env=env,
                R_min=0.0,
                R_max=reward_scale
            )

    # MountainCar
    if "MountainCar-v0" in env_list:
        env, _ = gymnax.make("MountainCar-v0")
        env = Gymnax2JymWrapper(env)
        env = FlattenObservationWrapper(env)
        env = LogWrapper(env)
        # env = VecEnvWrapper(env)
        if normalize_rewards == True:
            env = NormalizeVecRewardWrapper(env)
        if normalize_obs == True:
            env = NormalizeVecObsWrapper(env)
        env_suite["MountainCar-v0"] = EnvSuiteParams(
                name="MountainCar-v0",
                env=env,
                R_min = -200.0,
                R_max = -118.0
            )
    

    # Acrobot
    if "Acrobot-v1" in env_list:
        env, _ = gymnax.make("Acrobot-v1")
        env = Gymnax2JymWrapper(env)
        env = FlattenObservationWrapper(env)
        env = LogWrapper(env)
        # env = VecEnvWrapper(env)
        if normalize_rewards == True:
            env = NormalizeVecRewardWrapper(env)
        if normalize_obs == True:
            env = NormalizeVecObsWrapper(env)
        env_suite["Acrobot-v1"] = EnvSuiteParams(
                name="Acrobot-v1",
                env=env,
                R_min = -500.0,
                R_max = -75.0
            )
    
    # Asterix-MinAtar
    if "Asterix-MinAtar" in env_list:
        env, _ = gymnax.make("Asterix-MinAtar")
        env = Gymnax2JymWrapper(env)
        env = FlattenObservationWrapper(env)
        env = LogWrapper(env)
        # env = VecEnvWrapper(env)
        if normalize_rewards == True:
            env = NormalizeVecRewardWrapper(env)
        if normalize_obs == True:
            env = NormalizeVecObsWrapper(env)
        env_suite["Asterix-MinAtar"] = EnvSuiteParams(
                name="Asterix-MinAtar",
                env=env,
                R_min = 0.0,
                R_max = 100.0
            )
    
    # Freeway-MinAtar
    if "Freeway-MinAtar" in env_list:
        env, _ = gymnax.make("Freeway-MinAtar")
        env = Gymnax2JymWrapper(env)
        env = FlattenObservationWrapper(env)
        env = LogWrapper(env)
        # env = VecEnvWrapper(env)
        if normalize_rewards == True:
            env = NormalizeVecRewardWrapper(env)
        if normalize_obs == True:
            env = NormalizeVecObsWrapper(env)
        env_suite["Freeway-MinAtar"] = EnvSuiteParams(
                name="Freeway-MinAtar",
                env=env,
                R_min = 0.0,
                R_max = 10.0
            )
    
    # MinAtar Breakout
    if "Breakout-MinAtar" in env_list:
        env, _ = gymnax.make("Breakout-MinAtar")
        env = Gymnax2JymWrapper(env)
        env = FlattenObservationWrapper(env)
        env = LogWrapper(env)
        # env = VecEnvWrapper(env)
        if normalize_rewards == True:
            env = NormalizeVecRewardWrapper(env)
        if normalize_obs == True:
            env = NormalizeVecObsWrapper(env)
        env_suite["Breakout-MinAtar"] = EnvSuiteParams(
                name="Breakout-MinAtar",
                env=env,
                R_min = 0.0,
                R_max = 28.0
            )
    
    # SpaceInvaders-MinAtar
    if "SpaceInvaders-MinAtar" in env_list:
        env, _ = gymnax.make("SpaceInvaders-MinAtar")
        env = Gymnax2JymWrapper(env)
        env = FlattenObservationWrapper(env)
        env = LogWrapper(env)
        # env = VecEnvWrapper(env)
        if normalize_rewards == True:
            env = NormalizeVecRewardWrapper(env)
        if normalize_obs == True:
            env = NormalizeVecObsWrapper(env)
        env_suite["SpaceInvaders-MinAtar"] = EnvSuiteParams(
                name="SpaceInvaders-MinAtar",
                env=env,
                R_min = 0.0,
                R_max = 131.0
            )

    # Catch-bsuite
    if "Catch-bsuite" in env_list:
        env, _ = gymnax.make("Catch-bsuite")
        env = Gymnax2JymWrapper(env)
        env = FlattenObservationWrapper(env)
        env = LogWrapper(env)
        # env = VecEnvWrapper(env)
        if normalize_rewards == True:
            env = NormalizeVecRewardWrapper(env)
        if normalize_obs == True:
            env = NormalizeVecObsWrapper(env)
        env_suite["Catch-bsuite"] = EnvSuiteParams(
                name="Catch-bsuite",
                env=env,
                R_min = -1.0,
                R_max = 1.0
            )
    
    # Catch-bsuite large
    for _, x in enumerate([2, 3]):
        if f"Catch-bsuite-{x}" in env_list:
            env, _ = gymnax.make("Catch-bsuite", rows= x*10, columns= x*5)
            env = Gymnax2JymWrapper(env)
            env = FlattenObservationWrapper(env)
            env = LogWrapper(env)
            # env = VecEnvWrapper(env)
            if normalize_rewards == True:
                env = NormalizeVecRewardWrapper(env)
            if normalize_obs == True:
                env = NormalizeVecObsWrapper(env)
            env_suite[f"Catch-bsuite-{x}"] = EnvSuiteParams(
                    name="Catch-bsuite",
                    env=env,
                    R_min = -1.0,
                    R_max = 1.0
                )
    
    # DeepSea-bsuite
    if "DeepSea-bsuite" in env_list:
        env, _ = gymnax.make("DeepSea-bsuite")
        env = Gymnax2JymWrapper(env)
        env = FlattenObservationWrapper(env)
        env = LogWrapper(env)
        # env = VecEnvWrapper(env)
        if normalize_rewards == True:
            env = NormalizeVecRewardWrapper(env)
        if normalize_obs == True:
            env = NormalizeVecObsWrapper(env)
        env_suite["DeepSea-bsuite"] = EnvSuiteParams(
                name="DeepSea-bsuite",
                env=env,
                R_min = 0.0,
                R_max = 1.0
            )
    
    # DeepSea-bsuite large
    for _, x in enumerate([3, 5]):
        if f"DeepSea-bsuite-{x}" in env_list:
            env, _ = gymnax.make("DeepSea-bsuite", size=x*8)
            env = Gymnax2JymWrapper(env)
            env = FlattenObservationWrapper(env)
            env = LogWrapper(env)
            # env = VecEnvWrapper(env)
            if normalize_rewards == True:
                env = NormalizeVecRewardWrapper(env)
            if normalize_obs == True:
                env = NormalizeVecObsWrapper(env)
            env_suite[f"DeepSea-bsuite-{x}"] = EnvSuiteParams(
                    name="DeepSea-bsuite",
                    env=env,
                    R_min = 0.0,
                    R_max = 1.0
                )
    
    # Snake
    # if "Snake-v1" in env_list:
    #     env = jumanji.make("Snake-v1")
    #     env = Jumanji2JymWrapper(env)
    #     env = FlattenObservationWrapper(env)
    #     env = LogWrapper(env)
    #     # env = VecEnvWrapper(env)
    #     if normalize_rewards == True:
    #         env = NormalizeVecRewardWrapper(env)
    #     if normalize_obs == True:
    #         env = NormalizeVecObsWrapper(env)

    #     env_suite["Snake-v1"] = EnvSuiteParams(
    #             name="Snake-v1",
    #             env=env,
    #             R_min = 0.0,
    #             R_max = 1.0
    #         )
    

    if "MemoryChain-bsuite" in env_list:
        env, _ = gymnax.make("MemoryChain-bsuite")
        env = Gymnax2JymWrapper(env)
        env = FlattenObservationWrapper(env)
        env = LogWrapper(env)
        # env = VecEnvWrapper(env)
        if normalize_rewards == True:
            env = NormalizeVecRewardWrapper(env)
        if normalize_obs == True:
            env = NormalizeVecObsWrapper(env)
        env_suite["MemoryChain-bsuite"] = EnvSuiteParams(
                name="MemoryChain-bsuite",
                env=env
            )
    
    if "DiscountingChain-bsuite" in env_list:
        env, _ = gymnax.make("DiscountingChain-bsuite")
        env = Gymnax2JymWrapper(env)
        env = FlattenObservationWrapper(env)
        env = LogWrapper(env)
        # env = VecEnvWrapper(env)
        if normalize_rewards == True:
            env = NormalizeVecRewardWrapper(env)
        if normalize_obs == True:
            env = NormalizeVecObsWrapper(env)
        env_suite["DiscountingChain-bsuite"] = EnvSuiteParams(
                name="DiscountingChain-bsuite",
                env=env
            )
    
    if "MNISTBandit-bsuite" in env_list:
        env, _ = gymnax.make("MNISTBandit-bsuite")
        env = Gymnax2JymWrapper(env)
        env = FlattenObservationWrapper(env)
        env = LogWrapper(env)
        # env = VecEnvWrapper(env)
        if normalize_rewards == True:
            env = NormalizeVecRewardWrapper(env)
        if normalize_obs == True:
            env = NormalizeVecObsWrapper(env)
        env_suite["MNISTBandit-bsuite"] = EnvSuiteParams(
                name="MNISTBandit-bsuite",
                env=env
            )
    
    if "FourRooms-misc" in env_list:
        env, _ = gymnax.make("FourRooms-misc")
        env = Gymnax2JymWrapper(env)
        env = FlattenObservationWrapper(env)
        env = LogWrapper(env)
        # env = VecEnvWrapper(env)
        if normalize_rewards == True:
            env = NormalizeVecRewardWrapper(env)
        if normalize_obs == True:
            env = NormalizeVecObsWrapper(env)
        env_suite["FourRooms-misc"] = EnvSuiteParams(
                name="FourRooms-misc",
                env=env
            )
    
    if "BernoulliBandit-misc" in env_list:
        env, _ = gymnax.make("BernoulliBandit-misc")
        env = Gymnax2JymWrapper(env)
        env = FlattenObservationWrapper(env)
        env = LogWrapper(env)
        # env = VecEnvWrapper(env)
        if normalize_rewards == True:
            env = NormalizeVecRewardWrapper(env)
        if normalize_obs == True:
            env = NormalizeVecObsWrapper(env)
        env_suite["BernoulliBandit-misc"] = EnvSuiteParams(
                name="BernoulliBandit-misc",
                env=env
            )
    
    if "GaussianBandit-misc" in env_list:
        env, _ = gymnax.make("GaussianBandit-misc")
        env = Gymnax2JymWrapper(env)
        env = FlattenObservationWrapper(env)
        env = LogWrapper(env)
        # env = VecEnvWrapper(env)
        if normalize_rewards == True:
            env = NormalizeVecRewardWrapper(env)
        if normalize_obs == True:
            env = NormalizeVecObsWrapper(env)
        env_suite["GaussianBandit-misc"] = EnvSuiteParams(
                name="GaussianBandit-misc",
                env=env
            )
    
    if "Pong-misc" in env_list:
        env, _ = gymnax.make("Pong-misc")
        env = Gymnax2JymWrapper(env)
        env = FlattenObservationWrapper(env)
        env = LogWrapper(env)
        # env = VecEnvWrapper(env)
        if normalize_rewards == True:
            env = NormalizeVecRewardWrapper(env)
        if normalize_obs == True:
            env = NormalizeVecObsWrapper(env)
        env_suite["Pong-misc"] = EnvSuiteParams(
                name="Pong-misc",
                env=env
            )
    
    return env_suite

