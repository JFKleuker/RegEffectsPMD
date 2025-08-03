"""
Mapping to encode the environment suites based on their string identifier.
"""

env_map = {
    "classic": ["Acrobot-v1", "Catch-bsuite", "DeepSea-bsuite", "CartPole-v1"],
    "MountainCar-v0": ["MountainCar-v0"],
    "Acrobot-v1": ["Acrobot-v1"],
    "Catch-bsuite": ["Catch-bsuite"],
    "Snake-v1": ["Snake-v1"],
    "DeepSea-bsuite": ["DeepSea-bsuite"],
    "CartPole-v1": ["CartPole-v1"],
    "Asterix-MinAtar": ["Asterix-MinAtar"],
    "Freeway-MinAtar": ["Freeway-MinAtar"],
    "Breakout-MinAtar": ["Breakout-MinAtar"],
    "SpaceInvaders-MinAtar": ["SpaceInvaders-MinAtar"],
    "DiscountingChain-bsuite": ["DiscountingChain-bsuite"],
    "MemoryChain-bsuite": ["MemoryChain-bsuite"],
    "MNISTBandit-bsuite": ["MNISTBandit-bsuite"],
    "FourRooms-misc": ["FourRooms-misc"],
    "BernoulliBandit-misc": ["BernoulliBandit-misc"],
    "GaussianBandit-misc": ["GaussianBandit-misc"],
    "Pong-misc": ["Pong-misc"],
    "Snake-v1" : ["Snake-v1"],
    "CartPole_scaled": ["CartPole-v1-100", "CartPole-v1-200", "CartPole-v1-300", "CartPole-v1-400"],
    "CartPole_scaled2": ["CartPole-v1-750", "CartPole-v1-1000", "CartPole-v1-333", "CartPole-v1-143"],
    "CartPole_scaled3": ["CartPole-v1-50", "CartPole-v1-5", "CartPole-v1-1"],
    "bsuite_scaled": ["Catch-bsuite-2", "Catch-bsuite-3"],
    "bsuite_scaled2": ["DeepSea-bsuite-3", "DeepSea-bsuite-5"],
}
