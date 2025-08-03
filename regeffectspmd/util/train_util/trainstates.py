import optax
import equinox as eqx
from typing import NamedTuple, Union


class TrainState_OffPolPMD(NamedTuple):
    q_critic1: eqx.Module
    q_critic2: eqx.Module
    actor: eqx.Module
    alpha: Union[eqx.Module, float]
    lambda_: Union[eqx.Module, float]
    q_critic1_target: eqx.Module
    q_critic2_target: eqx.Module
    actor_optimizer_state: optax.OptState
    q1_optimizer_state: optax.OptState
    q2_optimizer_state: optax.OptState
    alpha_optimizer_state: Union[optax.OptState, None]

