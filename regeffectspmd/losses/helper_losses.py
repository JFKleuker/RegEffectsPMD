import jax.numpy as jnp

def generate_alpha_reg_function(
        alpha_reg_type, 
        alpha_tsallis_q,
        **kwargs
        ):
    """
    Generate the MDP regularizer
    Args:
        alpha_reg_type: str, the type of regularizer
            entropy: h = - Shannon Entropy
            2-norm: h = - squared L2 norm of the action probs
            tsallis: h = - Tsallis Entropy

        alpha_tsallis_q: float, the q parameter for Tsallis entropy
    """
    return {
        "entropy": (lambda p, log_p, a: (p * a * log_p).sum(axis=-1), 
                    lambda p, log_p: p * log_p),
        "2-norm": (lambda p, log_p, a: jnp.linalg.norm(a * p, ord=2, axis=-1), 
                   lambda p, log_p: p**2),
        "tsallis": (lambda p, log_p, a: 1 / (alpha_tsallis_q - 1) * a * (p - (p**alpha_tsallis_q)).sum(axis=-1), 
                    lambda p, log_p: 1 / (alpha_tsallis_q - 1) * (p - (p**alpha_tsallis_q))),
        "max_": (lambda p, log_p, a: jnp.max(a * p, axis=-1), 
                 lambda p, log_p, a: 0)
    }.get(alpha_reg_type, None)




def generate_distance(
        name, 
        tsallis_q: float = None,
        **kwargs
        ):
    """
    Generate the trust-region function
    
    Args:
        name: str, the type of regularizer
            kl: D_KL(pi:pi_old|s) (reverse KL)
            reverse_kl: D_KL(pi_old:pi|s) (actually forward KL)
            tsallis-bregman: Tsallis Bregman divergence
            jeffrey: Jeffrey's divergence
            L2: squared L2 norm
            Lp: Bregman corresponding to h(x) = ||x||_p^p

        tsallis_q (optional): float, the q parameter for Tsallis entropy
    
    Returns:
        A function that takes in p, log_p, q, log_q and returns the distance
    """
    return {
        "None": lambda p, log_p, q, log_q: 0,
        "kl": lambda p, log_p, q, log_q: (p * (log_p - log_q)).sum(axis=-1),
        "reverse_kl": lambda p, log_p, q, log_q: (q * (log_q - log_p)).sum(axis=-1),
        "tsallis-bregman": lambda p, log_p, q, log_q: 1 / (tsallis_q - 1) * (
            p**tsallis_q - q**tsallis_q - tsallis_q * q**(tsallis_q - 1) * (p - q)
        ).sum(axis=-1),
        "L2": lambda p, log_p, q, log_q: ((p - q)**2).sum(axis=-1),
        "max_-bregman": lambda p, log_p, q, log_q: jnp.max(p, axis=-1) - jnp.max(q, axis=-1) - jnp.take_along_axis(p, jnp.expand_dims(jnp.argmax(q, axis=-1), axis=-1), axis=-1).squeeze() + jnp.take_along_axis(q, jnp.expand_dims(jnp.argmax(q, axis=-1), axis=-1), axis=-1).squeeze() 
    }.get(name, lambda p, log_p, q, log_q: 0)
    
