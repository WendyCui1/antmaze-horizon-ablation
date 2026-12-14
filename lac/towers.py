import flax.linen as nn
import jax.numpy as jnp
from lac import residual as _scale

HIDDEN_DIMS = (512, 512, 512)
LATENT_DIM = 512


class ScaleLACActor(nn.Module):
    action_dim: int
    depth: int

    @nn.compact
    def __call__(self, observations):
        hidden = _scale.MLP(HIDDEN_DIMS, activate_final=True, residual_depth=self.depth)(observations)
        return nn.Dense(self.action_dim, kernel_init=_scale.default_init(1e-2))(hidden)


class ScaleLACCritic(nn.Module):
    depth: int
    num_atoms: int

    @nn.compact
    def __call__(self, observations, actions):
        state, goal = jnp.split(observations, 2, axis=-1)
        dims = (*HIDDEN_DIMS, LATENT_DIM)
        state_action = jnp.concatenate((state, actions), axis=-1)
        phi = _scale.MLP(dims, layer_norm=True, residual_depth=self.depth, name='phi')(state_action)
        psi = _scale.MLP(dims, layer_norm=True, residual_depth=self.depth, name='psi')(goal)
        features = (phi * psi) / jnp.sqrt(LATENT_DIM)
        logits = nn.Dense(self.num_atoms, kernel_init=_scale.default_init(1e-2))(features)
        return nn.softmax(logits, axis=-1)[None, ...]  # LAC expects a leading critic axis.
