from typing import Any, Optional, Sequence

import distrax
import flax
import flax.linen as nn
import jax
import jax.numpy as jnp


def default_init(scale=1.0):
    """Default kernel initializer."""
    return nn.initializers.variance_scaling(scale, 'fan_avg', 'uniform')


def ensemblize(cls, num_qs, out_axes=0, **kwargs):
    """Ensemblize a module."""
    return nn.vmap(
        cls,
        variable_axes={'params': 0},
        split_rngs={'params': True},
        in_axes=None,
        out_axes=out_axes,
        axis_size=num_qs,
        **kwargs,
    )


class Identity(nn.Module):
    """Identity layer."""

    def __call__(self, x):
        return x


class ScalingResidualStack(nn.Module):
    """Four Dense/LayerNorm/Swish layers per Scaling CRL residual block."""

    depth: int

    @nn.compact
    def __call__(self, x):
        width = x.shape[-1]
        kernel_init = nn.initializers.lecun_uniform()
        for block in range(self.depth // 4):
            residual = x
            for layer in range(4):
                name = f'block_{block}_{layer}'
                residual = nn.Dense(width, kernel_init=kernel_init, name=name)(residual)
                residual = nn.swish(nn.LayerNorm(name=f'{name}_norm')(residual))
            x = x + residual
        return x


class MLP(nn.Module):
    """Multi-layer perceptron.

    Attributes:
        hidden_dims: Hidden layer dimensions.
        activations: Activation function.
        activate_final: Whether to apply activation to the final layer.
        kernel_init: Kernel initializer.
        layer_norm: Whether to apply layer normalization.
    """

    hidden_dims: Sequence[int]
    activations: Any = nn.gelu
    activate_final: bool = False
    kernel_init: Any = default_init()
    layer_norm: bool = False
    residual_depth: int = 0

    @nn.compact
    def __call__(self, x):
        for i, size in enumerate(self.hidden_dims):
            if self.residual_depth and i + 1 == len(self.hidden_dims) and not self.activate_final:
                x = ScalingResidualStack(self.residual_depth, name='scaling_residual')(x)
            x = nn.Dense(size, kernel_init=self.kernel_init)(x)
            if i + 1 < len(self.hidden_dims) or self.activate_final:
                x = self.activations(x)
                if self.layer_norm:
                    x = nn.LayerNorm()(x)
        if self.residual_depth and self.activate_final:
            x = ScalingResidualStack(self.residual_depth, name='scaling_residual')(x)
        return x
