
import tensorflow as tf
from ..util import VariableNamespace

_epsilon_default = 1e-1
_epsilon_0_default = 1.
_varepsilon_default = 1e-2
_fill_nan_default = float('nan')
_noise_default = 0.
_clip_default = 1e4
_oriented_gradient_default = True

_epsilon = tf.Variable(_epsilon_default)
_epsilon_0 = tf.Variable(_epsilon_0_default)
_varepsilon = tf.Variable(_varepsilon_default)
_fill_nan = tf.Variable(_fill_nan_default)
_noise = tf.Variable(_noise_default)
_clip = tf.Variable(_clip_default)
_oriented_gradient = tf.Variable(_oriented_gradient_default)

config = VariableNamespace(
    epsilon=_epsilon, 
    epsilon_0=_epsilon_0, 
    varepsilon=_varepsilon, 
    fill_nan=_fill_nan, 
    noise=_noise, 
    clip=_clip, 
    orientation=_oriented_gradient,
    _constant=('default',)
)
config.default = VariableNamespace(
    epsilon=_epsilon_default, 
    epsilon_0=_epsilon_0_default, 
    varepsilon=_varepsilon_default, 
    fill_nan=_fill_nan_default, 
    noise=_noise_default, 
    clip=_clip_default, 
    orientation=_oriented_gradient_default,
    _constant=...,
)

from inspect import _empty as EMPTY, _void as VOID
class CACHE:
    pass
