
#
# Subclassing of some `Constraint` classes 
# from Keras v3.5.0 (https://github.com/keras-team/keras/blob/v3.5.0/keras/src/constraints/constraints.py)
# Additional classes are also implemented.
#

import tensorflow as tf
from tensorflow import keras

from ..util import _as_decorator
from ..abstract import LogicalTensor

class Constraint(keras.constraints.Constraint, LogicalTensor):
    @classmethod
    def _as_logical_tensor(cls, obj):
        if obj is None:
            obj = 'identity'
        return get_constraint(obj)

class MinMax(Constraint):
    min: tf.Tensor
    max: tf.Tensor
    def __init__(self, *args):
        if len(args) > 2:
            raise ValueError
        self.min, self.max = args if len(args) == 2 else (-(m := args[0]), m) if len(args) == 1 else (-1, 1)
    def __call__(self, w):
        return tf.clip_by_value(w, tf.cast(self.min, dtype := w.dtype), tf.cast(self.max, dtype))
    def get_config(self):
        return {"min": self.min, "max": self.max}

class Identity(Constraint):
    def __call__(self, w):
        return w
    def get_config(self):
        return {}

class MaxNorm(keras.constraints.MaxNorm, Constraint):
    max_value: tf.Tensor = 2.
    axis: int = 0

class NonNeg(keras.constraints.NonNeg, Constraint):
    pass

class UnitNorm(keras.constraints.UnitNorm, Constraint):
    axis: int = 0

class MinMaxNorm(keras.constraints.MinMaxNorm, Constraint):
    max_value: tf.Tensor = 0.
    min_value: tf.Tensor = 1.
    rate: tf.Tensor = 1.
    axis: int

_contraint_register = {
    'Identity': Identity,
    'identity': Identity,
    'MinMax': MinMax,
    'min_max': MinMax,
    'MaxNorm': MaxNorm,
    'max_norm': MaxNorm,
    'NonNeg': NonNeg,
    'non_neg': NonNeg,
    'UnitNorm': UnitNorm,
    'unit_norm': UnitNorm,
    'MinMaxNorm': MinMaxNorm,
    'min_max_norm': MinMaxNorm
}

@_as_decorator((Constraint, type(None)), input=(str, type(None), type))
def get_constraint(name=None, *args, **kwargs):
    if name is None:
        if args or kwargs:
            raise TypeError
        return None
    if isinstance(name, keras.constraints.Constraint):
        if args or kwargs:
            raise TypeError
        kwargs = name.__dict__
        name = type(name).__name__
    if isinstance(name, str):
        if name not in _contraint_register:
            raise NotImplementedError
        name = _contraint_register[name]
    if not isinstance(name, type):
        raise TypeError
    if not issubclass(name, Constraint):
        raise ValueError
    return name(*args, **kwargs)


