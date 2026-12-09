
import tensorflow as tf, numpy as np

from .util import _as_decorator
from .api import LogicalTensor, FuzzyTensor, SparseFuzzyTensor, convert_to_fuzzy, additive_negation, _fuzzy_unary, _fuzzy_binary, _fuzzy_transform
from .tnorm import TNormTensor, as_tnorm_tensor

class Negator(LogicalTensor):
    @classmethod
    def _as_logical_tensor(cls, obj):
        return as_negator_tensor(obj)
    def __call__(self, x):
        raise NotImplementedError

class AdditiveNegator(Negator):
    def __call__(self, x):
        return additive_negation(x)

class IntuitionisticNegator(Negator):
    tnorm: TNormTensor
    def __call__(self, x):
        return self.tnorm.residuum(x, self.tnorm._0)

_negator_register = {
    'additive': AdditiveNegator,
    'linear': AdditiveNegator,
    'intuisionistic': IntuitionisticNegator
}

@_as_decorator(Negator, input=(str, type))
def as_negator_tensor(name='linear', **kwargs):
    if isinstance(name, str):
        if name not in _negator_register:
            raise NotImplementedError
        name = _negator_register[name]
    if not isinstance(name, type):
        raise TypeError
    if not issubclass(name, Negator):
        raise ValueError
    return name(**kwargs)



