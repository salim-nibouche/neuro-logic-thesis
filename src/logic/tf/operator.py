

import tensorflow as tf, numpy as np

from functools import wraps

from .util import _as_decorator, sparse_restrict_to, _where_
from .operation import safe_multiply, safe_subtract, safe_reciprocal, minimum, relu
from .api import LogicalTensor, FuzzyTensor, SparseFuzzyTensor, convert_to_fuzzy, _fuzzy_unary, _fuzzy_binary, _fuzzy_transform, additive_negation
from .tnorm import TNormTensor, AdditiveTNormTensor, MinimumTNormTensor, LukasiewiczTNormTensor, ProductTNormTensor, SigmoidTNormTensor, as_tnorm_tensor

class Implication(LogicalTensor):
    @classmethod
    def _as_logical_tensor(cls, obj):
        return as_implication_tensor(obj)
    def __call__(self, x, y, /):
        raise NotImplementedError

class ResiduumImplication(Implication):
    tnorm: TNormTensor = 'product'
    def __repr__(self):
        return "Residuum(%r)" % self.tnorm
    def __call__(self, x, y, /):
        return self.tnorm.residuum(x, y)

class ResiduumLikeImplication(Implication):
    delta: AdditiveTNormTensor = 'product'
    bbot: AdditiveTNormTensor = 'product'
    def __init__(self, delta='product', bbot=None):
        delta = as_tnorm_tensor(delta)
        bbot = delta if bbot is None else as_tnorm_tensor(bbot)
        self.delta, self.bbot = delta, bbot
    def __repr__(self):
        return "ResiduumLike(%r, %r)" % (self.delta, self.bbot)
    @_fuzzy_binary(method=True)
    def __call__(self, x, y, /):
        return self.bbot(relu(safe_subtract(self.delta.g(y), self.delta.g(x))))

_implication_register = {
    'residuum': ResiduumImplication,
    'residuum_like': ResiduumLikeImplication
}

@_as_decorator(Implication, input=(str, type))
def as_implication_tensor(name='product', **kwargs):
    if isinstance(name, str):
        if name not in _implication_register:
            raise NotImplementedError
        name = _implication_register[name]
    if not isinstance(name, type):
        raise TypeError
    if not issubclass(name, Implication):
        raise ValueError
    return name(**kwargs)

class Conjunction(LogicalTensor):
    @classmethod
    def _as_logical_tensor(cls, obj):
        return as_conjunction_tensor(obj)
    def __call__(self, x, y, /):
        raise NotImplementedError

class TNormConjunction(Conjunction):
    tnorm: TNormTensor = 'product'
    def __repr__(self):
        return "TNormConjunction(%r)" % self.tnorm
    def __call__(self, x, y, /):
        return self.tnorm.conjunction(x, y)

class TNormLikeConjunction(Conjunction):
    delta: AdditiveTNormTensor = 'product'
    bbot: AdditiveTNormTensor = 'product'
    def __init__(self, delta='product', bbot=None):
        delta = as_tnorm_tensor(delta)
        bbot = delta if bbot is None else as_tnorm_tensor(bbot)
        self.delta, self.bbot = delta, bbot
    def __repr__(self):
        return "TNormLikeConjunction(%r, %r)" % (self.delta, self.bbot)
    @_fuzzy_binary(method=True)
    def __call__(self, x, y, /):
        return self.bbot(self.delta.g(y) + self.delta.g(x))

_conjunction_register = {
    'tnorm': TNormConjunction,
    'tnorm_like': TNormLikeConjunction
}

@_as_decorator(Conjunction, input=(str, type))
def as_conjunction_tensor(name='product', **kwargs):
    if isinstance(name, str):
        if name not in _conjunction_register:
            raise NotImplementedError
        name = _conjunction_register[name]
    if not isinstance(name, type):
        raise TypeError
    if not issubclass(name, Conjunction):
        raise ValueError
    return name(**kwargs)

class Implication(LogicalTensor):
    @classmethod
    def _as_logical_tensor(cls, obj):
        return as_implication_tensor(obj)
    def __call__(self, x, y, /):
        raise NotImplementedError

class ResiduumImplication(Implication):
    tnorm: TNormTensor = 'product'
    def __repr__(self):
        return "Residuum(%r)" % self.tnorm
    def __call__(self, x, y, /):
        return self.tnorm.residuum(x, y)

class ResiduumLikeImplication(Implication):
    delta: AdditiveTNormTensor = 'product'
    bbot: AdditiveTNormTensor = 'product'
    def __init__(self, delta='product', bbot=None):
        delta = as_tnorm_tensor(delta)
        bbot = delta if bbot is None else as_tnorm_tensor(bbot)
        self.delta, self.bbot = delta, bbot
    def __repr__(self):
        return "ResiduumLike(%r, %r)" % (self.delta, self.bbot)
    @_fuzzy_binary(method=True)
    def __call__(self, x, y, /):
        return self.bbot(relu(safe_subtract(self.delta.g(y), self.delta.g(x))))

_implication_register = {
    'residuum': ResiduumImplication,
    'residuum_like': ResiduumLikeImplication
}

@_as_decorator(Implication, input=(str, type))
def as_implication_tensor(name='product', **kwargs):
    if isinstance(name, str):
        if name not in _implication_register:
            raise NotImplementedError
        name = _implication_register[name]
    if not isinstance(name, type):
        raise TypeError
    if not issubclass(name, Implication):
        raise ValueError
    return name(**kwargs)


