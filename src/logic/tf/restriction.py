

import tensorflow as tf, numpy as np

from functools import wraps

from .util import _as_decorator, sparse_restrict_to, _where_
from .operation import safe_multiply, safe_reciprocal, minimum, relu
from .api import LogicalTensor, FuzzyTensor, SparseFuzzyTensor, convert_to_fuzzy, _fuzzy_unary, _fuzzy_binary, _fuzzy_transform, additive_negation
from .tnorm import TNormTensor, AdditiveTNormTensor, MinimumTNormTensor, LukasiewiczTNormTensor, ProductTNormTensor, SigmoidTNormTensor, as_tnorm_tensor

class Reciprocal(LogicalTensor):
    @classmethod
    def _as_logical_tensor(cls, obj):
        return as_reciprocal_tensor(obj)
    def __call__(self, x, /):
        return _where_(u <= 1., lambda: self.upper(tf.clip_by_value(u, 0., 1.)), lambda: self.lower(tf.maximum(u, 1.)))
    def lower(self, u, /):
        raise NotImplementedError
    def upper(self, u, /):
        raise NotImplementedError

class AdditiveReciprocal(Reciprocal):
    delta: AdditiveTNormTensor = 'product'
    def __repr__(self):
        return "AdditiveReciprocal(delta=%r)" % self.delta
    def lower(self, u, /):
        return self.delta.ginv(u - 1.)
    def upper(self, u, /):
        return self.delta.g(u) + 1.

class ProductReciprocal(AdditiveReciprocal):
    delta: SigmoidTNormTensor = 'sigmoid'
    def __repr__(self):
        return "ProductReciprocal()"
    def __call__(self, u, /):
        return safe_reciprocal(relu(u))
    def lower(self, u, /):
        return safe_reciprocal(relu(u))
    def upper(self, u, /):
        return safe_reciprocal(relu(u))

_reciprocal_register = {
    'product': ProductReciprocal,
    'additive': AdditiveReciprocal
}

@_as_decorator(Reciprocal, input=(str, type))
def as_reciprocal_tensor(name='product', **kwargs):
    if isinstance(name, str):
        if name not in _reciprocal_register:
            raise NotImplementedError
        name = _reciprocal_register[name]
    if not isinstance(name, type):
        raise TypeError
    if not issubclass(name, Reciprocal):
        raise ValueError
    return name(**kwargs)

def _restriction(fun):
    @tf.function(reduce_retracing=True)
    def _fun_(self, x, y):
        if not isinstance(x, (FuzzyTensor, SparseFuzzyTensor)) or not isinstance(y, (FuzzyTensor, SparseFuzzyTensor)):
            raise NotImplementedError
        if isinstance(y, SparseFuzzyTensor):
            with tf.control_dependencies([
                tf.Assert(y.default_value == 0., ('',))
            ]):
                if isinstance(x, SparseFuzzyTensor):
                    x = SparseFuzzyTensor(values=sparse_restrict_to(x.values, y.values, x.default_value), default_value=x.default_value)
                else:
                    x = SparseFuzzyTensor(values=sparse_restrict_to(x.values, y.values))
        elif isinstance(x, SparseFuzzyTensor):
            x = x.dense
        assert isinstance(x, SparseFuzzyTensor) == isinstance(y, SparseFuzzyTensor)
        if isinstance(x, SparseFuzzyTensor):
            z = SparseFuzzyTensor(values=tf.sparse.map_values(lambda a,b: fun(self, a, b), x.values, y.values), default_value=fun(x.default_value, y.default_value))
        else:
            z = FuzzyTensor(values=fun(self, x.values, y.values))
        return z
    @wraps(fun)
    def fun_(self, x, y):
        x = convert_to_fuzzy(x)
        y = convert_to_fuzzy(y)
        return _fun_(self, x, y)
    return fun_

def _multiplication(fun):
    @tf.function(reduce_retracing=True)
    def _fun_(self, x, y):
        if isinstance(y, (FuzzyTensor, SparseFuzzyTensor)):
            with tf.control_dependencies([tf.Assert(y.default_value == 0., ('',))] if isinstance(y, SparseFuzzyTensor) else []):
                y = y.values
        if not isinstance(x, (FuzzyTensor, SparseFuzzyTensor)) or not isinstance(y, (tf.Tensor, tf.SparseTensor)):
            raise NotImplementedError
        if isinstance(y, tf.SparseTensor):
            if isinstance(x, SparseFuzzyTensor):
                x = SparseFuzzyTensor(values=sparse_restrict_to(x.values, y, x.default_value), default_value=x.default_value)
            else:
                x = SparseFuzzyTensor(values=sparse_restrict_to(x.values, y))
        elif isinstance(x, SparseFuzzyTensor):
            x = x.dense
        assert isinstance(x, SparseFuzzyTensor) == isinstance(y, tf.SparseTensor)
        if isinstance(x, SparseFuzzyTensor):
            z = SparseFuzzyTensor(values=tf.sparse.map_values(lambda a,b: fun(self, a, b), x.values, y), default_value=fun(x.default_value, y.default_value))
        else:
            z = FuzzyTensor(values=fun(self, x.values, y))
        return z
    @wraps(fun)
    def fun_(self, x, y):
        x = convert_to_fuzzy(x)
        if not isinstance(y, (FuzzyTensor, SparseFuzzyTensor, tf.Tensor, tf.SparseTensor)):
            y = tf.cast(y, x.dtype)
        return _fun_(self, x, y)
    return fun_

class Restriction(LogicalTensor):
    @classmethod
    def _as_logical_tensor(cls, obj):
        return as_restriction_tensor(obj)
    def __call__(self, x, y, /, *, dual=False):
        dual = bool(dual)
        return self.restrict(x, y) if not dual else self.corestrict(x, y)
    def restrict(self, x, y, /):
        raise NotImplementedError
    def corestrict(self, x, y, /):
        raise NotImplementedError
    def multiply(self, x, u, /):
        raise NotImplementedError
    def pow(self, x, u, /):
        raise NotImplementedError
    def transform(x, /, *, dual=False):
        return self.restrict(1., x) if not dual else self.corestrict(0., x)

class TNormRestriction(Restriction):
    tnorm: TNormTensor = 'product'
    reciprocal: Reciprocal = 'product'
    def __repr__(self):
        return "TNormRestriction(tnorm=%r, reciprocal=%r)" % (self.tnorm, self.reciprocal)
    @_restriction
    def restrict(self, x, y, /):
        return self.tnorm.operation(x, y).values
    def corestrict(self, x, y, /):
        return additive_negation(self.restrict(additive_negation(x), y))
    @_multiplication
    def multiply(self, x, u, /):
        return _where_(u <= 1., lambda: self.tnorm.operation(x, tf.clip_by_value(u, 0., 1.)).values, lambda: self.tnorm.residuum(self.reciprocal.lower(tf.maximum(u, 1.)), x).values)
    def pow(self, x, u, /):
        return additive_negation(self.multiply(additive_negation(x), u))
    def transform(x, /, *, dual=False):
        return x if not dual else additive_negation(x)

class ResiduumRestriction(Restriction):
    tnorm: TNormTensor = 'product'
    reciprocal: Reciprocal = 'product'
    def __repr__(self):
        return "ResiduumRestriction(tnorm=%r, reciprocal=%r)" % (self.tnorm, self.reciprocal)
    def restrict(self, x, y, /):
        return additive_negation(self.corestrict(additive_negation(x), y))
    @_restriction
    def corestrict(self, x, y, /):
        return self.tnorm.residuum(y, x).values
    def multiply(self, x, u, /):
        return additive_negation(self.pow(additive_negation(x), u))
    @_multiplication
    def pow(self, x, u, /):
        return _where_(u <= 1., lambda: self.tnorm.residuum(tf.clip_by_value(u, 0., 1.), x).values, lambda: self.tnorm.operation(self.reciprocal.lower(tf.maximum(u, 1.)), x).values)
    @_fuzzy_unary(method=True)
    def transform(x, /, *, dual=False):
        x = self.tnorm.residuum(x, self.tnorm._0).values
        return x if dual else 1. - x

class ProductRestriction(TNormRestriction):
    tnorm: ProductTNormTensor = 'product'
    reciprocal: ProductReciprocal = 'product'
    def __repr__(self):
        return "ProductRestriction()"
    @_restriction
    def restrict(self, x, y, /):
        return safe_multiply(x, y)
    @_multiplication
    def multiply(self, x, u, /):
        return tf.math.minimum(safe_multiply(x, relu(u)), 1.)

class MinimumRestriction(TNormRestriction):
    tnorm: MinimumTNormTensor = 'minimum'
    reciprocal: ProductReciprocal = 'product'
    def __repr__(self):
        return "MinimumRestriction()"
    @_restriction
    def restrict(self, x, y, /):
        return minimum(x, y)
    @_multiplication
    def multiply(self, x, y, /):
        return minimum(x, relu(y))

class MultiplicationRestriction(Restriction):
    delta: AdditiveTNormTensor = 'linear'
    bot: AdditiveTNormTensor = 'linear'
    bbot: AdditiveTNormTensor = 'linear'
    def __repr__(self):
        return """%s(
    delta=%s,
    bot=%s,
    bbot=%s
)""" % ((type(self).__name__,) + tuple(
            repr(field).replace('\n', '\n    ')
            for field in (self.delta, self.bot, self.bbot)))
    def __init__(self, delta='linear', bot='linear', bbot=None):
        self.delta = delta
        self.bot = bot
        self.bbot = bbot if bbot is not None else delta
    @_restriction
    def restrict(self, x, y, /):
        return self.bbot.ginv_(safe_multiply(self.delta.g_(x), self.bot.g_(y)))
    @_restriction
    def corestrict(self, x, y, /):
        return self.bbot.ginv(safe_multiply(self.delta.g(x), self.bot.g_(y)))
    @_multiplication
    def multiply(self, x, u, /):
        return self.bbot.ginv_(safe_multiply(self.delta.g_(x), relu(u)))
    @_multiplication
    def pow(self, x, u, /):
        return self.bbot.ginv(safe_multiply(self.delta.g(x), relu(u)))
    @_fuzzy_unary(method=True)
    def transform(x, /, *, dual=False):
        return self.bbot.ginv_(safe_multiply(self.delta._1, self.bot.g_(x))) if not dual else self.bbot.ginv(safe_multiply(self.delta._1, self.bot.g_(x)))

_restriction_register = {
    'tnorm': TNormRestriction,
    'residuum': ResiduumRestriction,
    'product': ProductRestriction,
    'minimum': MinimumRestriction,
    'multiplication': MultiplicationRestriction
}

@_as_decorator(Restriction, input=(str, type))
def as_restriction_tensor(name='product', **kwargs):
    if isinstance(name, str):
        if name not in _restriction_register:
            raise NotImplementedError
        name = _restriction_register[name]
    if not isinstance(name, type):
        raise TypeError
    if not issubclass(name, Restriction):
        raise ValueError
    return name(**kwargs)


