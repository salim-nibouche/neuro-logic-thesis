
import tensorflow as tf
from typing import Union

from .abstract import LogicalTensor, LogicalScope, current_scope, _api_transform, _register_scope
from .negator import Negator, AdditiveNegator
from .tnorm import TNormTensor, AdditiveTNormTensor, MinimumTNormTensor, ProductTNormTensor, as_tnorm_tensor
from .restriction import Restriction, ProductRestriction, as_restriction_tensor
from .normalization import Normalization, as_normalization_tensor
from .estimation import MeasureTensor, EstimationTensor, SugenoEstimation, PossibilityMeasure, ProbabilityMeasure, as_estimation_tensor
from .api import additive_negation, infimum, supremum, reduce_inf, reduce_sup, _fuzzy_binary, _fuzzy_unary, _fuzzy_estimation
from .util import _as_decorator, _process_dot_args, _process_dot_op, _process_estimation_args
from .operation import relu, clip, safe_multiply
from .config import ncpu

class AbstractLogic(LogicalTensor):
    scope = _register_scope('logic', default=lambda: LogicTensor())
    @classmethod
    def _as_logical_tensor(cls, obj):
        return as_logic_tensor(obj)
    def __call__(self, **kwargs):
        if not (set(kwargs) <= set(self.__dict__)):
            raise ValueError
        kwargs = self.__dict__ | kwargs
        return type(self)(**kwargs)

def _process_normalize(where, normalize, default, axis, processes):
    if isinstance(normalize, Normalization.Item) or normalize is None:
        return normalize
    if normalize is ...:
        normalize = default
    with LogicalScope(ncpu=processes):
        normalize = as_normalization_tensor(normalize)(where, axis=axis) if where is not None else None
    assert isinstance(normalize, Normalization.Item) or normalize is None
    return normalize

class LogicTensor(AbstractLogic):
    negator: Negator = 'additive'
    tnorm: TNormTensor = 'product'
    tconorm: TNormTensor = 'product'
    aggregation: Union[AdditiveTNormTensor, MinimumTNormTensor] = 'product'
    restriction: Restriction = 'product'
    corestriction: Restriction = 'product'
    multiplication: Restriction = 'product'
    exponentiation: Restriction = dict(name='multiplication', delta='product')
    universal_estimation: EstimationTensor = dict(name='choquet', measure='probability')
    existential_estimation : EstimationTensor = dict(name='choquet', measure='probability')
    def __init__(
        self, tnorm='product', tconorm=None, aggregation=None, negator='additive', 
        restriction=None, corestriction=None, multiplication=None, exponentiation=None,
        estimation=None, universal_estimation=None, existential_estimation=None
    ):
        self.tnorm = tnorm = as_tnorm_tensor(tnorm)
        self.tconorm = tconorm = as_tnorm_tensor(tconorm) if tconorm is not None else tnorm
        self.aggregation = tnorm if aggregation is None else aggregation
        self.negator = negator
        if estimation is not None and (universal_estimation is not None or existential_estimation is not None):
            raise ValueError
        if estimation is None and universal_estimation is None and existential_estimation is None:
            estimation = dict(name='choquet', measure='probability')
        elif estimation is None and (universal_estimation is None or existential_estimation is None):
            estimation = universal_estimation if existential_estimation is None else existential_estimation
            universal_estimation = existential_estimation = None
        if universal_estimation is not None:
            self.universal_estimation = universal_estimation = as_estimation_tensor(universal_estimation)
        if existential_estimation is not None:
            self.existential_estimation = existential_estimation = as_estimation_tensor(existential_estimation)
        if estimation is not None:
            universal_estimation = existential_estimation = estimation = as_estimation_tensor(estimation)
            self.universal_estimation = self.existential_estimation = estimation
        self.restriction = restriction = (
            as_restriction_tensor('multiplication', delta=restriction) if isinstance(restriction, AdditiveTNormTensor)
            else as_restriction_tensor(restriction) if restriction is not None 
            else existential_estimation.restriction
        )
        self.corestriction = corestriction = (
            as_restriction_tensor('multiplication', delta=corestriction) if isinstance(corestriction, AdditiveTNormTensor)
            else as_restriction_tensor(corestriction) if corestriction is not None 
            else universal_estimation.restriction
        )
        self.multiplication = multiplication = (
            as_restriction_tensor('multiplication', delta=multiplication) if isinstance(multiplication, AdditiveTNormTensor)
            else as_restriction_tensor(multiplication) if multiplication is not None 
            else as_restriction_tensor('multiplication', delta=tconorm) if isinstance(tconorm, AdditiveTNormTensor)
            else as_restriction_tensor('product')
        )
        self.exponentiation = exponentiation = (
            as_restriction_tensor('multiplication', delta=exponentiation) if isinstance(exponentiation, AdditiveTNormTensor)
            else as_restriction_tensor(exponentiation) if exponentiation is not None 
            else as_restriction_tensor('multiplication', delta=tnorm) if isinstance(tnorm, AdditiveTNormTensor)
            else as_restriction_tensor('multiplication', delta='product')
        )
    def __repr__(self):
        return """LogicTensor(
    negator=%s,
    tnorm=%s,
    tconorm=%s,
    universal_estimation=%s,
    existential_estimation=%s,
    restriction=%s,
    corestriction=%s,
    multiplication=%s,
    exponentiation=%s
)""" % tuple(
            repr(field).replace('\n', '\n    ')
            for field in (
            self.negator, self.tnorm, self.tconorm, self.universal_estimation, self.existential_estimation, 
            self.restriction, self.corestriction, self.multiplication, self.exponentiation
        ))
    def relu(self, u, /):
        return relu(u)
    def clip(self, a, /):
        return clip(a)
    def negation(self, x, /):
        return self.negator(x)
    def infimum(self, x, y, /):
        return infimum(x, y)
    def supremum(self, x, y, /):
        return supremum(x, y)
    def conjonction(self, x, y, /):
        return self.tnorm.operation(x, y)
    def implication(self, x, y, /):
        return self.tnorm.residuum(x, y)
    def equivalence(self, x, y, /):
        return self.tnorm.equivalence(x, y)
    def cosymmetric_difference(self, x, y, /):
        return self.tnorm.cosymmetric_difference(x, y)
    def disjunction(self, x, y, /):
        return self.tconorm.disjunction(x, y)
    def difference(self, x, y, /):
        return self.tconorm.difference(x, y)
    def coequivalence(self, x, y, /):
        return self.tconorm.coequivalence(x, y)
    def symmetric_difference(self, x, y, /):
        return self.tconorm.symmetric_difference(x, y)
    def restrict(self, x, y, /):
        return self.restriction.restrict(x, y)
    def corestrict(self, x, y, /):
        return self.corestriction.corestrict(x, y)
    def multiply(self, x, u, /):
        return self.multiplication.multiply(x, u)
    def pow(self, x, u, /):
        return self.exponentiation.pow(x, u)
    def crossentropy(self, f, /, weight=None, *, probabilize=False, axis=-1, keepdims=False):
        return self.tnorm.crossentropy(f, weight=weight, probabilize=probabilize, axis=axis, keepdims=keepdims)
    def aggregate(self, f, /, weight=None, *, alpha=0., beta=0., axis=-1, keepdims=False):
        return self.aggregation.aggregate(f, weight=weight, alpha=alpha, beta=beta, axis=axis, keepdims=keepdims)
    def coaggregate(self, f, /, weight=None, *, alpha=0., beta=0., axis=-1, keepdims=False):
        return self.aggregation.coaggregate(f, weight=weight, alpha=alpha, beta=beta, axis=axis, keepdims=keepdims)
    def conj(self, f, /, weight=None, *, probabilize=False, axis=-1, keepdims=False):
        return self.tnorm.conj(f, weight=weight, probabilize=probabilize, axis=axis, keepdims=keepdims)
    def disj(self, f, /, weight=None, *, probabilize=False, axis=-1, keepdims=False):
        return self.tconorm.disj(f, weight=weight, probabilize=probabilize, axis=axis, keepdims=keepdims)
    def all(self, f, /, where=None, *, axis=-1, keepdims=False, normalize=..., processes=ncpu):
        normalize = _process_normalize(where, normalize, self.universal_estimation.normalize, axis, processes)
        return additive_negation(self.universal_estimation(additive_negation(f), where, axis=axis, keepdims=keepdims, normalize=normalize, processes=processes))
    def any(self, f, /, where=None, *, axis=-1, keepdims=False, normalize=..., processes=ncpu):
        normalize = _process_normalize(where, normalize, self.existential_estimation.normalize, axis, processes)
        return self.existential_estimation(f, where, axis=axis, keepdims=keepdims, normalize=normalize, processes=processes)
    def inf(self, f, /, where=None, *, axis=-1, keepdims=False, normalize=..., processes=ncpu):
        return reduce_inf(f, where=where, axis=axis, keepdims=keepdims, normalize=normalize, processes=processes)
    def sup(self, f, /, where=None, *, axis=-1, keepdims=False, normalize=..., processes=ncpu):
        return reduce_sup(f, where=where, axis=axis, keepdims=keepdims, normalize=normalize, processes=processes)
    @tf.function(reduce_retracing=True)
    def dot(self, source, target, /, where=None, *, axis=-1, operation='*', estimation='sup', normalize=..., keepdims=False, processes=ncpu):
        if not isinstance(estimation, str) or estimation not in ('all', 'any', 'inf', 'sup'):
            raise ValueError
        source, target, where, _ = _process_dot_args(source, target, where, axis)
        return getattr(self, estimation)(_process_dot_op(self, operation)(source, target), axis=axis, where=where, normalize=normalize, keepdims=keepdims, processes=processes)
    def inclusion(self, source, target, /, *, axis=-1, normalize=..., keepdims=False, processes=ncpu):
        return self.dot(source, target, where=source, axis=axis, operation='\\', estimation='all', normalize=normalize, keepdims=keepdims, processes=processes)
    @tf.function(reduce_retracing=True)
    def double_inclusion(self, source, target, /, *, axis=-1, normalize=..., alpha=0., beta=0., keepdims=False, processes=ncpu):
        if not isinstance(normalize, (tuple, list)):
            normalize = (normalize, normalize)
        if len(normalize) != 2:
            raise ValueError
        inclusions = tf.stack([
            self.inclusion(source, target, axis=axis, normalize=normalize[0], keepdims=keepdims, processes=processes),
            self.inclusion(target, source, axis=axis, normalize=normalize[1], keepdims=keepdims, processes=processes)
        ]).values
        return self.aggregate(
            inclusions, 
            axis=0, alpha=alpha, beta=beta
        )
    @tf.function(reduce_retracing=True)
    def symmetric_inclusion(self, source, target, /, *, axis=-1, normalize=..., alpha=0., beta=0., keepdims=False, processes=ncpu):
        if not isinstance(normalize, (tuple, list)):
            normalize = (normalize, normalize)
        if len(normalize) != 2:
            raise ValueError
        inclusions = tf.stack([
            self.inclusion(source, target, axis=axis, normalize=normalize[0], keepdims=keepdims, processes=processes),
            self.inclusion(target, source, axis=axis, normalize=normalize[1], keepdims=keepdims, processes=processes)
        ]).values
        return self.coaggregate(
            inclusions,
            axis=0, alpha=alpha, beta=beta
        )
    def intersection(self, f, g, /, where=None, *, axis=-1, normalize=..., keepdims=False, processes=ncpu):
        return self.dot(f, g, where=where, axis=axis, operation='&', estimation='any', normalize=normalize, keepdims=keepdims, processes=processes)
    def union(self, f, g, /, where=None, *, axis=-1, normalize=..., keepdims=False, processes=ncpu):
        return self.dot(f, g, where=where, axis=axis, operation='|', estimation='any', normalize=normalize, keepdims=keepdims, processes=processes)
    def link(self, f, g, /, where=None, *, axis=-1, normalize=..., keepdims=False, processes=ncpu):
        return self.dot(f, g, where=where, axis=axis, operation='&', estimation='sup', normalize=normalize, keepdims=keepdims, processes=processes)
    def cover(self, f, g, /, where=None, *, axis=-1, normalize=..., keepdims=False, processes=ncpu):
        return self.dot(f, g, where=where, axis=axis, operation='|', estimation='inf', normalize=normalize, keepdims=keepdims, processes=processes)
    @tf.function(reduce_retracing=True)
    def jaccard(self, f, g, /, where=None, *, axis=-1, normalize=..., keepdims=False, processes=ncpu):
        f, g, where, _ = _process_dot_args(f, g, where, axis)
        normalize = _process_normalize(where, normalize, self.existential_estimation.normalize, axis, processes)
        return self.implication(
            self.union(f, g, where=where, axis=axis, normalize=normalize, keepdims=keepdims, processes=processes),
            self.intersection(f, g, where=where, axis=axis, normalize=normalize, keepdims=keepdims, processes=processes)
        )
    @tf.function(reduce_retracing=True)
    def jaccard_inclusion(self, f, g, /, where=None, *, axis=-1, normalize=..., keepdims=False, processes=ncpu):
        f, g, where, _ = _process_dot_args(f, g, where, axis)
        normalize = _process_normalize(where, normalize, self.existential_estimation.normalize, axis, processes)
        return self.implication(
            self.any(f, where=where, axis=axis, normalize=normalize, keepdims=keepdims, processes=processes),
            self.intersection(f, g, where=where, axis=axis, normalize=normalize, keepdims=keepdims, processes=processes)
        )
    @tf.function(reduce_retracing=True)
    def overlap(self, f, g, /, where=None, *, method='max', axis=-1, normalize=..., keepdims=False, processes=ncpu):
        if method not in ('min', 'max'):
            raise ValueError
        f, g, where, _ = _process_dot_args(f, g, where, axis)
        normalize = _process_normalize(where, normalize, self.existential_estimation.normalize, axis, processes)
        total_shape = tf.maximum(tf.shape(f), tf.shape(g))
        axis_shape = tf.where(tf.range(tf.size(total_shape)) == axis, total_shape, 0)
        f_ = tf.broadcast_to(f, tf.maximum(tf.shape(f), axis_shape))
        g_ = tf.broadcast_to(g, tf.maximum(tf.shape(g), axis_shape))
        return self.implication(
            (tf.minimum if method == 'min' else tf.maximum)(
                self.any(f_, where=where, axis=axis, normalize=normalize, keepdims=keepdims, processes=processes),
                self.any(g_, where=where, axis=axis, normalize=normalize, keepdims=keepdims, processes=processes)
            ),
            self.intersection(f, g, where=where, axis=axis, normalize=normalize, keepdims=keepdims, processes=processes)
        )
    @tf.function(reduce_retracing=True)
    def dice(self, f, g, /, where=None, *, axis=-1, normalize=..., keepdims=False, alpha=0., beta=0., processes=ncpu):
        f, g, where, _ = _process_dot_args(f, g, where, axis)
        normalize = _process_normalize(where, normalize, self.existential_estimation.normalize, axis, processes)
        total_shape = tf.maximum(tf.shape(f), tf.shape(g))
        axis_shape = tf.where(tf.range(tf.size(total_shape)) == axis, total_shape, 0)
        f_ = tf.broadcast_to(f, tf.maximum(tf.shape(f), axis_shape))
        g_ = tf.broadcast_to(g, tf.maximum(tf.shape(g), axis_shape))
        f_measure = self.any(f_, where=where, axis=axis, normalize=normalize, keepdims=keepdims, processes=processes)
        g_measure = self.any(g_, where=where, axis=axis, normalize=normalize, keepdims=keepdims, processes=processes)
        measure_shape = tf.maximum(tf.shape(f_measure), tf.shape(g_measure))
        f_measure = tf.broadcast_to(f_measure, measure_shape)
        g_measure = tf.broadcast_to(g_measure, measure_shape)
        static_measure_shape = tf.broadcast_static_shape(f.shape, g.shape)
        measure = tf.stack([f_measure.values, g_measure.values])
        measure = tf.ensure_shape(measure, [2, *static_measure_shape[:axis], *((1,) if keepdims else ()), *static_measure_shape[axis + 1:]])
        return self.implication(
            self.aggregate(measure, axis=0, alpha=alpha, beta=beta),
            self.intersection(f, g, where=where, axis=axis, normalize=normalize, keepdims=keepdims, processes=processes)
        )

_logic_register = {
    'propositional': LogicTensor
}

@_as_decorator(AbstractLogic, input=(str, type))
def as_logic_tensor(name='propositional', **kwargs):
    if isinstance(name, str):
        if name not in _logic_register:
            raise NotImplementedError
        name = _logic_register[name]
    if not isinstance(name, type):
        raise TypeError
    if not issubclass(name, AbstractLogic):
        raise ValueError
    return name(**kwargs)






