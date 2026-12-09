
import tensorflow as tf, numpy as np, typing

from functools import wraps

from .config import ncpu
from .abstract import current_scope, current_ncpu, LogicalScope
from .util import (
    _as_decorator, _process_axis, _process_estimation_args,
    sparse_restrict_to, gather_along_axis, cummax, tf_shift, _field_repr
)
from .operation import safe_multiply, safe_subtract, relu, clip
from .api import LogicalTensor, FuzzyTensor, SparseFuzzyTensor, convert_to_fuzzy, _fuzzy_unary, _fuzzy_binary, _fuzzy_transform, _fuzzy_estimation
from .tnorm import TNormTensor, AdditiveTNormTensor, MinimumTNormTensor, ProductTNormTensor, LukasiewiczTNormTensor, as_tnorm_tensor

from .normalization import Normalization, as_normalization_tensor
from .restriction import Restriction, MinimumRestriction, ProductRestriction, TNormRestriction, MultiplicationRestriction

_epsilon = None

def _is_dim(atom):
    return (
        isinstance(atom, (int, np.integer)) 
    or  (hasattr(atom, 'shape') and len(atom.shape) == 0 and atom.dtype.name.startswith('int'))
    )

def _is_shape(atom):
    return (
        (isinstance(atom, (tuple, list)) and all(isinstance(i, (int, np.integer)) for i in atom)) 
    or  (hasattr(atom, 'shape') and len(atom.shape) > 0 and atom.dtype.name.startswith('int'))
    )

def _process_atom(atom, dtype):
    if atom is None:
        return None
    atom = tf.cast(atom, dtype)
    atom_shape = tf.shape(atom)
    with tf.control_dependencies([
        tf.Assert((tf.size(atom_shape) > 0) & (tf.reduce_prod(atom_shape) > 0), ('',))
    ]):
        return atom

@tf.function(reduce_retracing=True)
def _restricted_atom_(self, chi, normalize, processes):
    atom = self._atom
    if chi is not None:
        if normalize is not None:
            if isinstance(normalize, Normalization.Item):
                chi = normalize.apply(self.restriction, chi).values
            else:
                with LogicalScope(ncpu=processes):
                    chi = normalize(chi, restriction=self.restriction).values
        if atom is not None:
            chi_rank, atom_rank = tf.rank(chi), tf.rank(atom)
            with tf.control_dependencies([
                tf.Assert(rank_chi >= rank_atom, ('',))
            ]):
                if rank_chi > rank_atom:
                    tf_ = tf.sparse if isinstance(atom, tf.SparseTensor) else tf
                    atom = tf_.reshape(atom, tf.concat([tf.ones([rank_chi - rank_atom], dtype=rank_atom.dtype), tf.shape(atom)], 0))
                else:
                    atom = atom
                shape = tf.shape(atom)
                with tf.control_dependencies([
                    tf.Assert(tf.reduce_all((tf.shape(chi) == shape) | (shape == 1)), ('',))
                ]):
                    return self.restriction(chi, atom).values
        else:
            return chi
    return atom if atom is not None else tf.constant([1.], dtype=self.dtype)

def _restricted_atom(self, chi, normalize, processes):
    if chi is not None:
        chi = tf.cast(chi, self.dtype)
    if normalize is ...:
        normalize = self.normalize
    if normalize is not None and not isinstance(normalize, Normalization.Item):
        normalize = as_normalization_tensor(normalize)
    return _restricted_atom_(self, chi, normalize, processes)

@tf.function(reduce_retracing=True)
def _unitarize_atom_(atom, axis, norm):
    axis = _process_axis(axis, tf.rank(atom))
    if isinstance(atom, tf.SparseTensor):
        measure = getattr(tf.sparse, norm)(atom, axis=axis, keepdims=True)
        measure = tf.gather_nd(measure, tf.where(tf.expand_dims(tf.range(len(atom.shape)) != axis, 0), atom.indices, 0))
        atom = tf.sparse.map_values(lambda x: tf.math.divide_no_nan(x, measure), atom)
    else:
        measure = getattr(tf, norm)(atom, axis=axis, keepdims=True)
        atom = tf.math.divide_no_nan(atom, measure)
    return atom

def _unitarize_atom(atom, axis, norm):
    axis = tf.cast(axis, 'int32')
    return _unitarize_atom_(atom, axis, norm)

class MeasureTensor(LogicalTensor):
    dtype: tf.DType
    normalize : Normalization
    restriction: Restriction
    def __repr__(self):
        return "%s(\n    normalize=%r,\n    restriction=%r,\n    dtype=%r\n)" % (
            type(self).__name__, self.normalize, self.restriction, self.dtype
        )
    def atom(self, /, where=None, indices=None, *, axis=-1, normalize=..., processes=ncpu):
        raise AttributeError
    def cumul(self, /, where=None, indices=None, *, axis=-1, reverse=False, normalize=..., processes=ncpu):
        raise NotImplementedError
    @classmethod
    def _as_logical_tensor(cls, obj):
        return as_measure_tensor(obj)
    def __call__(self, /, where=None, indices=None, *, axis=-1, keepdims=False, normalize=..., processes=ncpu):
        raise NotImplementedError
        

class PossibilityMeasure(MeasureTensor):
    _atom: typing.Union[tf.Tensor, tf.SparseTensor, None]
    restriction: MinimumRestriction
    def __repr__(self):
        return "%s(\n    shape=%r,\n    normalize=%r,\n    restriction=%r,\n    dtype=%r\n)" % (
            type(self).__name__, self._atom.shape if self._atom is not None else None, 
            self.normalize, self.restriction, self.dtype
        )
    def __init__(self, atom=None, normalize=None, dtype='float32'):
        self._atom = _process_atom(atom, dtype)
        self.dtype = dtype
        self.normalize = normalize
        self.restriction = MinimumRestriction()
    @_fuzzy_transform(sparse=..., sparse_assert=lambda x: x.default_value == 0., method=True, cast_kwargs=dict(axis='int32'))
    def atom(self, /, where=None, indices=None, *, axis=-1, normalize=..., processes=ncpu):
        atom = _restricted_atom(self, where, normalize, processes)
        atom = _unitarize_atom(atom, axis, 'reduce_max')
        return clip(gather_along_axis(atom, indices, axis, processes=processes) if indices is not None else atom)
    @_fuzzy_transform(sparse=..., sparse_assert=lambda x: x.default_value == 0., method=True, cast_kwargs=dict(axis='int32'))
    def cumul(self, /, where=None, indices=None, *, axis=-1, reverse=False, normalize=..., processes=ncpu):
        atom = self.atom(where=where, indices=indices, axis=axis, normalize=normalize, processes=processes).values
        return clip(cummax(atom, axis=axis, reverse=reverse))
    def __call__(self, /, where=None, indices=None, *, axis=-1, keepdims=False, normalize=..., processes=ncpu):
        atom = self.atom(where=where, indices=indices, axis=axis, normalize=normalize, processes=processes).values
        return clip(tf.reduce_max(atom, axis=axis, keepdims=keepdims))

class ProbabilityMeasure(MeasureTensor):
    _atom: typing.Union[tf.Tensor, None]
    restriction: ProductRestriction
    def __repr__(self):
        return "%s(\n    shape=%r,\n    normalize=%r,\n    restriction=%r,\n    dtype=%r\n)" % (
            type(self).__name__, self._atom.shape if self._atom is not None else None, 
            self.normalize, self.restriction, self.dtype
        )
    def __init__(self, atom=None, normalize=None, dtype='float32'):
        self._atom = _process_atom(atom, dtype)
        self.dtype = dtype
        self.normalize = normalize
        self.restriction = ProductRestriction()
    @_fuzzy_transform(sparse=..., sparse_assert=lambda x: x.default_value == 0., method=True, cast_kwargs=dict(axis='int32'))
    def atom(self, /, where=None, indices=None, *, axis=-1, normalize=..., processes=ncpu):
        atom = _restricted_atom(self, where, normalize, processes)
        atom = _unitarize_atom(atom, axis, 'reduce_sum')
        return clip(gather_along_axis(atom, indices, axis, processes=processes) if indices is not None else atom)
    @_fuzzy_transform(sparse=..., sparse_assert=lambda x: x.default_value == 0., method=True, cast_kwargs=dict(axis='int32'))
    def cumul(self, /, where=None, indices=None, *, axis=-1, reverse=False, normalize=..., processes=ncpu):
        atom = self.atom(where=where, indices=indices, axis=axis, normalize=normalize, processes=processes).values
        return clip(tf.cumsum(atom, axis=axis, reverse=reverse))
    def __call__(self, /, where=None, indices=None, *, axis=-1, keepdims=False, normalize=..., processes=ncpu):
        atom = self.atom(where=where, indices=indices, axis=axis, normalize=normalize, processes=processes).values
        return clip(tf.reduce_sum(atom, axis=axis, keepdims=keepdims))

class AdditiveMeasure(MeasureTensor):
    _atom: typing.Union[tf.Tensor, None]
    total: tf.Tensor
    restriction: ProductRestriction
    def __repr__(self):
        return "%s(\n    shape=%r,\n    total=%r,\n    normalize=%r,\n    restriction=%r,\n    dtype=%r\n)" % (
            type(self).__name__, self._atom.shape if self._atom is not None else None, 
            self.total, self.normalize, self.restriction, self.dtype
        )
    def __init__(self, atom=None, total=1., normalize=None, dtype='float32'):
        self._atom = _process_atom(atom, dtype)
        self.dtype = dtype
        with tf.control_dependencies([
            tf.Assert(tf.cast(total, 'float32') >= 1., ('',))
        ]):
            self.total = tf.cast(total, dtype)
        self.normalize = normalize
        self.restriction = ProductRestriction()
    @_fuzzy_transform(sparse=..., sparse_assert=lambda x: x.default_value == 0., method=True, cast_kwargs=dict(axis='int32'))
    def atom(self, /, where=None, indices=None, *, axis=-1, normalize=..., processes=ncpu):
        atom = _restricted_atom(self, where, normalize, processes)
        atom = _unitarize_atom(atom, axis, 'reduce_sum') * self.total
        return gather_along_axis(atom, indices, axis, processes=processes) if indices is not None else atom
    @_fuzzy_transform(sparse=..., sparse_assert=lambda x: x.default_value == 0., method=True, cast_kwargs=dict(axis='int32'))
    def cumul(self, /, where=None, indices=None, *, axis=-1, reverse=False, normalize=..., processes=ncpu):
        atom = self.atom(where=where, indices=indices, axis=axis, normalize=normalize, processes=processes).values
        return tf.cumsum(atom, axis=axis, reverse=reverse)
    def __call__(self, /, where=None, indices=None, *, axis=-1, keepdims=False, normalize=..., processes=ncpu):
        atom = self.atom(where=where, indices=indices, axis=axis, normalize=normalize, processes=processes).values
        return tf.reduce_sum(atom, axis=axis, keepdims=keepdims)

class DecomposableMeasure(MeasureTensor):
    _additive_transform: AdditiveMeasure
    total: tf.Tensor
    tnorm: AdditiveTNormTensor
    restriction: MultiplicationRestriction
    epsilon: typing.Union[tf.Tensor, None]
    _1: tf.Tensor
    def __repr__(self):
        return "%s(\n    shape=%r,\n    tnorm=%s,\n    total=%r,\n    normalize=%r,\n    restriction=%r,\n    epsilon=%s,\n    dtype=%r\n)" % (
            type(self).__name__, self._additive_transform._atom.shape if self._additive_transform._atom is not None else None, 
            repr(self.tnorm).replace('\n', '\n    '), self.total, self.normalize, self.restriction, _field_repr(self.epsilon), self.dtype
        )
    def __init__(self, atom=None, tnorm='linear', total=1., normalize=None, dtype='float32', epsilon=_epsilon):
        self.tnorm = tnorm = as_tnorm_tensor(tnorm)
        self.epsilon = epsilon = tf.cast(epsilon, dtype) if epsilon is not None else None
        self._1 = tnorm.bound
        if atom is not None:
            if epsilon is not None:
                atom = epsilon + atom * (1. - 2. * epsilon)
            atom = tnorm.g_(atom)
        with tf.control_dependencies([
            tf.Assert(tf.math.is_finite(self._1), ('',))
        ]):
            self._additive_transform = additive_transform = AdditiveMeasure(
                atom, total=total, normalize=normalize, dtype=dtype
            )
        self.dtype = additive_transform.dtype
        self.total = additive_transform.total
        self.normalize = additive_transform.normalize
        self.restriction = MultiplicationRestriction(delta=tnorm)
    def _ginv_(self, u):
        if self.epsilon is not None:
            u = self.epsilon + u * (1. - 2. * self.epsilon)
        return self.tnorm.ginv_(u * self._1)
    @_fuzzy_transform(sparse=..., sparse_assert=lambda x: x.default_value == 0., method=True, cast_kwargs=dict(axis='int32'))
    def atom(self, /, where=None, indices=None, *, axis=-1, normalize=..., processes=ncpu):
        return self._ginv_(self._additive_transform.atom(where=where, indices=indices, axis=axis, normalize=normalize, processes=processes).values)
    @_fuzzy_transform(sparse=..., sparse_assert=lambda x: x.default_value == 0., method=True, cast_kwargs=dict(axis='int32'))
    def cumul(self, /, where=None, indices=None, *, axis=-1, reverse=False, normalize=..., processes=ncpu):
        return self._ginv_(self._additive_transform.cumul(where=where, indices=indices, axis=axis, reverse=reverse, normalize=normalize, processes=processes).values)
    def __call__(self, /, where=None, indices=None, *, axis=-1, keepdims=False, normalize=..., processes=ncpu):
        return self._ginv_(self._additive_transform(where=where, indices=indices, axis=axis, keepdims=keepdims, normalize=normalize, processes=processes).values)

_measure_register = {
    'possibility': PossibilityMeasure,
    'probability': ProbabilityMeasure,
    'decomposable': DecomposableMeasure
}

@_as_decorator(MeasureTensor, input=(str, type))
def as_measure_tensor(name='probability', **kwargs):
    if isinstance(name, str):
        if name not in _measure_register:
            raise NotImplementedError
        name = _measure_register[name]
    if not isinstance(name, type):
        raise TypeError
    if not issubclass(name, MeasureTensor):
        raise ValueError
    return name(**kwargs)

class EstimationTensor(LogicalTensor):
    measure: MeasureTensor
    @property
    def restriction(self):
        return self.measure.restriction
    @property
    def dtype(self):
        return self.measure.dtype
    @property
    def normalize(self):
        return self.measure.normalize
    def __call__(self, f, /, where=None, *, axis=-1, keepdims=False, normalize=..., processes=ncpu):
        raise NotImplementedError
    def _clip(self, x):
        return x if self.epsilon is None else self.epsilon + x * (1. - 2. * self.epsilon)
    @classmethod
    def _as_logical_tensor(cls, obj):
        return as_estimation_tensor(obj)
    def semi_convexity(self, num=128, dim=16):
        from .random import random_fuzzy_set
        f = random_fuzzy_set([2, num, dim])
        f_1, f_2 = f[0], f[1] + 1e-2
        return tf.reduce_all(self(~f_1, f_2) / ~self(f_1, f_2))
    def semi_intensivity(self, num=128, dim=16):
        from .random import random_fuzzy_set
        from .api import fuzzy_sup
        f = random_fuzzy_set([2, num, dim])
        f_1, f_2 = f[0], f[1] + 1e-2
        return tf.reduce_all(fuzzy_sup(f_1, f_2) / self(f_1, f_2))
    def sub_additivity(self, num=128, dim=16):
        from .random import random_fuzzy_set
        f = random_fuzzy_set([3, num, dim])
        f_1, f_2, g = f[0], f[1], f[2] + 1e-2
        return tf.reduce_all((self(f_1, g) + self(f_2, g)) / self(f_1 + f_2, g))

def _is_lukasiewicz(tnorm):
    return tnorm is None or isinstance(tnorm, LukasiewiczTNormTensor)

class TConormEstimation(EstimationTensor):
    delta: AdditiveTNormTensor = 'linear'
    bot: AdditiveTNormTensor = 'linear'
    bbot: AdditiveTNormTensor = 'linear'
    diamond: Restriction = 'multiplication'
    epsilon: typing.Union[tf.Tensor, None] = _epsilon
    def __repr__(self):
        return "%s(\n    measure=%s,\n    delta=%s,\n    bot=%s,\n    bbot=%s,\n    epsilon=%s\n)" % (
            type(self).__name__, 
            repr(self.measure).replace('\n', '\n    '), 
            repr(self.delta).replace('\n', '\n    '), 
            repr(self.bot).replace('\n', '\n    '), 
            repr(self.bbot).replace('\n', '\n    '), 
            _field_repr(self.epsilon)
        )
    def __init__(self, measure, delta='linear', bot='linear', bbot='linear', diamond='linear', epsilon=_epsilon):
        self.measure = as_measure_tensor(measure)
        self.delta = as_tnorm_tensor(delta)
        self.bot = as_tnorm_tensor(bot)
        self.bbot = as_tnorm_tensor(bbot)
        self.diamond = dict(name='multiplication', delta=delta, bot=bot, bbot=bbot)
        self.epsilon = tf.cast(epsilon, self.measure.dtype) if epsilon is not None else None
    @_fuzzy_estimation(method=True)
    @tf.function(reduce_retracing=True)
    def __call__(self, f, /, where=None, *, axis=-1, keepdims=False, normalize=..., processes=ncpu):
        f, where, _ = _process_estimation_args(f, where, axis)
        I = tf.argsort(f, axis=axis)
        f_i = gather_along_axis(f, I, axis, processes=processes)
        mu = self.measure.cumul(where, I, axis=axis, reverse=True, normalize=normalize, processes=processes).values
        if isinstance(self.measure, AdditiveMeasure):
            mu = safe_cast(mu)
        f_i = self.delta.g_(self._clip(f_i))
        mu = self.bot.g_(self._clip(mu))
        e = tf.reduce_sum(safe_multiply(safe_subtract(f_i, tf_shift(f_i, axis=axis)), mu), axis=axis, keepdims=keepdims)
        e = self.bbot.ginv_(relu(e))
        return e

class SugenoEstimation(TConormEstimation):
    delta: MinimumTNormTensor = 'minimum'
    bot: MinimumTNormTensor = 'minimum'
    bbot: MinimumTNormTensor = 'minimum'
    diamond: TNormRestriction = 'minimum'
    def __repr__(self):
        return "%s(measure=%s, diamond=%s, epsilon=%s)" % (
            type(self).__name__, 
            repr(self.measure).replace('\n', '\n    '), 
            repr(self.diamond).replace('\n', '\n    '), 
            _field_repr(self.epsilon)
        )
    def __init__(self, measure, diamond='minimum', epsilon=_epsilon):
        self.measure = as_measure_tensor(measure)
        self.diamond = dict(name='tnorm', tnorm=diamond)
        self.delta = self.bot = self.bbot = 'minimum'
        self.epsilon = tf.cast(epsilon, self.measure.dtype) if epsilon is not None else None
    @_fuzzy_estimation(method=True)
    @tf.function(reduce_retracing=True)
    def __call__(self, f, /, where=None, *, axis=-1, keepdims=False, normalize=..., processes=ncpu):
        f, where, _ = _process_estimation_args(f, where, axis)
        if isinstance(self.measure, PossibilityMeasure) and self.diamond is None:
            atom = self.measure.atom(where, axis=axis, normalize=normalize, processes=processes).values
            return tf.reduce_max(tf.minimum(f, atom), axis=axis, keepdims=keepdims)
        I = tf.argsort(f, axis=axis)
        f_i = gather_along_axis(f, I, axis, processes=processes)
        mu = self.measure.cumul(where, I, axis=axis, reverse=True, normalize=normalize, processes=processes).values
        if isinstance(self.measure, AdditiveMeasure):
            mu = clip(mu)
        diamond = self.diamond
        if not isinstance(diamond.tnorm, (MinimumTNormTensor, ProductTNormTensor)):
            f_i = self._clip(f_i)
            mu  = self._clip(mu)
        return tf.reduce_max(diamond.tnorm.operation(f_i, mu).values, axis=axis, keepdims=keepdims)

class ChoquetEstimation(TConormEstimation):
    def __repr__(self):
        return "%s(\n    measure=%s,\n    delta=%s,\n    epsilon=%s\n)" % (
            type(self).__name__, 
            repr(self.measure).replace('\n', '\n    '), 
            repr(self.delta).replace('\n', '\n    '), 
            _field_repr(self.epsilon)
        )
    def __init__(self, measure, delta='linear', epsilon=_epsilon):
        self.measure = as_measure_tensor(measure)
        self.delta = self.bbot = delta = as_tnorm_tensor(delta)
        self.bot = bot = as_tnorm_tensor('linear')
        self.diamond = dict(name='multiplication', delta=delta, bot=bot, bbot=delta)
        self.epsilon = tf.cast(epsilon, self.measure.dtype) if epsilon is not None else None
    @_fuzzy_estimation(method=True)
    @tf.function(reduce_retracing=True)
    def __call__(self, f, /, where=None, *, axis=-1, keepdims=False, normalize=..., processes=ncpu):
        if isinstance(self.measure, (ProbabilityMeasure, AdditiveMeasure)):
            f, where, _ = _process_estimation_args(f, where, axis)
            atom = self.measure.atom(where, axis=axis, normalize=normalize, processes=processes).values
            f = self.delta.g_(self._clip(f))
            e = tf.reduce_sum(safe_multiply(f, atom), axis=axis, keepdims=keepdims)
            e = self.delta.ginv_(relu(e))
            return e
        return TConormEstimation.__call__(self, f, where=where, axis=axis, keepdims=keepdims, normalize=normalize, processes=processes)

class WeberEstimation(TConormEstimation):
    def __repr__(self):
        return "%s(\n    measure=%s,\n    delta=%s,\n    bot=%s,\n    epsilon=%s\n)" % (
            type(self).__name__, 
            repr(self.measure).replace('\n', '\n    '), 
            repr(self.delta).replace('\n', '\n    '), 
            repr(self.bot).replace('\n', '\n    '), 
            _field_repr(self.epsilon)
        )
    def __init__(self, measure, delta='linear', bot='linear', epsilon=_epsilon):
        self.measure = as_measure_tensor(measure)
        delta = as_tnorm_tensor(delta)
        delta_bound = delta.bound
        with tf.control_dependencies([
            tf.Assert(tf.math.abs(delta_bound - 1.) <= 1e-2, ('',))
        ]):
            self.delta = tf.identity(delta)
        self.bbot = self.bot = bot = as_tnorm_tensor(bot)
        self.diamond = dict(name='multiplication', delta=delta, bot=bot, bbot=bot)
        self.epsilon = tf.cast(epsilon, self.measure.dtype) if epsilon is not None else None

_estimation_register = {
    'sugeno': SugenoEstimation,
    'choquet': ChoquetEstimation,
    'weber': WeberEstimation,
    'tconorm': TConormEstimation
}

@_as_decorator(EstimationTensor, input=(str, type))
def as_estimation_tensor(name='choquet', **kwargs):
    if isinstance(name, str):
        if name not in _estimation_register:
            raise NotImplementedError
        name = _estimation_register[name]
    if not isinstance(name, type):
        raise TypeError
    if not issubclass(name, EstimationTensor):
        raise ValueError
    return name(**kwargs)


