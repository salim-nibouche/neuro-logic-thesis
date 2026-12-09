import tensorflow as tf, numpy as np

from typing import Mapping, Tuple, Union
from functools import wraps, partial

from .config import ncpu
from .util import _as_decorator, _where_, switch_case, switch_case_operation, _process_estimation_args, _groupby_str, _numpy_repr
from .api import (
    LogicalTensor, FuzzyTensor, SparseFuzzyTensor, convert_to_fuzzy, _fuzzy_binary, _fuzzy_unary, _fuzzy_estimation, 
    additive_negation, infimum, supremum, reduce_inf, reduce_sup
)
from .abstract import current_ncpu
from .operation import (
    Operation, Compose, WhereOperation, StaticWhereOperation, CachedOperation, 
    safe_divide, safe_multiply, safe_subtract, safe_reciprocal, safe_gradient,
    relu, clip, clip_gradient, upper_clip, soft_clip, soft_relu, abs,
    lukasiewicz_tnorm, bounded_add, bounded_subtract, lukasiewicz_residuum, lukasiewicz_equivalence, 
    minimum, maximum, minimum_residuum, minimum_difference, minimum_equivalence, 
    product, product_residuum, product_equivalence, sigmoid_inv, safe_exp, safe_log,
    config
)
from .generic import GenericLogicalType

_epsilon = 1e-2

def _tf_(x, dtype):
    return tf.cast(x, dtype)

def __init__(self, /, u=None, *, scale=None, dtype='float32', **kwargs):
    cls = type(self)
    if u is not None:
        if len(kwargs):
            raise ValueError
        u = _tf_(u, dtype)
        u = tf.cond(tf.rank(u) == 0, lambda: tf.expand_dims(u, 0), lambda: u)
        self.u = u
    else:
        default = cls.default_params
        if not all(map(default.__contains__, kwargs)):
            raise ValueError(repr((type(self), kwargs)))
        params = default | kwargs
        params = {key: _tf_(val, dtype) for key, val in params.items()}
        self.u = _tf_(cls.u_from_params(**params), dtype)
    self.dtype = dtype
    self.scale = cls.scale * _tf_(scale, dtype) if scale is not None else _tf_(cls.scale, dtype)
    self._1 = tf.constant(1., dtype=dtype)
    self._0 = tf.constant(0., dtype=dtype)

class TNormTensor(LogicalTensor):
    u: tf.Tensor = np.array([])
    u_dim = staticmethod(0)
    default_params = staticmethod(dict())
    scale: tf.Tensor = 1.
    dtype: tf.DType
    _0: tf.Tensor
    _1: tf.Tensor
    __init__ = __init__
    def rescale(self, /, operation, *args, **kwargs):
        return self
    @property
    def params(self):
        return type(self).params_from_u(self.u)
    def __repr__(self):
        return "%s(u=%s, scale=%s, dtype=%r)" % (
            type(self).__name__[:-6], _numpy_repr(self.u), _numpy_repr(self.scale), self.dtype
        )
    @classmethod
    def _as_logical_tensor(cls, obj):
        return as_tnorm_tensor(obj)
    @property
    def shape(self):
        return self.u.shape[1:]
    def expand_dims(self, inputs, /):
        return tf.reshape(inputs, inputs.shape.concatenate(tf.ones_like(tf.shape(self.u[1:]))))
    def cast(self, x, /):
        return _tf_(x, self.dtype)
    @staticmethod
    def u_from_params():
        raise NotImplementedError
    @staticmethod
    def params_from_u(u):
        raise NotImplementedError
    @staticmethod
    def _check_kwargs():
        pass
    @staticmethod
    def _check_u(u, /):
        pass
    def negation(self, x, /):
        return additive_negation(x)
    @_fuzzy_unary(method=True)
    def clip(self, x, /, *, epsilon=_epsilon):
        return _epsilon + clip(x) * (1. - 2. * epsilon)
    @_fuzzy_unary(method=True)
    def smooth_clip(self, x, /):
        from .layer import smooth_clip
        return smooth_clip(x)
    def operation(self, x, y, /):
        raise NotImplementedError
    def residuum(self, x, y, /):
        raise NotImplementedError
    def __call__(self, *args):
        raise NotImplementedError
    def __getitem__(self, x, y, /):
        return self.residuum(x, y)
    def infimum(self, x, y, /):
        return infimum(x, y)
    def supremum(self, x, y, /):
        return supremum(x, y)
    def conjonction(self, x, y, /):
        return self.operation(x, y)
    def disjunction(self, x, y, /):
        return additive_negation(self.operation(additive_negation(x), additive_negation(y)))
    def implication(self, x, y, /):
        return self.residuum(x, y)
    def difference(self, x, y, /):
        return additive_negation(self.residuum(additive_negation(y), additive_negation(x)))
    def equivalence(self, x, y, /):
        raise infimum(self.residuum(x, y), self.residuum(y, x))
    def coequivalence(self, x, y, /):
        return self.equivalence(additive_negation(x), additive_negation(y))
    def cosymmetric_difference(self, x, y, /):
        return additive_negation(self.equivalence(x, y))
    def symmetric_difference(self, x, y, /):
        return additive_negation(self.equivalence(additive_negation(x), additive_negation(y)))

class AdditiveTNormTensor(TNormTensor):
    def rescale(self, /, operation, *args, **kwargs):
        args = tf.nest.map_structure(lambda _: tf.cast(_, self.dtype), args)
        return type(self)(u=self.u, scale=operation(self.scale, *args, **kwargs), dtype=self.dtype)
    @staticmethod
    def _g(x, *u):
        raise NotImplementedError
    @staticmethod
    def _ginv(x, *u):
        raise NotImplementedError
    @tf.function(reduce_retracing=True)
    def _g_(self, x, /):
        u = self.u
        with tf.control_dependencies([
            self._check_u(u)
        ]):
            u = tuple(u[i] for i in range(self.u_dim))
            with tf.control_dependencies([
                tf.Assert(tf.reduce_all(x <= 1.) & tf.reduce_all(x >= 0.), ('UndefinedError',))
            ]):
                scale = self.scale
                y = self._g(x, *u)
                shape = tf.broadcast_dynamic_shape(tf.shape(y), tf.shape(scale))
                y, scale = tf.broadcast_to(y, shape), tf.broadcast_to(scale, shape)
                return relu(safe_multiply(y, clip_gradient(scale)))
    @tf.function(reduce_retracing=True)
    def _ginv_(self, x, /):
        u = self.u
        with tf.control_dependencies([
            self._check_u(u)
        ]):
            u = tuple(u[i] for i in range(self.u_dim))
            with tf.control_dependencies([
                tf.Assert(tf.reduce_all(x >= 0.), ('UndefinedError',))
            ]):
                scale = self.scale
                shape = tf.broadcast_dynamic_shape(tf.shape(x), tf.shape(scale))
                x, scale = tf.broadcast_to(x, shape), tf.broadcast_to(scale, shape)
                return clip(self._ginv(safe_divide(x, clip_gradient(scale)), *u))
    def g(self, x, /):
        x = tf.cast(x, self.dtype)
        return self._g_(x)
    def ginv(self, x, /):
        x = tf.cast(x, self.dtype)
        return self._ginv_(x)
    def g_(self, x, /):
        return self.g(1. - x)
    def ginv_(self, x, /):
        return 1. - self.ginv(x)
    @property
    def bound(self):
        return self.g(self._0)
    @property
    def is_bounded(self):
        return tf.math.is_finite(self.bound)
    @_fuzzy_binary(method=True)
    def operation(self, x, y, /):
        return self.ginv(self.g(x) + self.g(y))
    @_fuzzy_binary(method=True)
    def residuum(self, x, y, /):
        return self.ginv(relu(safe_subtract(self.g(y), self.g(x))))
    @_fuzzy_binary(method=True)
    def equivalence(self, x, y, /):
        return self.ginv(abs(safe_subtract(self.g(y), self.g(x))))
    def crossentropy(self, f, /, weight=None, *, axis=-1, probabilize=False, keepdims=False):
        f = tf.cast(f, self.dtype)
        if weight is not None:
            weight = tf.cast(weight, self.dtype)
        axis = int(axis)
        probabilize = bool(probabilize)
        keepdims = bool(keepdims)
        return self._crossentropy(f, weight=weight, axis=axis, probabilize=probabilize, keepdims=keepdims)
    @_fuzzy_estimation(method=True, domain='weight', accept_none=True, output_type='loss')
    @tf.function(reduce_retracing=True)
    def _crossentropy(self, f, /, weight=None, *, axis=-1, probabilize=False, keepdims=False):
        f, weight, _ = _process_estimation_args(f, weight, axis)
        f = self.g(f)
        if weight is None:
            return relu((tf.reduce_mean if probabilize else tf.reduce_sum)(f, axis=axis, keepdims=keepdims))
        i = tf.reduce_sum(safe_multiply(f, weight), axis=axis, keepdims=keepdims)
        if probabilize:
            i = tf.math.divide_no_nan(i, tf.reduce_sum(weight, axis=axis, keepdims=keepdims))
        return relu(i)
    def conj(self, f, /, weight=None, *, axis=-1, probabilize=False, keepdims=False):
        f = tf.cast(f, self.dtype)
        if weight is not None:
            weight = tf.cast(weight, self.dtype)
        axis = int(axis)
        probabilize = bool(probabilize)
        keepdims = bool(keepdims)
        return self._conj(f, weight=weight, axis=axis, probabilize=probabilize, keepdims=keepdims)
    @_fuzzy_estimation(method=True, domain='weight', accept_none=True)
    def _conj(self, f, /, weight=None, *, axis=-1, probabilize=False, keepdims=False):
        return self.ginv(self._crossentropy(f, weight=weight, axis=axis, probabilize=probabilize, keepdims=keepdims))
    def disj(self, f, /, weight=None, *, axis=-1, probabilize=False, keepdims=False):
        return additive_negation(self.conj(additive_negation(f), weight=weight, axis=axis, probabilize=probabilize, keepdims=keepdims))
    def sparse_conj(self, f, /, weight=None, *, axis=-1, output_is_sparse=False, probabilize=False, keepdims=False):
        if not isinstance(f, (tf.SparseTensor, SparseFuzzyTensor)):
            raise TypeError
        with tf.control_dependencies(
            [tf.Assert(f.default_value == 1., ('',))] if isinstance(f, SparseFuzzyTensor) else []
        ):
            f = tf.cast(f, self.dtype)
            if weight is not None:
                weight = tf.cast(weight, self.dtype)
            axis = int(axis)
            probabilize = bool(probabilize)
            keepdims = bool(keepdims)
            if isinstance(f, SparseFuzzyTensor):
                f = f.values
            c = self._sparse_conj(
                f, weight=weight, axis=axis, 
                output_is_sparse=output_is_sparse, 
                probabilize=probabilize, keepdims=keepdims
            )
            return SparseFuzzyTensor(values=c, default_value=1.) if output_is_sparse else FuzzyTensor(values=c)
    @tf.function(reduce_retracing=True)
    def _sparse_conj(self, f, /, weight=None, *, axis=-1, output_is_sparse=False, probabilize=False, keepdims=False):
        shape = tf.shape(f)
        with tf.control_dependencies(
            [tf.Assert((tf.rank(weight) == 1) & (tf.size(weight) == shape[axis]), ('',))] if weight is not None else []
        ):
            f = tf.sparse.map_values(self.g, f)
            if weight is None:
                s = shape[axis] if probabilize else 1.
                i = tf.sparse.reduce_sum(f, axis=axis, keepdims=keepdims, output_is_sparse=output_is_sparse)
                transform = lambda _: self.ginv(relu(_ / s))
                return tf.sparse.map_values(transform, i) if output_is_sparse else transform(i)
            s = tf.reduce_sum(weight) if probabilize else 1.
            weight = tf.gather(weight, f.indices[:, axis])
            i = tf.sparse.reduce_sum(tf.sparse.map_values(lambda _: safe_multiply(_, weight), f), axis=axis, keepdims=keepdims, output_is_sparse=output_is_sparse)
            transform = lambda _: self.ginv(relu(tf.math.divide_no_nan(_, s)))
            return tf.sparse.map_values(transform, i) if output_is_sparse else transform(i)
    def sparse_disj(self, f, /, weight=None, *, axis=-1, output_is_sparse=False, probabilize=False, keepdims=False):
        return additive_negation(self.sparse_conj(additive_negation(f), weight=weight, axis=axis, output_is_sparse=output_is_sparse, probabilize=probabilize, keepdims=keepdims))
    def aggregate(self, f, /, weight=None, *, alpha=0., beta=0., axis=-1, keepdims=False):
        f = tf.cast(f, self.dtype)
        if weight is not None:
            weight = tf.cast(weight, self.dtype)
        if isinstance(alpha, float):
            alpha = np.array(alpha)
        alpha = tf.cast(alpha, self.dtype)
        beta = tf.cast(beta, self.dtype)
        axis = int(axis)
        keepdims = bool(keepdims)
        return self._aggregate(f, weight=weight, alpha=alpha, beta=beta, axis=axis, keepdims=keepdims)
    @_fuzzy_estimation(method=True, domain='weight', accept_none=True)
    @tf.function(reduce_retracing=True)
    def _aggregate(self, f, /, weight=None, *, alpha=0., beta=0., axis=-1, keepdims=False):
        with tf.control_dependencies([
            tf.Assert((-1. <= alpha) & (alpha <= 1.), ('',))
        ]):
            dual = tf.math.reciprocal(alpha) < 0.
            f, weight, _ = _process_estimation_args(f, weight, axis)
            f = tf.cond(dual, lambda: 1. - f, lambda: f)
            f = self.g(f)
            i = relu(
                tf.reduce_mean(f, axis=axis, keepdims=keepdims) if weight is None
                else tf.math.divide_no_nan(
                    tf.reduce_sum(safe_multiply(f, weight), axis=axis, keepdims=keepdims), 
                    tf.reduce_sum(weight, axis=axis, keepdims=keepdims)
                )
            )
            i = tf.cond(alpha == 0., lambda: i, lambda: (
                (1 - tf.math.abs(alpha)) * i 
            +   tf.math.abs(alpha)       * tf.reduce_max(f, axis=axis, keepdims=keepdims)
            ))
            i = tf.cond(beta == 0., lambda: i, lambda: i * tf.math.pow(tf.cast(tf.shape(f)[axis], self.dtype), beta))
            i = self.ginv(i)
            return tf.cond(dual, lambda: 1. - i, lambda: i)
    def coaggregate(self, f, /, weight=None, *, alpha=0., beta=0., axis=-1, keepdims=False):
        return self.aggregate(f, weight=weight, alpha=-alpha, beta=beta, axis=axis, keepdims=keepdims)
    def __call__(self, *args):
        match len(args):
            case 0:
                return self._1
            case 1:
                return args[0]
            case 2:
                return self.operation(*args)
            case _:
                return self.ginv(tf.reduce_sum(self.g(tf.stack(args, axis=0)), axis=0))
    def loss_negation(self, loss, /):
        return self.g(1. - self.ginv(loss))
    def loss_disjunction(self, x, y, /):
        return self.loss_negation(self.loss_negation(x) + self.loss_negation(y))
    def exp(self, x, /):
        return self.g(tf.math.sigmoid(-x))
    def log(self, x, /):
        return -sigmoid_inv(self.ginv(x))
    def expm1(self, x, /):
        return self.exp(x) - 1.
    def log1p(self, x, /):
        return self.log(1. + x)
    def tanh(self, x, /):
        ex, emx = self.exp(x), self.exp(-x)
        return safe_divide(safe_subtract(ex, emx), ex + emx)
    def sigmoid(self, x, /):
        return 1. - self.ginv(safe_exp(x))
    def sigmoid_inverse(self, x, /):
        return safe_log(self.g(1. - x))
    def softmax(self, x, /, *, axis=-1):
        w = self.exp(x)
        return w / tf.reduce_sum(w, axis=axis, keepdims=True)
    def convexity_regularization(self, /):
        x_ = tf.range(101., dtype=self.dtype) / 100.
        h = 1. / 100.
        bound = self.bound
        x = tf.stop_gradient(tf.cond(tf.math.is_finite(bound), lambda: x_, lambda: x_[1:]))
        f = self.g(x)
        f = f / f[0]
        f_ = (f[1:] - f[:-1]) / h
        f__ = (f_[1:] - f_[:-1]) / h
        return tf.reduce_mean(relu(-f__))
    def concavity_regularization(self, /):
        x_ = tf.range(101., dtype=self.dtype) / 100.
        h = 1. / 100.
        bound = self.bound
        x = tf.stop_gradient(tf.cond(tf.math.is_finite(bound), lambda: x_, lambda: x_[1:]))
        f = self.g(x)
        f = f / f[0]
        f_ = (f[1:] - f[:-1]) / h
        f__ = (f_[1:] - f_[:-1]) / h
        return tf.reduce_mean(relu(f__))
    def regularity_regularization(self, /):
        x_ = tf.range(101., dtype=self.dtype) / 100.
        h = 1. / 100.
        bound = self.bound
        x = tf.stop_gradient(tf.cond(tf.math.is_finite(bound), lambda: x_, lambda: x_[1:]))
        f = self.g(x)
        f = f / f[0]
        f_ = (f[1:] - f[:-1]) / h
        f__ = (f_[1:] - f_[:-1]) / h
        f___ = (f__[1:] - f__[:-1]) / h
        return minimum(tf.reduce_mean(relu(f___)), tf.reduce_mean(relu(-f___)))

class PseudoAdditiveTNormTensor(AdditiveTNormTensor):
    alpha: AdditiveTNormTensor
    beta: AdditiveTNormTensor
    def __init__(self, /, alpha, beta, *, scale=None):
        alpha = as_tnorm_tensor(alpha, type=AdditiveTNormTensor)
        beta  = as_tnorm_tensor(beta, type=AdditiveTNormTensor)
        if alpha.dtype != beta.dtype:
            raise TypeError
        if not isinstance(scale, tuple):
            scale = (scale,) * 2
        if len(scale) != 2:
            raise ValueError
        if scale[0] is not None:
            alpha = alpha.rescale(tf.math.multiply, scale[0])
        if scale[1] is not None:
            beta  = beta .rescale(tf.math.multiply, scale[1])
        self.alpha, self.beta = alpha, beta
        self.dtype = dtype = alpha.dtype
        self.u = tf.constant([], dtype=dtype)
        self.scale = self._1 = tf.constant(1., dtype=dtype)
        self._0 = tf.constant(0., dtype=dtype)
    def __repr__(self):
        return "%s(alpha=%r, beta=%r)" % (type(self).__name__[:-6], self.alpha, self.beta)
    def rescale(self, /, operation, *args, **kwargs):
        return type(self)(
            alpha=self.alpha.rescale(operation, *args, **kwargs), 
            beta=self.beta.rescale(operation, *args, **kwargs)
        )
    def g(self, x, /):
        return self.alpha.g(x)
    def ginv(self, x, /):
        return self.beta.ginv(x)
    def g_(self, x, /):
        return self.alpha.g_(x)
    def ginv_(self, x, /):
        return self.beta.ginv_(x)
    def convexity_regularization(self, /):
        return (self.alpha.convexity_regularization() + self.beta.convexity_regularization()) / 2.
    def concavity_regularization(self, /):
        return (self.alpha.concavity_regularization() + self.beta.concavity_regularization()) / 2.
    def regularity_regularization(self, /):
        return (self.alpha.regularity_regularization() + self.beta.regularity_regularization()) / 2.

class TNormTensor0D(TNormTensor):
    u_dim = staticmethod(0)
    def __repr__(self):
        return "%s(scale=%s, dtype=%r)" % (
            type(self).__name__[:-6], _numpy_repr(self.scale), self.dtype
        )
    p = property()
    @staticmethod
    def u_from_params(*args, **kwargs):
        return tf.constant([])
    @staticmethod
    def params_from_u(u):
        with tf.control_dependencies([
            tf.Assert(tf.reduce_all(tf.shape(u) == [0]), ('',))
        ]):
            return dict()

class TNormTensor1D(TNormTensor):
    u_dim = staticmethod(1)
    @property
    def p(self):
        return self.params['p']
    @staticmethod
    def u_from_params(p):
        return tf.expand_dims(p, 0)
    @staticmethod
    def params_from_u(u):
        with tf.control_dependencies([
            tf.Assert(tf.shape(u)[0] == 1, ('',))
        ]):
            return dict(p=u[0])

class TNormTensor1Dexp(TNormTensor):
    u_dim = staticmethod(1)
    @property
    def p(self):
        return self.params['p']
    @staticmethod
    def u_from_params(p):
        return tf.expand_dims(tf.math.log(p), 0)
    @staticmethod
    def params_from_u(u):
        with tf.control_dependencies([
            tf.Assert(tf.shape(u)[0] == 1, ('',))
        ]):
            return dict(p=tf.math.exp(u[0]))

class TNormTensor1Dexpm1(TNormTensor):
    u_dim = staticmethod(1)
    @property
    def p(self):
        return self.params['p']
    @staticmethod
    def u_from_params(p):
        return tf.expand_dims(tf.math.log1p(p), 0)
    @staticmethod
    def params_from_u(u):
        with tf.control_dependencies([
            tf.Assert(tf.shape(u)[0] == 1, ('',))
        ]):
            return dict(p=tf.math.expm1(u[0]))

class MinimumTNormTensor(TNormTensor0D):
    __init__ = __init__
    @staticmethod
    def _check_u(u):
        return tf.Assert(tf.reduce_all(tf.shape(u) == [0]), ('ValueError',))
    operation = staticmethod(infimum)
    @staticmethod
    @_fuzzy_binary
    def residuum(x, y, /):
        return minimum_residuum(x, y)
    disjunction = staticmethod(supremum)
    @staticmethod
    @_fuzzy_binary
    def difference(x, y, /):
        return minimum_difference(x, y)
    @staticmethod
    @_fuzzy_binary
    def equivalence(x, y, /):
        return minimum_equivalence(x, y)
    def __call__(self, *args):
        match len(args):
            case 0:
                return self._1
            case 1:
                return args[0]
            case 2:
                return self.operation(*args)
            case _:
                return tf.reduce_min(tf.stack(args, axis=0), axis=0)
    def conj(self, f, /, weight=None, *, axis=-1, probabilize=False, keepdims=False):
        return reduce_inf(f, weight, axis=axis, keepdims=keepdims)
    def disj(self, f, /, weight=None, *, axis=-1, probabilize=False, keepdims=False):
        return reduce_sup(f, weight, axis=axis, keepdims=keepdims)
    @tf.function(reduce_retracing=True)
    def aggregate(self, f, /, weight=None, *, alpha=0., beta=0., axis=-1, keepdims=False):
        if isinstance(alpha, float):
            alpha = np.array(alpha)
        alpha = tf.cast(alpha, self.dtype)
        dual = tf.math.reciprocal(alpha) < 0.
        return tf.cond(dual, lambda: reduce_sup(f, weight, axis=axis, keepdims=keepdims), lambda: reduce_inf(f, weight, axis=axis, keepdims=keepdims))
    def coaggregate(self, f, /, weight=None, *, alpha=0., beta=0., axis=-1, keepdims=False):
        return self.aggregate(f, weight=weight, alpha=-alpha, beta=beta, axis=axis, keepdims=keepdims)

class ProductTNormTensor(TNormTensor0D, AdditiveTNormTensor):
    __init__ = __init__
    @staticmethod
    def _check_u(u):
        return tf.Assert(tf.reduce_all(tf.shape(u) == [0]), ('ValueError',))
    class _g(metaclass=Operation):
        def signature(x, /): pass
        def operation(x, /):
            return - tf.math.log(x)
        @safe_gradient
        def gradient(x, /):
            return - tf.math.reciprocal(x)
    class _ginv(metaclass=Operation):
        def signature(x, /): pass
        def operation(x, /):
            return tf.math.exp(-x)
        @safe_gradient
        def gradient(x, /):
            return - tf.math.exp(-x)
    @staticmethod
    @_fuzzy_binary
    def operation(x, y, /):
        return product(x, y)
    @staticmethod
    @_fuzzy_binary
    def residuum(x, y, /):
        return product_residuum(x, y)
    @staticmethod
    @_fuzzy_binary
    def equivalence(x, y, /):
        return product_equivalence(x, y)
    def __call__(self, *args):
        match len(args):
            case 0:
                return self._1
            case 1:
                return args[0]
            case 2:
                return self.operation(*args)
            case _:
                return tf.reduce_prod(tf.stack(args, axis=0), axis=0)

class LukasiewiczTNormTensor(TNormTensor0D, AdditiveTNormTensor):
    __init__ = __init__
    @staticmethod
    def _check_u(u):
        return tf.Assert(tf.reduce_all(tf.shape(u) == [0]), ('ValueError',))
    class _g(metaclass=Operation):
        def signature(x, /): pass
        def operation(x, /):
            return relu(1. - x)
    class _ginv(metaclass=Operation):
        def signature(x, /): pass
        def operation(x, /):
            return clip(1. - x)
    def g_(self, x, /):
        return safe_multiply(relu(x), clip_gradient(self.scale))
    def ginv_(self, x, /):
        return clip(safe_divide(x, clip_gradient(self.scale)))
    @staticmethod
    @_fuzzy_binary
    def operation(x, y, /):
        return lukasiewicz_tnorm(x, y)
    @staticmethod
    @_fuzzy_binary
    def residuum(x, y, /):
        return lukasiewicz_residuum(x, y)
    @staticmethod
    @_fuzzy_binary
    def disjunction(x, y, /):
        return bounded_add(x, y)
    @staticmethod
    @_fuzzy_binary
    def difference(x, y, /):
        return bounded_subtract(x, y)
    @staticmethod
    @_fuzzy_binary
    def equivalence(x, y, /):
        return lukasiewicz_equivalence(x, y)
    @staticmethod
    def cosymmetric_difference(x, y, /):
        return additive_negation(LukasiewiczTNormTensor.coequivalence(x, y))
    coequivalence = equivalence
    symmetric_difference = cosymmetric_difference
    def __call__(self, *args):
        match len(args):
            case 0:
                return self._1
            case 1:
                return args[0]
            case 2:
                return self.operation(*args)
            case _:
                return relu(tf.reduce_sum(tf.stack(args, axis=0), axis=0) - len(args) + 1.)
    def loss_negation(self, loss, /):
        return relu(1. - loss)

class SchweizerSklarTNormTensor(TNormTensor1D, AdditiveTNormTensor):
    default_params = staticmethod(dict(p=0.))
    u: tf.Tensor = np.array([0.])
    __init__ = __init__
    @staticmethod
    def _check_kwargs(p):
        tf.Assert(tf.reduce_all(tf.math.is_finite(p)), ('ValueError',))
    @staticmethod
    def _check_u(u):
        return tf.Assert((tf.shape(u)[0] == 1) & (tf.reduce_all(tf.math.is_finite(u))), ('ValueError',))
    class _g(metaclass=StaticWhereOperation):
        def signature(x, u, /): pass
        def condition(x, u, /):
            return tf.math.abs(u) <= _epsilon
        class negative(metaclass=Operation):
            def operation(x, u, /):
                    return (1. - tf.math.pow(x, u)) / u
            @safe_gradient
            def gradient(x, u, /):
                    return [
                        - tf.math.pow(x, u - 1.),
                        tf.math.xdivy(tf.math.multiply_no_nan(1. - tf.math.xlogy(u, x), tf.math.pow(x, u)) - 1., tf.math.square(u))
                    ]
        class positive(metaclass=Operation):
            def operation(x, u, /):
                    ulogx = tf.math.xlogy(u, x)
                    return -tf.math.log(x) * (1. + ulogx / 2. * (1. + ulogx / 3.))
            @safe_gradient
            def gradient(x, u, /):
                    ulogx = tf.math.xlogy(u, x)
                    return [-(1. + ulogx * (ulogx / 2. + 1.)) / x, -(tf.math.log(x)**2 * (0.5 + ulogx * (1. / 3. + ulogx / 8.)))]
    class _ginv(metaclass=StaticWhereOperation):
        def signature(x, u, /): pass
        def condition(x, u, /):
            return (tf.math.abs(u) <= _epsilon) | (tf.math.multiply_no_nan(x, u) > 1.)
        class negative(metaclass=Operation):
            def operation(x, u, /):
                return tf.math.pow(tf.maximum(1. - tf.math.multiply_no_nan(x, u), 0.), tf.math.reciprocal(u))
            @safe_gradient
            def gradient(x, u, /):
                ux = tf.math.multiply_no_nan(x, u)
                ux_ = tf.maximum(1. - ux, 0.)
                uinv = tf.math.reciprocal(u)
                df_dx = - tf.math.pow(ux_, uinv - 1.)
                return [
                    df_dx,
                    tf.math.multiply_no_nan(tf.math.xlogy(ux_, ux_) + tf.where(x == float('inf'), tf.constant(0., dtype=ux.dtype), ux), df_dx) / tf.math.square(u)
                ]
        class positive(metaclass=Operation):
            def operation(x, u, /):
                return tf.where(
                    tf.math.abs(u) <= _epsilon, 
                    tf.math.multiply_no_nan(1. - tf.math.multiply_no_nan(tf.math.square(x), u) / 2., tf.math.exp(-x)),
                    0.
                )
            @safe_gradient
            def gradient(x, u, /):
                e = -tf.math.exp(-x)
                ux = tf.math.multiply_no_nan(x, u)
                cond = tf.math.abs(u) <= _epsilon
                return [
                    tf.where(cond, tf.math.multiply_no_nan(1. - tf.math.multiply_no_nan((x - 2.) / 2., ux), e), 0.),
                    tf.where(cond, tf.math.multiply_no_nan(tf.math.square(x) / 2. * (1. - tf.math.multiply_no_nan((3 * x - 8.) / 6., ux)), e), 0.),
                ]

class HamacherTNormTensor(TNormTensor1Dexp, AdditiveTNormTensor):
    default_params = staticmethod(dict(p=0.))
    u: tf.Tensor = np.array([-np.inf])
    __init__ = __init__
    @staticmethod
    def _check_kwargs(p):
        tf.Assert(tf.reduce_all(tf.math.logical_and(tf.math.is_finite(p), p >= 0.)), ('ValueError',))
    @staticmethod
    def _check_u(u):
        return tf.Assert((tf.shape(u)[0] == 1) & (tf.reduce_all(tf.math.is_finite(u) | (u == -float('inf')))), ('ValueError',))
    class _g(metaclass=StaticWhereOperation):
        def signature(x, u, /): pass
        def condition(x, u, /):
            p = tf.math.exp(u)
            y = tf.math.reciprocal(x) - 1.
            return tf.math.multiply_no_nan(y, p) <= _epsilon
        class negative(metaclass=Operation):
            def operation(x, u, /):
                    p = tf.math.exp(u)
                    y = tf.math.reciprocal(x) - 1.
                    return tf.math.log1p(p * y) / p
            @safe_gradient
            def gradient(x, u, /):
                    p = tf.math.exp(u)
                    y = tf.math.reciprocal(x) - 1.
                    py = p * y
                    b = 1. + py
                    return [
                        - tf.math.reciprocal(tf.math.multiply_no_nan(b, tf.math.square(x))),
                        (1. - tf.math.reciprocal(b) - tf.math.log1p(py)) / p
                    ]
        class positive(metaclass=Operation):
            def operation(x, u, /):
                    p = tf.math.exp(u)
                    y = tf.math.reciprocal(x) - 1.
                    return y * (1. - tf.math.multiply_no_nan(y, p) / 2.)
            @safe_gradient
            def gradient(x, u, /):
                    p = tf.math.exp(u)
                    y = tf.math.reciprocal(x) - 1.
                    return [
                        - tf.math.pow(x, -2.) * (1. - tf.math.multiply_no_nan(y, p)), 
                        - tf.math.multiply_no_nan(tf.math.square(y), p) / 2.
                    ]
    class _ginv(metaclass=StaticWhereOperation):
        def signature(x, u, /): pass
        def condition(x, u, /):
            p = tf.math.exp(u)
            return tf.math.multiply_no_nan(x, p) <= _epsilon
        class negative(metaclass=Operation):
            def operation(x, u, /):
                    p = tf.math.exp(u)
                    return p * tf.math.reciprocal(p + tf.math.exp(p * x) - 1.)
            @safe_gradient
            def gradient(x, u, /):
                    p = tf.math.exp(u)
                    px = p * x
                    e = tf.math.exp(px)
                    a = tf.math.pow(e + p - 1., -2.)
                    return [
                        - tf.math.multiply_no_nan(tf.math.square(p) * e, a),
                        tf.math.multiply_no_nan(p * (e - px * e - 1.), a)
                    ]
        class positive(metaclass=Operation):
            def operation(x, u, /):
                    p = tf.math.exp(u)
                    return tf.math.reciprocal(x * (1. + tf.math.multiply_no_nan(x, p) / 2.) + 1.)
            @safe_gradient
            def gradient(x, u, /):
                    p = tf.math.exp(u)
                    px = tf.math.multiply_no_nan(x, p)
                    a = tf.math.square(x * (1. + px / 2.) + 1.)
                    return [
                        - (1. + px) / a,
                        tf.math.multiply_no_nan(tf.math.square(x), p) / a / 2.
                    ]

class FrankTNormTensor(TNormTensor1Dexp, AdditiveTNormTensor):
    default_params = staticmethod(dict(p=1.))
    u: tf.Tensor = np.array([0.])
    __init__ = __init__
    @staticmethod
    def _check_kwargs(p):
        tf.Assert(tf.reduce_all(tf.math.logical_and(tf.math.is_finite(p), p > 0.)), ('ValueError',))
    @staticmethod
    def _check_u(u):
        return tf.Assert((tf.shape(u)[0] == 1) & (tf.reduce_all(tf.math.is_finite(u))), ('ValueError',))
    class _g(metaclass=StaticWhereOperation):
        def signature(x, u, /): pass
        def condition(x, u, /):
            return (tf.math.abs(u) <= _epsilon) | (x <= _epsilon)
        class negative(metaclass=Operation):
            def operation(x, u, /):
                    return -tf.math.log((tf.math.exp(u * x) - 1.) / (tf.math.exp(u) - 1.))
            @safe_gradient
            def gradient(x, u, /):
                    e = 1. - tf.math.exp(- u * x)
                    return [
                        - u / e,
                        tf.math.reciprocal(1. - tf.math.exp(-u)) - x / e
                    ]
        class positive(metaclass=Operation):
            def operation(x, u, /):
                    ux = u * x
                    return tf.where(
                        tf.math.abs(u) <= _epsilon,
                        tf.math.polyval([(1. - tf.math.square(x)) / 24., -(x - 1.) / 2., -tf.math.log(x)], u),
                        - tf.math.log(ux / tf.math.expm1(u)) - ux / 2.
                        )
            @safe_gradient
            def gradient(x, u, /):
                    p = tf.math.exp(u)
                    return [
                        tf.math.polyval([- x / 12., tf.constant(-0.5, dtype=x.dtype), - tf.math.reciprocal(x)], u),
                        tf.where(
                            tf.math.abs(u) <= _epsilon, 
                            tf.math.polyval([
                                (1. - tf.math.square(x)) / 12., tf.constant(0., dtype=x.dtype),
                                (1. - x) / 2.
                            ], u),
                            tf.math.polyval([
                                tf.constant(-0.5, dtype=x.dtype), 
                                (p * (u - 1.) + 1.) / ((p - 1.) * u)
                            ], x),
                        )
                    ]
    class _ginv(metaclass=StaticWhereOperation):
        def signature(x, u, /): pass
        def condition(x, u, /):
            return tf.math.abs(u) <= _epsilon
        class negative(metaclass=Operation):
            def operation(x, u, /):
                    p = tf.math.exp(u)
                    return tf.math.log((p - 1.) * tf.math.exp(-x) + 1.) / u
            @safe_gradient
            def gradient(x, u, /):
                    e = tf.math.exp(x)
                    p = tf.math.exp(u)
                    a = 1. + (p - 1.) / e
                    cond = x == 0.
                    return [
                        (tf.math.reciprocal(a) - 1.) / u,
                        tf.math.reciprocal(tf.where(cond, tf.constant(1., dtype=x.dtype), tf.math.exp(x - u) * a) * u) - tf.where(cond, u, tf.math.log(a)) / tf.math.square(u)
                    ]
        class positive(metaclass=Operation):
            def operation(x, u, /):
                    e = tf.math.exp(-x)
                    return e + e * (1. - e) * u / 2.
            @safe_gradient
            def gradient(x, u, /):
                    e = tf.math.exp(-x)
                    return [
                        - e + e * (e - 0.5) * u,
                        e * tf.math.polyval([
                            tf.math.polyval(list(map(partial(tf.constant, dtype=x.dtype), [2., -3., 1.])), e) / 3.,
                            (1. - e) / 2.
                        ], u)
                    ]

class YagerTNormTensor(TNormTensor1Dexp, AdditiveTNormTensor):
    default_params = staticmethod(dict(p=1.))
    u: tf.Tensor = np.array([0.])
    __init__ = __init__
    @staticmethod
    def _check_kwargs(p):
        tf.Assert(tf.reduce_all(tf.math.logical_and(tf.math.is_finite(p), p > 0.)), ('ValueError',))
    @staticmethod
    def _check_u(u):
        return tf.Assert((tf.shape(u)[0] == 1) & (tf.reduce_all(tf.math.is_finite(u))), ('ValueError',))
    class _g(metaclass=Operation):
        def signature(x, u, /): pass
        def operation(x, u, /):
            return tf.math.pow(1. - x, tf.math.exp(u))
        gradient = safe_gradient(Operation.gradient_from_callable(operation).operation)
    class _ginv(metaclass=Compose):
        def operation_0(x, u, /):
            return Compose.Item(upper_clip(x), u)
        class operation_1(metaclass=Operation):
            def signature(x, u, /): pass
            def operation(x, u, /):
                return 1. - tf.math.pow(x, tf.math.exp(-u))
            @safe_gradient
            def gradient(x, u, /):
                p_ = tf.math.exp(-u)
                return [
                    tf.where(x <= 1., - p_ * tf.math.pow(x, p_ - 1.), 0.),
                    tf.where(x <= 1., tf.math.xlogy(p_ * tf.math.pow(x, p_), x), 0.)
                ]

class AczelAlsinaTNormTensor(TNormTensor1Dexp, AdditiveTNormTensor):
    default_params = staticmethod(dict(p=1.))
    u: tf.Tensor = np.array([0.])
    __init__ = __init__
    @staticmethod
    def _check_kwargs(p):
        tf.Assert(tf.reduce_all(tf.math.logical_and(tf.math.is_finite(p), p > 0.)), ('ValueError',))
    @staticmethod
    def _check_u(u):
        return tf.Assert((tf.shape(u)[0] == 1) & (tf.reduce_all(tf.math.is_finite(u))), ('ValueError',))
    class _g(metaclass=Operation):
        def signature(x, u, /): pass
        def operation(x, u, /):
            return tf.math.pow(-tf.math.log(x), tf.math.exp(u))
        @safe_gradient
        def gradient(x, u, /):
            p = tf.math.exp(u)
            _1 = tf.constant(1., dtype=x.dtype)
            log = tf.math.log(x) * tf.where(x == 1., _1, -_1)
            return [
                - p / tf.math.multiply_no_nan(tf.math.pow(log, 1. - p), x),
                tf.math.xlogy(p * tf.math.pow(log, p), log)
            ]
    class _ginv(metaclass=Operation):
        def signature(x, u, /): pass
        def operation(x, u, /):
            p_ = tf.math.exp(-u)
            return tf.math.exp(-tf.math.pow(x, p_))
        @safe_gradient
        def gradient(x, u, /):
            p_ = tf.math.exp(-u)
            xp = tf.math.pow(x, p_)
            e = tf.math.exp(- xp - u)
            return [
                - tf.math.multiply_no_nan(tf.math.pow(x, p_ - 1.), e),
                tf.math.xlogy(tf.math.multiply_no_nan(xp, e), x)
            ]

class DombiTNormTensor(TNormTensor1Dexp, AdditiveTNormTensor):
    default_params = staticmethod(dict(p=1.))
    u: tf.Tensor = np.array([0.])
    __init__ = __init__
    @staticmethod
    def _check_kwargs(p):
        tf.Assert(tf.reduce_all(tf.math.logical_and(tf.math.is_finite(p), p > 0.)), ('ValueError',))
    @staticmethod
    def _check_u(u):
        return tf.Assert((tf.shape(u)[0] == 1) & (tf.reduce_all(tf.math.is_finite(u))), ('ValueError',))
    class _g(metaclass=Operation):
        def signature(x, u, /): pass
        def operation(x, u, /):
            p = tf.math.exp(u)
            return tf.math.pow((1. - x) / x, p)
        @safe_gradient
        def gradient(x, u, /):
            p = tf.math.exp(u)
            a = tf.nn.relu(tf.math.reciprocal(x) - 1.)
            return [
                - p / tf.math.multiply_no_nan(tf.math.pow(tf.math.reciprocal(a), p - 1.), tf.math.square(x)),
                tf.math.multiply_no_nan(p, tf.math.xlogy(tf.math.pow(a, p), a))
            ]
    class _ginv(metaclass=Operation):
        def signature(x, u, /): pass
        def operation(x, u, /):
            return tf.math.reciprocal(tf.math.pow(x, tf.math.exp(-u)) + 1.)
        @safe_gradient
        def gradient(x, u, /):
            p_ = tf.math.exp(-u)
            xp = tf.math.pow(x, p_)
            a = tf.math.pow(1. + xp, -2.)
            return [
                - p_ * tf.math.multiply_no_nan(tf.math.pow(x, p_ - 1.), a),
                p_ * tf.math.xlogy(tf.math.multiply_no_nan(xp, a), x)
            ]
            return [
                - p_ * tf.math.pow(x, p_ - 1.) / a,
                p_ * tf.math.xlogy(xp, x) / a
            ]

class SugenoWeberTNormTensor(TNormTensor1Dexpm1, AdditiveTNormTensor):
    default_params = staticmethod(dict(p=0.))
    u: tf.Tensor = np.array([0.])
    __init__ = __init__
    @staticmethod
    def _check_kwargs(p):
        tf.Assert(tf.reduce_all(tf.math.logical_and(tf.math.is_finite(p), p > -1.)), ('ValueError',))
    @staticmethod
    def _check_u(u):
        return tf.Assert((tf.shape(u)[0] == 1) & (tf.reduce_all(tf.math.is_finite(u))), ('ValueError',))
    class _g(metaclass=StaticWhereOperation):
        def signature(x, u, /): pass
        def condition(x, u, /):
            return (tf.math.abs(u) <= _epsilon)
        class negative(metaclass=Operation):
            def operation(x, u, /):
                    p = tf.math.expm1(u)
                    return 1. - tf.math.log1p(p * x) / u
            @safe_gradient
            def gradient(x, u, /):
                    p = tf.math.expm1(u)
                    px = p * x
                    cond = x == 1.
                    _px = tf.where(cond, tf.constant(0., dtype=x.dtype), px)
                    return [
                        - p / (u * (px + 1.)),
                        tf.where(x == 1., u, tf.math.log1p(px)) / tf.math.square(u) - (_px + x) / ((_px + 1.) * u)
                    ]
        class positive(metaclass=Operation):
            def operation(x, u, /):
                    return (1. - x) * (1. - u * x / 2. * (1. - u * (2. * x + 1.) / 3.))
            @safe_gradient
            def gradient(x, u, /):
                    _x = 1. - x
                    return [
                        - 1. + u * ((x - 0.5) + u * (x * _x - (1. / 6.))),
                        _x * (- x / 2. * (1. - 2. * u * (2. * x + 1.) / 3.))
                    ]
    class _ginv(metaclass=Compose):
        class operation_1(metaclass=StaticWhereOperation):
            def signature(x, u, /): pass
            def condition(x, u, /):
                return (tf.math.abs(u) <= _epsilon)
            class negative(metaclass=Operation):
                def signature(x, u, /): pass
                def operation(x, u, /):
                    return tf.math.expm1(u * x) / tf.math.expm1(u)
                gradient = safe_gradient(Operation.gradient_from_callable(operation).operation)
            class positive(metaclass=Operation):
                def signature(x, u, /): pass
                def operation(x, u, /):
                    return x * (1. + u / 2. * (x - 1.) * (1. + u / 6. * (2. * x - 1.)))
                gradient = safe_gradient(Operation.gradient_from_callable(operation).operation)
        def operation_0(x, u, /):
            return Compose.Item(relu(1. - x), u)

class SoftProductTNormTensor(TNormTensor0D, AdditiveTNormTensor):
    __init__ = __init__
    @staticmethod
    def _check_u(u):
        return tf.Assert(tf.reduce_all(tf.shape(u) == [0]), ('ValueError',))
    class _g(metaclass=Operation):
        def signature(x, /): pass
        def operation(x, /):
            p = tf.cast(np.expm1(10.), x.dtype)
            return 10. - tf.math.log1p(p * x)
        @safe_gradient
        def gradient(x, /):
            u = 10.
            p = tf.cast(np.expm1(10.), x.dtype)
            return [- p / (p * x + 1.)]
    class _ginv(metaclass=Compose):
        class operation_1(metaclass=Operation):
            def signature(x, /): pass
            def operation(x, /):
                return tf.math.expm1(10. * x) / tf.cast(np.expm1(10.), x.dtype)
            gradient = safe_gradient(Operation.gradient_from_callable(operation).operation)
        def operation_0(x, /):
            return relu(1. - x / 10.)

class SigmoidTNormTensor(TNormTensor0D, AdditiveTNormTensor):
    __init__ = __init__
    @staticmethod
    def _check_u(u):
        return tf.Assert(tf.reduce_all(tf.shape(u) == [0]), ('ValueError',))
    class _g(metaclass=Operation):
        def signature(x, /): pass
        def operation(x, /):
            return tf.math.reciprocal(x) - 1.
        @safe_gradient
        def gradient(x, /):
            return [-tf.math.pow(x, -2.)]
    class _ginv(metaclass=Operation):
        def signature(x, /): pass
        def operation(x, /):
            return tf.math.reciprocal(x + 1.)
        @safe_gradient
        def gradient(x, /):
            return [-tf.math.pow(x + 1., -2.)]
    def loss_negation(self, loss, /):
        return tf.math.reciprocal(loss)
    def loss_disjunction(self, x, y, /):
        return (x * y) / (x + y)
    def exp(self, x, /):
        return tf.math.exp(x)
    def log(self, x, /):
        return tf.math.log(x)

class PiecewiseAdditiveTNormTensor(TNormTensor0D, AdditiveTNormTensor):
    split: tf.Tensor
    length: tf.Tensor
    num: tf.Tensor
    def __init__(
        self, /, values=None, split=None, *, length=None, num=None, 
        bound=None, ceil=None, scale=None, dtype='float32'
    ):
        if values is not None and length is not None:
            raise TypeError
        if values is None and length is None:
            values = 'linear'
        if isinstance(values, (str, dict, LogicalTensor)):
            values = as_tnorm_tensor(values, type=AdditiveTNormTensor)
        elif values is not None and not tf.is_tensor(values):
            values = tf.convert_to_tensor(values)
        if isinstance(values, TNormTensor):
            if num is None and split is None:
                raise TypeError
            if num is not None:
                if not tf.is_tensor(num):
                    num = tf.convert_to_tensor(num)
                if not num.dtype.is_integer:
                    raise TypeError
            _bound = values.bound
            values = values.g(tf.range(1., tf.cast(num, dtype) + 1.) / tf.cast(num, dtype) if split is None else split[1:])[::-1]
            _bound = (
                tf.cond(
                    tf.math.is_finite(_bound), 
                    lambda: _bound, 
                    lambda: (
                        (2. * values[-1] - values[-2]) if split is None 
                        else (values[-1] + (values[-1] - values[-2]) / (split[2] - split[1]) * (split[1] - split[0]))
                    )
                )
                if ceil is None else tf.cast(ceil, values.dtype)
            )
            values = tf.concat([values, [_bound]], 0)
        elif ceil is not None:
            raise ValueError
        elif num is not None:
            raise TypeError
        if values is None:
            values = tf.concat([[0.], tf.cumsum(length)], 0)
        else:
            length = values[1:] - values[:-1]
        with tf.control_dependencies([tf.Assert(tf.rank(length) == 1, ('',))]):
            num = tf.size(length)
        if split is None:
            split = tf.range(num + 1, dtype=dtype) / tf.cast(num, dtype)
            length_0 = tf.ones([num], dtype=dtype) / tf.cast(num, dtype)
        else:
            length_0 = split[1:] - split[:-1]
        split = tf.stack([split, values])
        length = tf.stack([length_0, length])
        with tf.control_dependencies([
            tf.Assert((tf.rank(split) == 2) & (tf.rank(length) == 2) & (num > 0), ('',)),
            tf.Assert(
                tf.reduce_all((tf.shape(split) == [2, num + 1])) 
            &   tf.reduce_all((tf.shape(length) == [2, num]))
            , ('',)),
            tf.Assert(
                tf.math.is_strictly_increasing(split[0])
            &   tf.math.is_strictly_increasing(split[1])
            &   (split[0, 0] == 0.) & (split[0, -1] == 1.)
            &   (split[1, 0] == 0.) & tf.math.is_finite(split[1, -1])
            , ('',))
        ]):
            self.split, self.length, self.num = tf.cast(split, dtype), tf.cast(length, dtype), num
        if bound is not None:
            if scale is not None:
                raise TypeError
            if not tf.is_tensor(bound):
                bound = tf.convert_to_tensor(bound)
            if not bound.dtype.is_floating:
                raise TypeError
            with tf.control_dependencies([
                tf.Assert(tf.rank(bound) == 0, ('',)),
                tf.Assert((bound > 0.) & tf.math.is_finite(bound), ('',))
            ]):
                scale = tf.cast(bound, dtype) / self.split[1, -1]
        __init__(self, dtype=dtype, scale=scale)
    def rescale(self, /, operation, *args, **kwargs):
        args = tf.nest.map_structure(lambda _: tf.cast(_, self.dtype), args)
        other = type(self).__new__(type(self))
        other.__dict__.update(self.__dict__ | dict(scale=operation(self.scale, *args, **kwargs)))
        return other
    @staticmethod
    def _check_u(u):
        return tf.Assert(tf.reduce_all(tf.shape(u) == [0]), ('ValueError',))
    def __repr__(self):
        return "%s(values=%s, split=%s, scale=%s, dtype=%r)" % (
            type(self).__name__[:-6], _numpy_repr(self.split[1]), _numpy_repr(self.split[0]), 
            _numpy_repr(self.scale), self.dtype
        )
    @staticmethod
    @tf.function(reduce_retracing=True)
    @tf.custom_gradient
    def _g(x, split, length, n):
        from .operation.util import _no_variables, _empty_gradient, _fill_none_gradient
        epsilon = tf.stop_gradient(config.epsilon)
        epsilon_0 = tf.stop_gradient(config.epsilon_0)
        varepsilon = tf.stop_gradient(config.varepsilon)
        clip = tf.stop_gradient(config.clip)
        test_0, test_1 = x >= 0., x <= 1.
        with tf.control_dependencies([tf.Assert(tf.reduce_all(test_0 & test_1), ('',))]):
            i = tf.reshape(tf.clip_by_value(tf.searchsorted(split[0], tf.reshape(x, [-1])) - 1, 0, n - 1), tf.shape(x))
            j = n - i - 1
            a = tf.gather(length[0], i)
            b = tf.gather(split[0], i + 1)
            alpha = tf.gather(length[1], j)
            beta = tf.gather(split[1], j)
            x1 = b - x
            y0 = tf.math.divide(x1, a)
            y = tf.minimum(beta + y0 * alpha, split[1, -1])
        @_no_variables
        def grad(u):
            if not isinstance(u, tf.Tensor): u = tf.convert_to_tensor(u)
            u_pos, u_neg = u > 0., u < 0.
            correct = tf.stop_gradient(tf.cond(
                epsilon_0 == 1., 
                lambda: tf.constant(1., dtype=epsilon_0.dtype),
                lambda: tf.where(
                    (test_1 & (x + varepsilon >= 1.) & u_neg) 
                |   (test_0 & (x <= varepsilon) & u_pos), 
                    epsilon_0, 1.
                )
            ))
            alpha_a = tf.clip_by_value(tf.math.divide(alpha, a), epsilon, clip) * correct
            g0 = tf.where(j == 0, 0., u)
            g1 = safe_multiply(u, alpha_a)
            g2 = tf.math.minimum(tf.math.divide(x1 * alpha_a, a), clip)
            d_x = -g1
            d_split = tf.stack([
                tf.math.unsorted_segment_sum(tf.where(j == 0, 0., g1), i + 1, n + 1),
                tf.math.unsorted_segment_sum(g0, j, n + 1)
            ])
            d_length = [
                - tf.math.unsorted_segment_sum(safe_multiply(u, g2), i, n),
                tf.math.unsorted_segment_sum(safe_multiply(u, y0 * correct), j, n)
            ]
            d_length[0] = tf.concat([[0], d_length[0][1:]], 0)
            d_length = tf.stack(d_length)
            return (d_x, d_split, d_length, None)
        return tf.stop_gradient(y), grad
    @staticmethod
    @tf.function(reduce_retracing=True)
    @tf.custom_gradient
    def _ginv(x, split, length, n):
        from .operation.util import _no_variables, _empty_gradient, _fill_none_gradient
        epsilon = tf.stop_gradient(config.epsilon)
        epsilon_0 = tf.stop_gradient(config.epsilon_0)
        varepsilon = tf.stop_gradient(config.varepsilon)
        clip = tf.stop_gradient(config.clip)
        test_0, test_1 = x >= 0., x <= split[1, -1]
        with tf.control_dependencies([tf.Assert(tf.reduce_all(test_0), ('',))]):
            i = tf.reshape(tf.clip_by_value(tf.searchsorted(split[1], tf.reshape(x, [-1])) - 1, 0, n - 1), tf.shape(x))
            j = n - i - 1
            a = tf.gather(length[1], i)
            b = tf.gather(split[1], i)
            alpha = tf.gather(length[0], j)
            beta = tf.gather(split[0], j + 1)
            x1 = x - b
            y0 = tf.math.divide(x1, a)
            y = tf.maximum(beta - y0 * alpha, 0.)
        @_no_variables
        def grad(u):
            if not isinstance(u, tf.Tensor): u = tf.convert_to_tensor(u)
            u_pos, u_neg = u > 0., u < 0.
            correct = tf.stop_gradient(tf.cond(
                epsilon_0 == 1., 
                lambda: tf.constant(1., dtype=epsilon_0.dtype),
                lambda: tf.where(
                    (test_1 & (x + varepsilon >= split[1, -1]) & u_neg) 
                |   (test_0 & (x <= varepsilon) & u_pos), 
                    epsilon_0, 1.
                )
            ))
            fill = tf.stop_gradient(tf.cond(
                epsilon == 0., 
                lambda: tf.constant(0., dtype=epsilon.dtype),
                lambda: tf.where(u_pos, epsilon, 0.)
            ))
            alpha_a = tf.clip_by_value(tf.math.divide(alpha, a), epsilon, clip) * correct
            g0 = tf.where(test_1 & (i != 0), u, 0.)
            g1 = safe_multiply(u, tf.where(test_1, alpha_a, fill))
            g2 = tf.math.minimum(tf.math.divide(tf.math.multiply(x1, alpha_a), a), clip)
            g2 = tf.where(test_1, g2, fill)
            g3 = tf.where(test_1, -y0, 0.)
            d_x = -g1
            d_split = tf.stack([
                tf.math.unsorted_segment_sum(g0, j + 1, n + 1),
                tf.math.unsorted_segment_sum(tf.where(i != 0, g1, 0.), i, n + 1)
            ])
            d_length = [
                tf.math.unsorted_segment_sum(safe_multiply(u, g3), j, n),
                tf.math.unsorted_segment_sum(safe_multiply(u, g2), i, n)
            ]
            d_length[0] = tf.concat([[0], d_length[0][1:]], 0)
            d_length = tf.stack(d_length)
            return (d_x, d_split, d_length, None)
        return tf.stop_gradient(y), grad
    @tf.function(reduce_retracing=True)
    def _g_(self, x, /):
        cls = type(self)
        scale = self.scale
        u = self.split, self.length, self.num
        y = cls._g(x, *u)
        shape = tf.broadcast_dynamic_shape(tf.shape(y), tf.shape(scale))
        y, scale = tf.broadcast_to(y, shape), tf.broadcast_to(scale, shape)
        return safe_multiply(y, clip_gradient(scale))
    @tf.function(reduce_retracing=True)
    def _ginv_(self, x, /):
        cls = type(self)
        scale = self.scale
        u = self.split, self.length, self.num
        shape = tf.broadcast_dynamic_shape(tf.shape(x), tf.shape(scale))
        x, scale = tf.broadcast_to(x, shape), tf.broadcast_to(scale, shape)
        return cls._ginv(safe_divide(x, clip_gradient(scale)), *u)
    @tf.function(reduce_retracing=True)
    def _g_v1(self, x, /):
        n = self.num
        i = tf.reshape(tf.clip_by_value(tf.searchsorted(self.split[0], tf.reshape(x, [-1])) - 1, 0, n - 1), tf.shape(x))
        j = n - i - 1
        a = tf.gather(self.length[0], i)
        b = tf.gather(self.split[0], i)
        alpha = tf.gather(self.length[1], j)
        beta = tf.gather(self.split[1], j)
        return tf.clip_by_value(1. - (x - b) / a, 0., 1.) * alpha + beta
    @tf.function(reduce_retracing=True)
    def _ginv_v1(self, x, /):
        n = self.num
        i = tf.reshape(tf.clip_by_value(tf.searchsorted(self.split[1], tf.reshape(x, [-1])) - 1, 0, n - 1), tf.shape(x))
        j = n - i - 1
        a = tf.gather(self.length[1], i)
        b = tf.gather(self.split[1], i)
        alpha = tf.gather(self.length[0], j)
        beta = tf.gather(self.split[0], j)
        return tf.clip_by_value(1. - safe_divide(x - b, a), 0., 1.) * alpha + beta
    @tf.function(reduce_retracing=True)
    def _g_v2(self, x, /):
        split, length, n = self.split, self.length, self.num
        from .operation.util import _no_variables, _empty_gradient, _fill_none_gradient
        epsilon = tf.stop_gradient(config.epsilon)
        epsilon_0 = tf.stop_gradient(config.epsilon_0)
        varepsilon = tf.stop_gradient(config.varepsilon)
        clip = tf.stop_gradient(config.clip)
        test_0, test_1 = x >= 0., x <= 1.
        with tf.control_dependencies([tf.Assert(tf.reduce_all(test_0 & test_1), ('',))]):
            i = tf.reshape(tf.clip_by_value(tf.searchsorted(split[0], tf.reshape(x, [-1])) - 1, 0, n - 1), tf.shape(x))
            j = n - i - 1
            a = tf.gather(length[0], i)
            b = tf.gather(split[0], i + 1)
            alpha = tf.gather(length[1], j)
            beta = tf.gather(split[1], j)
            x1 = b - x
            y0 = safe_divide(x1, a)
            return tf.minimum(beta + y0 * alpha, split[1, -1])
    @tf.function(reduce_retracing=True)
    def _ginv_v2(self, x, /):
        split, length, n = self.split, self.length, self.num
        from .operation.util import _no_variables, _empty_gradient, _fill_none_gradient
        epsilon = tf.stop_gradient(config.epsilon)
        epsilon_0 = tf.stop_gradient(config.epsilon_0)
        varepsilon = tf.stop_gradient(config.varepsilon)
        clip = tf.stop_gradient(config.clip)
        test_0, test_1 = x >= 0., x <= split[1, -1]
        with tf.control_dependencies([tf.Assert(tf.reduce_all(test_0), ('',))]):
            i = tf.reshape(tf.clip_by_value(tf.searchsorted(split[1], tf.reshape(x, [-1])) - 1, 0, n - 1), tf.shape(x))
            j = n - i - 1
            a = tf.gather(length[1], i)
            b = tf.gather(split[1], i)
            alpha = tf.gather(length[0], j)
            beta = tf.gather(split[0], j + 1)
            x1 = x - b
            y0 = safe_divide(x1, a)
            return tf.maximum(beta - y0 * alpha, 0.)
    def convexity_regularization(self, /):
        f_ = self.length[1] / self.length[0] / tf.reduce_sum(self.length[1])
        f__ = (f_[1:] - f_[:-1]) / self.length[0, :-1]
        return tf.reduce_mean(relu(-f__))
    def concavity_regularization(self, /):
        f_ = self.length[1] / self.length[0] / tf.reduce_sum(self.length[1])
        f__ = (f_[1:] - f_[:-1]) / self.length[0, :-1]
        return tf.reduce_mean(relu(f__))
    def regularity_regularization(self, /):
        f_ = self.length[1] / self.length[0] / tf.reduce_sum(self.length[1])
        f__ = (f_[1:] - f_[:-1]) / self.length[0, :-1]
        f___ = (f__[1:] - f__[:-1]) / self.length[0, :-2]
        return minimum(tf.reduce_mean(relu(f___)), tf.reduce_mean(relu(-f___)))

def _generic_g_case(cls):
    def g(x, u):
        u_shape = tf.shape(u)[0]
        with tf.control_dependencies([
            tf.Assert(u_shape == cls.u_dim, ('',)),
            cls._check_u(u)
        ]):
            u = tf.cond(u_shape == cls.u_dim, lambda: u, lambda: tf.zeros([cls.u_dim, 0], dtype=u.dtype))
            return cls._g(x, *tf.unstack(u, axis=0, num=cls.u_dim))
    return g

def _generic_ginv_case(cls):
    def ginv(x, u):
        u_shape = tf.shape(u)[0]
        with tf.control_dependencies([
            tf.Assert(u_shape == cls.u_dim, ('',)),
            cls._check_u(u)
        ]):
            u = tf.cond(u_shape == cls.u_dim, lambda: u, lambda: tf.zeros([cls.u_dim, 0], dtype=u.dtype))
            return cls._ginv(x, *tf.unstack(u, axis=0, num=cls.u_dim))
    return ginv

class GenericAdditiveTNormTensor(AdditiveTNormTensor, metaclass=GenericLogicalType):
    u_dim = staticmethod(None)
    default_params = staticmethod(None)
    _register = {
        'product': ProductTNormTensor,
        'lukasiewicz': LukasiewiczTNormTensor,
        'schweizer-sklar' : SchweizerSklarTNormTensor,
        'hamacher' : HamacherTNormTensor,
        'frank' : FrankTNormTensor,
        'yager' : YagerTNormTensor,
        'aczel-alsina' : AczelAlsinaTNormTensor,
        'dombi' : DombiTNormTensor,
        'sugeno-weber' : SugenoWeberTNormTensor,
        'soft_product' : SoftProductTNormTensor,
        'sigmoid' : SigmoidTNormTensor,
    }
    _alias = {
        'linear': 'lukasiewicz'
    }
    _generic_method = dict(
        g_=dict(case=('lukasiewicz',), default='super'),
        ginv_=dict(case=('lukasiewicz',), default='super'),
        operation=dict(case=('product', 'lukasiewicz',), default='super'),
        residuum=dict(case=('product', 'lukasiewicz', ), default='super'),
        equivalence=dict(case=('product', 'lukasiewicz',), default='super'),
        __call__=dict(case=('product', 'lukasiewicz',), default='super'),
        disjunction=dict(case=('lukasiewicz',), default='super'),
        difference=dict(case=('lukasiewicz',), default='super'),
        cosymmetric_difference=dict(case=('lukasiewicz',), default='super'),
        loss_negation=dict(case=('lukasiewicz', 'sigmoid'), default='super'),
        loss_disjunction=dict(case=('sigmoid',), default='super'),
        exp=dict(case=('sigmoid',), default='super'),
        log=dict(case=('sigmoid',), default='super')
    )
    @classmethod
    def _process_generic_args(cls, method, /, u=None, *, scale=None, dtype='float32', **kwargs):
        if u is None:
            reg = cls._register
            u = tf.cast(switch_case(method, {m: partial(getattr, reg[m], 'u') for m in reg}), dtype)
        return (), dict(u=u, scale=scale, dtype=dtype, **kwargs)
    def decode(self, method):
        cls = type(self)._register[method]
        return cls(u=self.u, scale=self.scale, dtype=self.dtype)
    def _check_u(self, u, /):
        reg = type(self)._register
        return switch_case(self.method, {m: partial(reg[m]._check_u, u) for m in reg})
    def _check_p(self, /, **kwargs):
        reg = type(self)._register
        return switch_case(self.method, {m: partial(reg[m]._check_p, **kwargs) for m in reg})
    _g = staticmethod(switch_case_operation({m: _generic_g_case(cls) for m, cls in _register.items()}))
    @tf.function(reduce_retracing=True)
    def _g_(self, x, /):
        with tf.control_dependencies([
            tf.Assert(tf.reduce_all(x <= 1.) & tf.reduce_all(x >= 0.), ('UndefinedError',))
        ]):
            scale = self.scale
            y = type(self)._g(self.method, x, self.u)
            shape = tf.broadcast_dynamic_shape(tf.shape(y), tf.shape(scale))
            y, scale = tf.broadcast_to(y, shape), tf.broadcast_to(scale, shape)
            return relu(safe_multiply(y, clip_gradient(scale)))
    _ginv = staticmethod(switch_case_operation({m: _generic_ginv_case(cls) for m, cls in _register.items()}))
    @tf.function(reduce_retracing=True)
    def _ginv_(self, x, /):
        with tf.control_dependencies([
            tf.Assert(tf.reduce_all(x >= 0.), ('UndefinedError',))
        ]):
            scale = self.scale
            shape = tf.broadcast_dynamic_shape(tf.shape(x), tf.shape(scale))
            x, scale = tf.broadcast_to(x, shape), tf.broadcast_to(scale, shape)
            return clip(type(self)._ginv(self.method, safe_divide(x, clip_gradient(scale)), self.u))
    def rescale(self, /, operation, *args, **kwargs):
        args = tf.nest.map_structure(lambda _: tf.cast(_, self.dtype), args)
        return type(self)(method=self.method, u=self.u, scale=operation(self.scale, *args, **kwargs), dtype=self.dtype)
    def __repr__(self):
        return "%s(method=%s, u=%s, scale=%s, dtype=%r)" % (
            type(self).__name__[:-6], _numpy_repr(self.method), _numpy_repr(self.u), _numpy_repr(self.scale), self.dtype
        )

class _PartialTNorm:
    def __init__(self, cls, x, method, u, scale, dtype, fun):
        self.cls, self.x, self.method, self.u, self.scale, self.dtype, self.fun = cls, x, method, u, scale, dtype, fun
    def __call__(self):
        kwargs = dict(u=self.u if not issubclass(self.cls, TNormTensor0D) else None, scale=self.scale, dtype=self.dtype)
        return getattr(self.cls(**kwargs), self.fun)(self.x)

class MixedAdditiveTNormTensor(AdditiveTNormTensor):
    method: tf.Tensor
    u: Union[tf.Tensor, tf.RaggedTensor]
    scale: Union[tf.Tensor, tf.RaggedTensor]
    processes: Union[int, None]
    def __repr__(self):
        return "AdditiveTNorm(\n    method=%s,\n    u=%s,\n    scale=%s,\n    dtype=%r\n)" % (
            _numpy_repr(self.method).replace('\n', '\n    '), 
            _numpy_repr(self.u).replace('\n', '\n    '), 
            _numpy_repr(self.scale).replace('\n', '\n    '), 
            self.dtype
        )
    def __init__(self, /, method='product', u=None, *, scale=None, dtype='float32', processes=...):
        self.method = method = tf.cast(method, tf.string)
        self.dtype = dtype
        self._1 = tf.constant(1., dtype=dtype)
        self._0 = tf.constant(0., dtype=dtype)
        u = tf.cast(u, dtype) if u is not None else tf.zeros(tf.shape(method), dtype=dtype)
        scale = scale = tf.cast(scale, dtype) if scale is not None else tf.constant(1., dtype=dtype)
        rank = tf.rank(method)
        u = tf.cond(tf.rank(u) == rank, lambda: tf.expand_dims(u, -1), lambda: u)
        method_shape, u_shape, scale_shape = tf.shape(method), tf.shape(u), tf.shape(scale)
        with tf.control_dependencies([
            tf.Assert(tf.reduce_all(method_shape == u_shape[:rank]) & tf.reduce_all(method_shape == scale_shape[:rank]), ('',))
        ]):
            shape = tf.broadcast_dynamic_shape(tf.concat([u_shape[:rank], u_shape[rank + 1:]], 0), scale_shape)
            u = tf.broadcast_to(u, tf.concat([shape[:rank], [u_shape[rank]], shape[rank:]], 0))
            scale = tf.broadcast_to(scale, shape)
            self.u = u
            self.scale = scale
            if processes is ...:
                processes = None
            self.processes = processes
    def rescale(self, /, operation, *args, **kwargs):
        args = tf.nest.map_structure(lambda _: tf.cast(_, self.dtype), args)
        return type(self)(
            method=self.method, u=self.u, scale=operation(self.scale, *args, **kwargs), 
            dtype=self.dtype, processes=self.processes
        )
    @staticmethod
    @tf.function(reduce_retracing=True)
    def _g(x, method, u, scale, dtype):
        return tf.case([
            (method == name, _PartialTNorm(cls, x, method, u, scale, dtype, '_g_'))
            for name, cls in [(name, cls) for name, cls in _tnorm_register.items() if name not in ('additive', 'piecewise', 'generic', 'pseudo') and issubclass(cls, AdditiveTNormTensor)]
        ])
    @staticmethod
    @tf.function(reduce_retracing=True)
    def _ginv(x, method, u, scale, dtype):
        return tf.case([
            (method == name, _PartialTNorm(cls, x, method, u, scale, dtype, '_ginv_'))
            for name, cls in [(name, cls) for name, cls in _tnorm_register.items() if name not in ('additive', 'piecewise', 'generic', 'pseudo') and issubclass(cls, AdditiveTNormTensor)]
        ])
    @tf.function(reduce_retracing=True)
    def _g_(self, x, processes, /):
        cls = type(self)
        method, u, scale, dtype = self.method, self.u, self.scale, self.dtype
        scalar = tf.rank(method) == 0
        x, method, u, scale = tf.cond(
            scalar, 
            lambda: (tf.expand_dims(x, tf.maximum(tf.rank(x) - tf.rank(scale), 0)), tf.expand_dims(method, 0), tf.expand_dims(u, 0), tf.expand_dims(scale, 0)), 
            lambda: (x, method, u, scale)
        )
        shape, rank = tf.shape(method), tf.rank(method)
        n = tf.reduce_prod(shape)
        xshape = tf.broadcast_dynamic_shape(tf.shape(x), tf.where(tf.range(tf.rank(scale)) < rank, tf.shape(scale), 1))
        x = tf.broadcast_to(x, xshape)
        batch_num = tf.maximum(tf.rank(x) - tf.rank(scale), 0)
        x, method, u, scale = (
            tf.reshape(x, tf.concat([tf.shape(x)[:batch_num], [-1], tf.shape(x)[batch_num + rank:]], 0)), 
            tf.reshape(method, [-1]),
            tf.reshape(u, tf.concat([[-1], tf.shape(u)[rank:]], 0)), 
            tf.reshape(scale, tf.concat([[-1], tf.shape(scale)[rank:]], 0))
        )
        u = tf.transpose(u, perm=tf.concat([[1, 0], tf.range(tf.rank(u))[2:]], 0))
        index, unique_method, inv, counts = _groupby_str(tf.range(n), method)
        perm = tf.concat([[batch_num], tf.range(batch_num), tf.range(batch_num + 1, tf.rank(x))], 0)
        result = tf.map_fn(
            lambda i: tf.transpose(cls._g(
                tf.gather(x, index[i], axis=batch_num), 
                unique_method[i], 
                tf.gather(u, index[i], axis=1), 
                tf.gather(scale, index[i]), 
                dtype
            ), perm=perm), 
            elems=tf.range(tf.size(unique_method)),
            fn_output_signature=tf.RaggedTensorSpec(shape=None, ragged_rank=0, dtype=dtype),
            parallel_iterations=processes
        )
        result = tf.gather_nd(result, inv)
        result = tf.transpose(result, perm=tf.concat([tf.range(1, batch_num + 1), [0], tf.range(batch_num + 1, tf.rank(result))], 0))
        result = tf.reshape(result, tf.concat([xshape[:batch_num], xshape[batch_num + tf.cast(scalar, batch_num.dtype):]], 0))
        return result
    @tf.function(reduce_retracing=True)
    def _ginv_(self, x, processes, /):
        cls = type(self)
        method, u, scale, dtype = self.method, self.u, self.scale, self.dtype
        scalar = tf.rank(method) == 0
        x, method, u, scale = tf.cond(
            scalar, 
            lambda: (tf.expand_dims(x, tf.maximum(tf.rank(x) - tf.rank(scale), 0)), tf.expand_dims(method, 0), tf.expand_dims(u, 0), tf.expand_dims(scale, 0)), 
            lambda: (x, method, u, scale)
        )
        shape, rank = tf.shape(method), tf.rank(method)
        n = tf.reduce_prod(shape)
        xshape = tf.broadcast_dynamic_shape(tf.shape(x), tf.where(tf.range(tf.rank(scale)) < rank, tf.shape(scale), 1))
        with tf.control_dependencies([
            tf.Assert(tf.rank(x) <= tf.size(xshape), ('',))
        ]):
            x = tf.broadcast_to(x, xshape)
            batch_num = tf.maximum(tf.rank(x) - tf.rank(scale), 0)
            x, method, u, scale = (
                tf.reshape(x, tf.concat([tf.shape(x)[:batch_num], [-1], tf.shape(x)[batch_num + rank:]], 0)), 
                tf.reshape(method, [-1]),
                tf.reshape(u, tf.concat([[-1], tf.shape(u)[rank:]], 0)), 
                tf.reshape(scale, tf.concat([[-1], tf.shape(scale)[rank:]], 0))
            )
            u = tf.transpose(u, perm=tf.concat([[1, 0], tf.range(tf.rank(u))[2:]], 0))
            index, unique_method, inv, counts = _groupby_str(tf.range(n), method)
            perm = tf.concat([[batch_num], tf.range(batch_num), tf.range(batch_num + 1, tf.rank(x))], 0)
            result = tf.map_fn(
                lambda i: tf.transpose(cls._ginv(
                    tf.gather(x, index[i], axis=batch_num), 
                    unique_method[i], 
                    tf.gather(u, index[i], axis=1), 
                    tf.gather(scale, index[i]), 
                    dtype
                ), perm=perm), 
                elems=tf.range(tf.size(unique_method)),
                fn_output_signature=tf.RaggedTensorSpec(shape=None, ragged_rank=0, dtype=dtype),
                parallel_iterations=processes
            )
            result = tf.gather_nd(result, inv)
            result = tf.transpose(result, perm=tf.concat([tf.range(1, batch_num + 1), [0], tf.range(batch_num + 1, tf.rank(result))], 0))
            result = tf.reshape(result, tf.concat([xshape[:batch_num], xshape[batch_num + tf.cast(scalar, batch_num.dtype):]], 0))
            return result
    def g(self, x):
        x = tf.cast(x, self.dtype)
        output_shape = tf.broadcast_static_shape(x.shape, self.scale.shape)
        processes = int(self.processes) if self.processes is not None else current_ncpu()
        return self._g_(x, processes)
    def ginv(self, x):
        x = tf.cast(x, self.dtype)
        output_shape = tf.broadcast_static_shape(x.shape, self.scale.shape)
        processes = int(self.processes) if self.processes is not None else current_ncpu()
        return self._ginv_(x, processes)
    def g_(self, x):
        return self.g(1. - x)
    def ginv_(self, x):
        return 1. - self.ginv(x)

_tnorm_register = {
    'minimum': MinimumTNormTensor,
    'godel': MinimumTNormTensor,
    'product': ProductTNormTensor,
    'lukasiewicz': LukasiewiczTNormTensor,
    'linear': LukasiewiczTNormTensor,
    'schweizer-sklar' : SchweizerSklarTNormTensor,
    'hamacher' : HamacherTNormTensor,
    'frank' : FrankTNormTensor,
    'yager' : YagerTNormTensor,
    'aczel-alsina' : AczelAlsinaTNormTensor,
    'dombi' : DombiTNormTensor,
    'sugeno-weber' : SugenoWeberTNormTensor,
    'soft_product' : SoftProductTNormTensor,
    'sigmoid' : SigmoidTNormTensor,
    'additive': MixedAdditiveTNormTensor,
    'generic': GenericAdditiveTNormTensor,
    'pseudo': PseudoAdditiveTNormTensor,
    'piecewise': PiecewiseAdditiveTNormTensor
}

@_as_decorator(TNormTensor, input=(str, type))
def as_tnorm_tensor(name='product', **kwargs):
    if isinstance(name, str):
        if name not in _tnorm_register:
            name = name.replace('_', '-')
        if name not in _tnorm_register:
            raise NotImplementedError
        name = _tnorm_register[name]
    if not isinstance(name, type):
        raise TypeError
    if not issubclass(name, TNormTensor):
        raise ValueError
    return name(**kwargs)



