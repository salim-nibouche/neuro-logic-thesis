
import tensorflow as tf, numpy as np, math, inspect
from functools import wraps

from .core import SemanticOperation, Operation, CachedOperation, StaticWhereOperation, WhereOperation, OrientedOperation, NoGradientWhere
from .globals import CACHE, VOID, EMPTY, _epsilon, _varepsilon, _fill_nan, _noise, _clip, _oriented_gradient
from .transform import clip_gradient as _clip_gradient

@tf.function(reduce_retracing=True)
def _rotation(epsilon):
    return tf.stop_gradient(tf.cond(
        tf.reduce_all(epsilon == 0.),
        lambda: tf.constant(1., dtype=epsilon.dtype),
        lambda: tf.stack([[tf.math.cos(epsilon), tf.math.sin(epsilon)], [-tf.math.sin(epsilon), tf.math.cos(epsilon)]])
    ))

@tf.function(reduce_retracing=True)
def _rotate(rotation, x, transpose=False):
    return tf.cond(
        tf.rank(rotation) == 0, lambda: x,
        lambda: tf.transpose(tf.matmul(tf.transpose(rotation), tf.transpose(tf.expand_dims(x, 0)), transpose_a=not transpose))[0]
    )

@tf.function(reduce_retracing=True)
def _boolean_choice(shape, dtype='float32'):
    return tf.stop_gradient(tf.cast(tf.random.uniform(shape, maxval=2, dtype='int32'), dtype))

@tf.function(reduce_retracing=True)
def _sgn_choice(shape, dtype='float32'):
    _1 = tf.constant(1., dtype=dtype)
    return tf.stop_gradient(tf.where(tf.random.uniform(shape, maxval=2, dtype='int32') == 1, _1, -_1))

@tf.function(reduce_retracing=True)
def _uniform_angle(shape, *args, dtype='float32'):
    if len(args) > 2:
        raise ValueError
    if len(args) == 0:
        args = (0., 1.)
    elif len(args) == 1:
        args = (0., args[0])
    return tf.random.uniform(shape, *(a * (math.pi / 2.) for a in args), dtype=dtype)

@tf.function(reduce_retracing=True)
def _equals(x, y, varepsilon=_varepsilon):
    return tf.cond(varepsilon == 0., lambda: x == y, lambda: tf.math.abs(x - y) <= varepsilon)

def _expand(x, /, rank, dtype='float32'):
    x = tf.cast(x, dtype)
    return tf.reshape(x, tf.concat([tf.shape(x), tf.ones([rank], dtype=rank.dtype)], 0))

def _one(dtype='float32'):
    return tf.constant(1., dtype=dtype)

def _zero(dtype='float32'):
    return tf.constant(0., dtype=dtype)

def _01(dtype='float32'):
    return tf.constant(0., dtype=dtype), tf.constant(1., dtype=dtype)

def _locals(vars=(), const_vars=()):
    if set(vars) & set(const_vars):
        raise ValueError
    frame = inspect.currentframe()
    try:
        dic = frame.f_back.f_locals
    finally:
        del frame
    return {key: dic[key] for key in vars}, {key: dic[key] for key in const_vars}

def _gradient_unstack(fun):
    signature = inspect.signature(fun)
    num = sum(p.kind in (p.POSITIONAL_OR_KEYWORD, p.POSITIONAL_ONLY) for p in signature.parameters.values())
    @wraps(fun)
    def fun_(*args, **kwargs):
        return tuple(tf.unstack(fun(*args, **kwargs), num=num))
    return fun_

class relu(metaclass=OrientedOperation):
    def signature(x, /, *, varepsilon=_varepsilon): pass
    def operation(x, /):
        return tf.maximum(x, 0.)
    def gradient(x, /):
        return [tf.cast(x >= 0., x.dtype)]
    def increasing_gradient(x, /):
        return [tf.ones_like(x)]
    def decreasing_gradient(x, /, *, varepsilon):
        return [tf.cast(x > tf.cast(varepsilon, x.dtype), x.dtype)]

class clip(metaclass=OrientedOperation):
    def signature(x, /, *, min=0., max=1., varepsilon=_varepsilon): pass
    def cache(x, /, *, min, max, varepsilon):
        min, max, varepsilon = (tf.cast(_, x.dtype) for _ in (min, max, varepsilon))
        return _locals((), ('min', 'max', 'varepsilon'))
    def operation(x, /, *, min, max):
        return tf.clip_by_value(x, min, max)
    def gradient(x, /, *, min, max):
        return [tf.cast((x <= max) & (x >= min), x.dtype)]
    def increasing_gradient(x, /, *, min, max, varepsilon):
        return [tf.cast(x < max - varepsilon, x.dtype)]
    def decreasing_gradient(x, /, *, min, max, varepsilon):
        return [tf.cast(x > min + varepsilon, x.dtype)]

class upper_clip(metaclass=OrientedOperation):
    def signature(x, /, *, max=1., varepsilon=_varepsilon): pass
    def cache(x, /, *, max, varepsilon):
        max, varepsilon = (tf.cast(_, x.dtype) for _ in (max, varepsilon))
        return _locals((), ('max', 'varepsilon'))
    def operation(x, /, *, max):
        return tf.minimum(x, max)
    def gradient(x, /, *, max):
        return [tf.cast(x <= max, x.dtype)]
    def increasing_gradient(x, /, *, max, varepsilon):
        return [tf.cast(x < max - varepsilon, x.dtype)]
    def decreasing_gradient(x, /):
        return [tf.ones_like(x)]

class lower_clip(metaclass=OrientedOperation):
    def signature(x, /, *, min=0., varepsilon=_varepsilon): pass
    def cache(x, /, *, min, varepsilon):
        min, varepsilon = (tf.cast(_, x.dtype) for _ in (min, varepsilon))
        return _locals((), ('min', 'varepsilon'))
    def operation(x, /, *, min):
        return tf.maximum(x, min)
    def gradient(x, /, *, min):
        return [tf.cast(x >= min, x.dtype)]
    def increasing_gradient(x, /, *, min, varepsilon):
        return [tf.ones_like(x)]
    def decreasing_gradient(x, /, *, min, varepsilon):
        return [tf.cast(x > min + varepsilon, x.dtype)]

class clip_gradient(metaclass=Operation):
    def signature(x, /, *, clip=_clip, fill_nan=_fill_nan, noise=_noise): pass
    def operation(x, /, *, clip=_clip, fill_nan=_fill_nan, noise=_noise):
        return x
    def derivative(u, x, /, *, clip=_clip, fill_nan=_fill_nan, noise=_noise):
        return tf.nest.pack_sequence_as((x,), _clip_gradient(u, clip=clip, fill_nan=fill_nan, noise=noise))

def safe_gradient(*a, clip=_clip, fill_nan=_fill_nan, noise=_noise):
    def decorator(gradient):
        @wraps(gradient)
        def gradient_(*args, **kwargs):
            return _clip_gradient(gradient(*args, **kwargs), clip=clip, fill_nan=fill_nan, noise=noise)
        return gradient_
    return decorator(*a) if a else decorator

class soft_relu(metaclass=Operation):
    def signature(x, /): pass
    def operation(x, /):
        return tf.maximum(x, 0.)
    def gradient(x, /):
        return [tf.ones_like(x)]

class soft_clip(metaclass=Operation):
    def signature(x, /): pass
    def operation(x, /):
        return tf.clip_by_value(x, 0., 1.)
    def gradient(x, /):
        return [tf.ones_like(x)]

class minimum(metaclass=OrientedOperation):
    def signature(x, y, /, *, eq, leq, neq_grad, epsilon=_epsilon, varepsilon=_varepsilon): pass
    def cache(x, y, /, *, epsilon, varepsilon):
        eq = _equals(x, y, tf.cast(varepsilon, x.dtype))
        leq = x - y < varepsilon
        neq_grad = tf.cast(tf.stack([leq, ~leq]), x.dtype)
        epsilon = tf.cast(epsilon, x.dtype)
        return _locals((), ('eq', 'leq', 'neq_grad', 'epsilon'))
    def operation(x, y, /, *, epsilon):
        return tf.math.minimum(x, y)
    @_gradient_unstack
    def gradient(x, y, /, *, eq, neq_grad):
        choice = _boolean_choice(tf.shape(x), x.dtype)
        choice = tf.stack([choice, 1. - choice])
        return tf.where(eq, choice, neq_grad)
    @_gradient_unstack
    def increasing_gradient(x, y, /, *, eq, neq_grad):
        return tf.where(eq, 0.5, neq_grad)
    @_gradient_unstack
    def decreasing_gradient(x, y, /, *, epsilon, eq, leq, neq_grad):
        choice = _boolean_choice(tf.shape(x), x.dtype)
        choice = tf.stack([choice, 1. - choice])
        rotation = _uniform_angle(tf.shape(x), epsilon, dtype=x.dtype)
        rotation = _rotation(tf.where(leq, -rotation, rotation))
        return tf.where(eq, choice, _rotate(rotation, neq_grad))

class maximum(metaclass=OrientedOperation):
    def signature(x, y, /, *, eq, geq, neq_grad, epsilon=_epsilon, varepsilon=_varepsilon): pass
    def cache(x, y, /, *, epsilon, varepsilon):
        eq = _equals(y, x, tf.cast(varepsilon, x.dtype))
        geq = y - x < varepsilon
        neq_grad = tf.cast(tf.stack([geq, ~geq]), x.dtype)
        epsilon = tf.cast(epsilon, x.dtype)
        return _locals((), ('eq', 'geq', 'neq_grad', 'epsilon'))
    def operation(x, y, /, *, epsilon):
        return tf.math.maximum(x, y)
    @_gradient_unstack
    def gradient(x, y, /, *, eq, neq_grad):
        choice = _boolean_choice(tf.shape(x), x.dtype)
        choice = tf.stack([choice, 1. - choice])
        return tf.where(eq, choice, neq_grad)
    @_gradient_unstack
    def increasing_gradient(x, y, /, *, epsilon, eq, geq, neq_grad):
        choice = _boolean_choice(tf.shape(x), x.dtype)
        choice = tf.stack([choice, 1. - choice])
        rotation = _uniform_angle(tf.shape(x), epsilon, dtype=x.dtype)
        rotation = _rotation(tf.where(geq, -rotation, rotation))
        return tf.where(eq, choice, _rotate(rotation, neq_grad))
    @_gradient_unstack
    def decreasing_gradient(x, y, /, *,  eq, neq_grad):
        return tf.where(eq, 0.5, neq_grad)

@tf.function(reduce_retracing=True)
@tf.custom_gradient
def _reduce_min(x, axis, orientation, varepsilon, epsilon):
    from .util import _no_variables, _empty_gradient, _fill_none_gradient
    rank = tf.rank(x)
    with tf.control_dependencies([
        tf.Assert(tf.rank(axis) == 0, ('',)),
        tf.Assert((- rank <= axis) & (axis < rank), ('',))
    ]):
        axis = axis % rank
    y = tf.reduce_min(x, axis=axis)
    @_no_variables
    def grad(u):
        if not isinstance(u, tf.Tensor): u = tf.convert_to_tensor(u)
        v = tf.broadcast_to(tf.expand_dims(u, axis), tf.shape(x))
        mask = x - tf.expand_dims(y, axis) <= varepsilon
        _0 = tf.constant(0., dtype=v.dtype)
        fill = tf.cond(orientation, lambda: tf.where(v <= _0, v * tf.stop_gradient(epsilon), _0), lambda: _0)
        d = tf.where(mask, v, fill)
        return (d, None, None, None, None)
    return tf.stop_gradient(y), grad

@tf.function(reduce_retracing=True)
@tf.custom_gradient
def _reduce_max(x, axis, orientation, varepsilon, epsilon):
    from .util import _no_variables, _empty_gradient, _fill_none_gradient
    rank = tf.rank(x)
    with tf.control_dependencies([
        tf.Assert(tf.rank(axis) == 0, ('',)),
        tf.Assert((- rank <= axis) & (axis < rank), ('',))
    ]):
        axis = axis % rank
    y = tf.reduce_max(x, axis=axis)
    @_no_variables
    def grad(u):
        if not isinstance(u, tf.Tensor): u = tf.convert_to_tensor(u)
        v = tf.broadcast_to(tf.expand_dims(u, axis), tf.shape(x))
        mask = tf.expand_dims(y, axis) - x <= varepsilon
        _0 = tf.constant(0., dtype=v.dtype)
        fill = tf.cond(orientation, lambda: tf.where(v >= _0, v * tf.stop_gradient(epsilon), _0), lambda: _0)
        d = tf.where(mask, v, fill)
        return (d, None, None, None, None)
    return tf.stop_gradient(y), grad

@tf.function(reduce_retracing=True)
@tf.custom_gradient
def _cummin(x, axis, orientation, varepsilon, epsilon):
    from .util import _no_variables, _empty_gradient, _fill_none_gradient
    rank = tf.rank(x)
    with tf.control_dependencies([
        tf.Assert(tf.rank(axis) == 0, ('',)),
        tf.Assert((- rank <= axis) & (axis < rank), ('',))
    ]):
        axis = axis % rank
    perm = tf.concat([[axis], tf.range(axis), tf.range(axis + 1, rank)], 0)
    perm_= tf.concat([tf.range(1, axis + 1), [0], tf.range(axis + 1, rank)], 0)
    y = tf.cond(axis == 0, lambda: x, lambda: tf.transpose(x, perm))
    y = tf.scan(tf.math.minimum, y, reverse=False)
    y = tf.cond(axis == 0, lambda: y, lambda: tf.transpose(y, perm_))
    @_no_variables
    def grad(u):
        if not isinstance(u, tf.Tensor): u = tf.convert_to_tensor(u)
        u_ = tf.expand_dims(u, axis)
        y_ = tf.expand_dims(y, axis)
        x_ = tf.expand_dims(x, axis + 1)
        r_ = tf.reshape(tf.range(tf.shape(x)[axis]), tf.concat([[-1], tf.ones([rank - axis - 1], dtype='int32')], 0))
        r = tf.expand_dims(r_, 1)
        mask = x_ - y_ <= varepsilon
        _0 = tf.constant(0., dtype=u.dtype)
        fill = tf.cond(orientation, lambda: tf.where(u_ <= _0, u_ * tf.stop_gradient(epsilon), _0), lambda: _0)
        d = tf.reduce_sum(tf.where(r <= r_, tf.where(mask, u_, fill), _0), axis=axis + 1)
        return (d, None, None, None, None)
    return tf.stop_gradient(y), grad

@tf.function(reduce_retracing=True)
@tf.custom_gradient
def _cummax(x, axis, orientation, varepsilon, epsilon):
    from .util import _no_variables, _empty_gradient, _fill_none_gradient
    rank = tf.rank(x)
    with tf.control_dependencies([
        tf.Assert(tf.rank(axis) == 0, ('',)),
        tf.Assert((- rank <= axis) & (axis < rank), ('',))
    ]):
        axis = axis % rank
    perm = tf.concat([[axis], tf.range(axis), tf.range(axis + 1, rank)], 0)
    perm_= tf.concat([tf.range(1, axis + 1), [0], tf.range(axis + 1, rank)], 0)
    y = tf.cond(axis == 0, lambda: x, lambda: tf.transpose(x, perm))
    y = tf.scan(tf.math.maximum, y, reverse=False)
    y = tf.cond(axis == 0, lambda: y, lambda: tf.transpose(y, perm_))
    @_no_variables
    def grad(u):
        if not isinstance(u, tf.Tensor): u = tf.convert_to_tensor(u)
        u_ = tf.expand_dims(u, axis)
        y_ = tf.expand_dims(y, axis)
        x_ = tf.expand_dims(x, axis + 1)
        r_ = tf.reshape(tf.range(tf.shape(x)[axis]), tf.concat([[-1], tf.ones([rank - axis - 1], dtype='int32')], 0))
        r = tf.expand_dims(r_, 1)
        mask = y_ - x_ <= varepsilon
        _0 = tf.constant(0., dtype=u.dtype)
        fill = tf.cond(orientation, lambda: tf.where(u_ >= _0, u_ * tf.stop_gradient(epsilon), _0), lambda: _0)
        d = tf.reduce_sum(tf.where(r <= r_, tf.where(mask, u_, fill), _0), axis=axis + 1)
        return (d, None, None, None, None)
    return tf.stop_gradient(y), grad

def _process_minmax_args(x, axis, orientation, varepsilon, epsilon):
    if not tf.is_tensor(x):
        x = tf.convert_to_tensor(x)
    if not x.dtype.is_floating:
        raise TypeError
    if not tf.is_tensor(axis):
        axis = tf.convert_to_tensor(axis)
    if not axis.dtype.is_integer:
        raise TypeError
    axis = tf.cast(axis, 'int32')
    if not tf.is_tensor(orientation):
        orientation = tf.convert_to_tensor(orientation)
    if orientation.dtype != 'bool':
        raise TypeError
    if not tf.is_tensor(varepsilon):
        varepsilon = tf.convert_to_tensor(varepsilon)
    if not varepsilon.dtype.is_floating:
        raise TypeError
    if not tf.is_tensor(epsilon):
        epsilon = tf.convert_to_tensor(epsilon)
    if not epsilon.dtype.is_floating:
        raise TypeError
    with tf.control_dependencies([tf.Assert((tf.rank(varepsilon) == 0) & (tf.rank(epsilon) == 0), ('',))]):
        varepsilon = tf.cast(varepsilon, x.dtype)
        epsilon = tf.cast(epsilon, x.dtype)
    return x, axis, orientation, varepsilon, epsilon

def reduce_min(x, /, *, axis=-1, keepdims=False, orientation=_oriented_gradient, varepsilon=_varepsilon, epsilon=_epsilon):
    x, axis, orientation, varepsilon, epsilon = _process_minmax_args(x, axis, orientation, varepsilon, epsilon)
    keepdims = bool(keepdims)
    y = _reduce_min(x, axis, orientation, varepsilon, epsilon)
    if keepdims:
        y = tf.expand_dims(y, axis)
    return y

def reduce_max(x, /, *, axis=-1, keepdims=False, orientation=_oriented_gradient, varepsilon=_varepsilon, epsilon=_epsilon):
    x, axis, orientation, varepsilon, epsilon = _process_minmax_args(x, axis, orientation, varepsilon, epsilon)
    keepdims = bool(keepdims)
    y = _reduce_max(x, axis, orientation, varepsilon, epsilon)
    if keepdims:
        y = tf.expand_dims(y, axis)
    return y

def cummin(x, /, *, axis=-1, reverse=False, orientation=_oriented_gradient, varepsilon=_varepsilon, epsilon=_epsilon):
    x, axis, orientation, varepsilon, epsilon = _process_minmax_args(x, axis, orientation, varepsilon, epsilon)
    reverse = bool(reverse)
    if reverse:
        x = tf.reverse(x, [axis])
    y = _cummin(x, axis, orientation, varepsilon, epsilon)
    if reverse:
        y = tf.reverse(y, [axis])
    return y

def cummax(x, /, *, axis=-1, reverse=False, orientation=_oriented_gradient, varepsilon=_varepsilon, epsilon=_epsilon):
    x, axis, orientation, varepsilon, epsilon = _process_minmax_args(x, axis, orientation, varepsilon, epsilon)
    reverse = bool(reverse)
    if reverse:
        x = tf.reverse(x, [axis])
    y = _cummax(x, axis, orientation, varepsilon, epsilon)
    if reverse:
        y = tf.reverse(y, [axis])
    return y

def infimum(x, y, /, *, epsilon=_epsilon, varepsilon=_varepsilon):
    return clip(minimum(x, y, epsilon=epsilon, varepsilon=varepsilon), varepsilon=varepsilon)

def supremum(x, y, /, *, epsilon=_epsilon, varepsilon=_varepsilon):
    return clip(maximum(x, y, epsilon=epsilon, varepsilon=varepsilon), varepsilon=varepsilon)

class threshold(metaclass=OrientedOperation):
    def signature(x, y, /, *, varepsilon=_varepsilon): pass
    def operation(x, y, /):
        return tf.minimum(x, y)
    def gradient(x, y, /):
        return [tf.cast(x <= y, x.dtype), -x / y * tf.cast(x <= y, x.dtype) + tf.minimum(x, y)]
    def increasing_gradient(x, /, *, varepsilon):
        return [tf.cast(x < 1. - tf.cast(varepsilon, x.dtype), x.dtype)]
    def decreasing_gradient(x, /):
        return [tf.ones_like(x)]


class abs(metaclass=OrientedOperation):
    def signature(x, /, *, sgn, zero, abs, varepsilon=_varepsilon): pass
    def cache(x, /, *, varepsilon):
        sgn = tf.math.sign(x)
        abs = tf.math.abs(x)
        zero = abs <= tf.cast(varepsilon, x.dtype)
        return _locals((), ('sgn', 'zero', 'abs'))
    def operation(x, /, *, abs):
        return abs
    def gradient(x, /, *, sgn, zero):
        return [tf.where(zero, 0., sgn)]
    def increasing_gradient(x, /, *,  sgn, zero):
        return [tf.where(zero, _sgn_choice(tf.shape(x), x.dtype), sgn)]
    decreasing_gradient = gradient

def positive(x, /, varepsilon=_varepsilon):
    return compare(0., x, varepsilon=varepsilon, epsilon=0.)

def negative(x, /, varepsilon=_varepsilon):
    return compare(x, 0., varepsilon=varepsilon, epsilon=0.)

def dirac(x, /, varepsilon=_varepsilon):
    return equals(x, 0., varepsilon=varepsilon, epsilon=0.)

class compare(metaclass=OrientedOperation):
    def signature(x, y, /, *, eq, leq, grad, rotated_grad, epsilon=_epsilon, varepsilon=_varepsilon): pass
    def cache(x, y, /, *, epsilon, varepsilon):
        eq = _equals(x, y, varepsilon)
        leq = x - y <= varepsilon
        grad = _expand([-1., 1.], tf.rank(x), x.dtype)
        rotation = _rotation(_uniform_angle(tf.shape(x), -epsilon / 2., epsilon / 2., dtype=x.dtype))
        rotated_grad = _rotate(rotation, grad)
        epsilon = tf.cast(epsilon, x.dtype)
        return _locals((), ('eq', 'leq', 'grad', 'rotated_grad', 'epsilon'))
    def operation(x, y, /, *, epsilon, leq):
        return tf.cast(leq, x.dtype)
    @_gradient_unstack
    def gradient(x, y, /, *,  eq, grad):
        return tf.where(eq, grad, 0.)
    @_gradient_unstack
    def increasing_gradient(x, y, /, *,  leq, rotated_grad):
        return tf.where(leq, 0., rotated_grad)
    @_gradient_unstack
    def decreasing_gradient(x, y, /, *,  leq, rotated_grad):
        return tf.where(leq, rotated_grad, 0.)

class equals(metaclass=OrientedOperation):
    def signature(x, y, /, *, eq, leq, rotation, epsilon=_epsilon, varepsilon=_varepsilon): pass
    def cache(x, y, /, *, epsilon, varepsilon):
        eq = _equals(x, y, varepsilon)
        leq = x - y <= varepsilon
        rotation = _rotation(_uniform_angle(tf.shape(x), -epsilon / 2., epsilon / 2., dtype=x.dtype))
        epsilon = tf.cast(epsilon, x.dtype)
        return _locals((), ('eq', 'leq', 'rotation', 'epsilon'))
    def operation(x, y, /, *, epsilon, eq):
        return tf.cast(eq, x.dtype)
    def gradient(x, y, /):
        return [tf.zeros_like(x), tf.zeros_like(y)]
    @_gradient_unstack
    def increasing_gradient(x, y, /, *, eq, leq, rotation):
        grad = _rotate(rotation, _expand([-1., 1.], tf.rank(x), x.dtype))
        return tf.where(eq, 0., tf.where(leq, grad, -grad))
    @_gradient_unstack
    def decreasing_gradient(x, y, /, *, eq, rotation):
        choice = _sgn_choice(tf.shape(x), x.dtype)
        return tf.where(eq, _rotate(rotation, tf.stack([choice, -choice])), 0.)

class safe_subtract(metaclass=Operation):
    def signature(x, y, /): pass
    class operation(metaclass=NoGradientWhere):
        def signature(x, y, /): pass
        def condition(x, y, /):
            return ((x == float('inf')) & (y == float('inf'))) | ((x == -float('inf')) & (y == -float('inf')))
        def positive(x, y, /):
            return tf.zeros_like(x)
        def negative(x, y, /):
            return tf.math.subtract(x, y)
    def derivative(u, x, y, /):
        u, = u
        grad = tf.stack([tf.ones_like(x), -tf.ones_like(y)])
        u = tf.broadcast_to(u, tf.shape(grad))
        return tuple(tf.unstack(safe_multiply.operation(u, grad), num=2))

class safe_multiply(metaclass=Operation):
    def signature(x, y, /): pass
    class operation(metaclass=NoGradientWhere):
        def signature(x, y, /): pass
        def condition(x, y, /):
            return (tf.math.is_inf(x) & (y == 0.)) | (tf.math.is_inf(y) & (x == 0.))
        def positive(x, y, /):
            return tf.zeros_like(x)
        def negative(x, y, /):
            return tf.math.multiply(x, y)
    def derivative(u, x, y, /):
        u, = u
        grad = tf.stack([y, x])
        u = tf.broadcast_to(u, tf.shape(grad))
        return tuple(tf.unstack(safe_multiply.operation(u, grad), num=2))

class safe_divide(metaclass=Operation):
    def signature(x, y, /): pass
    class operation(metaclass=NoGradientWhere):
        def signature(x, y, /): pass
        def condition(x, y, /):
            return (tf.math.is_inf(x) & tf.math.is_inf(y)) | ((x == 0.) & (y == 0.))
        def positive(x, y, /):
            return tf.where((x < 0.) ^ (y < 0.), -1., 1.)
        def negative(x, y, /):
            return tf.math.divide(x, y)
    def derivative(u, x, y, /):
        u, = u
        yinv = safe_reciprocal.operation(y)
        grad = tf.stack([yinv, - safe_multiply.operation(safe_divide.operation(x, y), yinv)])
        u = tf.broadcast_to(u, tf.shape(grad))
        return tuple(tf.unstack(safe_multiply.operation(u, grad), num=2))

class safe_reciprocal(metaclass=Operation):
    def signature(x, /): pass
    def operation(x, /):
        return tf.math.reciprocal(x)
    def derivative(u, x, /):
        u, = u
        return (- safe_multiply.operation(u, tf.math.square(safe_reciprocal(x))),)

class safe_exp(metaclass=Operation):
    def signature(x, /): pass
    def operation(x, /):
        return tf.math.exp(x)
    def derivative(u, x, /):
        u, = u
        return (safe_multiply.operation(u, safe_exp(x)),)

class safe_log(metaclass=Operation):
    def signature(x, /): pass
    def operation(x, /):
        return tf.math.log(x)
    def derivative(u, x, /):
        u, = u
        return (safe_multiply.operation(u, safe_reciprocal(x)),)

@tf.function(reduce_retracing=True)
def sigmoid_inv(y, /):
    return tf.math.log(y / (1. - y))

def product(x, y, /):
    return clip(tf.math.multiply(x, y), varepsilon=0.)

def lukasiewicz_tnorm(x, y, /, *, varepsilon=_varepsilon):
    return clip(x + y - 1., varepsilon=varepsilon)

def bounded_add(x, y, /, *, varepsilon=_varepsilon):
    return clip(tf.math.add(x, y), varepsilon=varepsilon)

def bounded_subtract(x, y, /, *, varepsilon=_varepsilon):
    return clip(tf.math.subtract(x, y), varepsilon=varepsilon)

class _minimum_residuum(metaclass=OrientedOperation):
    def signature(x, y, /, *, lneq, y_ind, epsilon=_epsilon, varepsilon=_varepsilon): pass
    def cache(x, y, /, *, epsilon, varepsilon):
        varepsilon = tf.cast(varepsilon, x.dtype)
        lneq = x < y - varepsilon
        y_ind = _expand([0., 1.], tf.rank(x), x.dtype)
        epsilon = tf.cast(epsilon, x.dtype)
        return _locals((), ('epsilon', 'lneq', 'y_ind', 'varepsilon'))
    def operation(x, y, /, *, epsilon):
        return tf.where(x <= y, 1., y)
    @_gradient_unstack
    def gradient(x, y, /, *, lneq, y_ind):
        return tf.where(lneq, 0., y_ind)
    @_gradient_unstack
    def increasing_gradient(x, y, /, *, epsilon, lneq, y_ind):
        rotation = _rotation(_uniform_angle(tf.shape(x), -epsilon, dtype=x.dtype))
        return tf.where(lneq, 0., _rotate(rotation, y_ind))
    @_gradient_unstack
    def decreasing_gradient(x, y, /, *, epsilon, lneq, y_ind, varepsilon):
        a = tf.reshape(tf.constant([-1., 1.], dtype=x.dtype), tf.concat([[2], tf.ones_like(tf.shape(x))], 0))
        choice = _boolean_choice(tf.shape(x), x.dtype)
        rotation = _rotation(_uniform_angle(tf.shape(x), -epsilon/2., epsilon/2., dtype=x.dtype))
        return tf.where(
            _equals(x, y, varepsilon), 
            tf.stack([-choice, 1. - choice]), 
            tf.where(lneq, _rotate(rotation, a), y_ind)
        )

def minimum_residuum(x, y, *, epsilon=_epsilon, varepsilon=_varepsilon):
    return clip(_minimum_residuum(x, y, epsilon=epsilon, varepsilon=varepsilon), varepsilon=0.)

def minimum_difference(x, y, *, epsilon=_epsilon, varepsilon=_varepsilon):
    return clip(1. - minimum_residuum(1. - y, 1. - x, epsilon=epsilon, varepsilon=varepsilon), varepsilon=0.)

def minimum_equivalence(x, y, /, *, epsilon=_epsilon, varepsilon=_varepsilon):
    return clip(maximum(equals(x, y, epsilon=epsilon, varepsilon=varepsilon), minimum(x, y, epsilon=epsilon, varepsilon=varepsilon), epsilon=0., varepsilon=-1.), varepsilon=0.)

def product_residuum(x, y, /):
    return clip(safe_divide(y, x), varepsilon=0.)

def product_equivalence(x, y, /):
    div = safe_divide(y, x)
    return clip(minimum(div, safe_reciprocal(div), epsilon=0., varepsilon=0.), varepsilon=0.)

def lukasiewicz_residuum(x, y, /, *, varepsilon=_varepsilon):
    return clip(y - x + 1., varepsilon=varepsilon)

def lukasiewicz_equivalence(x, y, /, *, varepsilon=_varepsilon):
    return relu(1. - abs(x - y, varepsilon=varepsilon), varepsilon=varepsilon)

_unary = [
    'abs', 'relu', 'clip', 'clip_gradient', 'lower_clip', 'upper_clip', 
    'soft_relu', 'soft_clip', 'dirac', 'negative', 'positive', 'safe_reciprocal', 'sigmoid_inv'
]

_binary = [
    'maximum', 'minimum', 'compare', 'equals', 'threshold', 'bounded_add', 'bounded_subtract', 
    'lukasiewicz_equivalence', 'lukasiewicz_residuum', 'lukasiewicz_tnorm', 
    'infimum', 'supremum', 'minimum_difference', 'minimum_equivalence', 'minimum_residuum', 
    'product', 'product_equivalence', 'product_residuum', 
    'safe_divide', 'safe_multiply', 'safe_subtract'
]
