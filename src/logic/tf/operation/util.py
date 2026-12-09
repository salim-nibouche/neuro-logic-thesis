
import tensorflow as tf, numpy as np, inspect, re
from functools import wraps, partial
from collections import defaultdict
from .globals import EMPTY, VOID, CACHE
from ..util import identity, _print, _print_wraps, _tf_trace

def taylor(f, *args, order=0, watch=None, merge=False, unconnected_gradients=tf.UnconnectedGradients.ZERO, **kwargs):
    args = tf.nest.map_structure(lambda x: x if tf.is_tensor(x) or callable(x) else tf.convert_to_tensor(x), args)
    if order == 0:
        return [f(*args, **kwargs)]
    if watch is None:
        watch = args
    with tf.GradientTape(persistent=not merge and order > 1) as scope:
        scope.watch(watch)
        y = taylor(f, *args, order=order - 1, watch=watch, merge=merge, unconnected_gradients=unconnected_gradients, **kwargs)
    gradient = lambda _: scope.gradient(_, watch, unconnected_gradients=unconnected_gradients)
    y.append(gradient(tf.nest.flatten(y[-1])) if merge else tf.nest.map_structure(gradient, y[-1]))
    return y

safe_multiply = tf.math.multiply_no_nan

def class_wraps(f, suffix=''):
    def decorator(cls):
        for attr in ('__module__', '__doc__'):
            try:
                value = getattr(f, attr)
            except AttributeError:
                pass
            else:
                setattr(cls, attr, value)
        for attr in ('__name__', '__qualname__'):
            try:
                value = getattr(f, attr)
            except AttributeError:
                pass
            else:
                setattr(cls, attr, value + suffix)
        cls.__wrapped__ = f
        return cls
    return decorator

def _attr_wraps(cls, name):
    def decorator(attr):
        attr.__module__ = cls.__module__
        attr.__name__ = name
        attr.__qualname__ = '.'.join([cls.__qualname__, name])
        return attr
    return decorator


def _no_variables(grad):
    @wraps(grad)
    def grad_(*u, variables=None):
        return (
            grad(*u) if variables is None else
            (grad(*u), tf.nest.map_structure(lambda x: None, variables))
        )
    return grad_
def _stop_gradient(s):
    return tf.nest.map_structure(lambda x: tf.stop_gradient(x) if tf.is_tensor(x) else x, s)

def _wrap_operation(op):
    def operation(*args, **kwargs):
        return _stop_gradient(op(*args, **kwargs))
    return operation

def _empty_gradient(args):
    return tf.nest.map_structure(lambda a: None, args)

def _fetch_floating_dtype(struct, default=None):
    dtype = next((_.dtype for _ in tf.nest.flatten(struct) if tf.is_tensor(_) and _.dtype.is_floating), default)
    if dtype is None:
        raise ValueError
    return dtype

def _spawn_dummy(struct):
    return tf.zeros_like(next(_ for _ in tf.nest.flatten(struct) if tf.is_tensor(_) and _.dtype.is_floating))

def _fill_none_gradient(grad, args, fill=None):
    return tf.nest.map_structure(
        lambda g, x: (
            g if tf.is_tensor(x) and x.dtype.is_floating 
            else fill(x) if fill is not None else None
        ), 
        grad, args
    )

def _fill_none_values(values, fill):
    return tf.nest.map_structure(lambda x: x if tf.is_tensor(x) and x.dtype.is_floating else fill(x), values)

def _gradient_from_derivative(cls, sgn, dual=False, meta=None, **kws):
    derivative = cls._callable
    if meta is None:
        meta = type(cls)
    if not dual:
        class gradient(metaclass=meta):
            signature = sgn
            _path = cls._path
            def operation(*args, **kwargs):
                u = (tf.ones_like(next(arg for arg in tf.nest.flatten(args) if tf.is_tensor(arg) and arg.dtype.is_floating)),)
                return derivative(u, *args, **kwargs, **kws)
    else:
        class gradient(metaclass=meta):
            signature = sgn
            _path = cls._path
            def operation(*args, **kwargs):
                u = (-tf.ones_like(next(arg for arg in tf.nest.flatten(args) if tf.is_tensor(arg) and arg.dtype.is_floating)),)
                return tf.nest.map_structure(tf.math.negative, derivative(u, *args, **kwargs, **kws))
    return gradient

def _derivative_signature(signature):
    i, u_name = 1, 'u'
    while u_name in signature.parameters:
        i += 1
        u_name = 'u_%d' % i
    return u_name, signature.replace(parameters=[
        inspect.Parameter(name=u_name, kind=inspect.Parameter.POSITIONAL_ONLY), 
        *signature.parameters.values()
    ])

def _derivative_from_operation(meta, operation, transform=identity, signature=None, path=None):
    if isinstance(operation, meta):
        operation = operation._callable
    if signature is None:
        _, signature = _derivative_signature(inspect.signature(operation))
    class derivative(metaclass=meta):
        _path = path
        locals()['signature'] = signature
        @tf.function(reduce_retracing=True)
        def operation(u, /, *args, **kwargs):
            dtype = _fetch_floating_dtype((u, args))
            dummy = tf.stop_gradient(tf.constant(0., dtype=dtype))
            watched_args = tf.nest.map_structure(lambda x: x if tf.is_tensor(x) and x.dtype.is_floating else dummy, args)
            with tf.GradientTape() as scope:
                scope.watch(watched_args)
                result = _offset_values_multiply(u, operation(*args, **_stop_gradient(kwargs)))
            grad = scope.gradient(result, watched_args, unconnected_gradients=tf.UnconnectedGradients.ZERO)
            return _fill_none_gradient(transform(grad), args, fill=partial(tf.zeros_like, dtype=dtype))
    return derivative

def _gradient_from_operation(meta, operation, transform=identity, signature=None, path=None):
    if isinstance(operation, meta):
        operation = operation._callable
    if signature is None:
        signature = inspect.signature(operation)
    class gradient(metaclass=meta):
        _path = path
        locals()['signature'] = signature
        @tf.function(reduce_retracing=True)
        def operation(*args, **kwargs):
            dtype = _fetch_floating_dtype(args)
            dummy = tf.stop_gradient(tf.constant(0., dtype=dtype))
            watched_args = tf.nest.map_structure(lambda x: x if tf.is_tensor(x) and x.dtype.is_floating else dummy, args)
            with tf.GradientTape() as scope:
                scope.watch(watched_args)
                result = operation(*args, **_stop_gradient(kwargs))
            grad = scope.gradient(result, watched_args, unconnected_gradients=tf.UnconnectedGradients.ZERO)
            return _fill_none_gradient(transform(grad), args, fill=partial(tf.zeros_like, dtype=dtype))
    return gradient

def _derivative_from_gradient(meta, gradient, transform=identity, signature=None, path=None, is_cached=False):
    if isinstance(gradient, meta):
        gradient = gradient._callable
    if signature is None:
        _, signature = _derivative_signature(inspect.signature(gradient))
    sgn = signature
    if not is_cached:
        class derivative(metaclass=meta):
            _path = path
            signature = sgn
            @tf.function(reduce_retracing=True)
            def operation(u, /, *args, **kwargs):
                dtype = _fetch_floating_dtype((u, args))
                grads = tf.stack(tf.nest.flatten(gradient(*args, **_stop_gradient(kwargs))))
                grads = transform(_offset_gradient_multiply(u, grads))
                return _fill_none_gradient(tf.nest.pack_sequence_as(args, tf.unstack(grads, num=len(tf.nest.flatten(args)))), args, fill=partial(tf.zeros_like, dtype=dtype))
    else:
        class derivative(metaclass=meta):
            _path = path
            signature = sgn
            @tf.function(reduce_retracing=True)
            def operation(u, /, cache, *args, **kwargs):
                dtype = _fetch_floating_dtype((u, args))
                grads = tf.stack(tf.nest.flatten(gradient(cache, *args, **_stop_gradient(kwargs))))
                grads = transform(_offset_gradient_multiply(u, grads))
                return _fill_none_gradient(tf.nest.pack_sequence_as(args, tf.unstack(grads, num=len(tf.nest.flatten(args)))), args, fill=partial(tf.zeros_like, dtype=dtype))
    return derivative

@tf.function(reduce_retracing=True)
def _offset_values_multiply(u, values):
    if u is None:
        return tf.nest.flatten(values)
    if not all(_.dtype.is_floating for _ in u):
        dtype = _fetch_floating_dtype(u)
        u = tf.nest.map_structure(lambda _: tf.cast(_, dtype) if not _.dtype.is_floating else _, u)
        values = tf.nest.map_structure(lambda _: tf.cast(_, dtype) if not _.dtype.is_floating else _, values)
    return tf.unstack(safe_multiply(tf.stack(u), tf.stack(tf.nest.flatten(values))), num=len(u))

@tf.function(reduce_retracing=True)
def _offset_gradient_multiply(u, gradient):
    if u is None:
        return gradient
    if not all(_.dtype.is_floating for _ in u):
        dtype = _fetch_floating_dtype(u)
        u = tf.nest.map_structure(lambda _: tf.cast(_, dtype) if not _.dtype.is_floating else _, u)
    return tf.reduce_sum(safe_multiply(tf.expand_dims(tf.stack(u), 1), gradient), axis=0)

@tf.function(reduce_retracing=True)
def _nest_broadcast(args, shape=None):
    args = tf.nest.map_structure(lambda x: x if tf.is_tensor(x) else tf.convert_to_tensor(x) if x is not None else None, args)
    if shape is None:
        flat_args = [arg for arg in tf.nest.flatten(args) if arg is not None]
        shape = tf.shape(flat_args[0])
        for arg in flat_args[1:]:
            shape = tf.broadcast_dynamic_shape(tf.shape(arg), shape)
    args = tf.nest.map_structure(lambda arg: tf.broadcast_to(arg, shape) if arg is not None else None, args)
    return args

def _get_index(operation_name):
    match = re.match(r'^operation(?:_(\d+))?$', operation_name)
    return int(match.group(1) or 0) if match else -1

def _get_method_index(method, operation_name):
    match = re.match(r'^%s_(\d+)$' % method, operation_name)
    return int(match.group(1)) if match else -1

def _equal_default(x, y):
    if x is y:
        return True
    if isinstance(x, (list, tuple)):
        return type(y) == type(x) and len(x) == len(y) and all(_equal_default(v, w) for v, w in zip(x, y))
    if isinstance(x, (str, int, float, np.number, set, frozenset)):
        return x == y
    if isinstance(x, dict):
        return type(y) == type(x) and _equal_default(list(x.items()), list(y.items()))
    if isinstance(x, np.ndarray):
        return isinstance(y, np.ndarray) and np.all(x == y)
    return False

def _combine_signature(*signatures):
    P = inspect.Parameter
    parameters = [list(sig.parameters.values()) for sig in signatures]
    sizes = [defaultdict(int) for _ in parameters]
    N = sum(len(params) for params in parameters)
    for params, s in zip(parameters, sizes):
        for p in params:
            s[p.kind] += 1
    for s in sizes:
        s['pos'] = s[P.POSITIONAL_ONLY] + s[P.POSITIONAL_OR_KEYWORD] + (0. if s[P.VAR_POSITIONAL] else float('inf'))
        s['pos_or_kw'] = s[P.POSITIONAL_ONLY] + s[P.POSITIONAL_OR_KEYWORD]
    pos_only_arity = max(s[P.POSITIONAL_ONLY] for s in sizes)
    if any(s['pos'] < pos_only_arity for s in sizes):
        raise ValueError
    max_pos_or_kw_arity = max(s['pos_or_kw'] for s in sizes)
    pos_names = {
        tuple(
            p.name if p.kind == P.POSITIONAL_OR_KEYWORD else None 
            for p in params if p.kind in (P.POSITIONAL_ONLY, P.POSITIONAL_OR_KEYWORD)
        ) for params in parameters
    }
    pos_names = {names + (None,) * (max_pos_or_kw_arity - len(names)) for names in pos_names}
    pos_names = list(map(set, zip(*pos_names)))
    if any(len(names - {None}) > 1 for names in pos_names[:pos_only_arity]):
        raise ValueError
    pos_or_kw_arity = next(
        (
            i for i in range(pos_only_arity, max_pos_or_kw_arity) 
            if len(pos_names[i]) != 1 or None in pos_names[i]
        ),  max_pos_or_kw_arity
    )
    assert all(len(names) == 1 and None not in names for names in pos_names[pos_only_arity:pos_or_kw_arity])
    for i in range(pos_only_arity, pos_or_kw_arity):
        pos_names[i] = (pos_names[i] - {None}).pop()
    key_only_names = {p.name for params in parameters for p in params[pos_or_kw_arity:] if p.kind in (P.POSITIONAL_OR_KEYWORD, P.KEYWORD_ONLY)}
    pos_key_names = set(pos_names[pos_only_arity: pos_or_kw_arity])
    if key_only_names & pos_key_names:
        raise ValueError
    key_names = key_only_names | pos_key_names
    all_names = key_names.copy()
    for i in range(pos_only_arity):
        try:
            pos_names[i] = next(name for name in pos_names[i] if name is not None and name not in all_names)
        except StopIteration:
            pos_names[i] = next('input_%d' % i for i in range(1, N + 1) if 'input_%d' % i not in all_names)
        all_names.add(pos_names[i])
    default = defaultdict(list)
    for params in parameters:
        for p in params[pos_only_arity:]:
            if p.kind in (P.POSITIONAL_OR_KEYWORD, P.KEYWORD_ONLY):
                default[p.name].append(p.default)
    default = {
        key: EMPTY if any(v is EMPTY for v in val)
             else CACHE if any(v is CACHE for v in val)
             else val[0] if all(_equal_default(v, val[0]) for v in val[1:]) 
             else VOID
        for key, val in default.items()
    }
    _params = [
        *(P(name=name, kind=P.POSITIONAL_ONLY) for name in pos_names[:pos_only_arity]),
        *(P(name=name, kind=P.POSITIONAL_OR_KEYWORD, default=default[name]) for name in pos_names[pos_only_arity: pos_or_kw_arity])
    ]
    if pos_or_kw_arity == max_pos_or_kw_arity and all(s[P.VAR_POSITIONAL] > 0 for s in sizes):
        var_pos_name = 'args' if 'args' not in all_names else next('args_%d' % i for i in range(1, N + 1) if 'args_%d' % i not in all_names)
        all_names.add(var_pos_name)
        _params.append(P(name=var_pos_name, kind=P.VAR_POSITIONAL))
    _params.extend(P(name=n, default=d, kind=P.KEYWORD_ONLY) for n, d in default.items() if n not in pos_key_names)
    if any(s[P.VAR_KEYWORD] > 0 for s in sizes):
        var_key_name = 'kwargs' if 'kwargs' not in all_names else next('kwargs_%d' % i for i in range(1, N + 1) if 'kwargs_%d' % i not in all_names)
        _params.append(P(name=var_key_name, kind=P.VAR_KEYWORD))
    return inspect.Signature(_params)

def _wrap_cache(meta, fun):
    if fun is None:
        return None
    if isinstance(fun, meta):
        fun = fun._callable
    sig = inspect.signature(fun)
    varkwargs = any(p.kind == p.VAR_KEYWORD for p in sig.parameters.values())
    if varkwargs:
        def fun_(*args, **kwargs):
            return fun(*args, **kwargs)
    else:
        keywords = {p.name for p in sig.parameters.values() if p.kind == p.KEYWORD_ONLY or p.kind == p.POSITIONAL_OR_KEYWORD}
        def fun_(*args, **kwargs):
            kwargs = {key: val for key, val in kwargs.items() if key in keywords}
            return fun(*args, **kwargs)
    return fun_

def _wrap_cached_operation(meta, _operation, gradient, derivative, cache_operation, transform, o_signature, d_signature, path):
    _operation, gradient, derivative = map(partial(_wrap_cache, meta), (_operation, gradient, derivative))
    class operation(metaclass=meta):
        _path = path
        signature = o_signature
        def operation(cache, *args, **kwargs):
            return _operation(*args, **cache, **kwargs)
    if derivative is None and gradient is None:
        class derivative(metaclass=meta):
            _path = path
            signature = d_signature
            @tf.function(reduce_retracing=True)
            def operation(u, /, cache, *args, **kwargs):
                uncached_derivative = operation.derivative._operation(u, cache, *args, **kwargs)
                cache_derivative = cache_operation.derivative.operation(tf.nest.flatten(uncached_derivative[0]), *args, **kwargs)
                return transform(tf.nest.map_structure(tf.math.add, uncached_derivative[1:], cache_derivative))
    elif derivative is None:
        _gradient = gradient if not isinstance(gradient, meta) else gradient._callable
        class derivative(metaclass=meta):
            _path = path
            signature = d_signature
            @tf.function(reduce_retracing=True)
            def operation(u, /, cache, *args, **kwargs):
                grads = transform(tf.stack(tf.nest.flatten(_gradient(*args, **cache, **_stop_gradient(kwargs)))))
                return tf.nest.pack_sequence_as(args, tf.unstack(_offset_gradient_multiply(u, grads), num=len(tf.nest.flatten(args))))
    else:
        _derivative = derivative if not isinstance(derivative, meta) else derivative._callable
        class derivative(metaclass=meta):
            _path = path
            signature = d_signature
            @tf.function(reduce_retracing=True)
            def operation(u, /, cache, *args, **kwargs):
                return transform(_derivative(u, cache, *args, **_stop_gradient(kwargs)))
    return operation, derivative

def _key_cache(meta, keys, signature=None, path=None):
    @partial(_derivable_cache, meta, signature=signature, path=path)
    def cache(*args, **kwargs):
        return {key: kwargs[key] for key in keys}, {}
    return cache


def _derivable_cache(meta, cache, signature=None, path=None):
    if isinstance(cache, meta):
        cache = cache._callable
    sgn = signature
    class cache_operation(metaclass=meta):
        _path = path
        signature = sgn
        operation = cache
        def derivative(u, /, *args, **kwargs):
            if not len(u):
                return tf.nest.map_structure(tf.zeros_like, args)
            dtype = _fetch_floating_dtype((u, args))
            dummy = tf.stop_gradient(tf.constant(0., dtype=dtype))
            watched_args = tf.nest.map_structure(lambda x: x if tf.is_tensor(x) and x.dtype.is_floating else dummy, args)
            with tf.GradientTape() as scope:
                scope.watch(watched_args)
                c = cache(*args, **_stop_gradient(kwargs))
                if not len(c[0]):
                    return tf.nest.map_structure(tf.zeros_like, args)
                if len(tf.nest.flatten(c)) == len(u) and len(c[1]):
                    u = tf.nest.flatten(tf.nest.pack_sequence_as(c, u)[0])
                result = _offset_values_multiply(u, c[0])
            grad = scope.gradient(result, watched_args, unconnected_gradients=tf.UnconnectedGradients.ZERO)
            return _fill_none_gradient(grad, args, fill=partial(tf.zeros_like, dtype=dtype))
    return cache_operation

def _process_subset(subset, size):
    if subset is None:
        subset = list(range(size))
    if isinstance(subset, (int, np.integer)):
        subset = tf.cast(subset, 'int32')
    elif isinstance(subset, tf.Tensor):
        tf.Assert(tf.rank(subset) == 0, ('',))
        subset = tf.cast(subset, 'int32')
    else:
        subset = [tf.convert_to_tensor(i) if not tf.is_tensor(i) else i for i in subset]
        tf.Assert(tf.reduce_all([tf.rank(i) == 0 for i in subset]), ('',))
        if not all(i.dtype.name.startswith('int') for i in subset):
            raise ValueError
        subset = [tf.cast(i, 'int32') for i in subset]
    subset_ = tf.stack(subset)
    tf.Assert(tf.reduce_all((subset_ < size) & (subset_ >= 0)), ('',))
    return subset

def _process_cache(cache, kwargs):
    kwds = {}
    if isinstance(cache, tuple):
        cache, kwds = cache
        assert not(set(cache) & set(kwds))
    kwargs = {key: val for key, val in kwargs.items() if key not in cache} | {key: _stop_gradient(val) for key, val in kwds.items()}
    return cache, kwargs

