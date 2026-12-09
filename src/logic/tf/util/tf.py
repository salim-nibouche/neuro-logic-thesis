

import tensorflow as tf, numpy as np, inspect, contextlib

from functools import wraps, partial

from ..config import ncpu

from .sparse import sparse_gather_along_axis
from .logic import _convert_to_tensor, _process_axis

def _eager_method(fun):
    @wraps(fun)
    def fun_(*args, **kwargs):
        if not tf.executing_eagerly():
            raise RuntimeError
        return fun(*args, **kwargs)
    return fun_

@contextlib.contextmanager
def graph_optimiziation_options(options):
    old_opts = tf.config.optimizer.get_experimental_options()
    old_opts |= {key: True for key in options if key not in old_opts}
    tf.config.optimizer.set_experimental_options(options)
    try:
        yield
    finally:
        tf.config.optimizer.set_experimental_options(old_opts)

@tf.function(reduce_retracing=True)
def _gather_along_axis(params, indices, axis, default_value, processes):
    n = tf.rank(params)
    axis = _process_axis(axis, n)
    with tf.control_dependencies([
        tf.Assert(tf.rank(indices) == n, ('',))
    ]):
        def _fun():
            _params = params
            _indices = indices
            shape = tf.shape(_params)
            indices_shape = tf.shape(_indices)
            with tf.control_dependencies([tf.Assert(
                (tf.reduce_all(shape[:axis] == indices_shape[:axis]))
            &   (tf.reduce_all(shape[axis+1:] == indices_shape[axis+1:])), 
                ('',)
            )]):
                dim = shape[axis]
                out_dim = indices_shape[axis]
                perm = tf.concat([tf.range(axis), tf.range(axis + 1, n), [axis]], 0)
                _params, _indices = tf.cond(
                    axis != n - 1,
                    lambda: (tf.transpose(_params, perm=perm),tf.transpose(_indices, perm=perm)),
                    lambda: (_params, _indices)
                )
                _params, _indices = tf.cond(
                    n != 2,
                    lambda: (tf.reshape(_params, [-1, dim]), tf.reshape(_indices, [-1, out_dim])),
                    lambda: (_params, _indices)
                )
                _params = tf.gather(_params, _indices, batch_dims=1, axis=1)
                _params = tf.cond(
                    n != 2,
                    lambda: tf.reshape(_params, tf.concat([tf.gather(shape, perm[:-1]), [out_dim]], 0)),
                    lambda: _params
                )
                _params = tf.cond(
                    axis != n - 1,
                    lambda: tf.transpose(_params, perm=tf.math.invert_permutation(perm)),
                    lambda: _params
                )
                return _params
        return tf.cond(n == 1, lambda: tf.gather(params, indices), _fun)

def gather_along_axis(params, indices, axis=-1, *, default_value=0., processes=ncpu):
    if isinstance(params, tf.SparseTensor):
        return sparse_gather_along_axis(params, indices, axis=axis, default_value=default_value, processes=processes)
    params = _convert_to_tensor(params)
    default_value = tf.cast(default_value, params.dtype)
    indices = tf.cast(indices, 'int64')
    axis = tf.cast(axis, 'int32')
    return _gather_along_axis(params, indices, axis, default_value, processes)

@tf.function(reduce_retracing=True)
def _cumulate(operation, values, axis, reverse):
    n = tf.rank(values)
    axis = _process_axis(axis, n)
    def _fun():
        _values = values
        perm = tf.concat([[axis], tf.range(axis), tf.range(axis + 1, n)], 0)
        perm_= tf.concat([tf.range(1, axis + 1), [0], tf.range(axis + 1, n)], 0)
        _tf = tf if not isinstance(_values, tf.SparseTensor) else tf.sparse
        _values = tf.cond(axis != 0, lambda: _tf.transpose(_values, perm), lambda: _values)
        _values = tf.scan(operation, _values, reverse=reverse)
        _values = tf.cond(axis != 0, lambda: _tf.transpose(_values, perm_), lambda: _values)
        return _values
    return tf.cond(
        tf.size(values) == 0,
        lambda: (
            tf.zeros_like(values) if not isinstance(values, tf.SparseTensor) 
            else tf.sparse.map_values(tf.zeros_like, values)
        ),
        _fun
    )

def cumulate(operation, values, axis=-1, *, reverse=False):
    values = _convert_to_tensor(values)
    axis = tf.cast(axis, 'int32')
    reverse = bool(reverse)
    return _cumulate(operation, values, axis, reverse)

def cummax(values, axis=-1, *, reverse=False):
    return cumulate(tf.maximum, values, axis=axis, reverse=reverse)

def sparse_reduce_sum(values, axis=-1, *, reverse=False):
    return cumulate(tf.sparse.add, values, axis=axis, reverse=reverse)

@tf.function(reduce_retracing=True)
def _tf_shift(values, axis):
    axis = _process_axis(axis, tf.rank(values))
    shape = tf.shape(values)
    return tf.concat(
        [
            tf.zeros(tf.concat([shape[:axis], [1], shape[axis + 1:]], 0), dtype=values.dtype), 
            tf.gather(values, tf.range(shape[axis] - 1), axis=axis)
        ], 
        axis
    )

def tf_shift(values, axis=-1):
    values = _convert_to_tensor(values)
    axis = tf.cast(axis, 'int32')
    return _tf_shift(values, axis)

def _keys_like(key, keys):
    if isinstance(key, (list, dict)) or not isinstance(keys, list):
        raise TypeError
    if isinstance(key, tuple):
        assert all(isinstance(_, tuple) and len(_) == len(key) for _ in keys)
        return tuple(_keys_like(k, list(ks)) for k, ks in zip(key, zip(*keys, strict=True), strict=True))
    if not tf.is_tensor(key):
        key = tf.convert_to_tensor(key)
    return tf.constant(keys, dtype=key.dtype)

@tf.function(reduce_retracing=True)
def _switch_case_index(key, keys):
    with tf.control_dependencies([tf.Assert(tf.reduce_all(tf.nest.flatten(
        tf.nest.map_structure(lambda k, ks: (tf.rank(k) == 0) & (tf.rank(ks) == 1), key, keys)
    )), ('',))]):
        mask = tf.reduce_all(tf.nest.flatten(tf.nest.map_structure(lambda k, ks: k == ks, key, keys)), axis=0)
        index = tf.where(mask)
        size = tf.size(index)
        with tf.control_dependencies([tf.Assert(size <= 1, ('',))]):
            return tf.cond(
                size == 1, 
                lambda: tf.cast(tf.squeeze(index), 'int32'),
                lambda: tf.constant(-1, dtype='int32')
            )

def switch_case(key, branch, default=None):
    if not isinstance(branch, dict):
        raise TypeError
    if not all(isinstance(_, (str, int, float)) for _ in branch):
        raise ValueError
    keys, fns = map(list, zip(*branch.items()))
    keys = _keys_like(key, keys)
    if not fns:
        if default is None:
            raise ValueError
        with tf.control_dependencies([tf.Assert(tf.reduce_all(tf.nest.flatten(
            tf.nest.map_structure(lambda k: tf.rank(k) == 0, key)
        )), ('',))]):
            return default()
    if default is None:
        def default():
            with tf.control_dependencies([tf.Assert(tf.constant(False), ('',))]):
                return fns[-1]()
    index = _switch_case_index(key, keys)
    if len(fns) == 1:
        return tf.cond(index >= 0, *fns, default)
    return tf.switch_case(index, fns, default=default)

def switch_case_operation(branch, default=None):
    from ..operation.util import _no_variables, _empty_gradient, _fill_none_gradient, _stop_gradient
    from ..operation.core import Operation
    if not isinstance(branch, dict):
        raise TypeError
    if not all(isinstance(_, (str, int, float)) for _ in branch):
        raise ValueError
    keys, fns = map(list, zip(*branch.items()))
    fns = [Operation.from_callable(_) if not isinstance(_, Operation) else _ for _ in fns]
    if not fns:
        raise ValueError
    if default is None:
        def default(*args, **kwargs):
            with tf.control_dependencies([tf.Assert(tf.constant(False), ('',))]):
                return fns[-1].operation(*args, **kwargs)
        def default_derivative(*args, **kwargs):
            with tf.control_dependencies([tf.Assert(tf.constant(False), ('',))]):
                return fns[-1].derivative.operation(*args, **kwargs)
    else:
        _default = Operation.from_callable(default) if not isinstance(default, Operation) else default
        default = _default.operation
        default_derivative = _default.derivative.operation
    @tf.function(reduce_retracing=True)
    @tf.custom_gradient
    def _operation(key, kwargs, *args):
        index = _switch_case_index(key, _keys_like(key, keys))
        @_no_variables
        def grad(*u):
            u = tuple(tf.convert_to_tensor(_) if not isinstance(_, tf.Tensor) else _ for _ in u)
            d = tf.switch_case(
                index, 
                [partial(_.derivative.operation, u, *args, **kwargs) for _ in fns],
                default=partial(default_derivative, u, *args, **kwargs)
            )
            return (_empty_gradient(key), _empty_gradient(kwargs), *_fill_none_gradient(d, args, fill=None))
        o = tf.switch_case(
            index, 
            [partial(_.operation, *args, **kwargs) for _ in fns], 
            default=partial(default, *args, **kwargs)
        )
        return _stop_gradient(o), grad
    def operation(key, /, *args, **kwargs):
        return _operation(key, kwargs, *args)
    return operation

