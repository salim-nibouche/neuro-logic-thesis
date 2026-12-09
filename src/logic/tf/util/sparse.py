
import tensorflow as tf

from ....utils import partial, rpartial
from ..config import ncpu

from .logic import _process_estimation_args, _process_axis, _convert_to_tensor

@tf.function(reduce_retracing=True)
def _indicator(x):
    return tf.sparse.map_values(tf.ones_like, x)

@tf.function(reduce_retracing=True)
def _coindicator(x):
    return tf.sparse.map_values(tf.zeros_like, x)

@tf.function(reduce_retracing=True)
def sparse_negator(x):
    return tf.sparse.map_values(lambda t: tf.constant(1, dtype=t.dtype) - t, x)

@tf.function(reduce_retracing=True)
def sparse_extend(x, y, *, default=0):
    if isinstance(default, int) and default == 0:
        x, y = tf.sparse.add(x, _coindicator(y)), tf.sparse.add(y, _coindicator(x))
    else:
        dtype = x.dtype
        _0 = tf.constant(0, dtype=dtype)
        default = tf.cast(default, dtype)
        x_ind, y_ind = tf.sparse.add(_indicator(x), _coindicator(y)), tf.sparse.add(_indicator(y), _coindicator(x))
        x_ind, y_ind = (tf.sparse.map_values(lambda _: tf.where(tf.cast(_, 'bool'), _0, default), _) for _ in (x_ind, y_ind))
        x, y = tf.sparse.add(x, x_ind), tf.sparse.add(y, y_ind)
    return x, y

@tf.function(reduce_retracing=True)
def sparse_maximum(x, y, *, default=0):
    return tf.sparse.map_values(tf.maximum, *sparse_extend(x, y, default=default))

@tf.function(reduce_retracing=True)
def sparse_minimum(x, y, *, default=0):
    return tf.sparse.map_values(tf.minimum, *sparse_extend(x, y, default=default))

def _process_continuous_slice(item, shape):
    size = (
        item.stop - item.start if item.stop is not None and item.start is not None 
        else shape if item.stop is None and item.start is None
        else item.stop if item.start is None
        else shape - item.start
    )
    return tf.cast(item.start if item.start is not None else 0, 'int64'), tf.cast(size, 'int64')

@tf.function(reduce_retracing=True)
def _groupby(values, hash_values):
    I = tf.argsort(hash_values)
    values = tf.gather(values, I)
    inv = tf.math.invert_permutation(I)
    hash_values, I, counts = tf.unique_with_counts(tf.gather(hash_values, I), out_idx=tf.int32)
    values = tf.RaggedTensor.from_value_rowids(values, I, nrows=tf.size(hash_values), validate=False)
    inv0 = tf.gather(I, inv)
    inv1 = tf.gather(tf.ragged.range(counts).values, inv)
    inv = tf.stack([inv0, inv1], axis=1)
    return values, hash_values, inv, counts

@tf.function(reduce_retracing=True)
def _groupby_str(values, hash_values):
    hash_values, I, counts = tf.unique_with_counts(hash_values, out_idx=tf.int32)
    sort_index = tf.argsort(I)
    values = tf.gather(values, sort_index)
    values = tf.RaggedTensor.from_value_rowids(values, I, nrows=tf.size(hash_values), validate=False)
    inv = tf.gather(tf.ragged.range(counts).values, tf.math.invert_permutation(sort_index))
    inv = tf.stack([I, inv], axis=1)
    return values, hash_values, inv, counts

@tf.function(reduce_retracing=True)
def _groupby_nd(values, hash_values, shape):
    hash_values = tf.reduce_sum(hash_values * tf.math.cumprod(shape, exclusive=True, reverse=True), axis=1)
    values, hash_values, inv, counts = _groupby(values, hash_values)
    hash_values = tf.transpose(tf.unravel_index(indices=hash_values, dims=shape))
    return values, hash_values, inv, counts

@tf.function(reduce_retracing=True)
def _ragged_to_sparse_2d(ragged_values, ragged_indices, shape):
    row_splits = ragged_values.row_splits
    ragged_size = row_splits[1:] - row_splits[:-1]
    values = ragged_values.values
    indices = tf.stack([tf.repeat(tf.range(shape[0], dtype='int64'), ragged_size), ragged_indices.values], axis=1)
    return values, indices

@tf.function(reduce_retracing=True)
def _sparse_to_ragged_2d(values, indices, shape):
    partitions = indices[:, 0]
    num_partitions = shape[0]
    ragged_values = tf.ragged.stack_dynamic_partitions(values, partitions, num_partitions)
    ragged_indices = tf.ragged.stack_dynamic_partitions(indices[:, 1], partitions, num_partitions)
    return ragged_values, ragged_indices

@tf.function(reduce_retracing=True)
def _sparse_gather_1d(x, I, default_value):
    I = tf.ensure_shape(I, [None])
    unique, inv = tf.unique(I)
    perm = tf.argsort(unique)
    unique = tf.gather(unique, perm)
    inv = tf.gather(tf.math.invert_permutation(perm), inv)
    y = tf.SparseTensor(
        values=tf.zeros(tf.shape(unique), dtype=x.dtype),
        indices=tf.expand_dims(unique, 1), dense_shape=tf.shape(x, 'int64')
    )
    x = _sparse_restrict_to(x, y, default_value)
    return tf.gather(x.values, inv)

@tf.function(reduce_retracing=True)
def _sparse_gather_1d_to_sparse(x, I):
    I = tf.ensure_shape(I, [None])
    ragged_I, unique, inv, counts = _groupby(tf.range(tf.size(I), dtype='int64'), I)
    unique = tf.ensure_shape(unique, [None])
    y = tf.SparseTensor(
        values=tf.ones(tf.shape(unique), dtype=x.dtype),
        indices=tf.expand_dims(unique, 1), dense_shape=tf.shape(x, 'int64')
    )
    xindicator = _sparse_restrict_to(_indicator(x), y, tf.constant(0., dtype=x.dtype))
    x = _sparse_restrict_to(x, y, tf.constant(0., dtype=x.dtype))
    mask = xindicator.values == 1.
    values = tf.boolean_mask(x.values, mask)
    size = tf.boolean_mask(counts, mask)
    values = tf.repeat(values, size)
    indices = tf.gather(ragged_I, tf.boolean_mask(tf.range(tf.size(unique)), mask)).values
    return tf.sparse.reorder(tf.SparseTensor(
        values=values, indices=tf.expand_dims(indices, 1), 
        dense_shape=tf.cast([tf.size(I)], 'int64')
    ))

@tf.function(reduce_retracing=True)
def _sparse_gather_2d(x, I):
    I = tf.ensure_shape(I, [None])
    shape = tf.shape(x)
    ragged_values, ragged_indices = _sparse_to_ragged_2d(x.values, x.indices, shape)
    ragged_values = tf.gather(ragged_values, I)
    ragged_indices = tf.gather(ragged_indices, I)
    shape = tf.concat([tf.expand_dims(tf.cast(tf.size(I), 'int64'), 0), tf.cast(shape[1:], 'int64')], 0)
    values, indices = _ragged_to_sparse_2d(ragged_values, ragged_indices, shape)
    return tf.sparse.reorder(tf.SparseTensor(values=values, indices=indices, dense_shape=shape))

@tf.function(reduce_retracing=True)
def _sparse_gather(params, indices, axis):
    n = tf.rank(params)
    axis = _process_axis(axis, n)
    indices = tf.ensure_shape(indices, [None])
    if n == 1:
        return _sparse_gather_1d_to_sparse(tf.sparse.reshape(params, [-1]), indices)
    else:
        shape = tf.shape(params)
        dim = shape[axis]
        perm = tf.concat([[axis], tf.range(axis), tf.range(axis + 1, n)], 0)
        params = tf.cond(axis != 0, lambda: tf.sparse.transpose(params, perm=perm), lambda: params)
        if n != 2:
            params = tf.sparse.reshape(params, [dim, -1])
            params = _sparse_gather_2d(params, indices)
            params = tf.sparse.reshape(params, tf.concat([[tf.size(indices)], tf.gather(shape, perm[1:])], 0))
        else:
            params = _sparse_gather_2d(params, indices)
        params = tf.cond(axis != 0, lambda: tf.sparse.transpose(params, perm=tf.math.invert_permutation(perm)), lambda: params)
        return params

def sparse_gather(params, indices, axis=0):
    params = _convert_to_tensor(params)
    axis = tf.cast(axis, 'int32')
    indices = tf.cast(indices, 'int64')
    return _sparse_gather(params, indices, axis)

@tf.function(reduce_retracing=True)
def _sparse_gather_along_axis(params, indices, axis, default_value, processes):
    n = tf.rank(params)
    axis = _process_axis(axis, n)
    with tf.control_dependencies([
        tf.Assert(tf.rank(indices) == n, ('',))
    ]):
            shape = tf.shape(params)
            indices_shape = tf.shape(indices)
            with tf.control_dependencies([tf.Assert(
                (tf.reduce_all(shape[:axis] == indices_shape[:axis]))
            &   (tf.reduce_all(shape[axis+1:] == indices_shape[axis+1:])), 
                ('',)
            )]):
                dim = shape[axis]
                out_dim = indices_shape[axis]
                perm = tf.concat([tf.range(axis), tf.range(axis + 1, n), [axis]], 0)
                if axis != n - 1:
                    params = tf.sparse.transpose(params, perm=perm)
                    indices = tf.transpose(indices, perm=perm)
                else:
                    params, indices = params, indices
                if n != 2:
                    params = tf.sparse.reshape(params, [-1, dim])
                    indices = tf.reshape(indices, [-1, out_dim])
                else:
                    params, indices = params, indices
                params = tf.map_fn(
                    fn=lambda i: _sparse_gather_1d(
                        tf.sparse.reshape(tf.sparse.slice(params, start=[i, 0], size=[1, dim]), [dim]), 
                        indices[i], default_value
                    ),
                    elems=tf.range(tf.shape(params)[0]),
                    fn_output_signature=tf.TensorSpec([None], params.dtype),
                    parallel_iterations=processes
                )
                if n != 2:
                    params = tf.reshape(params, tf.concat([tf.gather(shape, perm[:-1]), [out_dim]], 0))
                else:
                    params = params
                if axis != n - 1:
                    params = tf.transpose(params, perm=tf.math.invert_permutation(perm))
                else:
                    params = params
                return params

def sparse_gather_along_axis(params, indices, axis=-1, *, default_value=0., processes=ncpu):
    params = _convert_to_tensor(params)
    default_value = tf.cast(default_value, params.dtype)
    indices = tf.cast(indices, 'int64')
    axis = tf.cast(axis, 'int32')
    return _sparse_gather_along_axis(params, indices, axis, default_value, processes)

@tf.function(reduce_retracing=True)
def _sparse_stack(vals, axis):
    rank0, shape0 = tf.rank(vals[0]), tf.shape(vals[0])
    axis = _process_axis(axis, rank0 + 1)
    with tf.control_dependencies([
        tf.Assert(tf.reduce_all([tf.reduce_all(tf.shape(x)[:rank0] == shape0[:tf.rank(x)]) for x in vals[1:]]), ('',))
    ]):
        values = tf.concat([x.values for x in vals], 0)
        indices = tf.concat([
            tf.concat([
                x.indices[:, :axis], 
                tf.fill([tf.shape(x.indices)[0], 1], tf.cast(i, 'int64')), 
                x.indices[:, axis:]
            ], 1)
            for i, x in enumerate(vals)
        ], 0)
        shape = tf.concat([shape0[:axis], [len(vals)], shape0[axis:]], 0)
        stacked = tf.SparseTensor(values=values, indices=indices, dense_shape=tf.cast(shape, 'int64'))
        stacked = tf.cond(axis == 0, lambda: stacked, lambda: tf.sparse.reorder(stacked))
        return stacked

def sparse_stack(vals, axis=0, name=None):
    vals = list(map(_convert_to_tensor, vals))
    axis = tf.cast(axis, 'int32')
    return _sparse_stack(vals, axis)

def _sparse_stack_repeat(x, n):
    values = tf.tile(x.values, [n])
    indices = tf.concat([tf.expand_dims(tf.repeat(tf.range(n, dtype='int64'), tf.shape(x.indices)[0]), 1), tf.tile(x.indices, [n, 1])], 1)
    shape = tf.concat([[n], tf.shape(x)], 0)
    return tf.SparseTensor(values=values, indices=indices, dense_shape=tf.cast(shape, 'int64'))

def _sparse_broadcast_(x, y, xdefault, ydefault):
    return (
        tf.cond(
            xdefault == 0., 
            lambda: tf.sparse.add(x, _coindicator(y)),
            lambda: sparse_negator(tf.sparse.add(sparse_negator(x), _coindicator(y)))
        ), 
        tf.cond(
            ydefault == 0., 
            lambda: tf.sparse.add(y, _coindicator(x)),
            lambda: sparse_negator(tf.sparse.add(sparse_negator(y), _coindicator(x)))
        )
    )

def _sparse_broadcast(x, y, xdefault, ydefault):
    xrank, xshape, yrank, yshape = tf.rank(x), tf.shape(x), tf.rank(y), tf.shape(y)
    with tf.control_dependencies([
        tf.Assert((xrank == yrank) & tf.reduce_all(xshape[:yrank] == yshape[:xrank]), ('',))
    ]):
        xindices_shape, yindices_shape = tf.shape(x.indices), tf.shape(y.indices)
        return tf.cond(
            (xindices_shape[0] == yindices_shape[0]) 
        &   tf.reduce_all(x.indices[:yindices_shape[0]] == y.indices[:xindices_shape[0]]),
            lambda: (x, y),
            lambda: _sparse_broadcast_(x, y, xdefault, ydefault)
        )

def _sparse_broadcast_to(x, shape, rank):
    xshape = tf.shape(x, out_type='int64')
    with tf.control_dependencies([
        tf.Assert(tf.reduce_all((xshape == shape) | (xshape == 1)), ('',))
    ]):
        perm0 = tf.boolean_mask(tf.range(rank), tf.ensure_shape(xshape != shape, [None]))
        perm1 = tf.boolean_mask(tf.range(rank), tf.ensure_shape(xshape == shape, [None]))
        perm = tf.concat([perm0, perm1], 0)
        x = tf.sparse.reshape(x, tf.gather(shape, perm1))
        x = _sparse_stack_repeat(x, tf.reduce_prod(tf.gather(shape, perm0)))
        x = tf.sparse.reshape(x, tf.concat([tf.gather(shape, perm0), tf.gather(shape, perm1)], 0))
        x = tf.sparse.transpose(x, perm=tf.math.invert_permutation(perm))
        return tf.SparseTensor(values=x.values, indices=x.indices, dense_shape=shape)

@tf.function(reduce_retracing=True)
def _sparse_broadcast_to_(x, shape):
    xrank = tf.rank(x)
    rank = tf.size(shape)
    with tf.control_dependencies([
        tf.Assert(xrank <= rank, ('',))
    ]):
        x = tf.sparse.reshape(x, tf.concat([tf.ones(rank - xrank, dtype='int64'), tf.shape(x, out_type='int64')], 0))
        return tf.cond(tf.reduce_all(tf.shape(x, out_type='int64') == shape), lambda: x, lambda: _sparse_broadcast_to(x, shape, rank))

def sparse_broadcast_to(x, shape, name=None):
    x = _convert_to_tensor(x)
    if not isinstance(x, tf.SparseTensor):
        raise TypeError
    shape = tf.cast(shape, 'int64')
    return _sparse_broadcast_to_(x, shape)

@tf.function(reduce_retracing=True)
def _tf_sparse_broadcast(x, y, default_value_x, default_value_y):
    n, m = tf.rank(x), tf.rank(y)
    xshape, yshape = tf.shape(x), tf.shape(y)
    if n < m:
        xshape = tf.concat([tf.ones([m - n], dtype=xshape.dtype), xshape], 0)
        yshape = yshape
    elif n > m:
        xshape = xshape
        yshape = tf.concat([tf.ones([n - m], dtype=xshape.dtype), yshape], 0)
    else:
        xshape = xshape
        yshape = yshape
    shape = tf.maximum(xshape, yshape)
    x = sparse_broadcast_to(x, shape)
    y = sparse_broadcast_to(y, shape)
    return _sparse_broadcast(x, y, default_value_x, default_value_y)

def sparse_broadcast(x, y, default_value_x=0., default_value_y=0.):
    x, y = _convert_to_tensor(x), _convert_to_tensor(y)
    if not isinstance(x, tf.SparseTensor) and isinstance(y, tf.SparseTensor):
        raise TypeError
    default_value_x, default_value_y = tf.cast(default_value_x, x.dtype), tf.cast(default_value_y, y.dtype)
    return _tf_sparse_broadcast(x, y, default_value_x, default_value_y)

@tf.function(reduce_retracing=True)
def _sparse_restrict_to(x, y, default_value):
    xshape, yshape = tf.shape(x), tf.shape(y)
    with tf.control_dependencies([
        tf.Assert((tf.size(xshape) == tf.size(yshape)) & tf.reduce_all(xshape == yshape), ('',))
    ]):
        x = tf.cond(
            default_value == 0.,
            lambda: tf.sparse.add(x, _coindicator(y)),
            lambda: sparse_negator(tf.sparse.add(sparse_negator(x), _coindicator(y)))
        )
        yindicator = tf.sparse.add(_coindicator(x), _indicator(y))
        values = tf.boolean_mask(x.values, yindicator.values == 1.)
        return tf.SparseTensor(values=values, indices=y.indices, dense_shape=tf.cast(tf.shape(y), 'int64'))

@tf.function(reduce_retracing=True)
def _sparse_restrict_to_(x, y, default_value):
    y = _indicator(y)
    n, m = tf.rank(x), tf.rank(y)
    xshape, yshape = tf.shape(x), tf.shape(y)
    if n < m:
        xshape = tf.concat([tf.ones([m - n], dtype=xshape.dtype), xshape], 0)
        yshape = yshape
    elif n > m:
        xshape = xshape
        yshape = tf.concat([tf.ones([n - m], dtype=xshape.dtype), yshape], 0)
    else:
        xshape = xshape
        yshape = yshape
    shape = tf.maximum(xshape, yshape)
    x = sparse_broadcast_to(x, shape) if isinstance(x, tf.SparseTensor) else tf.broadcast_to(x, shape)
    y = sparse_broadcast_to(y, shape)
    return (
        _sparse_restrict_to(x, y, default_value) if isinstance(x, tf.SparseTensor) 
        else tf.SparseTensor(values=tf.gather_nd(x, y.indices), indices=y.indices, dense_shape=tf.shape(y, out_type='int64'))
    )

def sparse_restrict_to(x, y, default_value=0.):
    x, y = _convert_to_tensor(x), _convert_to_tensor(y)
    if not isinstance(x, (tf.SparseTensor, tf.Tensor)):
        raise TypeError
    default_value = tf.cast(default_value, x.dtype)
    if not isinstance(y, tf.SparseTensor):
        if not y.dtype.is_integer:
            raise TypeError
        y = tf.SparseTensor(
            values=tf.ones(tf.shape(y)[0], dtype=x.dtype), 
            indices=tf.cast(y, 'int64'), dense_shape=tf.shape(x, out_type='int64')
        )
    return _sparse_restrict_to_(x, y, default_value)

def _matmul_expand(x, y):
    i = len(y.shape)
    if i == 0:
        raise ValueError
    if i == 1:
        return x, y
    xshape = tf.shape(x)
    reshape = tf.concat([xshape[:-1], [1] * (i - 1) + [xshape[-1]]], 0)
    tf_reshape = tf.reshape if not isinstance(x, tf.SparseTensor) else tf.sparse.reshape
    return tf_reshape(x, tf.concat([tf.shape(x), tf.ones_like(tf.shape(y)[1:])], 0)), y

def _standard_sparse(x, y):
    xshape = tf.shape(x.values)
    yshape = tf.shape(y.values)
    return (
        (x.default_value == 0.) & (y.default_value == 0.) 
    &   (tf.size(xshape) == tf.size(yshape))
    &   tf.reduce_all(xshape == yshape)
    )

def _py_standard_sparse(x, y):
    return len(x.values.shape) == len(y.values.shape)

@tf.function(reduce_retracing=True)
def _sparse_estimate_1d(f, g, fun, args, default_value, restrict=True, **kwargs):
    if not isinstance(f, tf.SparseTensor):
        f = tf.SparseTensor(values=tf.gather(f, g.indices[:, 0]), indices=g.indices, dense_shape=tf.cast(tf.shape(f), 'int64'))
    if restrict:
        f = _sparse_restrict_to(f, g, default_value)
        return fun(*args, f.values, g.values, **kwargs)
    else:
        with tf.control_dependencies([
            tf.Assert(tf.reduce_all(f.indices == g.indices), ('',))
        ]):
            return fun(*args, f.values, g.values, **kwargs)

@tf.function(reduce_retracing=True)
def _sparse_estimate_2d(f, g, fun, args, default_value, **kwargs):
    processes = kwargs.pop('processes', ncpu)
    with tf.control_dependencies([
        tf.Assert(tf.reduce_all(tf.shape(f) == tf.shape(g)), ('',))
    ]):
        if not isinstance(f, tf.SparseTensor):
            f = tf.SparseTensor(values=tf.gather_nd(f, g.indices), indices=g.indices, dense_shape=tf.cast(tf.shape(f), 'int64'))
        f = _sparse_restrict_to(f, g, default_value)
        dim = tf.shape(f)[1]
        return tf.map_fn(
            fn=lambda x: _sparse_estimate_1d(
                tf.sparse.reshape(tf.sparse.slice(x, start=[0, 0], size=[1, dim]), [dim]), 
                tf.sparse.reshape(tf.sparse.slice(x, start=[1, 0], size=[1, dim]), [dim]),
                fun, args, default_value, restrict=False, **kwargs
            ),
            elems=sparse_stack([f, g], axis=1),
            fn_output_signature=tf.TensorSpec([1], g.values.dtype),
            parallel_iterations=processes
        )

@tf.function(reduce_retracing=True)
def _sparse_estimate(fun, args, f, g, default_value, axis, **kwargs):
    keepdims = kwargs.pop('keepdims', False)
    default_value = tf.cast(default_value, f.dtype)
    tf_ = tf if not isinstance(f, tf.SparseTensor) else tf.sparse
    fshape, gshape = tf.shape(f), tf.shape(g)
    n = tf.rank(f)
    axis = _process_axis(axis, n)
    dim = fshape[axis]
    if tf.rank(g) == 1:
        fun_ = rpartial(_sparse_estimate_1d, fun, args, default_value, **kwargs, keepdims=True)
        perm = tf.concat([tf.range(axis), tf.range(axis + 1, n), [axis]], 0)
        if axis != n - 1:
            f = tf_.transpose(f, perm=perm)
        else:
            f = f
        if n != 2:
            f = tf_.reshape(f, [-1, dim])
        else:
            f = f
        if n > 1:
            e = tf.map_fn(
                fn=lambda x: fun_(x, g), elems=f,
                fn_output_signature=tf.TensorSpec([1], g.values.dtype),
                parallel_iterations=kwargs.get('processes', ncpu)
            )
        else:
            e = fun_(f, g)
        if n != 2:
            e = tf.reshape(e, tf.concat([fshape[:-1], [1]], 0))
        else:
            e = e
        if axis != n - 1:
            e = tf.transpose(e, perm=tf.math.invert_permutation(perm))
        else:
            e = e
    else:
        fun_ = rpartial(_sparse_estimate_2d, fun, args, default_value, **kwargs, keepdims=True)
        f, g, _ = _process_estimation_args(f, g, axis)
        with tf.control_dependencies([
            tf.Assert(gshape[axis] == dim, ('',))
        ]):
            perm0 = tf.boolean_mask(tf.range(n), tf.shape(g) != tf.shape(f))
            perm1 = tf.boolean_mask(tf.range(n), (tf.shape(g) == tf.shape(f)) & (tf.range(n) != axis))
            perm = tf.concat([perm0, perm1, [axis]], 0)
            f = tf_.transpose(f, perm=perm)
            fshape_ = tf.shape(f)
            f = tf_.reshape(f, [tf.reduce_prod(tf.gather(fshape, perm0)), tf.reduce_prod(tf.gather(fshape, perm1)), dim])
            g = tf.sparse.transpose(g, perm=perm)
            g = tf.sparse.reshape(g, [tf.reduce_prod(tf.gather(gshape, perm1)), dim])
            e = tf.map_fn(
                fn=lambda x: fun_(x, g), elems=f,
                fn_output_signature=tf.TensorSpec([None, 1], g.values.dtype),
                parallel_iterations=kwargs.get('processes', ncpu)
            )
            e = tf.reshape(e, tf.concat([fshape_[:-1], [1]], 0))
            e = tf.transpose(e, perm=tf.math.invert_permutation(perm))
    if not keepdims:
        eshape = tf.shape(e)
        e = tf.reshape(e, tf.concat([eshape[:axis], eshape[axis + 1:]], 0))
    return e

