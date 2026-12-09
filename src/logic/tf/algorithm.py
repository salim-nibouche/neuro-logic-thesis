
import numpy as np, tensorflow as tf

from .config import ncpu

from .util import (
    partial, rpartial, compose, _is_scalar, switch_case,
    _process_continuous_slice, _ragged_to_sparse_2d, _sparse_to_ragged_2d, 
    _sparse_restrict_to, _sparse_gather_2d, sparse_maximum, sparse_minimum
)
from .operation import relu, soft_relu

from .tnorm import TNormTensor, AdditiveTNormTensor, as_tnorm_tensor, SigmoidTNormTensor
from .api import AbstractFuzzyTensor, FuzzyTensor, SparseFuzzyTensor, convert_to_fuzzy, _fuzzy_transform, _batchable, batch_predict

@tf.function(reduce_retracing=True)
def _sparse_matrix_gather(params, source=None, target=None):
    if source is not None:
        params = _sparse_gather_2d(params, source)
    if target is not None:
        return tf.sparse.transpose(_sparse_gather_2d(tf.sparse.transpose(params), target))
    return params

def sparse_matrix_gather(params, source=None, target=None):
    if isinstance(source, slice) and source == slice(None):
        source = None
    if isinstance(target, slice) and target == slice(None):
        target = None
    if source is not None:
        source = tf.cast(source, 'int64')
    if target is not None:
        target = tf.cast(target, 'int64')
    if isinstance(params, SparseFuzzyTensor):
        return SparseFuzzyTensor(values=_sparse_matrix_gather(params.values, source=source, target=target), default_value=params.default_value)
    if isinstance(params, tf.SparseTensor):
        return _sparse_matrix_gather(params, source=source, target=target)
    raise TypeError

@tf.function(reduce_retracing=True)
def _groupby_min(values, indices):
    I = tf.argsort(indices)
    values = tf.gather(values, I)
    indices, I = tf.unique(tf.gather(indices, I), out_idx=tf.int64)
    values = tf.RaggedTensor.from_value_rowids(values, I, nrows=tf.cast(tf.size(indices), 'int64'), validate=False)
    values = tf.reduce_min(values, axis=1)
    return values, indices

@tf.function(reduce_retracing=True)
def _groupby_min_2d(values, indices, shape):
    indices = tf.reduce_sum(indices * tf.stack([shape[1], 1]), axis=1)
    values, indices = _groupby_min(values, indices)
    indices = tf.transpose(tf.unravel_index(indices=indices, dims=shape))
    return values, indices

def _index_size(x, shape):
    return (
        1 if _is_scalar(x) 
        else shape if x is None
        else (len(range(shape)[x]) if shape is not None else None) if isinstance(x, slice)
        else x.shape[0]
    )

def _index_size_tensor(x, shape):
    return tf.cast(
        tf.constant(1) if _is_scalar(x) 
        else shape if x is None
        else tf.size(tf.range(shape)[x]) if isinstance(x, slice)
        else tf.size(x),
        'int64'
    )

def _as_1d_tensor(x):
    return tf.cond(tf.rank(x) == 0, lambda: tf.expand_dims(x, 0), lambda: x)

def _as_2d_tensor(x):
    return tf.cond(tf.rank(x) == 1, lambda: tf.expand_dims(x, 1), lambda: x)

def _transform(a, max_dist):
    return tf.maximum(max_dist - a, 0.)

def _transform_inv(a, max_dist):
    return tf.maximum(max_dist - a, 0.)

@tf.function(reduce_retracing=True)
def _random_sample(x, sample=1):
  length = tf.shape(x)[0]
  return tf.cond(tf.less_equal(length, sample), lambda: x, lambda: tf.gather(x, tf.random.shuffle(tf.range(length))[:sample]))

@tf.function(reduce_retracing=True)
def random_sample(x, sample=1):
    return tf.map_fn(partial(_random_sample, sample=sample), x)

@tf.function(reduce_retracing=True)
def _random_range_sample(size, sample=1):
  return tf.cond(tf.less_equal(size, sample), lambda: tf.range(size), lambda: tf.sort(tf.stop_gradient(tf.random.shuffle(tf.range(size))[:sample])))

@tf.function(reduce_retracing=True)
def random_ragged_range_sample(size, sample=1):
    return tf.stop_gradient(tf.map_fn(
        partial(_random_range_sample, sample=sample), size, 
        fn_output_signature=tf.RaggedTensorSpec(shape=[None], dtype=size.dtype, ragged_rank=0)
    ))

@tf.function(reduce_retracing=True)
def _random_sample_mask(size, sample=1):
    return tf.cond(
        tf.less_equal(size, sample), lambda: tf.ones([size], dtype='bool'), 
        lambda: tf.scatter_nd(
            tf.expand_dims(tf.stop_gradient(tf.random.shuffle(tf.range(size))[:sample]), 1), 
            tf.ones([sample], dtype='bool'), [size]
        )
    )

@tf.function(reduce_retracing=True)
def random_ragged_sample_mask(size, sample=1):
    return tf.stop_gradient(tf.map_fn(
        partial(_random_sample_mask, sample=sample), size, 
        fn_output_signature=tf.RaggedTensorSpec(shape=[None], dtype='bool', ragged_rank=0)
    ))

@tf.function(reduce_retracing=True)
def nsmallest_indices(x, k=1, out_idx=tf.int32):
    size = tf.size(x, out_type=out_idx)
    k = tf.cast(k, out_idx)
    return tf.cond(
        tf.less_equal(size, k), lambda: tf.range(size),
        lambda: tf.sort(tf.math.top_k(-x, k, sorted=False, index_type=out_idx).indices)
    )

def _process_kernel(kernel, transform, dtype):
    if kernel is not None:
        if not tf.is_tensor(kernel):
            kernel = tf.convert_to_tensor(kernel)
        kernel = tf.cast(kernel, dtype)
    tnorm, method = transform
    tnorm = as_tnorm_tensor(tnorm, type=AdditiveTNormTensor)
    return kernel, (tnorm, method)

def _apply_kernel_worker(values, kernel, tnorm, method):
    if method == 'g':
        f, g = compose(tnorm.ginv, relu), tnorm.g
    elif method == 'g_':
        f, g = compose(tnorm.ginv_, relu), tnorm.g_
    elif method == 'sigmoid':
        f, g = tnorm.sigmoid, tnorm.sigmoid_inverse
    else:
        raise NotImplementedError
    return f(tf.sparse.sparse_dense_matmul(tf.sparse.map_values(g, values), kernel))

@tf.function(reduce_retracing=True)
def _apply_kernel(values, kernel, transform):
    if not isinstance(values, tf.SparseTensor):
        raise TypeError
    if kernel is None:
        return tf.sparse.to_dense(values)
    tnorm, method = transform
    cases = {
        _: partial(_apply_kernel_worker, values, kernel, tnorm, _) 
        for _ in ('g', 'g_', 'sigmoid')
    }
    return cases[method]() if isinstance(method, str) else switch_case(method, cases)

def transitive_closure(
    relation, source=None, target=None, kernel=None, transform=('sigmoid', 'sigmoid'), tnorm='product', 
    depth=None, max_dist=None, max_update_size=None, sample=None, epsilon=1e-2,
    dense=False, batch_size=None, processes=1
):
    if isinstance(relation, SparseFuzzyTensor):
        with tf.control_dependencies([
            tf.Assert(relation.default_value == 0., ('',))
        ]):
            relation = relation.values
    matrix_shape = tf.shape(relation, 'int64')
    with tf.control_dependencies([
        tf.Assert(matrix_shape[0] == matrix_shape[1], ('',))
    ]):
        if max_dist is None:
            max_dist = 1e4
        max_dist = tf.cast(max_dist, relation.dtype)
        epsilon = tf.cast(epsilon, relation.dtype)
        if depth is None:
            depth = float('inf')
        depth = tf.cast(depth, 'float32')
        if sample is not None:
            sample = tf.convert_to_tensor(sample)
            if not (sample.dtype.is_floating or sample.dtype.is_integer):
                raise ValueError
        tnorm = as_tnorm_tensor(tnorm)
        if source is None:
            source = tf.range(matrix_shape[0])
        if isinstance(source, slice):
            source = tf.range(shape[0])[source]
        source = tf.cast(source, 'int64')
        if not isinstance(target, slice) and target is not None:
            target = tf.cast(target, 'int64')
        if not dense:
            if kernel is not None:
                raise ValueError
            if batch_size is not None:
                batch_size = tf.cast(batch_size, 'int64')
                return SparseFuzzyTensor(_batched_transitive_closure(
                    relation, matrix_shape, source, target, tnorm, depth, max_dist, 
                    max_update_size, sample, epsilon, batch_size, processes
                ))
            return SparseFuzzyTensor(_transitive_closure(
                relation, matrix_shape, source, target, tnorm, depth, max_dist, 
                max_update_size, sample, epsilon
            ))
        else:
            kernel, transform = _process_kernel(kernel, transform, relation.dtype)
            if batch_size is not None:
                batch_size = tf.cast(batch_size, 'int64')
                return FuzzyTensor(_dense_batched_transitive_closure(
                    relation, matrix_shape, source, target, kernel, transform, tnorm, 
                    depth, max_dist, max_update_size, sample, epsilon, batch_size, processes
                ))
            values = _transitive_closure(
                relation, matrix_shape, source, target, tnorm, 
                depth, max_dist, max_update_size, sample, epsilon
            )
            return FuzzyTensor(_apply_kernel(values, kernel, transform))

def _batched_transitive_closure_worker(i, batch_size, source, kwargs):
    values = _transitive_closure(source=source[i: i + batch_size], **kwargs)
    values, indices = values.values, values.indices
    indices = tf.stack([indices[:, 0] + i, indices[:, 1]], axis=1)
    return values, indices

@tf.function(reduce_retracing=True)
def _batched_transitive_closure(relation, matrix_shape, source, target, tnorm, depth, max_dist, max_update_size, sample, epsilon, batch_size, processes):
    size = tf.shape(source, out_type='int64')[0]
    reminder = size % batch_size
    kwargs=dict(
        relation=relation, matrix_shape=matrix_shape, target=target, tnorm=tnorm, depth=depth, 
        max_dist=max_dist, max_update_size=max_update_size, sample=sample, epsilon=epsilon
    )
    worker = partial(_batched_transitive_closure_worker, batch_size=batch_size, source=source, kwargs=kwargs)
    if size > reminder:
        values, indices = tf.map_fn(
            fn=worker, 
            elems=tf.range(0, size - reminder, batch_size, dtype='int64'),
            fn_output_signature=(
                tf.RaggedTensorSpec(shape=[None], ragged_rank=0, dtype=relation.dtype), 
                tf.RaggedTensorSpec(shape=[None, 2], ragged_rank=0, dtype='int64')
            ),
            parallel_iterations=processes
        )
        values = tf.reshape(values, [-1])
        indices = tf.reshape(indices, [-1, 2])
    else:
        values = tf.constant([], dtype=relation.dtype)
        indices = tf.zeros([0, 2], dtype='int64')
    if reminder == 0:
        values, indices = values, indices
    else:
        values, indices = tf.nest.map_structure(
            lambda x, y: tf.concat([x, y], 0), 
            (values, indices), 
            worker(size - reminder)
        )
    target_size = (
        matrix_shape[1] if target is None 
        else tf.size(tf.range(matrix_shape[1])[target]) if isinstance(target, slice) 
        else tf.shape(target, out_type='int64')[0]
    )
    return tf.SparseTensor(values=values, indices=indices, dense_shape=[size, target_size])

@tf.function(reduce_retracing=True)
def _dense_batched_transitive_closure_worker(i, batch_size, source, kernel, transform, kwargs):
    values = _transitive_closure(source=source[i: i + batch_size], **kwargs)
    return _apply_kernel(values, kernel, transform)

@tf.function(reduce_retracing=True)
def _dense_batched_transitive_closure(
    relation, matrix_shape, source, target, kernel, transform, tnorm, 
    depth, max_dist, max_update_size, sample, epsilon, batch_size, processes
):
    size = tf.shape(source, out_type='int64')[0]
    target_size = (
        matrix_shape[1] if target is None 
        else tf.size(tf.range(matrix_shape[1])[target]) if isinstance(target, slice) 
        else tf.shape(target, out_type='int64')[0]
    ) if kernel is None else tf.shape(kernel)[1]
    reminder = size % batch_size
    kwargs=dict(
        relation=relation, matrix_shape=matrix_shape, target=target, tnorm=tnorm, depth=depth, 
        max_dist=max_dist, max_update_size=max_update_size, sample=sample, epsilon=epsilon
    )
    worker = partial(
        _dense_batched_transitive_closure_worker, 
        source=source, kernel=kernel, transform=transform, 
        batch_size=batch_size, kwargs=kwargs
    )
    if size > reminder:
        values = tf.map_fn(
            fn=worker, 
            elems=tf.range(0, size - reminder, batch_size, dtype='int64'),
            fn_output_signature=tf.TensorSpec(shape=[None, None], dtype=relation.dtype),
            parallel_iterations=processes
        )
        values = tf.reshape(values, [-1, target_size])
    else:
        values = tf.zeros([0, target_size], dtype=relation.dtype)
    if reminder == 0:
        values = values
    else:
        values = tf.concat([values, worker(size - reminder)], 0)
    return values

@tf.function(reduce_retracing=True)
def _transitive_closure(relation, matrix_shape, source, target, tnorm, depth, max_dist, max_update_size, sample, epsilon):
    source = _as_1d_tensor(source)
    max_score = _transform_inv(tf.constant(0., dtype=relation.dtype), max_dist)
    ragged_values, ragged_indices = _sparse_to_ragged_2d(relation.values, relation.indices, matrix_shape)
    ragged_values = tf.ragged.map_flat_values(tnorm.g, ragged_values)
    ragged_sizes = ragged_values.row_lengths()
    shape = tf.stack([tf.cast(tf.size(source), 'int64'), matrix_shape[1]])
    if sample is not None and sample.dtype.is_integer:
        sample = tf.cast(sample, ragged_sizes.dtype)
    x = tf.SparseTensor(
        values=tf.fill([shape[0]], max_score), 
        indices=tf.stack([tf.range(shape[0], dtype='int64'), tf.cast(source, 'int64')], axis=1), 
        dense_shape=shape
    )
    x_values, x_indices = _transform(x.values, max_dist), x.indices
    adj_sizes = tf.gather(ragged_sizes, x_indices[:, 1])
    j = tf.constant(0, dtype='float32')
    while tf.math.logical_and(j < depth, tf.reduce_sum(adj_sizes) > 0):
        tf.autograph.experimental.set_loop_options(
            shape_invariants=[
                (x_indices, tf.TensorShape([None, 2])), 
                (x_values, tf.TensorShape([None])), 
                (adj_sizes, tf.TensorShape([None])),
                (x.dense_shape, tf.TensorShape([2])), 
                (x.indices, tf.TensorShape([None, 2])), 
                (x.values, tf.TensorShape([None]))
            ]
        )
        x_indices_1 = x_indices[:, 1]
        adj_values, adj_indices =  tf.gather(ragged_values, x_indices_1), tf.gather(ragged_indices, x_indices_1)
        _adj_sizes = adj_sizes
        if sample is not None:
            if sample.dtype.is_floating:
                sample_mask = tf.ragged.map_flat_values(lambda _: tf.random.uniform(tf.shape(_), dtype=sample.dtype) < sample, adj_values)
                adj_values, adj_indices = (tf.ragged.boolean_mask(_, sample_mask) for _ in (adj_values, adj_indices))
            elif sample.dtype.is_integer:
                sample_mask = random_ragged_sample_mask(adj_sizes, sample=sample)
                adj_values, adj_indices = (tf.ragged.boolean_mask(_, sample_mask) for _ in (adj_values, adj_indices))
            else:
                raise RuntimeError
            _adj_sizes = adj_values.row_lengths()
            if tf.reduce_sum(_adj_sizes) < 1:
                continue
        x_values_ = tf.repeat(x_values, _adj_sizes) + adj_values.values
        x_indices_ = tf.stack([tf.repeat(x_indices[:, 0], _adj_sizes), adj_indices.values], axis=1)
        x_values_, x_indices_ = _groupby_min_2d(x_values_, x_indices_, shape)
        if max_update_size is not None:
            sample_indices = nsmallest_indices(x_values_, k=max_update_size)
            x_values_ = tf.gather(x_values_, sample_indices)
            x_indices_ = tf.gather(x_indices_, sample_indices)
        x_ = tf.SparseTensor(values=_transform_inv(x_values_, max_dist), indices=x_indices_, dense_shape=shape)
        x_ = sparse_maximum(x, x_)
        x_remaining = tf.sparse.add(x_, tf.sparse.map_values(tf.negative, x))
        mask = x_remaining.values > epsilon
        x_values = _transform(tf.boolean_mask(x_.values, mask), max_dist)
        x_indices = tf.gather(x_remaining.indices, tf.where(mask)[:, 0])
        adj_sizes = tf.gather(ragged_sizes, x_indices[:, 1])
        x = x_
        j = j + 1.
        x.indices.set_shape(tf.TensorShape([None, 2]))
    r = tf.sparse.map_values(lambda _: tnorm.ginv(_transform(_, max_dist)), x)
    if target is not None:
        r = sparse_matrix_gather(r, source=None, target=target)
    return r



