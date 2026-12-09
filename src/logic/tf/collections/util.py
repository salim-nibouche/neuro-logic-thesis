
import tensorflow as tf
from ..util import (
    graph_optimiziation_options, _eager_method, _field_repr, 
    partial, rpartial, identity,
    Counter, hashable, IdRegister, IdHash, Mapping,
    sparse_maximum, sparse_minimum, sparse_gather, sparse_restrict_to,
    dataset_merge, _gen_spawn
)
from ..abstract import LogicalTensor
from ..fuzzy import AbstractFuzzyTensor, FuzzyTensor, SparseFuzzyTensor
from ..operation import safe_multiply

_default_dtype = 'int64'

def _as_hashable(x):
    if tf.is_tensor(x):
        x = x.numpy()
    return map(tuple, x) if len(x.shape) > 1 else x

@tf.function(reduce_retracing=True)
def _groupby_(keys, values):
    I = tf.argsort(keys)
    inv = tf.math.invert_permutation(I)
    values = tf.gather(values, I)
    keys = tf.gather(keys, I)
    keys, I = tf.unique(keys, out_idx=tf.int32)
    inv = tf.gather(I, inv)
    values = tf.RaggedTensor.from_value_rowids(values, I, nrows=tf.size(keys), validate=False)
    return keys, values, inv

@tf.function(reduce_retracing=True)
def _groupby_with_index_(keys, values):
    I = tf.argsort(keys)
    inv = tf.math.invert_permutation(I)
    values = tf.gather(values, I)
    keys = tf.gather(keys, I)
    keys, I = tf.unique(keys, out_idx=tf.int32)
    values = tf.RaggedTensor.from_value_rowids(values, I, nrows=tf.size(keys), validate=False)
    counts = values.row_lengths()
    inv0 = tf.gather(I, inv)
    inv1 = tf.gather(tf.ragged.range(counts).values, inv)
    inv = tf.stack([inv0, inv1], axis=1)
    return keys, values, inv, counts

@tf.function(reduce_retracing=True)
def _groupby_segment_map(fun, keys, values):
    if not isinstance(fun, str):
        raise TypeError
    if fun not in ('sum', 'prod', 'min', 'max', 'mean'):
        raise ValueError
    I = tf.argsort(keys)
    inv = tf.math.invert_permutation(I)
    values = tf.gather(values, I)
    keys = tf.gather(keys, I)
    keys, I = tf.unique(keys, out_idx=tf.int32)
    inv = tf.gather(I, inv)
    values = getattr(tf.math, 'segment_' + fun)(values, I)
    return keys, values, inv

@tf.function(reduce_retracing=True)
def _groupby_segment_variance(keys, values):
    I = tf.argsort(keys)
    inv = tf.math.invert_permutation(I)
    values = tf.gather(values, I)
    keys = tf.gather(keys, I)
    keys, I = tf.unique(keys, out_idx=tf.int32)
    inv = tf.gather(I, inv)
    values = tf.square(values - tf.gather(tf.math.segment_mean(values, I), I))
    values = tf.math.segment_mean(values, I)
    return keys, values, inv

def _groupby_segment_std(cls, keys, values):
    keys, variance, inv = _groupby_segment_variance(keys, values)
    return keys, tf.sqrt(variance), inv

@tf.function(reduce_retracing=True)
def _ravel_multi_index(tensors, shape, axis):
    if not all(_.dtype.is_integer for _ in (tensors, shape, axis)):
        raise TypeError
    rank = tf.rank(tensors)
    with tf.control_dependencies([tf.Assert(
        (axis < rank) & (axis >= -rank)
    &   (tf.reduce_prod(shape) > 0), 
    ('',))]):
        axis = axis % rank
        strides = tf.math.cumprod(shape, exclusive=True, reverse=True)
        strides = tf.reshape(strides, tf.where(tf.range(rank) == axis, -1, 1))
        return tf.reduce_sum(tensors * strides, axis=axis)

def ravel_multi_index(tensors, shape, *, axis=-1):
    if not tf.is_tensor(tensors):
        tensors = tf.convert_to_tensor(tensors)
    if not tf.is_tensor(shape):
        shape = tf.convert_to_tensor(shape)
    return _ravel_multi_index(tensors, shape, tf.cast(axis, 'int32'))

@tf.function(reduce_retracing=True)
def _integer_pack(values):
    shape = tf.shape(values)
    values = tf.reshape(values, [shape[0], -1])
    min, max = tf.reduce_min(values, axis=0), tf.reduce_max(values, axis=0)
    values = values - min
    range = max - min + 1
    strides = tf.math.cumprod(range, exclusive=True, reverse=True)
    packed = tf.reshape(values @ tf.expand_dims(strides, 1), [-1])
    return packed, shape, min, range

def integer_pack(values):
    if not tf.is_tensor(values):
        values = tf.convert_to_tensor(values)
    if not values.dtype.is_integer:
        raise TypeError
    return _integer_pack(values)

@tf.function(reduce_retracing=True)
def _integer_unpack(values, shape, min, range):
    shape = tf.concat([[tf.shape(values, out_type=shape.dtype)[0]], shape[1:]], 0)
    return tf.reshape(min + tf.transpose(tf.unravel_index(values, range)), shape)

def integer_unpack(values, shape, min, range):
    if not tf.is_tensor(values):
        values = tf.convert_to_tensor(values)
    if not tf.is_tensor(shape):
        shape = tf.convert_to_tensor(shape)
    if not tf.is_tensor(min):
        min = tf.convert_to_tensor(min)
    if not tf.is_tensor(range):
        range = tf.convert_to_tensor(range)
    if not all(_.dtype.is_integer for _ in (values, shape, min, range)):
        raise TypeError
    return _integer_unpack(values, shape, min, range)

@tf.function(reduce_retracing=True)
def _hash_(keys):
    return tf.reshape(
        tf.cast(tf.fingerprint(data=keys), _default_dtype) 
    @   tf.expand_dims(tf.pow(tf.constant(2, dtype=_default_dtype), tf.cast(tf.range(8) * 8, _default_dtype)), 1),
        [-1]
    )

@tf.function(reduce_retracing=True)
def _hash(keys, axis=None):
    if axis is None:
        return tf.reshape(_hash_(tf.reshape(keys, [-1])), tf.shape(keys))
    else:
        rank = tf.rank(keys)
        shape = tf.shape(keys)
        with tf.control_dependencies([tf.Assert((axis < rank) & (axis >= -rank), ('',))]):
            axis = tf.cast(axis, rank.dtype) % rank
            perm = tf.concat([tf.range(axis), tf.range(axis + 1, rank), [axis]], 0)
            keys = tf.reshape(tf.transpose(keys, perm), [-1, shape[axis]])
            return tf.reshape(_hash_(keys), tf.gather(shape, perm[:-1]))

@tf.function(reduce_retracing=True)
def _integer_hash(values):
    if not values.dtype.is_integer:
        raise TypeError
    if tf.reduce_all(tf.shape(values)[1:] == 1):
        return tf.reshape(values, [-1])
    else:
        return integer_pack(values)[0]

def tensor_hash(values):
    if not tf.is_tensor(values):
        values = tf.convert_to_tensor(values)
    return _hash_(values)

def integer_hash(values):
    if not tf.is_tensor(values):
        values = tf.convert_to_tensor(values)
    return _integer_hash(values)

def dynamic_hash(values):
    return (integer_hash if values.dtype.is_integer else tensor_hash)(values)

@tf.function(reduce_retracing=True)
def _groupby_index_(keys):
    I = tf.argsort(keys)
    inv = tf.math.invert_permutation(I)
    keys = tf.gather(keys, I)
    keys, I, counts = tf.unique_with_counts(keys, out_idx=tf.int32)
    inv0 = tf.gather(I, inv)
    inv1 = tf.gather(tf.ragged.range(counts).flat_values, inv)
    inv = tf.stack([inv0, inv1], axis=1)
    return keys, inv, counts

@tf.function(reduce_retracing=True)
def _ragged_mesh_grid(i, j):
    i_row_lengths, j_row_lengths = i.row_lengths(), j.row_lengths()
    i_ = tf.repeat(i.flat_values, tf.repeat(j_row_lengths, i_row_lengths))
    j_ = tf.reshape(tf.repeat(j.to_tensor(-1), i_row_lengths, axis=0), [-1])
    j_ = tf.boolean_mask(j_, j_ >= 0)
    return i_, j_

