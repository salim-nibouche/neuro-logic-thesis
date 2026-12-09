
import tensorflow as tf

from .util import (
    graph_optimiziation_options, LogicalTensor, _default_dtype, _as_hashable, _hash_, 
    integer_hash, dynamic_hash, _ragged_mesh_grid, _groupby_index_, integer_pack, integer_unpack
)

@tf.function(reduce_retracing=True)
def _unique_nd(values):
    size = tf.shape(values)[0]
    if size == 0:
        unique = tf.zeros(tf.concat([[0], tf.shape(values)[1:]], 0), dtype=values.dtype)
        inv = counts = tf.constant([], dtype='int32')
        return unique, inv, counts
    elif size == 1:
        return values, tf.constant([0], dtype='int32'), tf.constant([1], dtype='int32')
    elif size == 2:
        if tf.reduce_all(values[:1] == values[1:2]):
            return values[:1], tf.zeros([2], dtype='int32'), tf.constant([2], dtype='int32')
        else:
            return values, tf.range(2), tf.ones([2], dtype='int32')
    elif tf.reduce_all(tf.shape(values)[1:] == 1):
        unique, inv, counts = tf.unique_with_counts(tf.reshape(values, [-1]), out_idx=tf.int32)
        unique = tf.reshape(unique, tf.concat([[tf.size(unique)], tf.shape(values)[1:]], 0))
        return unique, inv, counts
    else:
        if values.dtype.is_integer:
            hash_values, *cache = integer_pack(values)
            unique, inv, counts = tf.unique_with_counts(hash_values, out_idx=tf.int32)
            return integer_unpack(unique, *cache), inv, counts
        else:
            dims = tf.shape(values)[1:]
            _values = tf.reshape(values, [size, -1])
            hash_values = _hash_(_values)
            hash_values, inv, counts = _groupby_index_(hash_values)
            cumcounts = tf.math.cumsum(counts, exclusive=True)
            index = tf.math.invert_permutation(tf.gather(cumcounts, inv[:, 0]) + inv[:, 1])
            index = tf.RaggedTensor.from_row_lengths(index, counts, validate=False)
            i, j = _ragged_mesh_grid(index, index)
            mask = i >= j
            mask = tf.ensure_shape(mask, [None])
            i, j = (tf.boolean_mask(_, mask) for _ in (i, j))
            mask = tf.reduce_all(tf.gather(_values, i) == tf.gather(_values, j), axis=-1)
            mask = tf.ensure_shape(mask, [None])
            i, j = (tf.boolean_mask(_, mask) for _ in (i, j))
            index = tf.math.unsorted_segment_min(j, i, size)
            unique_index, inv, counts = tf.unique_with_counts(index, out_idx=tf.int32)
            unique = tf.gather(values, unique_index)
            return unique, inv, counts

def unique_nd(values):
    if not tf.is_tensor(values):
        values = tf.convert_to_tensor(values)
    return _unique_nd(values)

@tf.function(reduce_retracing=True)
def _argsort_hash(values):
    if tf.reduce_all(tf.shape(values)[1:] == 1):
        return tf.reshape(values, [-1])
    else:
        return integer_pack(values)[0] if values.dtype.is_integer else values

@tf.function(reduce_retracing=True)
def _argsort_nd(values, key, direction, stable):
    if key == 'unique' if isinstance(key, str) or (isinstance(key, tf.Tensor) and key.dtype == tf.string) else False:
        _, values, _ = _unique_nd(values)
        return tf.argsort(values, direction=direction, stable=stable)
    else:
        if isinstance(key, tf.Tensor):
            values = tf.case([(key == '', lambda: values)])
        else:
            values = values if key is None or (isinstance(key, str) and key == '') else key(values)
        values = _argsort_hash(values)
        with tf.control_dependencies([tf.Assert(tf.rank(values) == 1, ('NotImplemented',)),]):
            return tf.argsort(values, direction=direction, stable=stable)

def argsort_nd(values, *, key=None, direction='ASCENDING', stable=True):
    if not tf.is_tensor(values):
        values = tf.convert_to_tensor(values)
    if isinstance(key, str) and key == 'auto':
        key = None if values.dtype.is_integer else tf.cond(
            (not values.dtype.is_floating) | (tf.rank(values) > 1),
            lambda: tf.constant('unique'), lambda: tf.constant('')
        )
    return _argsort_nd(values, key, direction, stable)

def sort_nd(values, *, key=None, direction='ASCENDING', stable=True):
    return tf.gather(values, argsort_nd(values, key=key, direction=direction, stable=stable))

@tf.function(reduce_retracing=True)
def _where_pairwise_equals(x, y, /):
    if x.dtype != y.dtype:
        raise TypeError
    x_size, y_size = tf.shape(x)[0], tf.shape(y)[0]
    with tf.control_dependencies([
        tf.Assert(tf.rank(x) == tf.rank(y), ('',)),
        tf.Assert(tf.reduce_all(tf.shape(x)[1:] == tf.shape(y)[1:]), ('',))
    ]):
        x = tf.reshape(x, [x_size, -1])
        y = tf.reshape(y, [y_size, -1])
    if x.dtype.is_integer:
        if tf.reduce_all(tf.shape(x)[1:] == 1):
            hash_values = tf.concat([tf.reshape(x, [-1]), tf.reshape(y, [-1])], 0) 
        else:
            hash_values = integer_pack(tf.concat([x, y], 0))[0]
    else:
        hash_values = tf.concat([_hash_(x), _hash_(y)], 0)
    hash_values, I = tf.unique(hash_values, out_idx=tf.int32)
    i, j = I[:x_size], I[x_size:]
    i_counts = tf.math.unsorted_segment_sum(tf.ones(tf.shape(i), dtype='int32'), i, num_segments=tf.size(hash_values))
    j_counts = tf.math.unsorted_segment_sum(tf.ones(tf.shape(j), dtype='int32'), j, num_segments=tf.size(hash_values))
    argsort_x, argsort_y = map(tf.argsort, (i, j))
    I = tf.RaggedTensor.from_row_lengths(argsort_x, i_counts, validate=False)
    J = tf.RaggedTensor.from_row_lengths(argsort_y, j_counts, validate=False)
    I, J = _ragged_mesh_grid(I, J)
    if not x.dtype.is_integer:
        mask = tf.reduce_all(tf.gather(x, I) == tf.gather(y, J), axis=-1)
        mask = tf.ensure_shape(mask, [None])
        I, J = (tf.boolean_mask(_, mask) for _ in (I, J))
    return tf.stack([I, J], axis=-1)

@tf.function(reduce_retracing=True)
def _pairwise_equals(x, y, /):
    indices = _where_pairwise_equals(x, y)
    return tf.scatter_nd(indices, tf.ones(tf.shape(indices)[0], dtype='bool'), [tf.shape(x)[0], tf.shape(y)[0]])

@tf.function(reduce_retracing=True)
def _contains(x, y, /):
    indices = tf.unique(_where_pairwise_equals(y, x)[:, 0])[0]
    return tf.scatter_nd(tf.expand_dims(indices, 1), tf.ones(tf.size(indices), dtype='bool'), [tf.shape(y)[0]])

@tf.function(reduce_retracing=True)
def _index_of(x, y, /, *, method='first'):
    _method = 'unsorted_segment_' + ('min' if method == 'first' else 'max')
    yindices, xindices = tf.unstack(_where_pairwise_equals(y, x), axis=-1, num=2)
    xindices = getattr(tf.math, _method)(xindices, yindices, tf.shape(y)[0])
    nan = getattr(xindices.dtype, 'max' if method == 'first' else 'min')
    return tf.where(xindices == nan, -1, xindices)

class TensorSet(LogicalTensor):
    values: tf.Tensor
    def __init__(self, /, values, *, validate=True):
        if validate:
            self.values, _, _ = type(self).unique(values)
        else:
            self.values = values if tf.is_tensor(values) else tf.convert_to_tensor(values)
    @staticmethod
    def hash(keys, axis=None):
        if not tf.is_tensor(keys):
            keys = tf.convert_to_tensor(keys)
        if axis is not None:
            axis = tf.cast(axis, 'int32')
        return _hash(keys, axis=axis)
    unique = staticmethod(unique_nd)
    argsort = staticmethod(argsort_nd)
    sort = staticmethod(sort_nd)
    def pairwise_equals(x, y, /):
        if isinstance(x, TensorSet):
            x = x.values
        if isinstance(y, TensorSet):
            y = y.values
        if not tf.is_tensor(x):
            x = tf.convert_to_tensor(x)
        if not tf.is_tensor(y):
            y = tf.convert_to_tensor(y)
        return _pairwise_equals(x, y)
    def where_pairwise_equals(x, y, /):
        if isinstance(x, TensorSet):
            x = x.values
        if isinstance(y, TensorSet):
            y = y.values
        if not tf.is_tensor(x):
            x = tf.convert_to_tensor(x)
        if not tf.is_tensor(y):
            y = tf.convert_to_tensor(y)
        return _where_pairwise_equals(x, y)
    def contains(x, y, /):
        if isinstance(x, TensorSet):
            x = x.values
        if isinstance(y, TensorSet):
            y = y.values
        if not tf.is_tensor(x):
            x = tf.convert_to_tensor(x)
        if not tf.is_tensor(y):
            y = tf.convert_to_tensor(y)
        return _contains(x, y)
    def index_of(x, y, /, *, method='first'):
        if isinstance(x, TensorSet):
            x = x.values
        if isinstance(y, TensorSet):
            y = y.values
        if not tf.is_tensor(x):
            x = tf.convert_to_tensor(x)
        if not tf.is_tensor(y):
            y = tf.convert_to_tensor(y)
        return _index_of(x, y)
    def __len__(self):
        size, *_ = self.values.shape.as_list()
        if size is None:
            raise TypeError
        return size
    def __or__(x, y):
        is_set = False
        if isinstance(x, TensorSet):
            x = x.values
            is_set = True
        if isinstance(y, TensorSet):
            y = y.values
            is_set = True
        if not tf.is_tensor(x):
            x = tf.convert_to_tensor(x)
        if not tf.is_tensor(y):
            y = tf.convert_to_tensor(y)
        values = tf.concat([x, y], 0)
        return TensorSet(values) if is_set else values
    def __and__(x, y):
        validate = False
        is_set = False
        if isinstance(x, TensorSet):
            x = x.values
            is_set = True
        else:
            validate = True
        if isinstance(y, TensorSet):
            y = y.values
            is_set = True
        if not tf.is_tensor(x):
            x = tf.convert_to_tensor(x)
        if not tf.is_tensor(y):
            y = tf.convert_to_tensor(y)
        values = tf.boolean_mask(x, TensorSet.contains(y, x))
        return TensorSet(values, validate=validate) if is_set else values
    def __sub__(x, y):
        validate = False
        is_set = False
        if isinstance(x, TensorSet):
            x = x.values
            is_set = True
        else:
            validate = True
        if isinstance(y, TensorSet):
            y = y.values
            is_set = True
        if not tf.is_tensor(x):
            x = tf.convert_to_tensor(x)
        if not tf.is_tensor(y):
            y = tf.convert_to_tensor(y)
        values = tf.boolean_mask(x, ~TensorSet.contains(y, x))
        return TensorSet(values, validate=validate) if is_set else values
    def __xor__(x, y):
        validate = False
        is_set = False
        if isinstance(x, TensorSet):
            x = x.values
            is_set = True
        else:
            validate = True
        if isinstance(y, TensorSet):
            y = y.values
            is_set = True
        if not tf.is_tensor(x):
            x = tf.convert_to_tensor(x)
        if not tf.is_tensor(y):
            y = tf.convert_to_tensor(y)
        values = tf.concat([
            tf.boolean_mask(x, ~TensorSet.contains(y, x)),
            tf.boolean_mask(y, ~TensorSet.contains(x, y))
        ], 0)
        return TensorSet(values, validate=validate) if is_set else values
    def __eq__(x, y):
        x_counts = y_counts = None
        if isinstance(x, TensorSet):
            x = x.values
        else:
            if not tf.is_tensor(x):
                x = tf.convert_to_tensor(x)
            x, _, x_counts = TensorSet.unique(x)
        if isinstance(y, TensorSet):
            y = y.values
        else:
            if not tf.is_tensor(y):
                y = tf.convert_to_tensor(y)
            y, _, y_counts = TensorSet.unique(y)
        if tf.rank(x) != tf.rank(y):
            return tf.constant(False)
        elif ~tf.reduce_all(tf.shape(x) == tf.shape(y)):
            return tf.constant(False)
        else:
            indices = _where_pairwise_equals(x, y)
            equals = tf.shape(indices)[0] == tf.shape(x)[0]
            if x_counts is None and y_counts is None:
                return equals
            x_counts = (
                tf.ones(tf.shape(x)[0]) if x_counts is None 
                else x_counts
            )
            y_counts = (
                tf.ones(tf.shape(y)[0]) if y_counts is None 
                else tf.gather(
                    y_counts, 
                    tf.gather(
                        indices[:, 1], 
                        tf.argsort(indices[:, 0])
                    )
                )
            )
            return equals & tf.reduce_all(x_counts == y_counts)
    def __ne__(x, y):
        return ~TensorSet.__eq__(x, y)
    def __le__(x, y):
        if not isinstance(x, TensorSet):
            raise TypeError
        if not isinstance(y, TensorSet):
            raise TypeError
        x, y = x.values, y.values
        return tf.reduce_all(TensorSet.contains(y, x))
    def __ge__(x, y):
        if not isinstance(x, TensorSet):
            raise TypeError
        if not isinstance(y, TensorSet):
            raise TypeError
        x, y = x.values, y.values
        return tf.reduce_all(TensorSet.contains(x, y))
    def __lt__(x, y):
        if not isinstance(x, TensorSet):
            raise TypeError
        if not isinstance(y, TensorSet):
            raise TypeError
        x, y = x.values, y.values
        return tf.reduce_all(TensorSet.contains(y, x)) & (tf.shape(x)[0] < tf.shape(y)[0])
    def __gt__(x, y):
        if not isinstance(x, TensorSet):
            raise TypeError
        if not isinstance(y, TensorSet):
            raise TypeError
        x, y = x.values, y.values
        return tf.reduce_all(TensorSet.contains(x, y)) & (tf.shape(x)[0] > tf.shape(y)[0])
    def numpy(self):
        return set(_as_hashable(self.values.numpy()))

