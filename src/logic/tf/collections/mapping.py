
import tensorflow as tf, numpy as np, typing, itertools, inspect
from functools import wraps

from .util import (
    graph_optimiziation_options, LogicalTensor, _field_repr, _eager_method, _default_dtype, _as_hashable, _hash_, ravel_multi_index, 
    _groupby_, _groupby_segment_map, _groupby_segment_variance, _groupby_segment_std,
    partial, rpartial
)
from .set import TensorSet

from inspect import _empty as EMPTY
_type_ = type

def _groupby(keys, values):
    unique_keys, key_index, counts = TensorSet.unique(keys)
    key_index, values, inv = _groupby_(key_index, values)
    keys = tf.gather(unique_keys, key_index)
    return keys, values, inv

def _hashable_method(no_hash_fun, hash_fun, name=None):
    def fun(*args, **kwargs):
        use_hash = kwargs.pop('use_hash', False)
        if use_hash is ...:
            if isinstance(no_hash_fun, staticmethod):
                raise ValueError
            use_hash = args[0].use_hash
        return hash_fun(*args, **kwargs) if use_hash else no_hash_fun(*args, **kwargs)
    fun.__signature__ = inspect.signature(no_hash_fun)
    if name is None:
        fun.__name__ = no_hash_fun.__name__
        fun.__qualname__ = no_hash_fun.__qualname__
    else:
        fun.__name__ = name
        fun.__qualname__ = '.'.join([
            no_hash_fun.__qualname__.rsplit('.', 1)[0], name
        ])
    fun.__doc__ = '\n'.join(filter(bool, [
        no_hash_fun.__doc__, hash_fun.__doc__
    ]))
    fun.__module__ = no_hash_fun.__module__
    fun.__wrapped__ = no_hash_fun
    fun.__hash_wrapped__ = hash_fun
    return fun

class TensorMapping(LogicalTensor):
    keys: tf.Tensor
    values: typing.Union[tf.Tensor, tf.RaggedTensor]
    length: tf.Tensor
    built: bool
    use_hash: bool
    _attr = staticmethod(dict(
        keys=EMPTY, values=EMPTY
    ))
    _py_attr = staticmethod(dict(
        use_hash=False
    ))
    @classmethod
    def _validate(cls, keys, values):
        if not isinstance(keys, tf.Tensor):
            raise TypeError
        if not isinstance(values, (tf.Tensor, tf.RaggedTensor)):
            raise TypeError
        return [
           (tf.rank(keys) > 0) & (tf.rank(values) > 0),
            (tf.shape(keys)[0] == tf.shape(values)[0])
        ]
    @classmethod
    def _validate_py(cls, use_hash):
        if not isinstance(use_hash, bool):
            raise TypeError
    def _build(self, build, validate):
        if not isinstance(build, bool):
            raise TypeError
        self.length = tf.shape(self.keys)[0]
        self.built = build
    def __init__(
        self, /, keys, values, *, validate=True, build=True, **attributes
    ):
        cls = type(self)
        py_attributes = {
            attr: attributes.pop(attr, default) 
            for attr, default in cls._py_attr.items()
        }
        if any(val is EMPTY for val in py_attributes.values()):
            raise TypeError
        attributes.update(
            (attr, val) for attr, val in cls._attr.items() 
            if val is not EMPTY
        )
        if not tf.is_tensor(keys):
            keys = tf.convert_to_tensor(keys)
        if not tf.is_tensor(values):
            values = tf.convert_to_tensor(values)
        attributes.update(keys=keys, values=values)
        if not(set(attributes) >= set(cls._attr)):
            raise ValueError
        assertions = (
            [tf.Assert(_, ('',)) for _ in cls._validate(**attributes)]
            if validate else []
        )
        with tf.control_dependencies(assertions):
            for attr, val in attributes.items():
                setattr(self, attr, tf.identity(val) if validate else val)
        cls._validate_py(**py_attributes)
        for attr, val in py_attributes.items():
            setattr(self, attr, val)
        self._build(build, validate)
    def apply(self, /, keys=..., values=..., validate=False, build=False, **kwargs):
        cls = type(self)
        attrs = set(cls._attr) - {'keys', 'values'}
        for attr in attrs | set(cls._py_attr):
            kwargs.setdefault(attr, ...)
        if set(kwargs) != attrs | set(cls._py_attr):
            raise ValueError
        kwargs.update(keys=keys, values=values)
        attributes = {
            attr: getattr(self, attr) if val is ... 
                  else val(getattr(self, attr)) if callable(val)
                  else val
            for attr, val in kwargs.items()
        }
        return type(self)(**attributes, validate=validate, build=build)
    def build(self):
        return self if self.built else self.apply(validate=False, build=True)
    def astype(self, type, *, validate=True, build=True):
        if isinstance(type, _type_) and issubclass(type, TensorMapping):
            if _type_(self) is type and not validate:
                return self
            attributes = {attr: getattr(self, attr) for attr in type._attr | type._py_attr}
            return type(**attributes, build=build, validate=validate)
        raise TypeError
    @_eager_method
    def py(self):
        return dict(zip(
            _as_hashable(np.flip(self.keys.numpy(), axis=0)), 
            _as_hashable(np.flip(self.values.numpy(), axis=0))
        ))
    @_eager_method
    def pandas(self):
        import pandas as pd
        keys = self.keys.numpy()
        index = (
            pd.MultiIndex.from_tuples(list(_as_hashable(keys)), names=list(range(keys.shape[1]))) 
            if len(keys.shape) > 1 else list(_as_hashable(keys))
        )
        return pd.Series(list(_as_hashable(self.values)), index=index)
    @classmethod
    def from_py(cls, /, value, **kwargs):
        keys = tf.constant(list(value.keys()))
        values = tf.constant(list(value.values()))
        return cls(keys, values, **kwargs)
    @classmethod
    def from_pandas(cls, /, value, **kwargs):
        keys = tf.constant(value.index.values)
        values = tf.constant(value.values)
        return cls(keys, values, **kwargs)
    def __repr__(self):
        if tf.executing_eagerly():
            return '%s({%s})' % (type(self).__name__, ', '.join(': '.join(map(str, item)) for item in zip(self.keys.numpy(), self.values.numpy())))
        else:
            return '%s(keys=%s, values=%s)' % (
                type(self).__name__, _field_repr(self.keys), _field_repr(self.values)
            )
    @property
    def items(self):
        return tf.stack([self.keys, self.values], axis=1)
    def __len__(self):
        size, *_ = self.keys.shape.as_list()
        if size is None:
            raise ValueError
        return size
    def __getitem__(self, keys, *, use_hash=...):
        if not tf.is_tensor(keys):
            keys = tf.convert_to_tensor(keys)
        return self._getitem(keys, use_hash=use_hash)
    def __contains__(self, keys, *, use_hash=...):
        if not tf.is_tensor(keys):
            keys = tf.convert_to_tensor(keys)
        index = self._index_of(keys, use_hash=use_hash)
        return index >= 0
    @tf.function(reduce_retracing=True)
    def _key_equality_matrix(self, keys):
        if self.keys.dtype != keys.dtype:
            raise TypeError
        with tf.control_dependencies([
            tf.Assert(tf.rank(keys) == tf.rank(self.keys), ('',)),
            tf.Assert(tf.reduce_all(tf.shape(keys)[1:] == tf.shape(self.keys)[1:]), ('',))
        ]):
            return tf.ensure_shape(tf.reduce_all(
                tf.reshape(self.keys, [tf.shape(self.keys)[0], 1, -1]) 
            ==  tf.reshape(keys, [1, tf.shape(keys)[0], -1]), 
                axis=-1
            ), [None, None])
    def _hash_key_equality_matrix(self, keys):
        indices = self._key_equality_indices(keys, use_hash=True)
        return tf.scatter_nd(
            indices, tf.ones(tf.shape(indices)[:1], dtype='bool'), 
            [tf.shape(self.keys)[0], tf.shape(keys)[0]]
        )
    _key_equality_matrix = _hashable_method(_key_equality_matrix, _hash_key_equality_matrix)
    def _key_equality_indices(self, keys):
        return tf.where(self._key_equality_matrix(keys, use_hash=False))
    def _hash_key_equality_indices(self, keys):
        if self.keys.dtype != keys.dtype:
            raise TypeError
        return TensorSet.where_pairwise_equals(self.keys, keys)
    _key_equality_indices = _hashable_method(_key_equality_indices, _hash_key_equality_indices)
    @tf.function(reduce_retracing=True)
    def _index_of(self, keys):
        ndims = tf.rank(self.keys) - 1
        dim = tf.reduce_prod(tf.shape(self.keys)[1:])
        keys_shape = tf.shape(keys)[:tf.rank(keys) - ndims]
        with tf.control_dependencies([
            tf.Assert(tf.rank(keys) >= ndims, ('',)),
            tf.Assert(tf.reduce_all(tf.shape(keys)[tf.rank(keys) - ndims:] == tf.shape(self.keys)[1:]), ('',))
        ]):
            if (tf.size(keys) == 0) | (tf.size(self.keys) == 0):
                return tf.fill(keys_shape, tf.constant(-1, dtype='int64'))
            else:
                mask = tf.reduce_all(
                    tf.reshape(keys     , [-1, 1, dim])
                ==  tf.reshape(self.keys, [1, -1, dim]), 
                    axis=-1
                )
                index = tf.argmax(mask, axis=-1)
                exists = tf.reshape(tf.gather(mask, tf.expand_dims(index, -1), batch_dims=-1, axis=-1), [-1])
                return tf.reshape(tf.where(exists, index, -1), keys_shape)
    @tf.function(reduce_retracing=True)
    def _hash_index_of(self, keys):
        ndims = tf.rank(self.keys) - 1
        dim = tf.reduce_prod(tf.shape(self.keys)[1:])
        keys_shape = tf.shape(keys)[:tf.rank(keys) - ndims]
        with tf.control_dependencies([
            tf.Assert(tf.rank(keys) >= ndims, ('',)),
            tf.Assert(tf.reduce_all(tf.shape(keys)[tf.rank(keys) - ndims:] == tf.shape(self.keys)[1:]), ('',))
        ]):
                keys = tf.reshape(keys, [-1, dim])
                candidates = tf.reshape(self.keys, [-1, dim])
                return tf.cast(tf.reshape(TensorSet.index_of(candidates, keys), keys_shape), 'int64')
    _index_of = _hashable_method(_index_of, _hash_index_of)
    @tf.function(reduce_retracing=True)
    def _all_index_of(self, keys):
        ndims = tf.rank(self.keys) - 1
        dim = tf.reduce_prod(tf.shape(self.keys)[1:])
        keys_shape = tf.shape(keys)[:tf.rank(keys) - ndims]
        with tf.control_dependencies([
            tf.Assert(tf.rank(keys) >= ndims, ('',)),
            tf.Assert(tf.reduce_all(tf.shape(keys)[tf.rank(keys) - ndims:] == tf.shape(self.keys)[1:]), ('',))
        ]):
            if (tf.size(keys) == 0) | (tf.size(self.keys) == 0):
                return tf.RaggedTensor.from_row_lengths(
                    tf.constant([], dtype='int64'), 
                    tf.zeros([tf.reduce_prod(keys_shape)], dtype='int32'), 
                    validate=False
                )
            else:
                mask = tf.reduce_all(
                    tf.reshape(keys     , [-1, 1, dim])
                ==  tf.reshape(self.keys, [1, -1, dim]), 
                    axis=-1
                )
                index = tf.where(mask)
                I = ravel_multi_index(tf.cast(index[:, :-1], 'int32'), keys_shape)
                J = index[:, -1]
                row_lengths = tf.math.segment_sum(tf.ones_like(I), I)
                padding = tf.zeros([tf.reduce_prod(keys_shape) - tf.size(row_lengths)], dtype=row_lengths.dtype)
                row_lengths = tf.concat([row_lengths, padding], 0)
                return tf.RaggedTensor.from_row_lengths(J, row_lengths, validate=False)
    @tf.function(reduce_retracing=True)
    def _hash_all_index_of(self, keys):
        ndims = tf.rank(self.keys) - 1
        dim = tf.reduce_prod(tf.shape(self.keys)[1:])
        keys_shape = tf.shape(keys)[:tf.rank(keys) - ndims]
        with tf.control_dependencies([
            tf.Assert(tf.rank(keys) >= ndims, ('',)),
            tf.Assert(tf.reduce_all(tf.shape(keys)[tf.rank(keys) - ndims:] == tf.shape(self.keys)[1:]), ('',))
        ]):
            if (tf.size(keys) == 0) | (tf.size(self.keys) == 0):
                return tf.RaggedTensor.from_row_lengths(
                    tf.constant([], dtype='int64'), 
                    tf.zeros([tf.reduce_prod(keys_shape)], dtype='int32'), 
                    validate=False
                )
            else:
                keys = tf.reshape(keys, [-1, dim])
                candidates = tf.reshape(self.keys, [-1, dim])
                index = TensorSet.where_pairwise_equals(keys, candidates)
                index = tf.gather(index, tf.argsort(index[:, 0]))
                J, I = tf.cast(index[:, 1], 'int64'), tf.cast(index[:, 0], 'int32')
                row_lengths = tf.math.segment_sum(tf.ones_like(I), I)
                padding = tf.zeros([tf.reduce_prod(keys_shape) - tf.size(row_lengths)], dtype=row_lengths.dtype)
                row_lengths = tf.concat([row_lengths, padding], 0)
                return tf.RaggedTensor.from_row_lengths(J, row_lengths, validate=False)
    _all_index_of = _hashable_method(_all_index_of, _hash_all_index_of)
    @classmethod
    def _default_default(cls, values):
        if values.dtype.is_floating:
            return tf.constant(float('nan'), dtype=values.dtype)
        if values.dtype.is_integer:
            return tf.constant(-1, dtype=values.dtype)
        if values.dtype == tf.bool:
            return tf.constant(False, dtype=values.dtype)
        if values.dtype == tf.string:
            return tf.constant('', dtype=values.dtype)
        raise NotImplementedError
    @tf.function(reduce_retracing=True)
    def _getitem(self, keys):
        index = self._index_of(keys, use_hash=False)
        with tf.control_dependencies([tf.Assert(tf.reduce_all(index >= 0), ('',))]):
            return tf.gather(self.values, index)
    @tf.function(reduce_retracing=True)
    def _hash_getitem(self, keys):
        index = self._index_of(keys, use_hash=True)
        with tf.control_dependencies([tf.Assert(tf.reduce_all(index >= 0), ('',))]):
            return tf.gather(self.values, index)
    _getitem = _hashable_method(_getitem, _hash_getitem)
    @tf.function(reduce_retracing=True)
    def _get(self, keys, default):
        index = self._index_of(keys, use_hash=False)
        shape = tf.concat([tf.shape(index), tf.ones([tf.rank(self.values) - 1], dtype='int32')], 0)
        return tf.where(tf.reshape(index >= 0, shape), tf.gather(self.values, tf.maximum(index, 0)), default)
    @tf.function(reduce_retracing=True)
    def _hash_get(self, keys, default):
        index = self._index_of(keys, use_hash=True)
        shape = tf.concat([tf.shape(index), tf.ones([tf.rank(self.values) - 1], dtype='int32')], 0)
        return tf.where(tf.reshape(index >= 0, shape), tf.gather(self.values, tf.maximum(index, 0)), default)
    _get = _hashable_method(_get, _hash_get)
    def get(self, keys, default=None, *, use_hash=...):
        if default is None:
            default = type(self)._default_default(self.values) 
        if not tf.is_tensor(default):
            default = tf.convert_to_tensor(default)
        if default.dtype != self.values.dtype:
            raise TypeError
        if not tf.is_tensor(keys):
            keys = tf.convert_to_tensor(keys)
        return self._get(keys, default=default, use_hash=use_hash)
    def get_all(self, keys, *, use_hash=...):
        if not tf.is_tensor(keys):
            keys = tf.convert_to_tensor(keys)
        return tf.gather(self.values, self._all_index_of(keys, use_hash=use_hash))
    def sort_keys(self, /, *, key=None, direction='ASCENDING', stable=True):
        index = TensorSet.argsort(self.keys, key=key, direction=direction, stable=stable)
        return self.gather(index)
    def sort_values(self, /, *, key=None, direction='ASCENDING', stable=True):
        index = TensorSet.argsort(self.values, key=key, direction=direction, stable=stable)
        return self.gather(index)
    @tf.function(reduce_retracing=True)
    def drop_key_duplicates(self, /, *, keep='first', assert_unique=False):
        if keep is None:
            if assert_unique:
                raise NotImplementedError
            _, idx, count = TensorSet.unique(self.keys)
            return self.filter(tf.gather(count, idx) == 1)
        if keep not in ('first', 'last'):
            raise ValueError
        method = 'unsorted_segment_' + ('min' if keep == 'first' else 'max')
        _, segments, counts = TensorSet.unique(self.keys)
        index = getattr(tf.math, method)(tf.range(self.length), segments, tf.size(counts))
        assertions = []
        if assert_unique:
            if self.values.dtype.is_integer or self.values.dtype.is_floating:
                values = self.values
            else:
                _, values, _ = TensorSet.unique(self.values)
            assertions.append(tf.reduce_all(
                tf.math.unsorted_segment_min(values, segments, tf.size(counts))
            ==  tf.math.unsorted_segment_max(values, segments, tf.size(counts))
            ))
        with tf.control_dependencies([tf.Assert(_, ('',)) for _ in assertions]):
            return self.gather(index)
    @tf.function(reduce_retracing=True)
    def drop_value_duplicates(self, /, *, keep='first', assert_unique=False):
        if keep is None:
            if assert_unique:
                raise NotImplementedError
            _, idx, count = TensorSet.unique(self.values)
            return self.filter(tf.gather(count, idx) == 1)
        if keep not in ('first', 'last'):
            raise ValueError
        method = 'unsorted_segment_' + ('min' if keep == 'first' else 'max')
        _, segments, counts = TensorSet.unique(self.values)
        index = getattr(tf.math, method)(tf.range(self.length), segments, tf.size(counts))
        assertions = []
        if assert_unique:
            if self.values.dtype.is_integer or self.values.dtype.is_floating:
                values = self.values
            else:
                _, values, _ = TensorSet.unique(self.values)
            assertions.append(tf.reduce_all(
                tf.math.unsorted_segment_min(values, segments, tf.size(counts))
            ==  tf.math.unsorted_segment_max(values, segments, tf.size(counts))
            ))
        with tf.control_dependencies([tf.Assert(_, ('',)) for _ in assertions]):
            return self.gather(index)
    @tf.function(reduce_retracing=True)
    def _discard(self, keys):
        mask = ~tf.reduce_any(self._key_equality_matrix(keys, use_hash=False), axis=1)
        other = self.filter(mask)
        return other, mask
    @tf.function(reduce_retracing=True)
    def _hash_discard(self, keys):
        indices = self._key_equality_indices(keys, use_hash=True)
        discard_indices = tf.unique(indices[:, 0])[0]
        mask = ~tf.scatter_nd(
            tf.expand_dims(discard_indices, 1), 
            tf.ones(tf.size(discard_indices), dtype='bool'), 
            tf.shape(self.keys, out_type=discard_indices.dtype)[:1]
        )
        mask = tf.ensure_shape(mask, [None])
        other = self.filter(mask)
        return other, mask
    _discard = _hashable_method(_discard, _hash_discard)
    def discard(self, /, keys, *, return_mask=False, use_hash=...):
        if not tf.is_tensor(keys):
            keys = tf.convert_to_tensor(keys)
        other, mask = self._discard(keys, use_hash=use_hash)
        return (other, mask) if return_mask else other
    @tf.function(reduce_retracing=True)
    def _remove(self, keys):
        matrix = self._key_equality_matrix(keys, use_hash=False)
        with tf.control_dependencies([tf.Assert(
            tf.reduce_all(tf.reduce_any(matrix, axis=0)), 
        ('',))]):
            mask = ~tf.reduce_any(matrix, axis=1)
            other = self.filter(mask)
            return other, mask
    @tf.function(reduce_retracing=True)
    def _hash_remove(self, keys):
        indices = self._key_equality_indices(keys, use_hash=True)
        discard_indices = tf.unique(indices[:, 0])[0]
        exist_indices = tf.unique(indices[:, 1])[0]
        exist = tf.scatter_nd(
            tf.expand_dims(exist_indices, 1), 
            tf.ones(tf.size(exist_indices), dtype='bool'), 
            tf.shape(keys)[:1]
        )
        with tf.control_dependencies([tf.Assert(tf.reduce_all(exist), ('',))]):
            mask = ~tf.scatter_nd(
                tf.expand_dims(discard_indices, 1), 
                tf.ones(tf.size(discard_indices), dtype='bool'), 
                tf.shape(self.keys)[:1]
            )
            mask = tf.ensure_shape(mask, [None])
            other = self.filter(mask)
            return other, mask
    _remove = _hashable_method(_remove, _hash_remove)
    def remove(self, /, keys, *, return_mask=False, use_hash=...):
        if not tf.is_tensor(keys):
            keys = tf.convert_to_tensor(keys)
        other, mask = self._remove(keys, use_hash=use_hash)
        return (other, mask) if return_mask else other
    def permute(self, /, target=None, *, source=None, index=None, use_hash=...):
        if (
            not isinstance(target, (tf.Tensor, TensorPermutation, type(None))) 
        or  not isinstance(source, (tf.Tensor, type(None)))
        or  not isinstance(index, (tf.Tensor, type(None)))
        ):
            raise TypeError
        if use_hash is ...:
            use_hash = self.use_hash
        if index is not None:
            if not isinstance(index, tf.Tensor) or not index.dtype.is_integer:
                raise TypeError
            if source is not None or target is not None:
                raise ValueError
            with tf.control_dependencies([
                tf.Assert((tf.rank(index) == 1) & (tf.size(index) == self.length), ('',)),
                tf.Assert(tf.reduce_all(tf.sort(index) == tf.range(self.length, dtype=index.dtype)), ('',))
            ]):
                perm = tf.identity(index)
        else:
            if target is None:
                raise ValueError
            perm = (
                TensorPermutation(source, target, use_hash=use_hash) if source is not None 
                else TensorPermutation(self.keys, target, use_hash=use_hash) if isinstance(target, tf.Tensor) 
                else target
            )
            perm = TensorMapping(self.keys, self.keys, use_hash=use_hash).update(perm, use_hash=use_hash)
            perm = perm.astype(TensorPermutation).permutation_index
        return self.gather(perm)
    def compose(self, /, target=None, *, source=None, index=None, use_hash=...):
        if (
            not isinstance(target, (tf.Tensor, TensorMapping, type(None))) 
        or  not isinstance(source, (tf.Tensor, type(None)))
        or  not isinstance(index, (tf.Tensor, type(None)))
        ):
            raise TypeError
        if index is not None:
            if target is not None:
                raise ValueError
            if isinstance(index, tf.Tensor) and index.dtype.is_integer:
                with tf.control_dependencies([tf.Assert(tf.rank(index) == 1, ('',))]):
                    if source is None:
                        source = tf.range(tf.size(index))
                    index = tf.identity(index)
            elif isinstance(index, TensorMapping):
                if source is not None:
                    raise ValueError
                source, index = index.keys, index.values
                if not index.dtype.is_integer:
                    raise TypeError
            else:
                raise TypeError
            return self.apply(keys=source, values=tf.gather(self.values, index))
        else:
            if target is None:
                raise ValueError
            if source is None:
                if isinstance(target, TensorMapping):
                    source, target = target.keys, target.values
                else:
                    source = target
            return self.apply(keys=source, values=self.__getitem__(target, use_hash=use_hash))
    def gather(self, indices=None, *, keys=None, use_hash=...):
        if (indices is None) == (keys is None):
            raise ValueError
        if indices is not None:
            if not tf.is_tensor(indices):
                indices = tf.convert_to_tensor(indices)
            if not isinstance(indices, tf.Tensor) or not indices.dtype.is_integer:
                raise TypeError
            with tf.control_dependencies([tf.Assert(tf.rank(indices) == 1, ('',))]):
                return self.apply(
                    keys=tf.gather(self.keys, indices),
                    values=tf.gather(self.values, indices)
                )
        else:
            if not tf.is_tensor(keys):
                keys = tf.convert_to_tensor(keys)
            if not isinstance(keys, tf.Tensor) or not keys.dtype != self.keys.dtype:
                raise TypeError
            with tf.control_dependencies([tf.Assert(tf.rank(keys) == tf.rank(self.keys), ('',))]):
                indices = self._all_index_of(keys, use_hash=use_hash).flat_values
                return self.apply(
                    keys=tf.gather(self.keys, indices),
                    values=tf.gather(self.values, indices)
                )
    def filter(self, mask=None, *, keys=None, use_hash=...):
        if (mask is None) == (keys is None):
            raise ValueError
        if mask is not None:
            if not tf.is_tensor(mask) and not isinstance(mask, tf.experimental.ExtensionType):
                mask = tf.convert_to_tensor(mask)
            if isinstance(mask, TensorMapping):
                mask = mask.__getitem__(self.keys, use_hash=use_hash)
            if not isinstance(mask, tf.Tensor) or mask.dtype != tf.bool:
                raise TypeError
            return self.apply(
                keys=tf.boolean_mask(self.keys, mask),
                values=tf.boolean_mask(self.values, mask)
            )
        else:
            if not tf.is_tensor(keys):
                keys = tf.convert_to_tensor(keys)
            _, mask = self._discard(keys, use_hash=use_hash)
            mask = ~mask
            return self.apply(
                keys=tf.boolean_mask(self.keys, mask),
                values=tf.boolean_mask(self.values, mask)
            )
    def _attr_confront(self, other, attr):
        x, y = getattr(self, attr), getattr(other, attr)
        if not tf.is_tensor(x) and not tf.is_tensor(y):
            return tf.constant(bool(x == y))
        if not tf.is_tensor(x) or not tf.is_tensor(y) or x.dtype != y.dtype:
            return [tf.constant(False)]
        assertions = [
            tf.rank(x) == tf.rank(y),
            tf.reduce_all(tf.shape(x) == tf.shape(y))
        ]
        equals = x == y
        if x.dtype.is_floating:
            equals = equals | (tf.math.is_nan(x) & tf.math.is_nan(y))
        assertions.append(equals)
        return assertions
    @staticmethod
    @tf.function(reduce_retracing=True)
    def _confront_validate_matrix(matrix, mask_1, mask_2):
        if tf.reduce_any(mask_1):
            intersection_matrix = tf.boolean_mask(
                tf.boolean_mask(matrix, mask_1), mask_2, axis=1
            )
            source_dim, target_dim = tf.unstack(tf.shape(intersection_matrix), num=2)
            source_perm = tf.argsort(tf.argmax(intersection_matrix, axis=1))
            intersection_matrix = tf.gather(intersection_matrix, source_perm, axis=0)
            target_perm = tf.argsort(tf.argmax(intersection_matrix, axis=0))
            intersection_matrix = tf.cast(tf.gather(intersection_matrix, target_perm, axis=1), 'int32')
            source_counts = tf.reduce_sum(intersection_matrix, axis=0)
            target_counts = tf.reduce_sum(intersection_matrix, axis=1)
        else:
            source_dim = target_dim = tf.constant(0)
            source_perm = target_perm = source_counts = target_counts = tf.constant([], dtype='int32')
        return source_dim, target_dim, source_counts, target_counts, source_perm, target_perm
    @staticmethod
    @tf.function(reduce_retracing=True)
    def _confront_validate_indices(indices, mask_1, mask_2):
        indices, i, j, i_unique, j_unique = indices
        source_dim, target_dim = tf.size(i_unique), tf.size(j_unique)
        source_perm = tf.argsort(tf.math.unsorted_segment_min(j, i, source_dim))
        i = tf.gather(tf.math.invert_permutation(source_perm), i)
        target_perm = tf.argsort(tf.math.unsorted_segment_min(i, j, target_dim))
        j = tf.gather(tf.math.invert_permutation(target_perm), j)
        source_counts = tf.math.unsorted_segment_sum(tf.ones(tf.shape(j), dtype='int32'), j, target_dim)
        target_counts = tf.math.unsorted_segment_sum(tf.ones(tf.shape(i), dtype='int32'), i, source_dim)
        return source_dim, target_dim, source_counts, target_counts, source_perm, target_perm
    @classmethod
    @tf.function(reduce_retracing=True)
    def _confront_validate(cls, self, other, matrix, indices, mask_1, mask_2):
        if (matrix is None) == (indices is None):
            raise RuntimeError
        source_dim, target_dim, source_counts, target_counts, source_perm, target_perm = (
            cls._confront_validate_matrix(matrix, mask_1, mask_2) if matrix is not None 
            else cls._confront_validate_indices(indices, mask_1, mask_2)
        )
        perm = tf.gather(source_perm, tf.math.invert_permutation(target_perm))
        return [
            self.compatible_spec(other),
            source_dim == target_dim,
            tf.reduce_all(source_counts == target_counts),
            tf.reduce_all(
                tf.gather(tf.boolean_mask(self.values, mask_1), perm) 
            ==  tf.boolean_mask(other.values, mask_2)
            )
        ]
    @tf.function(reduce_retracing=True)
    def _confront_indices(self, other):
        indices = self._key_equality_indices(other.keys, use_hash=True)
        indices_1, inv_1 = tf.unique(indices[:, 0])
        indices_2, inv_2 = tf.unique(indices[:, 1])
        mask_1 = tf.scatter_nd(
            tf.expand_dims(indices_1, 1), 
            tf.ones(tf.size(indices_1), dtype='bool'), 
            tf.shape(self.keys, out_type=indices_1.dtype)[:1]
        )
        mask_2 = tf.scatter_nd(
            tf.expand_dims(indices_2, 1), 
            tf.ones(tf.size(indices_2), dtype='bool'), 
            tf.shape(other.keys, out_type=indices_2.dtype)[:1]
        )
        return mask_1, mask_2, (indices, inv_1, inv_2, indices_1, indices_2)
    @tf.function(reduce_retracing=True)
    def _confront_matrix(self, other):
        matrix = self._key_equality_matrix(other.keys, use_hash=False)
        mask_1 = tf.reduce_any(matrix, axis=1)
        mask_2 = tf.reduce_any(matrix, axis=0)
        return mask_1, mask_2, matrix
    def _confront(self, other, use_hash=..., validate=True):
        if not isinstance(self, TensorMapping) or not isinstance(other, TensorMapping):
            raise TypeError
        if use_hash is ...:
            use_hash = self.use_hash
        if use_hash:
            matrix = None
            mask_1, mask_2, indices = self._confront_indices(other)
        else:
            indices = None
            mask_1, mask_2, matrix = self._confront_matrix(other)
        mask_1, mask_2 = (tf.ensure_shape(_, [None]) for _ in (mask_1, mask_2))
        with tf.control_dependencies([
            tf.Assert(_, ('',)) for _ in type(self)._confront_validate(
                self, other, matrix, indices, mask_1, mask_2
            )
        ] if validate else []):
            return tuple(map(tf.identity, (
                mask_1, mask_2
            )))
    @tf.function(reduce_retracing=True)
    def merge(self, other, *, use_hash=..., validate=True):
        if not isinstance(self, TensorMapping) or not isinstance(other, TensorMapping):
            raise TypeError
        _, mask_2 = self._confront(other, use_hash=use_hash, validate=validate)
        return self.apply(
            keys=tf.concat([self.keys, tf.boolean_mask(other.keys, ~mask_2)], 0),
            values=tf.concat([self.values, tf.boolean_mask(other.values, ~mask_2)], 0)
        )
    @tf.function(reduce_retracing=True)
    def update(self, other, *, use_hash=...):
        if not isinstance(self, TensorMapping) or not isinstance(other, TensorMapping):
            raise TypeError
        difference = self.discard(other.keys, use_hash=use_hash)
        return self.apply(
            keys=tf.concat([difference.keys, other.keys], 0),
            values=tf.concat([difference.values, other.values], 0)
        )
    @tf.function(reduce_retracing=True)
    def __add__(self, other):
        if not isinstance(self, TensorMapping) or not isinstance(other, TensorMapping):
            raise TypeError
        with tf.control_dependencies([tf.Assert(tf.reduce_all([
            self._attr_confront(other, attr)
            for attr in type(self)._attr if attr not in ('keys', 'values')
        ]), ('',))]):
            return self.apply(
                keys=tf.concat([self.keys, other.keys], 0),
                values=tf.concat([self.values, other.values], 0)
            )
    concat = __add__
    @tf.function(reduce_retracing=True)
    @tf.function(reduce_retracing=True)
    def __or__(self, other, *, use_hash=..., validate=True):
        mask_1, _ = self._confront(other, use_hash=use_hash, validate=validate)
        return self.apply(
            keys=tf.concat([tf.boolean_mask(self.keys, ~mask_1), other.keys], 0),
            values=tf.concat([tf.boolean_mask(self.values, ~mask_1), other.values], 0)
        )
    union = __or__
    @tf.function(reduce_retracing=True)
    def __and__(self, other, *, use_hash=..., validate=True):
        mask_1, _ = self._confront(other, use_hash=use_hash, validate=validate)
        return self.apply(
            keys=tf.boolean_mask(self.keys, mask_1),
            values=tf.boolean_mask(self.values, mask_1)
        )
    intersection = __and__
    @tf.function(reduce_retracing=True)
    def __sub__(self, other, *, use_hash=..., validate=True):
        mask_1, _ = self._confront(other, use_hash=use_hash, validate=validate)
        return self.apply(
            keys=tf.boolean_mask(self.keys, ~mask_1),
            values=tf.boolean_mask(self.values, ~mask_1)
        )
    subtract = __sub__
    @tf.function(reduce_retracing=True)
    def __xor__(self, other, *, use_hash=..., validate=True):
        mask_1, mask_2 = self._confront(other, use_hash=use_hash, validate=validate)
        return self.apply(
            keys=tf.concat([
                tf.boolean_mask(self.keys, ~mask_1), 
                tf.boolean_mask(other.keys, ~mask_2)
            ], 0),
            values=tf.concat([
                tf.boolean_mask(self.values, ~mask_1), 
                tf.boolean_mask(other.values, ~mask_2)
            ], 0)
        )
    symmetric_difference = __xor__
    @tf.function(reduce_retracing=True)
    def compatible_spec(self, other):
        if not isinstance(self, TensorMapping) or not isinstance(other, TensorMapping):
            raise TypeError
        if (
            self.keys.dtype != other.keys.dtype 
        or  self.values.dtype != other.values.dtype
        ):
            return tf.constant(False)
        if (
            (tf.rank(self.keys) != tf.rank(other.keys)) 
        |   (tf.rank(self.values) != tf.rank(other.values))
        ):
            return tf.constant(False)
        elif (
            tf.reduce_any(tf.shape(self.keys)[1:] != tf.shape(other.keys)[1:])
        |   tf.reduce_any(tf.shape(self.values)[1:] != tf.shape(other.values)[1:])
        ):
            return tf.constant(False)
        else:
            return tf.reduce_all([
                self._attr_confront(other, attr)
                for attr in type(self)._attr if attr not in ('keys', 'values')
            ])
    def identical_spec(self, other):
        return self.compatible_spec(other) & (self.length == other.length)
    @tf.function(reduce_retracing=True)
    def identical(self, other):
        if ~self.identical_spec(other):
            return tf.constant(False)
        else:
            return (
                tf.reduce_all(self.keys == other.keys) 
            &   tf.reduce_all(self.values == other.values)
            )
    def __le__(self, other, *, use_hash=...):
        return self.__and__(other, use_hash=use_hash).identical(self)
    def __ge__(self, other, *, use_hash=...):
        return other.__and__(self, use_hash=use_hash).identical(other)
    def __lt__(self, other, *, use_hash=...):
        return self.__le__(other, use_hash=use_hash) & (self.length < other.length)
    def __gt__(self, other, *, use_hash=...):
        return self.__ge__(other, use_hash=use_hash) & (self.length > other.length)
    @tf.function(reduce_retracing=True)
    def __eq__(self, other, *, use_hash=...):
        if ~self.identical_spec(other):
            return tf.constant(False)
        else:
            perm = TensorPermutation(
                self.keys, other.keys, validate=False,
                use_hash=self.use_hash if use_hash is ... else use_hash
            ).permutation_index
            return (
                tf.reduce_all(tf.gather(self.keys, perm) == other.keys) 
            &   tf.reduce_all(tf.gather(self.values, perm) == other.values)
            )
    def __ne__(self, other, *, use_hash=...):
        return ~self.__eq__(other, use_hash=use_hash)
    def _inverse_attributes(self):
        cls = type(self)
        return dict(_cls=cls, keys=self.values, values=self.keys) | {
            attr: getattr(self, attr) for attr in cls._attr | cls._py_attr
            if attr not in ('keys', 'values')
        }
    def __neg__(self):
        attributes = self._inverse_attributes()
        return attributes.pop('_cls')(**attributes)
    inverse = __neg__
    @classmethod
    @tf.function(reduce_retracing=True)
    def reduce_merge(cls, mappings, *, use_hash=...):
        if (
            not isinstance(mappings, (list, tuple)) 
        or  not all(isinstance(mapping, cls) for mapping in mappings)
        ):
            raise TypeError
        mappings = [mapping.astype(cls, validate=False) for mapping in mappings]
        if not mappings:
            return cls(validate=False)
        return reduce(lambda x, y: cls.merge(x.build(), y.build(), use_hash=use_hash), mappings)
    @classmethod
    @tf.function(reduce_retracing=True)
    def reduce_union(cls, mappings, *, use_hash=...):
        if (
            not isinstance(mappings, (list, tuple)) 
        or  not all(isinstance(mapping, cls) for mapping in mappings)
        ):
            raise TypeError
        mappings = [mapping.astype(cls, validate=False) for mapping in mappings]
        if not mappings:
            return cls(validate=False)
        return reduce(lambda x, y: cls.union(x.build(), y.build(), use_hash=use_hash), mappings)
    @classmethod
    @tf.function(reduce_retracing=True)
    def reduce_intersection(cls, mappings, initial=None, *, use_hash=...):
        if (
            not isinstance(mappings, (list, tuple)) 
        or  not all(isinstance(mapping, cls) for mapping in mappings)
        ):
            raise TypeError
        mappings = [mapping.astype(cls, validate=False) for mapping in mappings]
        aggregate = lambda x, y: cls.intersection(x.build(), y.build(), use_hash=use_hash)
        return (
            reduce(aggregate, mappings) if initial is None 
            else reduce(aggregate, mappings, initial)
        )
    @classmethod
    @tf.function(reduce_retracing=True)
    def reduce_update(cls, mappings, *, use_hash=...):
        if (
            not isinstance(mappings, (list, tuple)) 
        or  not all(isinstance(mapping, cls) for mapping in mappings)
        ):
            raise TypeError
        mappings = [mapping.astype(cls, validate=False) for mapping in mappings]
        if not mappings:
            return cls(validate=False)
        return reduce(lambda x, y: cls.update(x.build(), y.build(), use_hash=use_hash), mappings)
    @classmethod
    @tf.function(reduce_retracing=True)
    def reduce_concat(cls, mappings):
        if (
            not isinstance(mappings, (list, tuple)) 
        or  not all(isinstance(mapping, cls) for mapping in mappings)
        ):
            raise TypeError
        mappings = [
            mapping.astype(cls, validate=False, build=False) 
            for mapping in mappings
        ]
        if not mappings:
            return cls(validate=False)
        attributes = {
            attr: getattr(mappings[0], attr)
            for attr in cls._attr | cls._py_attr 
            if attr not in ('keys', 'values')
        }
        with tf.control_dependencies([tf.Assert(tf.reduce_all([
            mappings[0]._attr_confront(mapping, attr)
            for mapping in mappings[1:] for attr in attributes
            if attr not in ('use_hash',)
        ]), ('',))]):
            return cls(
                tf.concat([mapping.keys for mapping in mappings], 0),
                tf.concat([mapping.values for mapping in mappings], 0),
                **attributes, validate=False, build=False
            )
    def groupby_keys(self, /, *, validate=False):
        keys, values, _ = _groupby(self.keys, self.values)
        return self.apply(keys=keys, values=values, validate=validate)
    def groupby_values(self, /, *, validate=False):
        with tf.control_dependencies([tf.Assert(tf.rank(self.values) == 1, ('',))]):
            attributes = self._inverse_attributes()
            cls = attributes.pop('_cls')
            keys, values, _ = _groupby(self.values, self.keys)
            attributes.update(keys=keys, values=values)
            return cls(**attributes, validate=validate, build=False)
    @staticmethod
    def _map(fun, values, **kwargs):
        if isinstance(fun, str):
            if fun in ('sum', 'prod', 'min', 'max', 'all', 'any', 'mean', 'std', 'variance'):
                axis = kwargs.pop('axis', -1)
                if axis is None:
                    values = tf.reshape(values, [tf.shape(values)[0], -1])
                    axis = 0
                kwargs['axis'] = axis + 1 if axis >= 0 else axis
                with tf.control_dependencies([tf.Assert(axis % tf.rank(values) != 0, ('',))]):
                    return getattr(tf.math, 'reduce_' + fun)(values, **kwargs)
            raise NotImplementedError
        return tf.map_fn(fun, values, **kwargs)
    def map_values(self, /, fun, args=None, kwds=None, *, validate=False, **kwargs):
        cls = type(self)
        if args or kwds:
            fun = rpartial(fun, *(args or ()), **(kwds or {}))
        attributes = {
            attr: kwargs.pop(attr, ...) for attr in cls._attr | cls._py_attr
            if attr not in ('keys', 'values')
        }
        values = cls._map(fun, self.values, **kwargs)
        return self.apply(keys=self.keys, values=values, **attributes, validate=validate)
    def map_keys(self, /, fun, args=None, kwds=None, *, validate=False, **kwargs):
        cls = type(self)
        if args or kwds:
            fun = rpartial(fun, *(args or ()), **(kwds or {}))
        attributes = {
            attr: kwargs.pop(attr, ...) for attr in cls._attr | cls._py_attr
            if attr not in ('keys', 'values')
        }
        keys = cls._map(fun, self.keys, **kwargs)
        return self.apply(keys=keys, values=self.values, **attributes, validate=validate)
    @classmethod
    def _groupby_map(cls, fun, keys, values, **kwargs):
        if isinstance(fun, str):
            if fun in ('sum', 'prod', 'min', 'max', 'mean'):
                if kwargs:
                    raise ValueError
                return _groupby_segment_map(fun, keys, values)
            if fun in ('all', 'any', 'std', 'variance'):
                if kwargs:
                    raise ValueError
                if fun == 'std':
                    return _groupby_segment_std(keys, values)
                if fun == 'variance':
                    return _groupby_segment_variance(keys, values)
                if fun in ('all', 'any'):
                    if values.dtype != tf.bool:
                        raise TypeError
                    fun = 'min' if fun == 'all' else 'max'
                    values = tf.cast(values, 'int8')
                    keys, values, inv = _groupby_segment_map(fun, keys, values)
                    values = tf.cast(values, 'bool')
                    return keys, values, inv
            raise NotImplementedError
        keys, values, inv = _groupby(keys, values)
        return keys, cls._map(fun, values, **kwargs), inv
    def groupby_keys_map(self, /, fun, args=None, kwds=None, *, validate=False, **kwargs):
        cls = type(self)
        if args or kwds:
            fun = rpartial(fun, *(args or ()), **(kwds or {}))
        attributes = {
            attr: kwargs.pop(attr, ...) for attr in cls._attr | cls._py_attr
            if attr not in ('keys', 'values')
        }
        keys, values, _ = cls._groupby_map(fun, self.keys, self.values, **kwargs)
        return self.apply(keys=keys, values=values, **attributes, validate=validate)
    def groupby_values_map(self, /, fun, args=None, kwds=None, *, validate=False, **kwargs):
        cls = type(self)
        if args or kwds:
            fun = rpartial(fun, *(args or ()), **(kwds or {}))
        attributes = {
            attr: kwargs.pop(attr, ...) for attr in type(self)._attr | cls._py_attr
            if attr not in ('keys', 'values')
        }
        values, keys, _ = cls._groupby_map(fun, self.values, self.keys, **kwargs)
        return self.apply(keys=keys, values=values, **attributes, validate=validate)
    @classmethod
    def apply_values(cls, /, fun, *args, sort='unique', validate=False, **kwargs):
        if not args:
            raise ValueError
        if not all(isinstance(_, cls) for _ in args):
            raise TypeError
        if sort is not False:
            args = [arg.sort_keys(key=None if sort is True else sort) for arg in args]
        keys = args[0].keys
        size = tf.shape(keys)[0]
        attributes = {
            attr: kwargs.pop(attr, val) for attr, val in (cls._attr | cls._py_attr).items()
            if attr not in ('keys', 'values')
        }
        if kwargs:
            fun = partial(fun, **kwargs)
        with tf.control_dependencies([
           tf.Assert(tf.reduce_all(tf.stack([tf.shape(arg.keys)[0] == size for arg in args[1:]])), ('',)), 
           tf.Assert(tf.reduce_all(tf.stack([tf.reduce_all(arg.keys == keys) for arg in args[1:]])), ('',)), 
        ]):
            values = fun(*(arg.values for arg in args))
            return cls(keys=keys, values=values, **attributes, validate=validate)

class TensorDict(TensorMapping):
    @classmethod
    def _validate(cls, keys, values):
        return super()._validate(keys, values) + [
            tf.shape(TensorSet.unique(keys)[0])[0] == tf.shape(keys)[0]
        ]
    @staticmethod
    @tf.function(reduce_retracing=True)
    def _confront_validate_matrix(matrix, mask_1, mask_2):
        if tf.reduce_any(mask_1):
            intersection_matrix = tf.boolean_mask(
                tf.boolean_mask(matrix, mask_1), mask_2, axis=1
            )
            source_dim, target_dim = tf.unstack(tf.shape(intersection_matrix), num=2)
            source_perm = tf.argsort(tf.argmax(intersection_matrix, axis=1))
            target_perm = tf.argsort(tf.argmax(tf.gather(intersection_matrix, source_perm, axis=0), axis=0))
        else:
            source_dim = target_dim = tf.constant(0)
            source_perm = target_perm = tf.constant([], dtype='int32')
        return source_dim, target_dim, source_perm, target_perm
    @staticmethod
    @tf.function(reduce_retracing=True)
    def _confront_validate_indices(indices, mask_1, mask_2):
        indices, i, j, i_unique, j_unique = indices
        source_dim, target_dim = tf.size(i_unique), tf.size(j_unique)
        source_perm = tf.argsort(tf.math.unsorted_segment_min(j, i, source_dim))
        target_perm = tf.argsort(tf.math.unsorted_segment_min(
            tf.gather(tf.math.invert_permutation(source_perm), i), j, target_dim
        ))
        return source_dim, target_dim, source_perm, target_perm
    @classmethod
    @tf.function(reduce_retracing=True)
    def _confront_validate(cls, self, other, matrix, indices, mask_1, mask_2):
        if (matrix is None) == (indices is None):
            raise RuntimeError
        source_dim, target_dim, source_perm, target_perm = (
            cls._confront_validate_matrix(matrix, mask_1, mask_2) if matrix is not None 
            else cls._confront_validate_indices(indices, mask_1, mask_2)
        )
        perm = tf.gather(source_perm, tf.math.invert_permutation(target_perm))
        return [
            self.compatible_spec(other),
            source_dim == target_dim,
            tf.reduce_all(
                tf.gather(tf.boolean_mask(self.values, mask_1), perm) 
            ==  tf.boolean_mask(other.values, mask_2)
            )
        ]
    @tf.function(reduce_retracing=True)
    def _all_index_of(self, keys):
        index = tf.reshape(self._index_of(keys, use_hash=False), [-1])
        mask = index >= 0
        return tf.RaggedTensor.from_row_lengths(
            tf.boolean_mask(index, mask), 
            tf.cast(mask, 'int32'), validate=False
        )
    @tf.function(reduce_retracing=True)
    def _hash_all_index_of(self, keys):
        index = tf.reshape(self._index_of(keys, use_hash=True), [-1])
        mask = index >= 0
        return tf.RaggedTensor.from_row_lengths(
            tf.boolean_mask(index, mask), 
            tf.cast(mask, 'int32'), validate=False
        )
    _all_index_of = _hashable_method(_all_index_of, _hash_all_index_of)
    @tf.function(reduce_retracing=True)
    def __eq__(self, other, *, use_hash=...):
        if not isinstance(self, TensorDict) or not isinstance(other, TensorDict):
            raise TypeError
        if ~self.identical_spec(other):
            return tf.constant(False)
        else:
            index = other._index_of(self.keys, use_hash=use_hash)
            if tf.reduce_any(index < 0):
                return tf.constant(False)
            else:
                return tf.reduce_all(self.values == tf.gather(other.values, index))
    def __add__(self, other):
        raise NotImplementedError
    concat = __add__
    @classmethod
    def reduce_concat(cls, mappings):
        raise NotImplementedError
    @classmethod
    @tf.function(reduce_retracing=True)
    def reduce_merge(cls, mappings, *, use_hash=...):
        concat = super().reduce_concat(mappings)
        if len(mappings) <= 1:
            return concat.build()
        return concat.drop_key_duplicates(keep='first', assert_unique=True)
    @classmethod
    @tf.function(reduce_retracing=True)
    def reduce_union(cls, mappings, *, use_hash=...):
        concat = super().reduce_concat(mappings)
        if len(mappings) <= 1:
            return concat
        return concat.drop_key_duplicates(keep='last', assert_unique=True)
    @classmethod
    @tf.function(reduce_retracing=True)
    def reduce_update(cls, mappings, *, use_hash=...):
        concat = super().reduce_concat(mappings)
        return concat.drop_key_duplicates(keep='last') if len(mappings) > 1 else concat

class TensorHashDict(TensorDict):
    _hash_table: typing.Union[tf.Tensor, None]
    _hash_size: tf.Tensor
    _py_attr = staticmethod(dict(
        use_hash=True
    ))
    hash = staticmethod(TensorSet.hash)
    @classmethod
    def _validate(cls, keys, values, _hash_size):
        if not isinstance(_hash_size, tf.Tensor) or not _hash_size.dtype.is_integer:
            raise TypeError
        return super()._validate(keys, values) + [
            tf.rank(_hash_size) == 0
        ]
    @classmethod
    def _validate_py(cls, use_hash):
        super()._validate_py(use_hash)
        if use_hash is not True:
            raise ValueError
    @staticmethod
    @tf.function(reduce_retracing=True)
    def _compile_hash_table(keys, hash_size):
        keys_hash = _hash_(keys) % hash_size
        I = tf.argsort(keys_hash)
        return tf.RaggedTensor.from_value_rowids(
            values=I, value_rowids=tf.gather(keys_hash, I),
            nrows=hash_size, validate=False
        ).to_tensor(-1)
    def _build(self, build, validate):
        super()._build(build, validate)
        self._hash_table = (
            type(self)._compile_hash_table(self.keys, self._hash_size)
            if build else None
        )
    def __init__(self, /, keys, values, *, hash_size=2**8, validate=True, build=True, **attributes):
        super().__raw_init__(
            keys, values, **attributes,
            _hash_size=tf.cast(hash_size, _default_dtype), 
            validate=validate, build=build
        )
    def _index_of(self, keys):
        raise NotImplementedError
    @tf.function(reduce_retracing=True)
    def _hash_index_of(self, keys):
        ndims = tf.rank(self.keys) - 1
        dim = tf.reduce_prod(tf.shape(self.keys)[1:])
        keys_shape = tf.shape(keys)[:tf.rank(keys) - ndims]
        with tf.control_dependencies([
            tf.Assert(tf.rank(keys) >= ndims, ('',)),
            tf.Assert(tf.reduce_all(tf.shape(keys)[tf.rank(keys) - ndims:] == tf.shape(self.keys)[1:]), ('',))
        ]):
            if (tf.size(keys) == 0) | (tf.size(self.keys) == 0):
                return tf.fill(keys_shape, tf.constant(-1, dtype='int64'))
            else:
                keys = tf.reshape(keys, [-1, dim])
                keys_hash = _hash_(keys) % self._hash_size
                ids = tf.gather(self._hash_table, keys_hash)
                candidates = tf.gather(self.keys, tf.maximum(ids, 0))
                candidates = tf.reshape(candidates, tf.concat([tf.shape(ids), [dim]], 0))
                mask = tf.reduce_all(tf.expand_dims(keys, 1) == candidates, axis=-1) & (ids >= 0)
                hash_indices = tf.expand_dims(tf.argmax(mask, axis=-1), -1)
                index = tf.gather(ids, hash_indices, batch_dims=-1, axis=-1)
                exists = tf.gather(mask, hash_indices, batch_dims=-1, axis=-1)
                return tf.cast(tf.reshape(tf.where(exists, index, -1), keys_shape), 'int64')
    _index_of = _hashable_method(_index_of, _hash_index_of)
    def _key_equality_matrix(self, keys):
        raise NotImplementedError
    def _hash_key_equality_matrix(self, keys):
        indices = self._hash_key_equality_indices(keys)
        return tf.scatter_nd(
            indices, tf.ones(tf.shape(indices)[:1], dtype='bool'),
            [tf.shape(self.keys)[0], tf.shape(keys)[0]]
        )
    _key_equality_matrix = _hashable_method(_key_equality_matrix, _hash_key_equality_matrix)
    def _key_equality_indices(self, keys):
        raise NotImplementedError
    @tf.function(reduce_retracing=True)
    def _hash_key_equality_indices(self, keys):
        ndims = tf.rank(self.keys) - 1
        dim = tf.reduce_prod(tf.shape(self.keys)[1:])
        with tf.control_dependencies([
            tf.Assert(tf.rank(keys) == tf.rank(self.keys), ('',)),
            tf.Assert(tf.reduce_all(tf.shape(keys)[1:] == tf.shape(self.keys)[1:]), ('',))
        ]):
            if (tf.size(keys) == 0) | (tf.size(self.keys) == 0):
                return tf.fill([0, 2], tf.constant(-1, dtype='int64'))
            else:
                keys_hash = _hash_(keys) % self._hash_size
                keys = tf.reshape(keys, [-1, dim])
                ids = tf.gather(self._hash_table, keys_hash)
                candidates = tf.gather(self.keys, tf.maximum(ids, 0))
                candidates = tf.reshape(candidates, tf.concat([tf.shape(ids), [dim]], 0))
                mask = tf.reduce_all(tf.expand_dims(keys, 1) == candidates, axis=-1) & (ids >= 0)
                indices = tf.cast(tf.where(mask), ids.dtype)
                return tf.cast(tf.stack([tf.gather_nd(ids, indices), indices[:, 0]], axis=-1), 'int64')
    _key_equality_indices = _hashable_method(_key_equality_indices, _hash_key_equality_indices)

class TensorPermutation(TensorMapping):
    values: tf.Tensor
    permutation_index: typing.Union[tf.Tensor, None]
    def _build(self, build, validate):
        super()._build(build, validate)
        if build:
            index = type(self)._permutation_index(self.keys, self.values, use_hash=self.use_hash)
            assertions = []
            if validate:
                assertions.extend([
                    tf.size(index) == self.length,
                    tf.reduce_all(tf.gather(self.keys, index) == self.values)
                ])
            with tf.control_dependencies([tf.Assert(_, ('',)) for _ in assertions]):
                self.permutation_index = tf.identity(index)
        else:
            self.permutation_index = None
    @staticmethod
    @tf.function(reduce_retracing=True)
    def _permutation_index(source, target):
        if not isinstance(source, tf.Tensor) or not isinstance(target, tf.Tensor):
            raise TypeError
        if source.dtype != target.dtype:
            raise TypeError
        with tf.control_dependencies([
            tf.Assert(tf.rank(source) == tf.rank(target), ('',)), 
            tf.Assert(tf.reduce_all(tf.shape(source) == tf.shape(target)), ('',)),
        ]):
            if source.dtype.is_integer:
                source_perm = TensorSet.argsort(source, stable=True)
                target_perm = TensorSet.argsort(target, stable=True)
                return tf.gather(source_perm, tf.math.invert_permutation(target_perm))
            else:
                if tf.size(source) == 0:
                    return tf.constant([], dtype='int32')
                else:
                    dim = tf.shape(source)[0]
                    matrix = tf.reduce_all(
                        tf.reshape(source, [dim, 1, -1]) 
                    ==  tf.reshape(target, [1, dim, -1]),
                        axis=-1
                    )
                    source_perm = tf.argsort(tf.argmax(matrix, axis=1))
                    target_perm = tf.argsort(tf.argmax(tf.gather(matrix, source_perm), axis=0))
                    return tf.gather(source_perm, tf.math.invert_permutation(target_perm))
    @staticmethod
    @tf.function(reduce_retracing=True)
    def _hash_permutation_index(source, target):
        if not isinstance(source, tf.Tensor) or not isinstance(target, tf.Tensor):
            raise TypeError
        if source.dtype != target.dtype:
            raise TypeError
        with tf.control_dependencies([
            tf.Assert(tf.rank(source) == tf.rank(target), ('',)), 
            tf.Assert(tf.reduce_all(tf.shape(source) == tf.shape(target)), ('',)),
        ]):
            if source.dtype.is_integer:
                source_perm = TensorSet.argsort(source, stable=True)
                target_perm = TensorSet.argsort(target, stable=True)
            else:
                dim = tf.shape(source)[0]
                indices = TensorSet.where_pairwise_equals(source, target)
                i, j = tf.unstack(indices, axis=-1, num=2)
                source_perm = tf.argsort(tf.math.unsorted_segment_min(j, i, dim))
                target_perm = tf.argsort(tf.math.unsorted_segment_min(tf.gather(tf.math.invert_permutation(source_perm), i), j, dim))
            return tf.gather(source_perm, tf.math.invert_permutation(target_perm))
    _permutation_index = _hashable_method(_permutation_index, _hash_permutation_index)
    def filter(self, mask):
        raise NotImplementedError
    def gather(self, indices):
        raise NotImplementedError
    def discard(self, keys):
        raise NotImplementedError
    def remove(self, keys):
        raise NotImplementedError
    def _confront(self, other):
        raise NotImplementedError

