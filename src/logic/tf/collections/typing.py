
import tensorflow as tf, pandas as pd, numpy as np, typing, itertools, weakref
from collections.abc import Mapping as _Mapping, Sequence as _Sequence
from functools import wraps
from .util import (
    LogicalTensor, AbstractFuzzyTensor, FuzzyTensor, SparseFuzzyTensor, 
    _field_repr, _eager_method, ravel_multi_index, sparse_gather,
    Counter, hashable, partial, rpartial, IdHash, Mapping
)
from .set import TensorSet
from .mapping import TensorMapping, TensorDict, TensorHashDict, TensorPermutation
from .domain import _default_dtype, CachedExtensionType, Domain, Element, StructuredDomain, Sequence, Index, Fuzzy, FUZZY, REAL, INTEGER, STRING, BOOLEAN
from inspect import _empty as EMPTY
from ..util import sparse_broadcast_to

class NaN:
    pass

class ContextName(metaclass=CachedExtensionType):
    _register = IdHash(key=rpartial(Mapping.__getitem__, 'key'))
    def __repr__(self):
        if tf.executing_eagerly():
            return '%s(id=%s, value=%s)' % (type(self).__name__, self.id.numpy(), self.value)
        else:
            return '%s(id=%s)' % (type(self).__name__, _field_repr(self.id))
    @classmethod
    @_eager_method
    def _id_from_py(cls, value=None):
        if value is not None:
            try:
                return cls._register.id_from_key(value)
            except KeyError:
                pass
    @classmethod
    def _cache_from_py(cls, value=None):
        if not hashable(value):
            raise TypeError
        key = value if value is not None else NaN()
        return super()._cache_from_py() | dict(value=value, key=key)
    @property
    @_eager_method
    def value(self):
        return type(self)._register[self.id.numpy()]['value']

def _as_context_name(name):
    return name if isinstance(name, ContextName) else ContextName.from_py(name)

def _process_names(names, type=None):
    if hashable(names) or isinstance(names, tf.Tensor):
        return names
    if isinstance(names, ContextName):
        return names.id
    if isinstance(names, _Sequence):
        names = list(names)
        if any(isinstance(name, ContextName) for name in names):
            _names = names
            return tf.stack([
                name.id if isinstance(name, ContextName) else name 
                for name in names
            ])
        if not all(map(hashable, names)):
            raise ValueError
    return names

def _process_mapping(source, target, type='mapping', process=None):
    if source is None:
        if isinstance(target, TensorMapping):
            if type == 'permutation' and not isinstance(target, TensorPermutation):
                raise TypeError
            return target
        elif isinstance(target, dict):
            if type == 'permutation' and set(target) != set(target.values()):
                raise TypeError
            return target
        elif all(isinstance(_, list) and len(_) == 2 for _ in target):
            source, target = map(process if process is not None else list, zip(*target))
        else:
            return _process_names(target)
    elif process is not None:
        source, target = map(process, (source, target))
    if isinstance(source, tf.Tensor) != isinstance(target, tf.Tensor):
        raise TypeError
    if type == 'mapping':
        return TensorMapping(source, target) if isinstance(source, tf.Tensor) else dict(zip(source, target, strict=True))
    elif type == 'permutation':
        if not isinstance(source, tf.Tensor) and (
            len(set(source)) != len(source) 
        or  len(set(target)) != len(target) 
        or  set(source) != set(target)
        ):
            raise ValueError
        return TensorPermutation(source, target) if isinstance(source, tf.Tensor) else dict(zip(source, target, strict=True))
    else:
        raise NotImplementedError

class Context(TensorDict):
    values: tf.Tensor
    _domain_type = staticmethod(Domain)
    _register = staticmethod(dict())
    _attr = staticmethod(dict(
        keys=EMPTY, values=EMPTY
    ))
    _py_attr = staticmethod(dict(
        use_hash=False
    ))
    @classmethod
    @_eager_method
    def from_items(cls, items=(), **kwargs):
        items = list(itertools.chain(map(tuple, items), kwargs.items()))
        names, domains = zip(*items, strict=True)
        return cls.from_sequences(names, domains)
    @classmethod
    def _keys_from_names(cls, names):
        return tf.stack([
            name.id if not isinstance(name.value, (int, np.integer)) 
            else tf.constant(-name.value - 2, _default_dtype)
            for name in names
        ]) if len(names) else tf.constant([], dtype=_default_dtype)
    @classmethod
    def _values_from_domains(cls, domains):
        m_1 = tf.constant(-1, dtype=_default_dtype)
        return tf.stack(
            [
                tf.stack([domain.id if not isinstance(domain, Index) else m_1 for domain in domains]),
                tf.stack([domain.size if isinstance(domain, Sequence) else m_1 for domain in domains]),
            ],
            axis=1
        ) if len(domains) else tf.reshape(tf.constant([], dtype=_default_dtype), [0, 2])
    @classmethod
    @_eager_method
    def from_sequences(cls, names=None, domains=None):
        if names is None and domains is None:
            names = domains = []
        elif names is None:
            names = list(range(len(domains)))
        elif domains is None:
            domains = [Index.from_py(0) for _ in names]
        names, domains = map(list, (map(_as_context_name, names), domains))
        if not all(isinstance(domain, cls._domain_type) for domain in domains):
            raise TypeError
        keys = cls._keys_from_names(names)
        values = cls._values_from_domains(domains)
        self = cls(keys, values)
        cls._register[id(self)] = Mapping(
            names=names, domains=domains, 
            mapping=Mapping((name.value, domain) for name, domain in zip(names, domains))
        )
        weakref.finalize(self, cls._register.__delitem__, id(self))
        return self
    @classmethod
    def _validate(cls, keys, values):
        if not isinstance(keys, tf.Tensor) or not isinstance(values, tf.Tensor):
            raise TypeError
        if keys.dtype != _default_dtype or values.dtype != _default_dtype:
            raise TypeError
        return [
           (tf.rank(keys) == 1) & (tf.rank(values) == 2),
            (tf.shape(keys)[0] == tf.shape(values)[0])
        &   (tf.shape(values)[1] == 2),
            (tf.size(TensorSet.unique(keys)[0]) == tf.size(keys))
        &   tf.reduce_all(keys != -1)
        &   tf.reduce_all(values >= -1)
        ]
    def _inverse_attributes(self):
        cls = type(self)
        return dict(_cls=TensorMapping, keys=self.values, values=self.keys) | {
            attr: getattr(self, attr) for attr in cls._attr | cls._py_attr
            if attr not in ('keys', 'values')
        }
    def __init__(self, /, keys=None, values=None, *, validate=True, **attributes):
        if keys is None and values is None:
            keys = values = tf.constant([], dtype=_default_dtype)
            values = tf.reshape(values, [0, 2])
        elif keys is None:
            values = tf.convert_to_tensor(values)
            keys = -tf.range(tf.shape(values)[0], dtype=_default_dtype) - 2
        elif values is None:
            keys = tf.convert_to_tensor(keys)
            size = tf.size(keys)
            values = tf.stack([
                tf.repeat(tf.constant(-1, dtype=_default_dtype), size),
                tf.repeat(tf.constant(0, dtype=_default_dtype), size)
            ], axis=1)
        keys, values = map(tf.convert_to_tensor, (keys, values))
        if not keys.dtype.is_integer or not values.dtype.is_integer:
            raise ValueError
        if keys.dtype != _default_dtype:
            keys = tf.cast(keys, _default_dtype)
        if values.dtype != _default_dtype:
            values = tf.cast(values, _default_dtype)
        super().__raw_init__(keys=keys, values=values, validate=validate, **attributes)
    def to_mapping(self, /, source='name', target='domain'):
        if not isinstance(source, str) or not isinstance(target, str):
            raise TypeError
        if (source, target) not in (('name', 'domain'), ('name', 'size'), ('domain', 'size')):
            raise ValueError
        keys = self.keys if source == 'name' else self.values[:, 0]
        values = self.values[:, 0] if target == 'domain' else self.values[:, 1]
        if source == 'domain':
            return TensorMapping(keys, values, validate=False).drop_key_duplicates().astype(TensorDict, validate=False)
        else:
            return TensorDict(keys, values, validate=False)
    @property
    def _names(self):
        return self.keys
    @property
    def _domains(self):
        return self.values[:, 0]
    @property
    def shape(self):
        return self.values[:, 1]
    @property
    def size(self):
        return tf.maximum(tf.reduce_prod(self.shape), -1)
    @property
    def rank(self):
        return tf.size(self.keys)
    @_eager_method
    def py(self):
        cls = type(self)
        try:
            return cls._register[id(self)]['mapping']
        except KeyError:
            keys, values = self.keys.numpy(), self.values.numpy()
            names = tuple(
                ContextName.from_id(id) if id >= -1 else ContextName.from_py(-id - 2)
                for id in keys
            )
            domains = tuple(
                cls._domain_type.from_id(id) if id != -1 else Index.from_py(size) 
                for id, size in values
            )
            assert all(
                (domain.size.numpy() == size) if isinstance(domain, Sequence) else (size == -1)
                for domain, size in zip(domains, values[:, 1])
            )
            mapping = Mapping((name.value, domain) for name, domain in zip(names, domains))
            cls._register[id(self)] = Mapping(names=names, domains=domains, mapping=mapping)
            weakref.finalize(self, cls._register.__delitem__, id(self))
            return mapping
    @property
    @_eager_method
    def names(self):
        return self.py().keys()
    @property
    @_eager_method
    def domains(self):
        return self.py().values()
    @property
    @_eager_method
    def items(self):
        return self.py().items()
    def __iter__(self):
        return iter(self.items)
    @classmethod
    def _as_logical_tensor(cls, obj):
        if isinstance(obj, _Sequence):
            obj = tuple(obj)
            if not all(isinstance(_, tuple) and len(_) == 2 for _ in obj):
                raise ValueError
            return cls.from_items(obj)
        return super()._as_logical_tensor(obj)
    def __repr__(self):
        if tf.executing_eagerly():
            if not len(self):
                return '%s()' % type(self).__name__
            return '%s(\n%s\n)' % (
                type(self).__name__, 
                ',\n'.join('    ' + ': '.join([str(name), repr(domain)]) for name, domain in self.items)
            )
        else:
            return '%s(_names=%s, _domains=%s, shape=%s)' % (
                type(self).__name__, _field_repr(self._names), _field_repr(self._domains), _field_repr(self.shape)
            )
    @_eager_method
    def pandas(self):
        return pd.MultiIndex.from_product([domain.values for domain in self.domains], names=list(self.names))
    def __getitem__(self, name):
        if isinstance(name, ContextName):
            name = name.id
        if not tf.is_tensor(name):
            return self.py()[name] if hashable(name) else np.vectorize(self.py().__getitem__)(name)
        if name.dtype != _default_dtype:
            name = tf.cast(name, _default_dtype)
        return super().__getitem__(name)
    def rename(self, /, target, *, source=None):
        names = _process_mapping(source, target, process=_process_names)
        if isinstance(names, dict):
            names = [names.get(name, name) for name in self.names]
        if isinstance(names, TensorMapping):
            names = names.get(self._names, self._names)
        if isinstance(names, tf.Tensor):
            return type(self)(names, self.values)
        if not tf.executing_eagerly():
            raise RuntimeError
        return type(self).from_sequences(names, self.domains)
    def discard(self, /, names, *, return_mask=False, use_hash=...):
        names = _process_names([names] if hashable(names) else names)
        if not tf.is_tensor(names):
            names = tf.stack([ContextName.from_py(name).id for name in names])
        return super().discard(names, return_mask=return_mask, use_hash=use_hash)
    def remove(self, /, names, *, return_mask=False, use_hash=...):
        names = _process_names([names] if hashable(names) else names)
        if not tf.is_tensor(names):
            names = tf.stack([ContextName.from_py(name).id for name in names])
        return super().remove(names, return_mask=return_mask, use_hash=use_hash)
    def permute(self, /, target=None, *, source=None, index=None, use_hash=...):
        if index is not None:
            return super().permute(target, source=source, index=index, use_hash=use_hash)
        names = _process_mapping(source, target, type='permutation', process=_process_names)
        if isinstance(names, dict):
            names = [names.get(name, name) for name in self.names]
        if isinstance(names, (TensorPermutation, tf.Tensor)):
            return super().permute(names, use_hash=use_hash)
        if not tf.executing_eagerly():
            raise RuntimeError
        return type(self).from_sequences(names, self[names])
    @classmethod
    def from_shape(cls, shape):
        if not isinstance(shape, tf.Tensor):
            shape = tf.convert_to_tensor(shape)
        if not shape.dtype.is_integer:
            raise TypeError
        size = tf.size(shape)
        return cls(values=tf.stack([
            tf.repeat(tf.constant(-1, dtype=_default_dtype), size),
            tf.cast(shape, _default_dtype)
        ], axis=1))

class FiniteContext(Context):
    _domain_type = staticmethod(Sequence)
    @classmethod
    def _validate(cls, keys, values):
        if not isinstance(keys, tf.Tensor) or not isinstance(values, tf.Tensor):
            raise TypeError
        if keys.dtype != _default_dtype or values.dtype != _default_dtype:
            raise TypeError
        return [
           (tf.rank(keys) == 1) & (tf.rank(values) == 2),
            (tf.shape(keys)[0] == tf.shape(values)[0])
        &   (tf.shape(values)[1] == 2),
            (tf.size(TensorSet.unique(keys)[0]) == tf.size(keys))
        &   tf.reduce_all(keys != -1)
        &   tf.reduce_all(values[:, 0] >= -1)
        &   tf.reduce_all(values[:, 1] >= 0)
        ]
    @property
    def size(self):
        return tf.reduce_prod(self.shape)

@tf.function(reduce_retracing=True)
def _cross_gather(values, item, context, scalar=False, default=0):
    if not isinstance(item, tuple):
        raise TypeError
    if not all(isinstance(_, (slice, Element, Sequence)) for _ in item):
        raise TypeError
    if isinstance(values, FuzzyTensor):
        values = FuzzyTensor(_cross_gather(values.values, item, context))
        if scalar:
            with tf.control_dependencies([tf.Assert(tf.rank(values.values) == 0, ('',))]):
                values = tf.identity(values)
        return values
    if isinstance(values, SparseFuzzyTensor):
        values = SparseFuzzyTensor(_cross_gather(values.values, item, context), default_value=values.default_value)
        if scalar:
            values, default_value = values.values, values.default_value
            with tf.control_dependencies([tf.Assert(tf.rank(values) == 0, ('',))]):
                values = FuzzyTensor(values.values[0] if tf.shape(values.values)[0] > 0 else default_value)
        return values
    if isinstance(values, tf.Tensor):
        for r, i in enumerate(item):
            if isinstance(i, slice):
                if not(i.start is None and i.stop is None and i.step is None):
                    raise ValueError
                continue
            if isinstance(i, Element):
                continue
            if isinstance(i, Sequence):
                if i.index is None:
                    raise ValueError
                with tf.control_dependencies([tf.Assert(i._super_domain.id == context.values[r, 0], ('',))]):
                    values = tf.gather(values, i.index, axis=r)
                continue
            raise TypeError
        if any(isinstance(_, Element) for _ in item):
            with tf.control_dependencies([tf.Assert(tf.reduce_all([
                i.domain.id == context.values[r, 0] for r, i in enumerate(item) if isinstance(i, Element)
            ]), ('',))]):
                values = values[tuple(i.index if isinstance(i, Element) else slice(None) for i in item)]
        return values
    if isinstance(values, tf.SparseTensor):
        for r, i in enumerate(item):
            if isinstance(i, slice):
                if not(i.start is None and i.stop is None and i.step is None):
                    raise ValueError
                continue
            if isinstance(i, Element):
                continue
            if isinstance(i, Sequence):
                if i.index is None:
                    raise ValueError
                with tf.control_dependencies([tf.Assert(i._super_domain.id == context.values[r, 0], ('',))]):
                    values = sparse_gather(values, i.index, axis=r)
                continue
            raise TypeError
        if any(isinstance(_, Element) for _ in item):
            _0 = tf.constant(0, dtype='int64')
            _1 = tf.constant(1, dtype='int64')
            shape = tf.shape(values, out_type='int64')
            start = [tf.cast(i.index, 'int64') if isinstance(i, Element) else _0 for i in item]
            size = [_1 if isinstance(i, Element) else shape[r] for r, i in enumerate(item)]
            reshape = [shape[r] for r, i in enumerate(item) if not isinstance(i, Element)]
            shape = shape[len(item):]
            start = tf.concat([tf.cast(tf.stack(start), dtype='int64'), tf.zeros_like(shape)], 0)
            size = tf.concat([tf.cast(tf.stack(size), dtype='int64'), shape], 0)
            reshape = tf.concat([tf.cast(tf.stack(reshape), dtype='int64'), shape], 0)
            with tf.control_dependencies([tf.Assert(tf.reduce_all([
                i.domain.id == context.values[r, 0] for r, i in enumerate(item) if isinstance(i, Element)
            ]), ('',))]):
                values = tf.sparse.reshape(tf.sparse.slice(values, start, size), reshape)
                if scalar:
                    with tf.control_dependencies([tf.Assert(tf.rank(values) == 0, ('',))]):
                        values = values.values[0] if tf.shape(values.values)[0] > 0 else tf.constant(0, dtype=values.values.dtype)
        return values
    raise TypeError

class TypedTensor(LogicalTensor):
    values: typing.Union[tf.Tensor, tf.SparseTensor, SparseFuzzyTensor, FuzzyTensor, tuple['TypedTensor', ...], typing.Mapping[str, 'TypedTensor']]
    _shape: tf.Tensor
    domain: Domain
    context: FiniteContext
    @staticmethod
    def _structured_method(method):
        @wraps(method)
        def method_(self, *args, **kwargs):
            if isinstance(self.values, tuple):
                return tuple(method_(val, *args, **kwargs) for val in self.values)
            if isinstance(self.values, tuple):
                return {key: method_(val, *args, **kwargs) for key, val in self.values.items()}
            return method(self, *args, **kwargs)
        return method_
    @property
    @_structured_method
    def nested_values(self):
        return self.values
    @classmethod
    def _validate(cls, values, domain, context):
        shape = tf.shape(values, out_type=context.shape.dtype)
        return [
            tf.rank(values) == context.rank,
            tf.reduce_all(shape == context.shape),
            domain.__contains__(values)
        ]
    def __init__(self, values, domain=None, context=None, *, validate=True):
        cls = type(self)
        if isinstance(values, tf.experimental.StructuredTensor):
            values = values._fields
        if not isinstance(values, (tf.Tensor, tf.SparseTensor, FuzzyTensor, SparseFuzzyTensor, tuple, _Mapping)):
            values = tf.convert_to_tensor(values)
        if domain is None:
            if isinstance(values, (FuzzyTensor, SparseFuzzyTensor)):
                domain = FUZZY
            elif values.dtype.is_floating:
                domain = REAL
            elif values.dtype.is_integer:
                domain = INTEGER
            elif values.dtype == tf.bool:
                domain = BOOLEAN
            elif values.dtype == tf.string:
                domain = STRING
            else:
                raise TypeError
        if not isinstance(domain, Domain):
            domain = Domain._as_logical_tensor(domain)
        if (
            isinstance(values, (FuzzyTensor, SparseFuzzyTensor)) 
        and not isinstance(domain, Fuzzy)
        ):
            raise ValueError
        if (
            isinstance(domain, Fuzzy)
        and not isinstance(values, (FuzzyTensor, SparseFuzzyTensor))
        ):
            if isinstance(values, tf.Tensor):
                values = FuzzyTensor(values)
            elif isinstance(values, tf.SparseTensor):
                values = SparseFuzzyTensor(values)
            else:
                raise TypeError
        if context is None:
            context = FiniteContext.from_shape(tf.shape(values))
        if not isinstance(context, FiniteContext):
            context = FiniteContext._as_logical_tensor(context)
        shape = next(tf.shape(_, out_type=context.shape.dtype) for _ in tf.nest.flatten(values))
        if validate:
            with tf.control_dependencies([
                tf.Assert(_, ('',)) for _ in tf.nest.flatten(tf.nest.map_structure(
                    lambda v, d: cls._validate(v, d, context), 
                    values, domain.structure if isinstance(domain, StructuredDomain) else domain
                ))
            ]):
                values = tf.nest.map_structure(tf.identity, values)
        if isinstance(values, _Sequence):
            values = tuple(cls(val, domain._structure[i], context, validate=False) for i, val in enumerate(values))
        if isinstance(values, _Mapping):
            values = {key: cls(val, domain._structure[key], context, validate=False) for key, val in values.items()}
        self.values, self._shape, self.domain, self.context = values, shape, domain, context
    @_eager_method
    @_structured_method
    def numpy(self):
        values = self.domain.py_from_ground(
            self.values.dense if isinstance(self.values, SparseFuzzyTensor) 
            else self.values
        )
        if isinstance(values, pd.Index):
            values = values.values
        shape = tuple(self.context.shape.numpy())
        return values
    @_eager_method
    def pandas(self):
        if isinstance(self.values, tuple):
            return tuple(val.pandas() for val in self.values)
        if isinstance(self.values, tuple):
            return {key: val.pandas() for key, val in self.values.items()}
        if isinstance(self.values, (tf.Tensor, FuzzyTensor)):
            values = self.numpy()
            values = values.reshape([-1, *values.shape[len(self.context):]])
            return pd.Series(values.tolist(), index=self.context.pandas())
        if isinstance(self.values, (tf.SparseTensor, SparseFuzzyTensor)):
            sparse_values = self.values
            if isinstance(sparse_values, SparseFuzzyTensor):
                sparse_values = sparse_values.values
            values = self.domain.py_from_ground(sparse_values.values)
            indices = tf.unstack(sparse_values.indices, axis=1, num=len(self.context.domains))
            index = pd.MultiIndex.from_arrays(
                [domain.values[indices.numpy()] for domain, indices in zip(self.context.domains, indices)], 
                names=list(self.context.names)
            )
            return pd.Series(values.tolist(), index=index)
        raise TypeError
    def __repr__(self):
        return '%s(\n    values=%s,\n    shape=%s,\n    domain=%s,\n    context=%s\n)' % (
            type(self).__name__, _field_repr(self.values), _field_repr(self.context.shape), 
            repr(self.domain), repr(self.context).replace('\n', '\n    ')
        )
    def apply(self, /, values=None, context=None, domain=None, validate=True):
        values = self.values if values is None else tf.nest.map_structure(values, self.nested_values) if callable(values) else values
        context = self.context if context is None else context
        domain = self.domain if domain is None else domain
        return type(self)(values, context=context, domain=domain, validate=validate)
    @_structured_method
    @tf.function(reduce_retracing=True)
    def _transpose(self, /, perm):
        return self.apply(
            values=lambda _: tf.transpose(_, perm=perm),
            context=self.context.permute(index=perm), 
            validate=False
        )
    def transpose(self, /, target=None, *, source=None, index=None):
        if index is not None:
            if target is not None or source is not None:
                raise ValueError
            perm = index
        else:
            if target is None:
                raise ValueError
            perm = _process_mapping(source, target, type='permutation', process=_process_names)
            if tf.is_tensor(perm):
                perm = TensorPermutation(self.context.keys, perm)
            if not isinstance(perm, TensorPermutation):
                raise TypeError
            perm = perm.permutation_index
        return self._transpose(perm)
    @tf.function(reduce_retracing=True)
    def _reshape(self, /, context, mapp, validate):
        source_unique, source_idx, source_count = tf.unique_with_counts(mapp.keys)
        target_unique, target_idx, target_count = tf.unique_with_counts(mapp.values)
        with tf.control_dependencies([
            tf.Assert(
                (tf.size(source_unique) == tf.size(self.context.keys))
            &   (tf.size(target_unique) == tf.size(context.keys)),
            ('',)),
            tf.Assert(
                tf.reduce_all(tf.sort(source_unique) == tf.sort(self.context.keys))
            &   tf.reduce_all(tf.sort(target_unique) == tf.sort(context.keys)),
            ('',)),
            tf.Assert(
                ~tf.reduce_any(
                    (tf.gather(source_count, source_idx) > 1)
                &   (tf.gather(target_count, target_idx) > 1)
                ),
            ('',))
        ]):
            shape_merge = TensorMapping(context.keys, context.shape, validate=False)[mapp.values]
            shape_split = TensorMapping(self.context.keys, self.context.shape, validate=False)[mapp.keys]
            inner_shape_split = TensorMapping(self.context.keys, self._shape, validate=False)[mapp.keys]
            hidden_shape = tf.minimum(shape_merge, shape_split)
            inner_hidden_shape = tf.minimum(shape_merge, inner_shape_split)
            shape = (
                TensorMapping(mapp.values, hidden_shape, validate=False)
                .groupby_keys_map('prod')[context.keys]
            )
            inner_shape = (
                TensorMapping(mapp.values, inner_hidden_shape, validate=False)
                .groupby_keys_map('prod')[context.keys]
            )
            with tf.control_dependencies([tf.Assert(
                tf.reduce_all((inner_shape == context.shape) | (inner_shape == 1))
            &   tf.reduce_all(shape == context.shape),
                ('',)
            )]):
                source_perm = tf.argsort(mapp.keys, stable=True)
                source_inv_perm = tf.math.invert_permutation(source_perm)
                target_perm = tf.argsort(mapp.values, stable=True)
                context_perm = tf.argsort(context.keys, stable=True)
                context_inv_perm = tf.math.invert_permutation(context_perm)
                perm_1 = tf.argsort(self.context.keys, stable=True)
                shape_1 = tf.gather(inner_hidden_shape, source_perm)
                perm_2 = tf.gather(source_inv_perm, target_perm)
                shape_2 = tf.gather(inner_shape, context_perm)
                def reshape(values):
                    values = tf.transpose(values, perm=perm_1)
                    values = tf.reshape(values, shape_1)
                    values = tf.transpose(values, perm=perm_2)
                    values = tf.reshape(values, shape_2)
                    values = tf.transpose(values, perm=context_inv_perm)
                    return values
                return self.apply(values=reshape, context=context, validate=validate)
    def reshape(self, /, context, target=None, *, source=None, validate=True):
        if not isinstance(context, FiniteContext):
            raise TypeError
        if target is None:
            target = context.keys
        mapp = _process_mapping(source, target, process=_process_names)
        if tf.is_tensor(mapp):
            mapp = TensorMapping(self.context.keys, mapp)
        if not isinstance(mapp, TensorMapping):
            raise TypeError
        return self._reshape(context, mapp, validate)
    @tf.function(reduce_retracing=True)
    def broadcast_to(self, context):
        with tf.control_dependencies([tf.Assert(self.context <= context, ('',))]):
            values = self.values
            shape0 = TensorMapping(self.context.keys, self._shape, validate=False)
            shape1 = TensorMapping(context.keys, context.shape, validate=False)
            expand_shape = shape1.remove(shape0.keys)
            expand_dims = tf.ones([tf.size(expand_shape.keys)], dtype=self._shape.dtype)
            keys = tf.concat([shape0.keys, expand_shape.keys], 0)
            shape_2 = tf.concat([self._shape, expand_dims], 0)
            perm_1 = TensorPermutation(keys, context.keys, validate=False).permutation_index
            def reshape(values):
                values = tf.reshape(values, shape_2)
                values = tf.transpose(values, perm_1)
                values = (
                    sparse_broadcast_to(values, context.shape) if isinstance(values, tf.SparseTensor)
                    else tf.broadcast_to(values, context.shape)
                )
                return values
            return self.apply(values=reshape, context=context, validate=False)
    def broadcast(*tensors):
        context = FiniteContext.reduce_merge([tensor.context for tensor in tensors])
        return tuple(tensor.broadcast_to(context) for tensor in tensors)
    @classmethod
    def apply_values(cls, /, fun, *args, domain=None, validate=True):
        if not args:
            raise ValueError
        if not all(isinstance(arg, cls) for arg in args):
            raise TypeError
        context = FiniteContext.reduce_merge([arg.context for arg in args])
        args = [arg.broadcast_to(context) for arg in args]
        values = fun(*(arg.values for arg in args))
        return cls(values, domain=domain, context=context, validate=validate)
    def apply_context(self, /, context=None, fun=None, *, validate=True):
        values = self.values if fun is None else fun(self.values)
        return type(self)(values, domain=self.domain, context=context, validate=validate)
    @classmethod
    def _getitem(cls, values, item, context):
        if not isinstance(item, tuple):
            item = item,
        if any(
            (isinstance(_, slice) and not(_.start is None and _.stop is None and _.step is None))
            or (isinstance(_, Domain) and not (isinstance(_, Sequence) and _.index is not None))
            for _ in item
        ):
            raise ValueError
        filt = []
        i = {i for i, x in enumerate(item) if x is ...}
        if len(i) > 1:
            raise ValueError
        if i:
            raise ValueError
        else:
            with tf.control_dependencies([
                tf.Assert(tf.reduce_all([
                    _._super_domain.id == context.values[j, 0] 
                    for j, _ in enumerate(item) if isinstance(_, Sequence)
                ]), ('',))
            ]):
                mask = tf.concat([
                    tf.constant([isinstance(_, (slice, Domain)) for _ in item], dtype='bool'),
                    tf.ones([context.rank - len(item)], dtype='bool')
                ], 0)
                domains = tf.concat([
                    *(
                        context.values[j: j + 1] if isinstance(_, slice) else Context._values_from_domains([_]) 
                        for j, _ in enumerate(item) if isinstance(_, (slice, Domain))
                    ),
                    context.values[len(item):]
                ], 0)
                keys = tf.boolean_mask(context.keys, mask)
        values = tf.nest.map_structure(lambda _: _cross_gather(_, item, context), values)
        return values, FiniteContext(keys, domains, validate=False)
    def __getitem__(self, item):
        values, context = type(self)._getitem(self.values, item, self.context)
        return self.apply(values=values, context=context)

class TypedFuzzyTensor(AbstractFuzzyTensor, TypedTensor):
    values: typing.Union[FuzzyTensor, SparseFuzzyTensor]
    domain: Fuzzy = FUZZY
    def __init__(self, values, context=None, domain=FUZZY, *, validate=True):
        if not isinstance(domain, Fuzzy):
            raise TypeError
        with tf.control_dependencies([tf.Assert(domain == FUZZY, ('',))]):
            super().__raw_init__(values, domain=domain, context=context, validate=validate)
    @property
    def dense(self):
        if isinstance(self.values, FuzzyTensor):
            return self
        return self.apply(values=self.values.dense)

class TypedFunction(LogicalTensor):
    source_domain: typing.Union[Domain, typing.Tuple[Domain, ...]]
    target_domain: typing.Union[Domain, typing.Tuple[Domain, ...]]
    def call(self, /, inputs, **kwargs):
        raise NotImplementedError
    def __call__(self, /, *inputs, **kwargs):
        typed = all(isinstance(_, TypedTensor) for _ in inputs)
        if any(isinstance(_, TypedTensor) for _ in inputs) and not typed:
            raise TypeError
        source_domain = (self.source_domain,) if isinstance(self.source_domain, Domain) else self.source_domain
        if len(inputs) != len(source_domain):
            raise ValueError
        if not typed:
            outputs = self.call(*inputs, **kwargs)
            if isinstance(self.target_domain, tuple):
                if not isinstance(outputs, (tuple, list)) or len(outputs) != len(self.target_domains):
                    raise RuntimeError
            return outputs
        with tf.control_dependencies([tf.Assert(tf.reduce_all([
            domain.__contains__(input.values) for input, domain in zip(inputs, source_domain, strict=True)
        ]), ('',))]):
            context = FiniteContext.reduce_merge([input.context for input in inputs])
            inputs = [input.broadcast_to(context) for input in inputs]
            outputs = self.call(*(input.values for input in inputs), **kwargs)
            if isinstance(self.target_domain, tuple):
                if not isinstance(outputs, (tuple, list)) or len(outputs) != len(self.target_domain):
                    raise RuntimeError
                return tuple(
                    TypedTensor(output, domain, context) 
                    for output, domain in zip(outputs, self.target_domain, strict=True)
                )
            return TypedTensor(outputs, self.target_domain, context)

class TypedReshape(LogicalTensor):
    source_domain: typing.Union[Sequence, typing.Tuple[Sequence, ...]]
    target_domain: typing.Union[Sequence, typing.Tuple[Sequence, ...]]
    names: typing.Union[None, ContextName, tf.Tensor, typing.Tuple[typing.Union[ContextName, tf.Tensor], ...]]
    @property
    def source_shape(self):
        domains = self.source_domain if isinstance(self.source_domain, tuple) else (self.source_domain,)
        return tf.stack([domain.size for domain in domains])
    @property
    def target_shape(self):
        domains = self.target_domain if isinstance(self.target_domain, tuple) else (self.target_domain,)
        return tf.stack([domain.size for domain in domains])
    @property
    def source_context(self):
        domains = self.source_domain if isinstance(self.source_domain, tuple) else (self.source_domain,)
        m_1 = tf.constant(-1, dtype=_default_dtype)
        return FiniteContext(
            values=tf.stack([
                tf.stack([
                    m_1 if isinstance(domain, Index) else domain.id, 
                    domain.size
                ]) for domain in domains
            ]), 
            validate=False
        )
    @property
    def target_context(self):
        domains = self.target_domain if isinstance(self.target_domain, tuple) else (self.target_domain,)
        names = None if self.names is None else self.names if isinstance(self.names, tuple) else (self.names,)
        m_1 = tf.constant(-1, dtype=_default_dtype)
        return FiniteContext(
            keys=tf.stack([
                name.id if isinstance(name, ContextName) else name 
                for name in names
            ]) if names is not None else - tf.range(len(domains), dtype=_default_dtype) - 2,
            values=tf.stack([
                tf.stack([
                    m_1 if isinstance(domain, Index) else domain.id, 
                    domain.size
                ]) for domain in domains
            ]),
            validate=False
        )
    def call(self, /, input, **kwargs):
        raise NotImplementedError
    def __call__(self, /, input, **kwargs):
        source_context = self.source_context
        target_context = self.target_context
        source_shape = source_context.shape
        target_shape = target_context.shape
        if not isinstance(input, TypedTensor):
            if not tf.is_tensor(input):
                input = tf.convert_to_tensor(input)
            with tf.control_dependencies([
                tf.Assert(tf.rank(input) == tf.size(source_shape), ('',)),
                tf.Assert(tf.reduce_all(tf.shape(input, out_type=source_shape.dtype) == source_shape), ('',)),
            ]):
                output = self.call(input, **kwargs)
                with tf.control_dependencies([
                    tf.Assert(tf.rank(output) == tf.size(output_shape), ('',)),
                    tf.Assert(tf.reduce_all(tf.shape(output, out_type=output_shape.dtype) == output_shape), ('',)),
                ]):
                    return tf.identity(output)
        with tf.control_dependencies([
            tf.Assert(input.context.rank == source_context.rank, ('',)),
            tf.Assert(tf.reduce_all(input.context.values == source_context.values), ('',)),
        ]):
            return TypedTensor(self.call(input.values, **kwargs), input.domain, target_context)

class SequenceFunction(TypedFunction):
    source_domain: typing.Union[Sequence, typing.Tuple[Sequence, ...]]
    target_domain: typing.Union[Domain, typing.Tuple[Sequence, ...]]
    mapping: tf.Tensor
    def call(self, *inputs):
        source_domains = self.source_domain if isinstance(self.source_domain, tuple) else (self.source_domain,)
        target_domains = self.target_domain if isinstance(self.target_domain, tuple) else (self.target_domain,)
        source_dims = [domain.size for domain in source_domains]
        target_dims = [domain.size for domain in target_domains]
        if len(inputs) > 1:
            strides = tf.math.cumprod(source_dims, exclusive=True, reverse=True)
            strides = tf.unstack(strides, num=len(source_domains))
            input = tf.add_n([tensor * stride for tensor, stride in zip(inputs, strides, strict=True)])
        else:
            input, = inputs
        output = tf.gather(self.mapping, input)
        if isinstance(self.target_domain, tuple):
            output = tf.unravel_index(output, target_dims)
            output = tuple(tf.unstack(output, num=len(target_dims)))
        return output
    @classmethod
    def from_py_mapping(cls, mapping, source, target):
        if not isinstance(mapping, _Mapping) and not callable(mapping):
            raise TypeError
        if (
            not isinstance(source, Sequence) 
        and not (isinstance(source, (tuple, list)) and all(isinstance(_, Sequence) for _ in source))
        ):
            raise TypeError
        if (
            not isinstance(target, Domain) 
        and not (isinstance(target, (tuple, list)) and all(isinstance(_, Sequence) for _ in target))
        ):
            raise TypeError
        source_space = (
            np.array(list(itertools.product(*source)), dtype='object')
            if isinstance(source, (list, tuple)) else source.values
        )
        target_space = (
            np.array(list(itertools.product(*target)), dtype='object')
            if isinstance(target, (list, tuple)) 
            else target.values if isinstance(target, Sequence)
            else None
        )
        target_index = (
            np.vectorize(dict(map(reversed, enumerate(target_space))).__getitem__) 
            if target_space is not None else identity
        )
        mapping = np.vectorize(mapping.__getitem__ if isinstance(mapping, _Mapping) else mapping, otypes='object')
        target_indices = target_index(mapping(source_space))
        target_indices = tf.constant(target_indices, dtype=_default_dtype)
        return cls(source_domain=source, target_domain=target, names=names, mapping=target_indices)

class MeshReshape(TypedReshape):
    def call(self, input):
        return tf.reshape(input, self.target_shape)

class DenseReshape(TypedReshape):
    mapping: tf.Tensor
    def call(self, input):
        output = input
        output = tf.reshape(output, [-1])
        output = tf.gather(output, self.mapping)
        output = tf.reshape(output, self.target_shape)
        return output
    @classmethod
    def from_py_mapping(cls, mapping, source, target, names=None):
        if not isinstance(mapping, _Mapping) and not callable(mapping):
            raise TypeError
        if (
            not isinstance(source, Sequence) 
        and not (isinstance(source, (tuple, list)) and all(isinstance(_, Sequence) for _ in source))
        ):
            raise TypeError
        if (
            not isinstance(target, Sequence) 
        and not (isinstance(target, (tuple, list)) and all(isinstance(_, Sequence) for _ in target))
        ):
            raise TypeError
        source_space = (
            np.array(list(itertools.product(*source)), dtype='object')
            if isinstance(source, (list, tuple)) else source.values
        )
        target_space = (
            np.array(list(itertools.product(*target)), dtype='object')
            if isinstance(target, (list, tuple)) else target.values
        )
        target_index = np.vectorize(dict(map(reversed, enumerate(target_space))).__getitem__)
        mapping = np.vectorize(mapping.__getitem__ if isinstance(mapping, _Mapping) else mapping, otypes='object')
        target_indices = target_index(mapping(source_space))
        return cls(source_domain=target, target_domain=source, names=names, mapping=target_indices)

class TypedMapping(TensorMapping):
    key_domain: Domain
    value_domain: Domain
    _attr = staticmethod(TensorMapping._attr | dict(
        key_domain=EMPTY,
        value_domain=EMPTY
    ))
    @classmethod
    def _validate(cls, keys, values, key_domain, value_domain):
        return super()._validate(keys, values) + [
            key_domain.__contains__(keys)
        &   value_domain.__contains__(values)
        ]
    def _inverse_attributes(self):
        return super()._inverse_attributes() | dict(
            key_domain=self.value_domain,
            value_domain=self.key_domain
        )
    def __getitem__(self, keys, *, use_hash=...):
        if isinstance(keys, TypedTensor):
            with tf.control_dependencies([tf.Assert(keys.domain == self.key_domain, ('',))]):
                values = super().__getitem__(keys.values, use_hash=use_hash)
                return keys.apply(values=values, domain=self.value_domain)
        return super().__getitem__(keys, use_hash=use_hash)
    def __contains__(self, keys, *, use_hash=...):
        if isinstance(keys, TypedTensor):
            with tf.control_dependencies([tf.Assert(keys.domain == self.key_domain, ('',))]):
                values = super().__contains__(keys.values, use_hash=use_hash)
                return keys.apply(values=values, domain=self.value_domain)
        return super().__contains__(keys, use_hash=use_hash)
    def get(self, keys, default=None, *, use_hash=...):
        if isinstance(keys, TypedTensor):
            with tf.control_dependencies([tf.Assert(keys.domain == self.key_domain, ('',))]):
                values = super().get(keys.values, default=default, use_hash=use_hash)
                return keys.apply(values=values, domain=self.value_domain)
        return super().get(keys, default=default, use_hash=use_hash)
    def discard(self, /, keys, *, use_hash=...):
        if isinstance(keys, TypedTensor):
            with tf.control_dependencies([tf.Assert(keys.domain == self.key_domain, ('',))]):
                return super().discard(keys.values, use_hash=use_hash)
        return super().discard(keys, use_hash=use_hash)
    def remove(self, /, keys, *, use_hash=...):
        if isinstance(keys, TypedTensor):
            with tf.control_dependencies([tf.Assert(keys.domain == self.key_domain, ('',))]):
                return super().remove(keys.values, use_hash=use_hash)
        return super().remove(keys, use_hash=use_hash)



