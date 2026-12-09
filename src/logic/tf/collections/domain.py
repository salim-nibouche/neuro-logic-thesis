
import tensorflow as tf, pandas as pd, numpy as np, typing
from collections.abc import Mapping as _Mapping, Sequence as _Sequence
from .util import (
    LogicalTensor, FuzzyTensor, SparseFuzzyTensor, 
    _field_repr, _eager_method, hashable, partial, rpartial
)
from ..abstract import CachedExtensionType

class _Array:
    class Cell:
        def __init__(self, value):
            self.value = value
        @staticmethod
        def get_value(cell):
            return cell.value
    def __init__(self, values):
        assert isinstance(values, list)
        if all(isinstance(value, list) for value in values):
            values = list(map(_Array, values))
            shapes = set(value.shape for value in values)
            if len(shapes) > 1:
                raise ValueError
            self.values = [value.values for value in values]
            self.shape = (len(values), *shapes.pop()) if values else ()
        else:
            self.values = [self.Cell(value) for value in values]
            self.shape = (len(values),)
    @property
    def array(self):
        return _vectorize_map(_Array.Cell.get_value, self.values)

def _vectorize(x):
    if isinstance(x, list):
        return _Array(x).array
    if not isinstance(x, (np.ndarray, pd.Index, pd.core.arrays.ExtensionArray)):
        raise TypeError
    return x

def _vectorize_map(f, x):
    y = np.vectorize(f, otypes=['object'])(x)
    if np.vectorize(rpartial(isinstance, (bool, int, float, np.generic)))(y).all():
        y = y.astype(np.result_type(*y.flatten()))
    return y

def _unpack_structure(x, structure, strict=False):
    if isinstance(x, pd.MultiIndex):
        if isinstance(structure, tuple):
            if x.nlevels != len(structure):
                raise ValueError
            return tuple(
                _unpack_structure(x.get_level_values(level=i), s, strict=strict)
                for i, s in enumerate(structure)
            )
        if isinstance(structure, _Mapping):
            if not getattr(set, '__eq__' if strict else '__le__')(set(structure), set(x.names)):
                raise ValueError
            return {
                key: _unpack_structure(x.get_level_values(key), s, strict=strict)
                for key, s in structure.items()
            }
        raise NotImplementedError
    if isinstance(structure, _Mapping):
        if not np.vectorize(rpartial(isinstance, _Mapping))(x).all():
            raise TypeError
        if strict and not np.vectorize(lambda _: set(_) == set(structure))(x).all():
            raise ValueError
        return {
            key: _unpack_structure(_vectorize_map(lambda cell: cell[key], x), s, strict=strict) 
            for key, s in structure.items()
        }
    if isinstance(structure, tuple):
        if not np.vectorize(rpartial(isinstance, tuple))(x).all():
            raise TypeError
        if not (np.vectorize(len)(x) == len(structure)).all():
            raise ValueError
        return tuple(
            _unpack_structure(_vectorize_map(lambda cell: cell[i], x), s, strict=strict)
            for i, s in enumerate(structure)
        )
    if isinstance(structure, Domain) or structure is None:
        return x
    raise NotImplementedError

def _unpack_structured_tensor(x, structure):
    if isinstance(structure, _Mapping):
        x = x._fields
        return {
            key: _unpack_structured_tensor(x[key], s)
            for key, s in structure.items()
        }
    if isinstance(structure, tuple):
        x = x._fields
        if set(x) != set(map(str, range(len(x)))):
            raise ValueError
        return tuple(
            _unpack_structured_tensor(x[str(i)], s)
            for i, s in enumerate(structure)
        )
    if isinstance(structure, Domain) or structure is None:
        return x
    if structure is ...:
        return {
            key: _unpack_structured_tensor(val, ...)
            for key, val in x._fields.items()
        }
    raise NotImplementedError

def _vectorize_structure(x, structure):
    if isinstance(structure, _Mapping):
        if not isinstance(x, _Mapping):
            raise TypeError
        if set(structure) != set(x):
            raise ValueError
        return {
            key: _vectorize_structure(x[key], s)
            for key, s in structure.items()
        }
    if isinstance(structure, tuple):
        if not isinstance(x, tuple):
            raise TypeError
        if len(structure) != len(x):
            raise ValueError
        return tuple(
            _vectorize_structure(x[i], s)
            for i, s in enumerate(structure)
        )
    if isinstance(structure, Domain) or structure is None:
        return _vectorize(x)
    raise NotImplementedError

def _set_structure_default(structure, default):
    if isinstance(structure, tuple):
        if not isinstance(default, tuple):
            raise TypeError
        if len(default) != len(structure):
            raise ValueError
        return tuple(_set_structure_default(s, d._structure_) for s, d in zip(structure, default))
    if isinstance(structure, _Mapping):
        if not isinstance(default, _Mapping):
            raise TypeError
        return {key: _set_structure_default(s, default[key]._structure_) for key, s in structure.items()}
    if structure is None:
        return default
    if isinstance(structure, Domain):
        return structure
    raise TypeError

_default_dtype = 'int64'

class Domain(metaclass=CachedExtensionType):
    _id_type = (int, np.integer)
    def __contains__(self, item):
        raise NotImplementedError
    def __eq__(self, other):
        if not isinstance(other, Domain):
            return tf.constant(False)
        return self.id == other.id
    @_eager_method
    def py_from_ground(self, ground):
        return ground.numpy()
    def _ground(self, values):
        return tf.constant(values)
    @_eager_method
    def ground_from_py(self, /, values=None, *, context=None, structure=None):
        from .typing import Context, FiniteContext
        if structure is not None:
            raise ValueError
        if values is None:
            if context is not None and not isinstance(context, (str, np.str_)):
                raise ValueError
            try:
                values = self.values
            except AttributeError:
                raise ValueError from None
            context = (Context if not isinstance(self, Sequence) else FiniteContext).from_items([(context, self)])
        else:
            if context is None:
                context = []
            if len(values.shape) > len(context):
                if isinstance(context, Context):
                    context = context.items
                context = [*context, *(((None, Index.from_py(dim)) for dim in values.shape[len(context):]))]
            if not isinstance(context, Context):
                context = (Context if not isinstance(self, Sequence) else FiniteContext).from_items(context)
            if isinstance(values, tf.experimental.StructuredTensor):
                values = _unpack_structured_tensor(values, ...)
            values = tf.nest.map_structure(lambda _: _.numpy() if tf.is_tensor(_) else _, values)
            values = _vectorize(values)
        values = self._ground(values)
        for _ in tf.nest.flatten(values):
            assert len(_.shape) == len(context)
        from .typing import TypedTensor
        return TypedTensor(values, domain=self, context=context)
    def sequence(self, /, values):
        return Sequence.from_py(values, super_domain=self)
    def sub_domain(self, /, values=None):
        if isinstance(values, Domain):
            if not isinstance(values, Sequence) or values.index is None:
                raise TypeError
            with tf.control_dependencies([tf.Assert(values._super_domain.id == self.id, ('',))]):
                return tf.identity(values)
        if values is None:
            values = self.values
        if isinstance(values, tf.Tensor):
            if not values.dtype.is_integer:
                raise TypeError
            values = self.values[values.numpy()]
        return self.sequence(values)

class StructuredDomain(Domain):
    _structure: typing.Union[tuple[Domain, ...], typing.Mapping[str, Domain]]
    @property
    def structure(self):
        structure = self._structure
        if structure is None:
            return structure
        if isinstance(structure, tuple):
            return tuple(s.structure if isinstance(s, StructuredDomain) else s for s in structure)
        if isinstance(structure, _Mapping):
            return {key: s.structure if isinstance(s, StructuredDomain) else s for key, s in structure.items()}
        raise RuntimeError
    def __repr__(self):
        return '%s(id=%s, structure=%r)' % (type(self).__name__, _field_repr(self.id), self.structure)
    @classmethod
    def _attributes_from_cache(cls, cache):
        structure = cache['structure']
        if isinstance(structure, tuple):
            structure = tuple(map(Domain.from_id, structure))
        elif isinstance(structure, _Mapping):
            structure = {key: Domain.from_id(i) for key, i in structure.items()}
        return super()._attributes_from_cache(cache) | dict(_structure=structure)
    @classmethod
    def _cache_from_py(cls, structure, **kwargs):
        cache = super()._cache_from_py(structure, **kwargs)
        _ref = cache['_ref']
        if isinstance(structure, tuple):
            _structure = []
            for s in structure:
                if not isinstance(s, Domain):
                    s = cls.from_py(structure=s)
                    _ref.append(s)
                _structure.append(s.id.numpy())
            structure = tuple(_structure)
        elif isinstance(structure, _Mapping):
            _structure = {}
            for key, s in structure.items():
                if not isinstance(s, Domain):
                    s = cls.from_py(structure=s)
                    _ref.append(s)
                _structure[key] = s.id.numpy()
            structure = _structure
        elif structure is not None and not isinstance(structure, Domain):
            raise ValueError
        return cache | dict(structure=structure)
    def __contains__(self, item):
        if isinstance(item, tf.experimental.StructuredTensor):
            item = item._fields
        atoms = tf.nn.flatten(item)
        rank = tf.rank(atoms[0])
        shape = tf.shape(atoms[0])
        if ~tf.reduce_all([tf.rank(_) == rank for _ in atoms[1:]]):
            return tf.constant(False)
        elif ~tf.reduce_all([tf.reduce_all(tf.shape(_) == shape) for _ in atoms[1:]]):
            return tf.constant(False)
        else:
            if isinstance(self._structure, tuple):
                if not isinstance(item, tuple) or len(item) != len(self._structure):
                    return tf.constant(False)
                else:
                    return tf.reduce_all([
                        domain.__contains__(x) 
                        for domain, x in zip(self._structure, item)
                    ])
            if isinstance(self._structure, _Mapping):
                if not isinstance(item, _Mapping) or set(item) != set(self._structure):
                    return tf.constant(False)
                else:
                    return tf.reduce_all([
                        domain.__contains__(item[key]) 
                        for key, domain in self._structure.items()
                    ])
            return tf.constant(False)

class Integer(Domain):
    def __contains__(self, item):
        if isinstance(item, (tf.Tensor, tf.SparseTensor)) and item.dtype.is_integer:
            return tf.constant(True)
        return tf.constant(False)

class PositiveInteger(Integer):
    def __contains__(self, item):
        if isinstance(item, tf.Tensor) and item.dtype.is_integer:
            return tf.reduce_all(item >= 0)
        if isinstance(item, tf.SparseTensor) and item.dtype.is_integer:
            return tf.reduce_all(item.values >= 0)
        return tf.constant(False)

class Boolean(Domain):
    def __contains__(self, item):
        if isinstance(item, (tf.Tensor, tf.SparseTensor)) and item.dtype == tf.bool:
            return tf.constant(True)
        return tf.constant(False)

class Real(Domain):
    def __contains__(self, item):
        if isinstance(item, tf.Tensor) and item.dtype.is_floating:
            return tf.reduce_all(~tf.math.is_nan(item))
        if isinstance(item, tf.SparseTensor) and item.dtype.is_floating:
            return tf.reduce_all(~tf.math.is_nan(item.values))
        return tf.constant(False)

class Fuzzy(Real):
    def __contains__(self, item):
        if isinstance(item, (FuzzyTensor, SparseFuzzyTensor)):
            return tf.constant(True)
        if isinstance(item, tf.Tensor) and item.dtype.is_floating:
            return tf.reduce_all((item <= 1.) & (item >= 0.))
        if isinstance(item, tf.SparseTensor) and item.dtype.is_floating:
            return tf.reduce_all((item.values <= 1.) & (item.values >= 0.))
        return tf.constant(False)

class Loss(Real):
    def __contains__(self, item):
        if isinstance(item, tf.Tensor) and item.dtype.is_floating:
            return tf.reduce_all(item >= 0.)
        if isinstance(item, tf.SparseTensor) and item.dtype.is_floating:
            return tf.reduce_all(item.values >= 0.)
        return tf.constant(False)

class String(Domain):
    def __contains__(self, item):
        if isinstance(item, (tf.Tensor, tf.SparseTensor)) and item.dtype == tf.string:
            return tf.constant(True)
        return tf.constant(False)

class Sequence(Domain):
    shape: tf.Tensor
    size: tf.Tensor
    _super_domain: typing.Union[Domain, None]
    index: typing.Union[tf.Tensor, None]
    @property
    @_eager_method
    def values(self):
        return type(self)._register[self.id.numpy()]['values']
    @property
    @_eager_method
    def index_mapping(self):
        return type(self)._register[self.id.numpy()]['index_mapping']
    @_eager_method
    def value_to_index(self, value):
        mapper = self.index_mapping.__getitem__
        return mapper(value) if hashable(value) else np.vectorize(mapper)(value)
    @property
    def super_domain(self):
        return self._super_domain
    @classmethod
    def _attributes_from_cache(cls, cache):
        attributes = super()._attributes_from_cache(cache)
        values, super_domain, index = cache['values'], cache['super_domain'], cache['index']
        assert len(values.shape) == 1
        return attributes | dict(
            shape=tf.constant(values.shape, dtype=_default_dtype), 
            size=tf.constant(values.shape[0], dtype=_default_dtype),
            _super_domain=super_domain,
            index=tf.constant(index, dtype=_default_dtype) if index is not None else None
        )
    @classmethod
    def _cache_from_py(cls, values, super_domain=None):
        values = cls._validate_values(values)
        index = None
        if super_domain is not None:
            if not isinstance(super_domain, Domain):
                super_domain = Sequence.from_py(super_domain)
            if isinstance(super_domain, Sequence):
                index = super_domain.value_to_index(values)
        cache = super()._cache_from_py(values, super_domain=super_domain, index=index)
        return cache | dict(
            values=values, index_mapping=cls._index_mapping(values, super_domain),
            super_domain=super_domain,
            index=index
        )
    @classmethod
    @_eager_method
    def _validate_values(cls, values):
        return pd.Index(values).rename(None)
    @classmethod
    @_eager_method
    def _index_mapping(cls, values, super_domain):
        return dict(map(reversed, enumerate(filter(hashable, values))))
    def __contains__(self, item):
        if isinstance(item, tf.Tensor) and item.dtype.is_integer:
            return tf.reduce_all((item >= 0) & (item < self.size))
        return tf.constant(False)
    @_eager_method
    def __len__(self):
        return self.size.numpy()
    @_eager_method
    def __getitem__(self, item):
        if tf.is_tensor(item):
            item = item.numpy()
        return Sequence.from_py(self.values[item], super_domain=self.super_domain)
    def __repr__(self):
        if tf.executing_eagerly():
            values_repr = repr(list(self.values))
            values_repr = values_repr[:46] + '...]' if len(values_repr) > 50 else values_repr
            return '%s(id=%r, shape=%r, values=%s%s)' % (
                type(self).__name__, self.id.numpy(), tuple(self.shape.numpy()), 
                values_repr, (', super_domain=%s' % repr(self._super_domain)) * (self._super_domain is not None)
            )
        else:
            return '%s(id=%s, shape=%s, values=<>%s)' % (
                type(self).__name__, _field_repr(self.id), _field_repr(self.shape),
                values_repr, (', super_domain=%s' % repr(self._super_domain)) * (self._super_domain is not None)
            )
    @_eager_method
    def map(self, f, super_domain=None):
        return type(self).from_py(f(self.values), super_domain=super_domain)
    def _ground(self, values):
        return tf.constant(self.value_to_index(values), dtype=_default_dtype)
    @_eager_method
    def py_from_ground(self, ground):
        return self.values[ground.numpy()]
    def element(self, value):
        return Element(tf.constant(self.value_to_index(value), dtype='int64'), self)
    @_eager_method
    def __and__(self, other):
        super_domain = None
        if self.super_domain.id.numpy() == other.super_domain.id.numpy():
            super_domain = self.super_domain
        return Sequence.from_py(self.values.intersection(other.values), super_domain=super_domain)
    @_eager_method
    def __or__(self, other):
        super_domain = None
        if self.super_domain.id.numpy() == other.super_domain.id.numpy():
            super_domain = self.super_domain
        return Sequence.from_py(self.values.union(other.values), super_domain=super_domain)
    @_eager_method
    def __add__(self, other):
        super_domain = None
        if self.super_domain.id.numpy() == other.super_domain.id.numpy():
            super_domain = self.super_domain
        return Sequence.from_py(self.values.append(other.values), super_domain=super_domain)
    @_eager_method
    def __subtract__(self, other):
        super_domain = None
        if self.super_domain.id.numpy() == other.super_domain.id.numpy():
            super_domain = self.super_domain
        return Sequence.from_py(self.values.difference(other.values), super_domain=super_domain)
    @_eager_method
    def __invert__(self):
        if self._super_domain is None:
            raise ValueError
        return Sequence.from_py(self._super_domain.values.difference(self.values), super_domain=self._super_domain)
    def __eq__(self):
        return self.id == other.id
    def __ne__(self):
        return self.id != other.id

class Element(LogicalTensor):
    index: tf.Tensor
    domain: Sequence
    def __init__(self, index, domain):
        if not tf.is_tensor(index):
            index = tf.convert_to_tensor(index)
        if not isinstance(domain, Domain):
            domain = Sequence.from_py(domain)
        if not isinstance(index, tf.Tensor) or not index.dtype.is_integer:
            raise TypeError
        if not isinstance(domain, Sequence):
            raise TypeError
        if index.dtype != 'int64':
            index = tf.cast(index, 'int64')
        with tf.control_dependencies([
            tf.Assert(tf.rank(index) == 0, ('',)),
            tf.Assert((index >= 0) & (index < domain.size), ('',))
        ]):
            self.index, self.domain = map(tf.identity, (index, domain))

class Categorical(Sequence):
    @classmethod
    @_eager_method
    def _validate_values(cls, values):
        values = super()._validate_values(values)
        if not values.is_unique:
            raise ValueError
        return values
    @classmethod
    def _process_sequence_structure(cls, values, structure):
        if isinstance(structure, Domain):
            return structure
        if structure is None:
            return cls.from_py(np.unique(values))
        if isinstance(structure, _Mapping):
            return {key: cls._process_sequence_structure(values[key], s) for key, s in structure.items()}
        if isinstance(structure, tuple):
            return tuple(cls._process_sequence_structure(v, s) for v, s in zip(values, structure))
        raise TypeError

class Index(Sequence):
    shape: tf.Tensor
    size: tf.Tensor
    _super_domain: PositiveInteger
    @classmethod
    def _attributes_from_cache(cls, cache):
        attributes = Domain._attributes_from_cache(cache)
        size, super_domain, index = cache['size'], cache['super_domain'], cache['index']
        assert isinstance(size, (int, np.integer))
        attributes.update(
            shape=tf.constant([size], dtype=_default_dtype), 
            size=tf.constant(size, dtype=_default_dtype),
            _super_domain=super_domain,
            index=tf.constant(index, dtype=_default_dtype) if index is not None else None
        )
        return attributes
    @classmethod
    def _cache_from_py(cls, size):
        super_domain = PositiveInteger.from_py()
        index = None
        if super_domain is not None:
            if not isinstance(super_domain, Domain):
                super_domain = Sequence.from_py(super_domain)
            if isinstance(super_domain, Sequence):
                index = super_domain.value_to_index(values)
        cache = Domain._cache_from_py(size, structure=None, super_domain=super_domain)
        return cache | dict(size=size, super_domain=super_domain, index=index)
    def __repr__(self):
        return '%s(size=%s)' % (type(self).__name__, _field_repr(self.size))
    @_eager_method
    def __getitem__(self, item):
        if tf.is_tensor(item):
            item = item.numpy()
        return Sequence.from_py(self.values[item], super_domain=self.super_domain, _structure=self._structure)
    @property
    @_eager_method
    def values(self):
        return pd.RangeIndex(self.size.numpy())
    @_eager_method
    def value_to_index(self, value):
        value = np.asarray(value)
        if not value.shape:
            value = value[()]
        if value.dtype.kind != 'i' or not ((value >= 0) & (value < self.size.numpy())).all():
            raise KeyError
        return value
    @_eager_method
    def map(self, f, *, name=None):
        return Sequence.from_py(f(self.values), name=name)

REAL = Real.from_py()
FUZZY = Fuzzy.from_py()
INTEGER = Integer.from_py()
BOOLEAN = Boolean.from_py()
STRING = String.from_py()
LOSS = Loss.from_py()
