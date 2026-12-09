
import tensorflow as tf, numpy as np, pandas as pd, scipy, re, types, typing, inspect
from tensorflow import keras

from enum import Flag, Enum, auto
from weakref import ref
from functools import wraps
from collections.abc import Mapping, Sequence

from ..util import keras_backend, identity, hashable
from ..abstract import LogicalTensor
from ..fuzzy import FuzzyTensor, SparseFuzzyTensor, AbstractFuzzyTensor, convert_to_fuzzy

from . import nest as _nest

class _typing:
    class Nest:
        pass
    class SubNest(Nest):
        pass
    class NestNode:
        pass
    class Nested:
        pass
    class NestedNode:
        pass
    class Identifier:
        pass
    class Hashable:
        pass
    class CachedVariable:
        pass
    class Variable:
        pass
    class TrainableVariable(Variable):
        pass
    class NonTrainableVariable(Variable):
        pass
    class Regex:
        def __init__(self, /, pattern):
            self.pattern = pattern
            self.compiled_pattern = re.compile(pattern)
        def match(self, /, string):
            return self.compiled_pattern.match(string)

globals().update((_, getattr(_typing, _)) for _ in (
    'Identifier', 'Hashable', 'Regex', 'NestedNode', 
    'Variable', 'TrainableVariable', 'NonTrainableVariable'
))

class TensorFlag(Flag):
    TENSOR = auto()
    SPARSE = auto()
    FUZZY = auto()
    DTYPE = auto()
    FLOATING = auto()
    INTEGER = auto()
    STRING = auto()
    BOOLEAN = auto()
    SCALAR = auto()
    SEQUENCE = auto()
    MATRIX = auto()
    _64BITS = auto()
    _32BITS = auto()
    _16BITS = auto()
    _8BITS = auto()

globals().update((attr, getattr(TensorFlag, attr)) for attr in (
    'TENSOR', 'SPARSE', 'FUZZY', 'DTYPE', 'FLOATING', 'INTEGER', 'STRING', 'BOOLEAN', 
    'SCALAR', 'SEQUENCE', 'MATRIX', '_64BITS', '_32BITS', '_16BITS', '_8BITS'
))

FLOAT64 = FLOATING | _64BITS
FLOAT32 = FLOATING | _32BITS
FLOAT16 = FLOATING | _16BITS

INT64 = INTEGER | _64BITS
INT32 = INTEGER | _32BITS
INT16 = INTEGER | _16BITS
INT8 = INTEGER | _8BITS

def validate(meta, cls, nest, signature=None):
    if isinstance(signature, str):
        assert isinstance(nest, str) and nest == signature
        return
    if isinstance(signature, (list, tuple, Sequence)):
        raise NotImplementedError
    if isinstance(signature, (dict, Mapping)):
        assert isinstance(nest, (dict, Mapping)), (type(nest), type(signature))
        if '**' in signature:
            signature = dict(signature)
            nest = dict(nest)
            fill_signature = signature.pop('**')
            assert set(nest) >= set(signature), (set(nest), set(signature))
            for key in signature:
                meta.validate(cls, nest.pop(key), signature[key])
            meta.validate(cls, nest, fill_signature)
            return
        assert set(nest) == set(signature), (set(nest), set(signature))
        for key in signature:
            meta.validate(cls, nest[key], signature[key])
        return
    if isinstance(signature, (types.GenericAlias, typing._GenericAlias)):
        if signature.__origin__ in (list, tuple, typing.List, typing.Tuple):
            origin = signature.__origin__
            if origin in (typing.List, typing.Tuple):
                origin = origin.__origin__
            signature = signature.__args__
            assert isinstance(nest, origin), type(nest)
            if ... in signature:
                assert len(signature) == 2 and signature[1] is ...
                signature = (signature[0],) * len(nest)
            assert len(nest) == len(signature)
            for x, y in zip(nest, signature):
                meta.validate(cls, x, y)
            return
        if signature.__origin__ in (dict, typing.Mapping):
            assert isinstance(nest, (dict, Mapping))
            for key, val in nest.items():
                meta.validate(cls, key, signature.__args__[0])
                meta.validate(cls, val, signature.__args__[1])
            return
        if signature.__origin__ == typing.Union:
            validated = False
            for s in signature.__args__:
                try:
                    meta.validate(cls, nest, s)
                except AssertionError:
                    pass
                else:
                    validated = True
                    break
            assert validated, signature
            return
        raise NotImplementedError
    if signature is typing.Self:
        assert isinstance(nest, Nest.ClassRef) and nest.cls is cls
        return
    if isinstance(signature, typing.TypeVar):
        assert isinstance(nest, Nest.ClassRef)
        _cls = nest.cls
        assert _cls is not None, nest
        bound = signature.__bound__
        if isinstance(bound, typing.ForwardRef):
            if isinstance(bound.__forward_arg__, str) and bound.__forward_arg__.startswith('self.'):
                assert _cls is not None and issubclass(_cls, getattr(cls, bound.__forward_arg__[5:]))
                return
        if isinstance(bound, type):
            assert _cls is not None and issubclass(_cls, bound)
            return
        raise NotImplementedError(signature.__bound__)
    if signature is bool:
        assert isinstance(nest, bool) or (isinstance(nest, (int, np.integer)) and nest in (0, 1))
        return
    if signature is int:
        assert isinstance(nest, (int, np.integer)), nest
        return
    if signature is float:
        assert isinstance(nest, (int, float, np.number))
        return
    if signature is tf.Tensor:
        assert isinstance(nest, tf.Tensor)
        return
    if signature is callable:
        assert callable(nest), nest
        return
    if signature is _typing.Nest:
        assert isinstance(nest, dict) and META in nest and isinstance(nest[META], Nest.ClassRef)
        _cls = nest[META].cls
        assert isinstance(nest, dict) and _cls is not None and isinstance(_cls, NestedType)
        meta.validate(_cls, nest, _cls.nest_signature)
        return
    if signature is _typing.SubNest:
        assert isinstance(nest, dict) and META in nest and isinstance(nest[META], Nest.ClassRef)
        _cls = nest[META].cls
        assert isinstance(nest, dict) and _cls is not None and isinstance(_cls, NestedType)
        signature = dict(_cls.nest_signature)
        signature.pop(VARIABLE)
        meta.validate(_cls, nest, signature)
        return
    if signature is _typing.NestNode:
        if isinstance(nest, (list, tuple, dict)):
            for _ in (nest.values() if isinstance(nest, dict) else nest):
                meta.validate(cls, _, _typing.NestNode)
            return
        assert (
            (
                hashable(nest) or tf.is_tensor(nest) 
                or isinstance(nest, (Nest.Ref, tf.experimental.ExtensionType))
            )
        and not isinstance(nest, (tf.Variable, keras_backend.Variable, Nest.Variable, type))
        )
        return
    if signature is _typing.CachedVariable:
        assert isinstance(nest, Nest.Variable), nest
        return
    if signature is _typing.Identifier:
        assert isinstance(nest, str) and nest.isidentifier(), nest
        return
    if isinstance(signature, _typing.Regex):
        assert isinstance(nest, str) and signature.match(nest), (nest, signature.pattern)
        return
    if signature is _typing.Hashable:
        assert hashable(nest), nest
        return
    if signature is tf.Variable or signature is _typing.Variable:
        assert isinstance(nest, Nest.VariableRef)
        return
    if signature is _typing.TrainableVariable:
        assert isinstance(nest, Nest.VariableRef) and nest.trainable
        return
    if signature is _typing.NonTrainableVariable:
        assert isinstance(nest, Nest.VariableRef) and not nest.trainable
        return
    if isinstance(signature, type) and isinstance(signature, NestedType):
        assert isinstance(nest, Nest.NestRef) 
        _cls = nest.type.cls
        assert _cls is not None and issubclass(_cls, signature)
        return
    if isinstance(signature, type):
        assert isinstance(nest, signature), (type(nest), signature)
        return
    raise NotImplementedError(signature)

def _cast_argument(cls, obj, signature):
    if obj is inspect._void:
        return obj
    if obj is inspect._empty:
        raise ValueError('required argument for signature %r' % signature)
    if signature is None or signature is ...:
        assert obj is signature, (type(obj), signature)
        return obj
    if isinstance(signature, (str, int, float, bool)):
        obj = _cast_argument(cls, obj, type(signature))
        assert obj == signature, (obj, signature)
        return obj
    if signature is tf.TensorShape:
        try:
            return tf.TensorShape(obj)
        except TypeError:
            raise AssertionError((obj, signature))
    if signature is tf.DType:
        if obj is None:
            obj = keras.config.dtype_policy().name
        try:
            return tf.as_dtype(obj)
        except TypeError:
            raise AssertionError((obj, signature))
    if signature is callable:
        assert callable(obj), (obj, signature)
        return obj
    if isinstance(signature, type) and issubclass(signature, Enum):
        assert isinstance(obj, signature) and obj in signature, (obj, signature)
        return obj
    if isinstance(signature, (set, frozenset)):
        assert hashable(obj) and obj in signature, (obj, signature)
        return _cast_argument(cls, obj, next(_ for _ in signature if _ == obj))
    if isinstance(signature, (list, tuple, Sequence)):
        size = len(signature)
        assert isinstance(obj, Sequence) and len(obj) >= size, (type(obj), signature)
        return signature([*(_cast_argument(cls, o, s) for o, s in zip(obj[:size], signature)), *obj[size:]])
    if isinstance(signature, (dict, Mapping)):
        signature = dict(signature)
        fill_signature = signature.pop('**', None)
        assert isinstance(obj, (dict, Mapping)), (type(obj), signature)
        assert set(obj) >= set(signature) if fill_signature is not None else set(obj) == set(signature), (set(obj), set(signature))
        obj = obj.copy()
        for key, s in signature.items():
            obj[key] = _cast_argument(cls, obj[key], s)
        fill = {key: val for key, val in obj.items() if key not in signature}
        if fill_signature is None:
            assert not fill
        else:
            obj.update(_cast_argument(cls, fill, fill_signature))
        return obj
    if isinstance(signature, (types.GenericAlias, typing._GenericAlias)):
        if signature.__origin__ in (list, tuple, typing.List, typing.Tuple):
            origin = signature.__origin__
            if origin in (typing.List, typing.Tuple):
                origin = origin.__origin__
            signature = signature.__args__
            assert isinstance(obj, Sequence), (obj, origin)
            if ... in signature:
                if not (len(signature) == 2 and signature[1] is ...):
                    raise ValueError(signature)
                signature = (signature[0],) * len(obj)
            assert len(obj) == len(signature), (len(obj), signature)
            return origin(_cast_argument(cls, o, s) for o, s in zip(obj, signature))
        if signature.__origin__ == Sequence:
            assert isinstance(obj, (list, tuple)), (obj, Sequence)
            s, = signature.__args__
            return type(obj)(_cast_argument(cls, o, s) for o in obj)
        if signature.__origin__ in (dict, typing.Mapping):
            assert isinstance(obj, (dict, Mapping)), (type(obj), signature)
            key_signature = signature.__args__[0]
            value_signature = signature.__args__[1]
            return type(obj)(
                (_cast_argument(cls, key, key_signature), _cast_argument(cls, o, value_signature))
                for key, o in obj.items()
            )
        if signature.__origin__ == typing.Union:
            validated = False
            for s in signature.__args__:
                try:
                    return _cast_argument(cls, obj, s)
                except AssertionError:
                    continue
            raise AssertionError((type(obj), signature))
        raise NotImplementedError
    if signature is typing.Self:
        if not isinstance(cls, type):
            raise ValueError
        assert obj is cls, (obj, signature)
        return obj
    if isinstance(signature, typing.TypeVar):
        assert isinstance(obj, type), (obj, signature)
        bound = signature.__bound__
        if isinstance(bound, typing.ForwardRef):
            if isinstance(bound.__forward_arg__, str) and bound.__forward_arg__.startswith('self.'):
                if not isinstance(cls, type):
                    raise ValueError
                assert issubclass(obj, getattr(cls, bound.__forward_arg__[5:])), (obj, signature)
                return obj
        if isinstance(bound, type):
            assert issubclass(obj, bound), (obj, signature)
            return obj
        raise NotImplementedError(signature.__bound__)
    if isinstance(signature, type) and issubclass(signature, LogicalTensor):
        if isinstance(obj, signature):
            return obj
        try:
            return signature._as_logical_tensor(obj)
        except (TypeError, ValueError):
            raise AssertionError((type(obj), signature))
    if signature is bool:
        signature = BOOLEAN | SCALAR
    if signature is int:
        signature = INTEGER | SCALAR
    if signature is float:
        signature = FLOATING | SCALAR
    if signature is str:
        signature = STRING | SCALAR
    if signature is tf.Tensor:
        signature = TENSOR
    if signature is tf.SparseTensor:
        signature = SPARSE
    if isinstance(signature, TensorFlag):
        if FUZZY in signature:
            signature = signature | FLOATING
        if sum(_ in signature for _ in (FLOATING, INTEGER, BOOLEAN, STRING)) > 1:
            raise ValueError
        if sum(_ in signature for _ in (_64BITS, _32BITS, _16BITS, _8BITS)) > 1:
            raise ValueError
        if _8BITS in signature and FLOATING in signature:
            raise ValueError
        if (any(_ in signature for _ in (_64BITS, _32BITS, _16BITS, _8BITS)) 
        and not any(_ in signature for _ in (FLOATING, INTEGER))
        ):
            raise ValueError
        if sum(_ in signature for _ in (TENSOR, SPARSE)) > 1:
            raise ValueError
        if sum(_ in signature for _ in (SCALAR, SEQUENCE, MATRIX)) > 1:
            raise ValueError
        if (DTYPE in signature
        and any(_ in signature for _ in (TENSOR, SPARSE, SCALAR, SEQUENCE, MATRIX))
        ):
            raise ValueError
        if DTYPE in signature:
            obj = _cast_argument(cls, obj, tf.DType)
            if FLOATING in signature:
                assert obj.is_floating, (obj, signature)
            if INTEGER in signature:
                assert obj.is_integer, (obj, signature)
            if BOOLEAN in signature:
                assert obj == 'bool', (obj, signature)
            if STRING in signature:
                assert obj == 'string', (obj, signature)
            if _64BITS in signature:
                assert obj.name.endswith('64'), (obj, signature)
            if _32BITS in signature:
                assert obj.name.endswith('32'), (obj, signature)
            if _16BITS in signature:
                assert obj.name.endswith('16'), (obj, signature)
            if _8BITS in signature:
                assert obj.name.endswith('8'), (obj, signature)
            return obj
        if TENSOR not in signature and SPARSE not in signature and FUZZY not in signature:
            assert not any(tf.is_tensor(_) or isinstance(_, tf.experimental.ExtensionType) for _ in tf.nest.flatten(obj))
            if not isinstance(obj, (np.ndarray, bool, int, float, str, np.number, np.bool_, np.str_)):
                try:
                    obj = np.asarray(obj)
                except (ValueError, TypeError):
                    raise AssertionError((type(obj), signature))
        if TENSOR in signature:
            if FUZZY in signature:
                try:
                    obj = convert_to_fuzzy(obj, cls='tensor')
                except TypeError:
                    raise AssertionError((type(obj), signature)) from None
                assert isinstance(obj, FuzzyTensor), (type(obj), signature)
            else:
                if not tf.is_tensor(obj):
                    try:
                        obj = tf.convert_to_tensor(obj)
                    except ValueError:
                        raise AssertionError((type(obj), signature)) from None
                assert isinstance(obj, tf.Tensor), (type(obj), signature)
        if SPARSE in signature:
            if FUZZY in signature:
                try:
                    obj = convert_to_fuzzy(obj, cls='sparse')
                except TypeError:
                    raise AssertionError((type(obj), signature)) from None
                assert isinstance(obj, SparseFuzzyTensor), (type(obj), signature)
            else:
                if isinstance(obj, dict):
                    assert ({'indices', 'values', 'dense_shape'} <= set(obj) 
                        <= {'indices', 'values', 'dense_shape', 'default_value'}
                    ), (set(obj), signature)
                    indices, values, dense_shape = (obj[_] for _ in ('indices', 'values', 'dense_shape'))
                    if not tf.is_tensor(indices):
                        indices = tf.convert_to_tensor(indices)
                    if not tf.is_tensor(dense_shape):
                        dense_shape = tf.convert_to_tensor(dense_shape)
                    if not tf.is_tensor(values):
                        values = tf.convert_to_tensor(values)
                    assert (
                        all(isinstance(_, tf.Tensor) for _ in (values, indices, dense_shape))
                    and indices.dtype.is_integer and dense_shape.dtype.is_integer and values.dtype.is_floating
                    ), (obj, signature)
                    obj = tf.sparse.reorder(tf.SparseTensor(
                        values=values, indices=tf.cast(indices, 'int64'), dense_shape=tf.cast(dense_shape, 'int64')
                    ))
                elif isinstance(obj, (pd.Series, pd.DataFrame)):
                    assert (
                        (isinstance(obj, (pd.Series, pd.core.arrays.ExtensionArray)) and isinstance(obj.dtype, pd.SparseDtype))
                    or  (isinstance(obj, pd.DataFrame) and obj.dtypes.apply(rpartial(isinstance, pd.SparseDtype)).all())
                    ), (obj, signature)
                    if isinstance(obj, pd.Series):
                        obj = obj.values
                    values = (
                        obj.sp_values if isinstance(obj, pd.core.arrays.ExtensionArray) else
                        np.concatenate([series.values.sp_values for _, series in obj.items()])
                    )
                    indices = (
                        np.expand_dims(obj.sp_index.indices, 1) if isinstance(obj, pd.core.arrays.ExtensionArray) else
                        np.concatenate([
                            np.stack([series.values.sp_index.indices, np.full(len(series), i)], axis=1)
                            for i, (_, series) in enumerate(obj.items())
                        ], axis=0)
                    )
                    obj = tf.sparse.reorder(tf.SparseTensor(
                        values=tf.constant(values),
                        indices=tf.constant(indices, dtype='int64'),
                        dense_shape=tf.constant(obj.shape, dtype='int64')
                    ))
                elif scipy.sparse.issparse(obj):
                    obj = obj.tocoo()
                    obj = tf.sparse.reorder(tf.SparseTensor(
                        values=tf.constant(obj.data),
                        indices=tf.constant(np.stack(obj.coords, axis=-1), dtype='int64'),
                        dense_shape=tf.constant(obj.shape, dtype='int64')
                    ))
                assert isinstance(obj, tf.SparseTensor), (type(obj), signature)
        if FUZZY in signature:
            assert isinstance(obj, AbstractFuzzyTensor), (type(obj), signature)
        if SCALAR in signature:
            if tf.is_tensor(obj) or isinstance(obj, tf.experimental.ExtensionType):
                with tf.control_dependencies(tf.Assert(tf.rank(obj) == 0, ('',))):
                    obj = tf.identity(obj)
            elif isinstance(obj, np.ndarray):
                assert not obj.shape, (obj.shape, signature)
                obj = obj[()]
            else:
                assert isinstance(obj, (bool, int, float, str, np.number, np.bool_, np.str_)), (type(obj), signature)
        if SEQUENCE in signature:
            if tf.is_tensor(obj) or isinstance(obj, tf.experimental.ExtensionType):
                with tf.control_dependencies(tf.Assert(tf.rank(obj) == 1, ('',))):
                    obj = tf.identity(obj)
            elif isinstance(obj, np.ndarray):
                assert len(obj.shape) == 1, (obj.shape, signature)
            else:
                raise AssertionError((type(obj), signature))
        if MATRIX in signature:
            if tf.is_tensor(obj) or isinstance(obj, tf.experimental.ExtensionType):
                with tf.control_dependencies(tf.Assert(tf.rank(obj) == 2, ('',))):
                    obj = tf.identity(obj)
            elif isinstance(obj, np.ndarray):
                assert len(obj.shape) == 2, (obj.shape, signature)
            else:
                raise AssertionError((type(obj), signature))
        if FLOATING in signature:
            if tf.is_tensor(obj) or isinstance(obj, tf.experimental.ExtensionType):
                assert hasattr(obj, 'dtype') and obj.dtype.is_floating, (getattr(obj, 'dtype', None), signature)
                if _64BITS in signature and obj.dtype != 'float64':
                    obj = tf.cast(obj, 'float64')
                if _32BITS in signature and obj.dtype != 'float32':
                    obj = tf.cast(obj, 'float32')
                if _16BITS in signature and obj.dtype != 'float16':
                    obj = tf.cast(obj, 'float16')
            elif isinstance(obj, np.ndarray):
                assert issubclass(obj.dtype.type, np.floating), (obj.dtype, signature)
                if _64BITS in signature and obj.dtype != 'float64':
                    obj = obj.astype('float64')
                if _32BITS in signature and obj.dtype != 'float32':
                    obj = obj.astype('float32')
                if _16BITS in signature and obj.dtype != 'float16':
                    obj = obj.astype('float16')
            else:
                assert isinstance(obj, (float, np.floating)), (type(obj), signature)
                if _64BITS in signature:
                    obj = np.float64(obj)
                elif _32BITS in signature:
                    obj = np.float32(obj)
                elif _16BITS in signature:
                    obj = np.float16(obj)
                else:
                    obj = float(obj)
        if INTEGER in signature:
            if tf.is_tensor(obj) or isinstance(obj, tf.experimental.ExtensionType):
                assert hasattr(obj, 'dtype') and obj.dtype.is_integer, (getattr(obj, 'dtype', None), signature)
                if _64BITS in signature and obj.dtype != 'int64':
                    obj = tf.cast(obj, 'int64')
                if _32BITS in signature and obj.dtype != 'int32':
                    obj = tf.cast(obj, 'int32')
                if _16BITS in signature and obj.dtype != 'int16':
                    obj = tf.cast(obj, 'int16')
                if _8BITS in signature and obj.dtype != 'int8':
                    obj = tf.cast(obj, 'int8')
            elif isinstance(obj, np.ndarray):
                assert issubclass(obj.dtype.type, np.integer), (obj.dtype, signature)
                if _64BITS in signature and obj.dtype != 'int64':
                    obj = obj.astype('int64')
                if _32BITS in signature and obj.dtype != 'int32':
                    obj = obj.astype('int32')
                if _16BITS in signature and obj.dtype != 'int16':
                    obj = obj.astype('int16')
                if _8BITS in signature and obj.dtype != 'int8':
                    obj = obj.astype('int8')
            else:
                assert isinstance(obj, (int, np.integer)), (type(obj), signature)
                if _64BITS in signature:
                    obj = np.int64(obj)
                elif _32BITS in signature:
                    obj = np.int32(obj)
                elif _16BITS in signature:
                    obj = np.int16(obj)
                elif _8BITS in signature:
                    obj = np.int8(obj)
                else:
                    obj = int(obj)
        if BOOLEAN in signature:
            if tf.is_tensor(obj) or isinstance(obj, tf.experimental.ExtensionType):
                assert hasattr(obj, 'dtype') and obj.dtype == 'bool', (getattr(obj, 'dtype', None), signature)
            elif isinstance(obj, np.ndarray):
                assert issubclass(obj.dtype.type, np.bool_), (obj.dtype, signature)
            else:
                assert isinstance(obj, (bool, np.bool_)), (type(obj), signature)
                obj = bool(obj)
        if STRING in signature:
            if tf.is_tensor(obj) or isinstance(obj, tf.experimental.ExtensionType):
                assert hasattr(obj, 'dtype') and obj.dtype == 'string', (getattr(obj, 'dtype', None), signature)
            elif isinstance(obj, np.ndarray):
                assert issubclass(obj.dtype.type, np.str_), (obj.dtype, signature)
            else:
                assert isinstance(obj, (str, np.str_)), (type(obj), signature)
                obj = str(obj)
        return obj
    if signature is _typing.Nested:
        obj = _cast_argument(cls, obj, typing.Union[NestedType.Base, NESTED])
        if isinstance(obj, NESTED):
            obj = obj.instanciate()
        return obj
    if signature is _typing.NestedNode:
        if (
            hashable(obj) or tf.is_tensor(obj) 
            or isinstance(obj, tf.experimental.ExtensionType)
            or isinstance(type(obj), NestedType)
        ):
            return obj
        if isinstance(obj, Sequence):
            return type(obj)(_cast_argument(cls, _, signature) for _ in obj)
        if isinstance(obj, Mapping):
            return type(obj)(
                (key, _cast_argument(cls, _, signature)) 
                for key, _ in obj.items()
            )
        raise AssertionError((type(obj), signature))
    if signature is _typing.Nest:
        raise NotImplementedError
    if signature is _typing.SubNest:
        raise NotImplementedError
    if signature is _typing.NestNode:
        raise NotImplementedError
    if signature is _typing.CachedVariable:
        raise NotImplementedError
    if signature is _typing.Identifier:
        assert isinstance(obj, (str, np.str_)), (type(obj), signature)
        obj = str(obj)
        assert obj.isidentifier(), (obj, signature)
        return obj
    if isinstance(signature, _typing.Regex):
        assert isinstance(obj, (str, np.str_)), (type(obj), signature.pattern)
        obj = str(obj)
        assert signature.match(obj), (obj, signature.pattern)
        return obj
    if signature is _typing.Hashable:
        assert hashable(obj), (type(obj), signature)
        return obj
    if signature is tf.Variable or signature is _typing.Variable:
        assert isinstance(obj, (tf.Variable, keras_backend.Variable)), (type(obj), signature)
        return obj
    if signature is _typing.TrainableVariable:
        assert isinstance(obj, (tf.Variable, keras_backend.Variable)), (type(obj), signature)
        assert obj.trainable, (obj.trainable, signature)
        return obj
    if signature is _typing.NonTrainableVariable:
        assert isinstance(obj, (tf.Variable, keras_backend.Variable)), (type(obj), signature)
        assert not obj.trainable, (obj.trainable, signature)
        return obj
    if isinstance(signature, NestedType):
        if not isinstance(obj, signature):
            obj = _cast_argument(cls, obj, NESTED[signature]).instanciate()
        return obj
    if isinstance(signature, type) and issubclass(signature, INSTANCE):
        if obj is ...:
            obj = dict()
        if isinstance(obj, str):
            obj = (obj,)
        if not isinstance(obj, (list, tuple, Mapping, INSTANCE)):
            try:
                return signature.cast(obj)
            except (TypeError, ValueError):
                raise AssertionError((type(obj), signature))
        if isinstance(obj, INSTANCE):
            assert issubclass(obj.__meta__, signature.__meta_base__), (obj.__meta__, signature.__meta_base__)
        elif isinstance(obj, Mapping):
            try:
                obj = signature(**obj)
            except (TypeError, ValueError):
                raise AssertionError((obj, signature))
        elif isinstance(obj, Sequence):
            assert len(obj), (obj, signature)
            try:
                obj = signature(*obj)
            except (TypeError, ValueError):
                raise AssertionError((obj, signature))
        return obj
    if isinstance(signature, INSTANCE):
        if obj is ...:
            obj = dict()
        if isinstance(obj, str):
            obj = (obj,)
        if not isinstance(obj, (list, tuple, Mapping, INSTANCE)):
            try:
                obj = signature.cast(obj)
            except (TypeError, ValueError):
                raise AssertionError((type(obj), signature))
            else:
                if not isinstance(obj, INSTANCE):
                    return obj
        obj = signature * _cast_argument(cls, obj, type(signature)[signature.__meta__])
        return obj.instanciate() if obj.__auto_init__ else obj
    if isinstance(signature, type):
        assert isinstance(obj, signature), (type(obj), signature)
        return obj
    raise NotImplementedError

def signature_decorator(fun=None, *, cls=None, register=None):
    __class__ = cls
    del cls
    if not isinstance(__class__, (type, str, type(None))):
        raise TypeError
    def decorator(method):
        if isinstance(method, type):
            raise TypeError
        if isinstance(method, property):
            if __class__ is None:
                raise ValueError
            if method.fset is None:
                return method
            fget, fset, fdel, doc = (getattr(method, _, None) for _ in ('fget', 'fset', 'fdel', '__doc__'))
            fget, fset = (signature_decorator(_, cls=__class__, register=register) for _ in (fget, fset))
            return property(fget, fset, fdel, doc=doc)
        if isinstance(method, staticmethod):
            if __class__ is None:
                raise ValueError
            if not callable(method.__wrapped__):
                return method
            signature = inspect.signature(method.__wrapped__)
            parameters = list(signature.parameters.values())
            return_annotation = signature.return_annotation
            if all(_.annotation is inspect._empty for _ in parameters) and return_annotation is inspect._empty:
                return method
            @staticmethod
            @wraps(method.__wrapped__)
            def method_(*args, **kwargs):
                cls = __class__ if isinstance(__class__, type) else register[__class__]
                bound = signature.bind(*args, **kwargs)
                bound.apply_defaults()
                (*args,), kwargs = bound.args, bound.kwargs
                for i, p in enumerate(parameters):
                    if p.annotation is inspect._empty:
                        continue
                    if p.kind <= p.POSITIONAL_OR_KEYWORD:
                        args[i] = _cast_argument(cls, args[i], p.annotation)
                        continue
                    if p.kind == p.VAR_POSITIONAL:
                        args[i:] = _cast_argument(cls, args[i:], p.annotation)
                        continue
                    if p.kind == p.KEYWORD_ONLY:
                        kwargs[p.name] = _cast_argument(cls, kwargs[p.name], p.annotation)
                        continue
                    if p.kind == p.VAR_KEYWORD:
                        done = {_.name: kwargs.pop(_.name) for _ in parameters if _.kind == _.KEYWORD_ONLY}
                        kwargs = _cast_argument(cls, kwargs, p.annotation)
                        kwargs.update(done)
                        continue
                result = method.__wrapped__(*args, **kwargs)
                if return_annotation is not inspect._empty:
                    result = _cast_argument(cls, result, return_annotation)
                return result
            return method_
        if isinstance(method, classmethod):
            if __class__ is None:
                raise ValueError
            signature = inspect.signature(method.__wrapped__)
            parameters = list(signature.parameters.values())
            return_annotation = signature.return_annotation
            if all(_.annotation is inspect._empty for _ in parameters) and return_annotation is inspect._empty:
                return method
            @classmethod
            @wraps(method.__wrapped__)
            def method_(cls, *args, **kwargs):
                if not issubclass(cls, __class__ if isinstance(__class__, type) else register[__class__]):
                    raise ValueError
                bound = signature.bind(cls, *args, **kwargs)
                bound.apply_defaults()
                (cls, *args), kwargs = bound.args, bound.kwargs
                for i, p in enumerate(parameters[1:]):
                    if p.annotation is inspect._empty:
                        continue
                    if p.kind <= p.POSITIONAL_OR_KEYWORD:
                        args[i] = _cast_argument(cls, args[i], p.annotation)
                        continue
                    if p.kind == p.VAR_POSITIONAL:
                        args[i:] = _cast_argument(cls, args[i:], p.annotation)
                        continue
                    if p.kind == p.KEYWORD_ONLY:
                        kwargs[p.name] = _cast_argument(cls, kwargs[p.name], p.annotation)
                        continue
                    if p.kind == p.VAR_KEYWORD:
                        done = {_.name: kwargs.pop(_.name) for _ in parameters if _.kind == _.KEYWORD_ONLY}
                        kwargs = _cast_argument(cls, kwargs, p.annotation)
                        kwargs.update(done)
                        continue
                result = method.__wrapped__(cls, *args, **kwargs)
                if return_annotation is not inspect._empty:
                    result = _cast_argument(cls, result, return_annotation)
                return result
            return method_
        if __class__ is not None:
            signature = inspect.signature(method)
            parameters = list(signature.parameters.values())
            return_annotation = signature.return_annotation
            if all(_.annotation is inspect._empty for _ in parameters) and return_annotation is inspect._empty:
                return method
            @wraps(method)
            def method_(self, *args, **kwargs):
                cls = type(self)
                if not issubclass(cls, __class__ if isinstance(__class__, type) else register[__class__]):
                    raise ValueError
                bound = signature.bind(self, *args, **kwargs)
                bound.apply_defaults()
                (self, *args), kwargs = bound.args, bound.kwargs
                for i, p in enumerate(parameters[1:]):
                    if p.annotation is inspect._empty:
                        continue
                    if p.kind <= p.POSITIONAL_OR_KEYWORD:
                        args[i] = _cast_argument(cls, args[i], p.annotation)
                        continue
                    if p.kind == p.VAR_POSITIONAL:
                        args[i:] = _cast_argument(cls, args[i:], p.annotation)
                        continue
                    if p.kind == p.KEYWORD_ONLY:
                        kwargs[p.name] = _cast_argument(cls, kwargs[p.name], p.annotation)
                        continue
                    if p.kind == p.VAR_KEYWORD:
                        done = {_.name: kwargs.pop(_.name) for _ in parameters if _.kind == _.KEYWORD_ONLY}
                        kwargs = done | _cast_argument(cls, kwargs, p.annotation)
                        continue
                result = method(self, *args, **kwargs)
                if return_annotation is not inspect._empty:
                    result = _cast_argument(cls, result, return_annotation)
                return result
            return method_
        else:
            signature = inspect.signature(method)
            parameters = list(signature.parameters.values())
            return_annotation = signature.return_annotation
            if all(_.annotation is inspect._empty for _ in parameters) and return_annotation is inspect._empty:
                return method
            @wraps(method)
            def method_(*args, **kwargs):
                bound = signature.bind(*args, **kwargs)
                bound.apply_defaults()
                (*args,), kwargs = bound.args, bound.kwargs
                for i, p in enumerate(parameters):
                    if p.annotation is inspect._empty:
                        continue
                    if p.kind <= p.POSITIONAL_OR_KEYWORD:
                        args[i] = _cast_argument(None, args[i], p.annotation)
                        continue
                    if p.kind == p.VAR_POSITIONAL:
                        args[i:] = _cast_argument(None, args[i:], p.annotation)
                        continue
                    if p.kind == p.KEYWORD_ONLY:
                        kwargs[p.name] = _cast_argument(None, kwargs[p.name], p.annotation)
                        continue
                    if p.kind == p.VAR_KEYWORD:
                        done = {_.name: kwargs.pop(_.name) for _ in parameters if _.kind == _.KEYWORD_ONLY}
                        kwargs = done | _cast_argument(None, kwargs, p.annotation)
                        continue
                result = method(*args, **kwargs)
                if return_annotation is not inspect._empty:
                    result = _cast_argument(None, result, return_annotation)
                return result
            return method_
    return decorator if fun is None else decorator(fun)

class INSTANCE_TYPE(type):
    def __new__(meta, name, bases, attrs):
        if not any(isinstance(_, INSTANCE_TYPE) for _ in bases) and INSTANCE is not None:
            bases = (*bases, INSTANCE)
        __standard__ = attrs.pop('__standard__', '__meta_base__' in attrs)
        if __standard__ and  '__meta_base__' not in attrs:
            raise ValueError
        register = {}
        for method_name, method in attrs.items():
            if (
                isinstance(method, (staticmethod, classmethod, property)) 
                or (callable(method) and not isinstance(method, type))
            ):
                attrs[method_name] = signature_decorator(
                    method, cls='', register=register
                )
        register[''] = cls = super().__new__(meta, name, bases, attrs)
        if __standard__:
            attrs['__meta_base__'].__partial_init__ = ref(cls)
        return cls
    def __instancecheck__(self, instance):
        return self.__subclasscheck__(type(instance))
    def __subclasscheck__(self, subclass):
        return (
            isinstance(subclass, INSTANCE_TYPE) 
        and issubclass(subclass.__meta_base__, self.__meta_base__)
        )

INSTANCE = None
class INSTANCE(metaclass=INSTANCE_TYPE):
    __slots__ = ('__args__', '__kwargs__', '__meta__', '__auto_init__')
    __meta_kwargs__ = dict(autoinit='__auto_init__')
    __meta_base__ = object
    __standard__ = False
    def __init__(self, *args, meta=None, autoinit=..., **kwargs):
        meta_base = type(self).__meta_base__
        meta = meta_base if meta is None else meta
        if not issubclass(meta, meta_base):
            raise TypeError((meta, meta_base))
        if autoinit is not True and autoinit is not False and autoinit is not ...:
            raise TypeError
        object.__setattr__(self, '__args__', list(args))
        object.__setattr__(self, '__kwargs__', kwargs)
        object.__setattr__(self, '__meta__', meta)
        object.__setattr__(self, '__auto_init__', autoinit)
    def __class_getitem__(cls, item):
        if not (isinstance(item, type) and issubclass(item, cls.__meta_base__)):
            raise TypeError
        std = getattr(item, '__partial_init__', None)
        if std is not None:
            std = std()
        if std is not None:
            cls = std
        return INSTANCE_TYPE.__new__(
            INSTANCE_TYPE, 
            cls.__name__ + '_' + item.__name__, 
            (cls,), 
            {
                '__qualname__': cls.__qualname__ + '_' + item.__qualname__,
                '__module__': cls.__module__,
                '__meta_base__': item,
                '__standard__': False,
                '__doc__': getattr(item, '__doc__', None)
            }
        )
    @property
    def signature(self):
        return inspect.signature(self.__meta__)
    @property
    def __arguments__(self):
        return self.signature.bind_partial(*self.__args__, **self.__kwargs__).arguments
    @classmethod
    def is_instance(cls, obj):
        return isinstance(obj, cls.__meta_base__)
    @classmethod
    def cast(cls, obj):
        if cls.is_instance(obj):
            return obj
        raise TypeError
    def instanciate(self):
        return self.__meta__(*self.__args__, **self.__kwargs__)
    def __repr__(self):
        return '%s[%s](%s)' % (
            type(self).__name__, self.__meta__.__name__, ', '.join((
                *('%r' % _ for _ in self.__args__),
                *('%s=%r' % _ for _ in self.__kwargs__.items()),
                '*',
                *('%s=%s' % (key, str(getattr(self, attr)) if getattr(self, attr) is not ... else '...') 
                  for key, attr in self.__meta_kwargs__.items())
            ))
        )
    def __constains__(self, item):
        if isinstance(item, str):
            return item in self.__kwargs__
        if isinstance(item, int):
            return item < len(self.__args__)
        raise TypeError
    def __getitem__(self, item):
        if isinstance(item, str):
            return self.__kwargs__[item]
        if isinstance(item, int):
            return self.__args__[item]
        raise TypeError
    def __setitem__(self, item, value):
        if isinstance(item, str):
            self.__kwargs__[item] = value
        elif isinstance(item, int):
            self.__args__[item] = value
        else:
            raise TypeError
    def __delitem__(self, item):
        if isinstance(item, str):
            del self.__kwargs__[item]
        elif isinstance(item, int):
            del self.__args__[item]
        else:
            raise TypeError
    def __getattr__(self, attr):
        try:
            return self.__arguments__[attr]
        except KeyError:
            return object.__getattribute__(self, attr)
    def __iter__(self):
        return iter(self.__args__)
    def keys(self):
        return self.__kwargs__.keys()
    def values(self):
        return self.__kwargs__.values()
    def items(self):
        return self.__kwargs__.items()
    def update(self, *args, **kwargs):
        self.__args__.extend(args)
        self.__kwargs__.update(kwargs)
    def setdefault(self, key, default, /):
        self.__kwargs__.setdefault(key, default)
    def get(self, /, key, default=None):
        if isinstance(item, str):
            return self.__kwargs__.get(key, default)
        raise TypeError
    def pop(self, /, key=None, default=None):
        if key is None:
            if default is not None:
                raise TypeError
            return self.__args__.pop()
        if isinstance(key, str):
            return self.__kwargs__.pop(key, default)
        raise TypeError
    def append(self, value, /):
        self.__args__.append(value)
    def extend(self, values, /):
        self.__args__.extend(values)
    def insert(self, index, object, /):
        self.__args__.insert(index, object)
    def __reversed__(self):
        return reversed(self.__args__)
    def replace(self, args=None, kwargs=None, meta=None, **meta_kwargs):
        if not(set(meta_kwargs) <= set(type(self).__meta_kwargs__)):
            raise TypeError
        if args is None:
            args = self.__args__
        if kwargs is None:
            kwargs = self.__kwargs__
        if meta is None:
            meta = self.__meta__
        for key, attr in type(self).__meta_kwargs__.items():
            value = meta_kwargs.pop(key, ...)
            meta_kwargs[key] = value if value is not ... else getattr(self, attr)
        return type(self)(*args, **kwargs, meta=meta, **meta_kwargs)
    def __mul__(self, other):
        if not(isinstance(other, INSTANCE) and issubclass(other.__meta__, self.__meta__)):
            raise TypeError
        meta_kwargs = dict()
        for key, attr in type(self).__meta_kwargs__.items():
            value = tuple(filter(....__ne__, (getattr(_, attr) for _ in (self, other))))
            value = any(value) if value else ...
            meta_kwargs[key] = value
        return self.replace(
            args=self.__args__ + other.__args__,
            kwargs=self.__kwargs__ | other.__kwargs__,
            meta=other.__meta__,
            **meta_kwargs
        )
    def __or__(self, other):
        if not isinstance(other, dict):
            raise TypeError
        other = dict(other)
        meta_kwargs = {
            key: other.pop(key) 
            for key in type(self).__meta_kwargs__ 
            if key in other
        }
        return self.replace(kwargs=self.__kwargs__ | other, **meta_kwargs)
    def __add__(self, other):
        if not isinstance(other, list):
            raise TypeError
        return self.replace(args=self.__args__ + other)
    def __ror__(self, other):
        if not isinstance(other, dict):
            raise TypeError
        other = dict(other)
        meta_kwargs = {
            key: other.pop(key) 
            for key, attr in type(self).__meta_kwargs__.items()
            if key in other and getattr(self, attr) is ...
        }
        return self.replace(kwargs=other | self.__kwargs__, **meta_kwargs)
    def __radd__(self, other):
        if not isinstance(other, list):
            raise TypeError
        return self.replace(args=other + self.__args__)
    def copy(self):
        return self.replace()
