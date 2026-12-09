
import tensorflow as tf, numpy as np, types, typing, threading, inspect, warnings
from tensorflow import keras
from weakref import WeakValueDictionary, ref
from contextlib import ExitStack
from functools import wraps, _c3_merge
from collections import defaultdict, OrderedDict
from collections.abc import Mapping, Sequence

from ..config import ncpu
from ..util import keras_backend, identity, hashable, partial, rpartial, _numpy_repr, Mapping as MappingProxy
from ..util.dataset import Dataset
from ..abstract import CachedExtensionType
from ..collections import Context
from ..fuzzy import FuzzyTensor, SparseFuzzyTensor, convert_to_fuzzy

from .constraint import Constraint, get_constraint
from .typing import _typing, signature_decorator, _cast_argument, INSTANCE
from .nest_process import _mask_variable_constraint, _stateless_nest, _descendants, _subnests, _sort_nest, _filtered_nest

_type = type

def descriptor(obj):
    cls = type(obj)
    return any(hasattr(cls, _) for _ in ('__get__', '__set__', '__del__'))

def tree_supremum(indices):
    indices = iter(indices)
    i = next(indices)
    for j in indices:
        if not i:
            return i
        jlen = len(j)
        while j[jlen - len(i):] != i:
            i = i[1:]
    return i

_nest_class_register = WeakValueDictionary()

def _register_nest_class(*args):
    for cls in args:
        if cls.__qualname__ in _nest_class_register:
            if _nest_class_register[cls.__qualname__] is not cls:
                warnings.warn('class <%s> has changed: register is overrided' % cls.__qualname__)
                _nest_class_register[cls.__qualname__] = cls
        else:
            _nest_class_register[cls.__qualname__] = cls

def _register_nest_alias(**kwargs):
    for name, cls in kwargs.items():
        if not isinstance(cls, NestedType):
            raise TypeError
        if cls.__qualname__ not in _nest_class_register:
            raise ValueError
        if name in _nest_class_register:
            warnings.warn('class alias `%s` has changed: register is overrided' % name)
        _nest_class_register[name] = cls

@keras_backend.trainer.base_trainer.tracking.no_automatic_dependency_tracking
def _assign_nest(self, struct, proxy, cache):
    object.__setattr__(self, '_nest', struct)
    object.__setattr__(self, '_proxy', proxy)
    object.__setattr__(self, '_children', cache)

class Nest:
    class Variable:
        __slots__ = ('_value', '_constraint', '_trainable', '_id')
        _transform = staticmethod(identity)
        _value_type = staticmethod(tf.Variable)
        def to_tensor(variable, dtype=None, name=None, as_ref=False):
            if as_ref and (dtype is not None or name is not None):
                return NotImplemented
            if as_ref:
                return NotImplemented
            value = variable._value
            if dtype is not None and value.dtype != dtype:
                value = tf.cast(value, dtype)
            return tf.identity(value, name=name)
        def __init__(self, value, constraint, trainable, id):
            self._value = value
            self._constraint = constraint
            self._trainable = trainable
            self._id = id
        def __repr__(self):
            return '%s(value=%s, trainable=%r, id=%r, name=%s)' % (
                '.'.join(type(self).__qualname__.split('.')[-2:]),
                _numpy_repr(self._value), self._trainable, self._id, self._value.name
            )
        @property
        def dtype(self):
            return self._value.dtype
        @property
        def shape(self):
            return self._value.shape
        def numpy(self):
            return self._value.numpy()
        @property
        def value(self):
            return self._value
        @property
        def constraint(self):
            return self._constraint
        @property
        def trainable(self):
            return self._trainable
        @property
        def id(self):
            return self._id
        def _method_wrapper(method, name):
            @wraps(method)
            def method_(self, *args, **kwargs):
                return getattr(self._value, name)(*args, **kwargs)
            return method_
        base = type(tf.Variable(0.))
        for name in (
            'assign', 'assign_add', 'assign_sub', 'scatter_update', 'scatter_add',
            'scatter_div', 'scatter_max', 'scatter_min', 'scatter_mul', 'scatter_nd_add', 'scatter_nd_sub',
            'scatter_nd_update', 'scatter_sub', 'batch_scatter_update', 'set_shape', 'get_shape', 'numpy',
            '__getitem__', '__iter__', '__lt__', '__le__', '__gt__', '__ge__', '__eq__', '__ne__',
            '__add__', '__sub__', '__mul__', '__matmul__', '__truediv__', '__floordiv__', '__mod__',
            '__pow__', '__and__', '__xor__', '__or__', 
            '__radd__', '__rsub__', '__rmul__', '__rmatmul__', '__rtruediv__', '__rfloordiv__', 
            '__rmod__', '__rpow__', '__rand__', '__rxor__', '__ror__',  
            # '__iadd__', '__isub__', '__imul__', '__itruediv__', '__ipow__', '__ifloordiv__', '__imod__',
            # '__imatmul__', '__iand__', '__ixor__', '__ior__',
            '__neg__', '__abs__', '__invert__',  '__complex__', '__int__', '__float__'
        ):
            locals()[name] = _method_wrapper(getattr(base, name), name)
        del base, name, _method_wrapper
        @classmethod
        def serialize(cls, variable, *, internal=True):
            if not isinstance(variable, (tuple, Nest.Variable)):
                raise TypeError
            id, variable = variable if isinstance(variable, tuple) else (variable.id, variable)
            trainable = variable.trainable
            constraint = variable.constraint
            if internal and isinstance(variable, Nest.Variable):
                assert variable.id == id
            if isinstance(variable, Nest.StatelessVariable):
                cls = Nest.StatelessVariable
            if isinstance(variable, (keras_backend.Variable, Nest.Variable)):
                variable = variable.value
            if (
                constraint is not None 
                and isinstance(constraint, keras.constraints.Constraint) 
                and not isinstance(constraint, Constraint)
            ):
                try:
                    constraint = get_constraint(constraint.__name__, **constraint.__dict__)
                except NotImplementedError:
                    pass
            state = cls._transform(variable), constraint, trainable, id
            if not cls.assert_serialized(state):
                raise TypeError
            return state
        @classmethod
        def deserialize(cls, state):
            if isinstance(state[0], tf.Tensor):
                cls = Nest.StatelessVariable
            if not cls.assert_serialized(state):
                raise TypeError(state)
            return cls(*state)
        @classmethod
        def assert_serialized(cls, state):
            return (
                isinstance(state, tuple) and len(state) == 4
            and isinstance(state[0], cls._value_type)
            and isinstance(state[1], (keras.constraints.Constraint, type(None)))
            and isinstance(state[2], bool)
            and isinstance(state[3], int)
            )
        def reindex_nest_id(self, i):
            return type(self).deserialize(type(self).serialize((i, self), internal=False))
        def mask_constraint(self):
            return type(self)(value=self._value, constraint=None, trainable=self._trainable, id=self._id)
        def mask_trainable(self):
            return type(self)(value=self._value, constraint=None, trainable=None, id=self._id)
        @property
        def stateless(self):
            return Nest.StatelessVariable(
                value=self._value.value() if not isinstance(self, Nest.StatelessVariable) else self._value, 
                constraint=None, trainable=False, id=self._id
            )
    class StatelessVariable(Variable):
        @staticmethod
        def _transform(v):
            if isinstance(v, tf.Variable):
                v = v.value()
            return v
        _value_type = staticmethod(tf.Tensor)
        def assign(self, value):
            self._value = value
    tf.register_tensor_conversion_function(Variable, Variable.to_tensor)
    class Ref(tf.experimental.ExtensionType):
        @property
        def _public_dict(self):
            return {key: val for key, val in self.__dict__.items() if key[:1] != '_'}
    class ClassRef(Ref):
        id: str
        def __init__(self, cls):
            _register_nest_class(cls)
            self.id = cls.__qualname__
        @property
        def cls(self):
            return _nest_class_register.get(self.id)
    class NestRef(Ref):
        id: int
        type: '_GLOBAL_Nest_ClassRef'
        def __init__(self, id, cls):
            self.id = id
            self.type = cls if isinstance(cls, Nest.ClassRef) else Nest.ClassRef(cls)
        def reindex_nest_id(self, i):
            return type(self)(id=i, cls=self.type)
    class VariableRef(Ref):
        id: int
    class Key:
        __slots__ = ('key', 'id')
        def __init__(self, key, id):
            self.key = key
            self.id = id
        def __le__(self, other):
            return not isinstance(other, type(self)) or self.id <= other.id
        def __ge__(self, other):
            return isinstance(other, type(self)) and self.id >= other.id
        def __lt__(self, other):
            return not isinstance(other, type(self)) or self.id < other.id
        def __gt__(self, other):
            return isinstance(other, type(self)) and self.id > other.id
        def __eq__(self, other):
            return isinstance(other, type(self)) and self.id == other.id
        def __ne__(self, other):
            return not isinstance(other, type(self)) or self.id != other.id
        def __hash__(self):
            return hash(('NEST_KEY', self.key, self.id))
        def __repr__(self):
            return '%s(%s)' % ('.'.join(type(self).__qualname__.rsplit('.', 2)[-2:]), self.key)
        def __reduce_ex__(self, protocol):
            return type(self), (self.key, self.id)
    @staticmethod
    def super(type, object_or_type, *, as_type=False):
        if isinstance(type, str):
            type = _nest_class_register[type]
        if not isinstance(type, NestedType):
            raise TypeError
        if as_type:
            if isinstance(object_or_type, NestedType):
                return super(type, object_or_type)
            if isinstance(object_or_type, NestedType.Base):
                return super(type, _type(object_or_type))
            if (isinstance(object_or_type, NestedType.Base.Proxy) 
            or  (isinstance(object_or_type, _type) and issubclass(object_or_type, NestedType.Base.Proxy))
            ):
                return super(type, object_or_type.META)
            raise TypeError
        if isinstance(object_or_type, (NestedType, NestedType.Base)):
            return super(type, object_or_type)
        if  (isinstance(object_or_type, NestedType.Base.Proxy) 
        or  (isinstance(object_or_type, _type) and issubclass(object_or_type, NestedType.Base.Proxy))
        ):
            return super(type.Proxy, object_or_type)
        raise TypeError
    @staticmethod
    def type(obj):
        if isinstance(obj, str):
            return _nest_class_register[obj]
        if isinstance(type(obj), NestedType):
            return type(obj)
        if isinstance(obj, NestedType.Base.Proxy):
            return obj.META
        raise TypeError
    @staticmethod
    def cast(obj, signature, *, context=None):
        return _cast_argument(context, obj, signature)
    @staticmethod
    def cache(obj):
        if isinstance(type(obj), NestedType):
            obj = obj.spawn
        if not isinstance(obj, NestedType.Base.Proxy):
            raise TypeError
        try:
            return object.__getattribute__(obj, '_CACHE')
        except AttributeError:
            cache = {}
            object.__setattr__(obj, '_CACHE', cache)
            return cache
    @staticmethod
    def has_cache(obj):
        if isinstance(type(obj), NestedType):
            obj = obj.spawn
        if not isinstance(obj, NestedType.Base.Proxy):
            raise TypeError
        try:
            object.__getattribute__(obj, '_CACHE')
        except AttributeError:
            return False
        else:
            return True
    @staticmethod
    def cache_hierarchy(obj, withassign=False):
        if isinstance(type(obj), NestedType):
            obj = obj.spawn
        if not isinstance(obj, NestedType.Base.Proxy):
            raise TypeError
        hierarchy = {}
        seen = set()
        for path, child in sorted((obj.children | {(): obj}).items(), key=lambda item: item[0]):
            if id(child) in seen:
                continue
            if Nest.has_cache(child):
                c = Nest.cache(child)
                if not withassign and 'assign' in c:
                    c = dict(c)
                    del c['assign']
                if c:
                    hierarchy[path] = c
            seen.add(id(child))
        return hierarchy
    @staticmethod
    def set_cache(obj, cache):
        if isinstance(type(obj), NestedType):
            obj = obj.spawn
        if not isinstance(obj, NestedType.Base.Proxy):
            raise TypeError
        object.__setattr__(obj, '_CACHE', cache)
    @staticmethod
    def set_cache_hierarchy(obj, cache):
        if isinstance(type(obj), NestedType):
            obj = obj.spawn
        if not isinstance(obj, NestedType.Base.Proxy):
            raise TypeError
        children = obj.children | {(): obj}
        for path, c in cache.items():
            child = children[path]
            if 'assign' in c:
                c = dict(c)
                child.assign(c.pop('assign'))
            object.__setattr__(child, '_CACHE', c)
    @staticmethod
    def del_cache(obj):
        if isinstance(type(obj), NestedType):
            obj = obj.spawn
        if not isinstance(obj, NestedType.Base.Proxy):
            raise TypeError
        object.__delattr__(obj, '_CACHE')
    class Serialize:
        @classmethod
        def serialize(cls, obj, cache=None):
            if isinstance(obj, (tf.Variable, keras_backend.Variable, type)):
                raise TypeError
            if cache is None:
                cache = {}
            if id(obj) in cache:
                return cache[id(obj)]
            cache[id(obj), 'instance'] = obj
            serialize = partial(cls.serialize, cache=cache)
            if isinstance(obj, Sequence) and not isinstance(obj, str):
                cache[id(obj)] = state = (tuple if isinstance(obj, tuple) else list)(map(serialize, obj))
                return state
            if isinstance(obj, Mapping):
                cache[id(obj)] = state = {key: serialize(val) for key, val in obj.items()}
                return state
            if isinstance(obj, Nest.Ref):
                cache[id(obj)] = state = cls.Ref(obj, serialize=serialize)
                return state
            if isinstance(obj, Nest.Variable):
                cache[id(obj)] = state = cls.Variable(obj, serialize=serialize)
                return state
            if isinstance(obj, tf.Tensor):
                cache[id(obj)] = state = cls.Tensor(obj, serialize=serialize)
                return state
            if isinstance(obj, tf.SparseTensor):
                cache[id(obj)] = state = cls.SparseTensor(obj, serialize=serialize)
                return state
            if isinstance(obj, tf.RaggedTensor):
                cache[id(obj)] = state = cls.RaggedTensor(obj, serialize=serialize)
                return state
            if isinstance(type(obj), CachedExtensionType):
                _id = (type(obj), obj.id.numpy())
                if _id in cache:
                    return cache[_id]
                cache[id(obj)] = cache[_id] = state = cls.CachedExtensionType(obj, serialize=serialize)
                return state
            if isinstance(obj, Context):
                cache[id(obj)] = state = cls.Context(obj, serialize=serialize)
                return state
            if isinstance(obj, tf.experimental.ExtensionType):
                cache[id(obj)] = state = cls.ExtensionType(obj, serialize=serialize)
                return state
            if tf.is_tensor(obj):
                raise NotImplementedError
            if isinstance(type(obj), NestedType) and isinstance(obj, keras.Model):
                cache[id(obj)] = state = cls.NestedModel(obj, serialize=serialize)
                return state
            if isinstance(type(obj), NestedType) or isinstance(obj, NestedType.Base.Proxy):
                cache[id(obj)] = state = cls.Nested(obj, serialize=serialize)
                return state
            if isinstance(obj, tf.distribute.Strategy):
                cache[id(obj)] = state = cls.DistributeStrategy(obj, serialize=serialize)
                return state
            if isinstance(obj, tf.data.Dataset):
                cache[id(obj)] = state = cls.Dataset(obj, serialize=serialize)
                return state
            if hashable(obj):
                return obj
            raise TypeError(type(obj))
        @classmethod
        def save(cls, obj, /, filepath, *, overwrite=True, **kwargs):
            import os
            if overwrite or not os.path.isfile(filepath):
                from ..util import save
                save(cls.serialize(obj), filepath, how='pickle', **kwargs)
        @classmethod
        def load(cls, /, filepath, **kwargs):
            from ..util import load
            return load(filepath, how='pickle', **kwargs)
        class Tensor:
            def __init__(self, obj, serialize=None):
                if not isinstance(obj, tf.Tensor):
                    raise TypeError
                if serialize is None:
                    serialize = Nest.Serialize.serialize
                self.values = obj.numpy()
                self.dtype = obj.dtype
            @staticmethod
            def construct(values, dtype):
                return tf.constant(values, dtype=dtype)
            def __reduce_ex__(self, protocol):
                return type(self).construct, (self.values, self.dtype)
        class SparseTensor:
            def __init__(self, obj, serialize=None):
                if not isinstance(obj, tf.SparseTensor):
                    raise TypeError
                if serialize is None:
                    serialize = Nest.Serialize.serialize
                self.values = serialize(obj.values)
                self.indices = serialize(obj.indices)
                self.dense_shape = serialize(obj.dense_shape)
            @staticmethod
            def construct(values, indices, dense_shape):
                return tf.SparseTensor(values=values, indices=indices, dense_shape=dense_shape)
            def __reduce_ex__(self, protocol):
                return type(self).construct, (self.values, self.indices, self.dense_shape)
        class RaggedTensor:
            def __init__(self, obj, serialize=None):
                if not isinstance(obj, tf.RaggedTensor):
                    raise TypeError
                if serialize is None:
                    serialize = Nest.Serialize.serialize
                self.flat_values = serialize(obj.flat_values)
                self.nested_row_splits = serialize(obj.nested_row_splits)
            @staticmethod
            def construct(flat_values, nested_row_splits,):
                return tf.RaggedTensor.from_nested_row_splits(
                    flat_values=flat_values, 
                    nested_row_splits=nested_row_splits, 
                    validate=False
                )
            def __reduce_ex__(self, protocol):
                return type(self).construct, (self.flat_values, self.nested_row_splits)
        class Ref:
            def __init__(self, ref, serialize=None):
                if not isinstance(ref, Nest.Ref):
                    raise TypeError
                if serialize is None:
                    serialize = Nest.Serialize.serialize
                self.type = type(ref)
                if isinstance(ref, Nest.ClassRef):
                    self.args = (ref.cls,)
                elif isinstance(ref, Nest.NestRef):
                    self.args = (ref.id, ref.type.cls)
                elif isinstance(ref, Nest.VariableRef):
                    self.args = (ref.id,)
                else:
                    raise NotImplementedError
            def __reduce_ex__(self, protocol):
                return self.type, self.args
        class Variable:
            def __init__(self, var, serialize=None):
                if not isinstance(var, Nest.Variable):
                    raise TypeError
                if serialize is None:
                    serialize = Nest.Serialize.serialize
                self.type = type(var)
                self.value = var.numpy()
                self.dtype = var.dtype
                self.args = (serialize(var.constraint), var.trainable, var.id)
            @staticmethod
            def construct(type, value, dtype, *args):
                return type(tf.Variable(tf.constant(value, dtype=dtype)), *args)
            def __reduce_ex__(self, protocol):
                return type(self).construct, (self.type, self.value, self.dtype, *self.args)
        class ExtensionType:
            def __init__(self, obj, serialize=None):
                if not isinstance(obj, tf.experimental.ExtensionType):
                    raise TypeError
                if serialize is None:
                    serialize = Nest.Serialize.serialize
                self.type = type(obj)
                self.state = serialize(obj.__dict__)
            @staticmethod
            def construct(cls, state):
                obj = cls.__new__(cls)
                obj.__dict__.update(state)
                return obj
            def __reduce_ex__(self, protocol):
                return type(self).construct, (self.type, self.state)
        class CachedExtensionType:
            def __init__(self, obj, serialize=None):
                if not isinstance(type(obj), CachedExtensionType):
                    raise TypeError
                if serialize is None:
                    serialize = Nest.Serialize.serialize
                self.type = type(obj)
                self.cache = tf.nest.map_structure(
                    lambda _: serialize(_) if tf.is_tensor(_) or isinstance(_, tf.experimental.ExtensionType) else _,
                    dict(type(obj)._register[obj.id.numpy()])
                )
                self.cache['_counter'] = type(self.cache['_counter'])()
            @staticmethod
            def construct(cls, cache):
                cache = MappingProxy(cache)
                attributes = cls._attributes_from_cache(cache)
                return cls(cls._register.register(cache), **attributes)
            def __reduce_ex__(self, protocol):
                return type(self).construct, (self.type, self.cache)
        class Context:
            def __init__(self, obj, serialize=None):
                if not isinstance(obj, Context):
                    raise TypeError
                if serialize is None:
                    serialize = Nest.Serialize.serialize
                self.type = type(obj)
                self.py = serialize(obj.py())
            @staticmethod
            def construct(cls, py):
                return cls.from_items(**py)
            def __reduce_ex__(self, protocol):
                return type(self).construct, (self.type, self.py)
        class DistributeStrategy:
            def __init__(self, obj, serialize=None):
                if not isinstance(obj, tf.distribute.Strategy):
                    raise TypeError
            @staticmethod
            def construct():
                return tf.distribute.get_strategy()
            def __reduce_ex__(self, protocol):
                return type(self).construct, ()
        class Nested:
            def __init__(self, obj, serialize=None):
                if not (isinstance(type(obj), NestedType) or isinstance(obj, NestedType.Base.Proxy)):
                    raise TypeError
                if serialize is None:
                    serialize = Nest.Serialize.serialize
                self.nest = serialize(obj.nest)
                self.reconstruct = isinstance(type(obj), NestedType)
            @staticmethod
            def construct(nest, reconstruct):
                proxy = nest[META].cls.spawn_from_nest(nest, validate=False)
                return proxy.reconstruct() if reconstruct else proxy
            def __reduce_ex__(self, protocol):
                return type(self).construct, (self.nest, self.reconstruct)
        class NestedModel:
            def __init__(self, obj, serialize=None):
                if not (isinstance(type(obj), NestedType) and isinstance(obj, keras.Model)):
                    raise TypeError
                if serialize is None:
                    serialize = Nest.Serialize.serialize
                self.nest = serialize(obj.nest)
                try:
                    history = obj.history
                except AttributeError:
                    self.history = None
                else:
                    self.history = type(self).History(**{
                        attr: val for attr, val in history.__dict__.items() 
                        if attr != '_model' and not isinstance(val, keras.Layer)
                    })
            class History:
                def __init__(self, **kwargs):
                    self.__dict__.update(kwargs)
                @property
                def model(self):
                    m = self._model()
                    if m is None:
                        raise AttributeError
                    return m
                @model.setter
                def model(self, value):
                    self._model = ref(value)
            @staticmethod
            def construct(nest, history):
                proxy = nest[META].cls.spawn_from_nest(nest, validate=False)
                model = proxy.reconstruct()
                if history is not None:
                    history.model = model
                model.history = history
                return model
            def __reduce_ex__(self, protocol):
                return type(self).construct, (self.nest, self.history)
        class Dataset:
            def __init__(self, obj, serialize=None):
                if not isinstance(obj, tf.data.Dataset):
                    raise TypeError
                if serialize is None:
                    serialize = Nest.Serialize.serialize
                self.raw = serialize(Dataset.fetch(obj))
                self.steps_per_epoch = getattr(obj, 'steps_per_epoch', inspect._empty)
                self.build_shape = getattr(obj, 'build_shape', inspect._empty)
            @staticmethod
            def construct(raw, steps_per_epoch=inspect._empty, build_shape=inspect._empty):
                obj = Dataset.from_tensor_slices(raw)
                if steps_per_epoch is not inspect._empty:
                    obj.steps_per_epoch = steps_per_epoch
                if build_shape is not inspect._empty:
                    obj.build_shape = build_shape
                return obj
            def __reduce_ex__(self, protocol):
                return type(self).construct, (self.raw, self.steps_per_epoch, self.build_shape)
    serialize = Serialize.serialize
    save = Serialize.save
    load = Serialize.load

_GLOBAL_Nest_ClassRef = Nest.ClassRef

META = Nest.Key('meta', 0)
CHILD = Nest.Key('child', 1)
VARIABLE = Nest.Key('variable', 2)
STATE = Nest.Key('state', 3)
SYMLINK = Nest.Key('symlink', 4)

def _variable_id(variable):
    if isinstance(variable, Nest.StatelessVariable):
        return ('stateless', id(variable.value))
    if isinstance(variable, (keras_backend.Variable, Nest.Variable)):
        variable = variable.value
    if hasattr(variable, "_distributed_container"):
        variable = variable._distributed_container()
    elif (
        isinstance(variable, tf.__internal__.CompositeTensor)
        and hasattr(variable, "handle")
        and hasattr(variable.handle, "_distributed_container")
    ):
        variable = variable.handle._distributed_container()
    return variable._unique_id

def _fetch_variable(variables, _):
    return (
        variables.get(_variable_id(_), _) 
        if isinstance(_, (tf.Variable, keras_backend.Variable, Nest.Variable))
        else variables.get(('stateless', id(_)), _) if isinstance(_, tf.Tensor)
        else _
    )

def nest_function(
    fun=None, *, compile=True, stateless=False, state=None, exclude_state=None, process_nest=None,
    serialize_variables=True, **compile_kwargs
):
    _Variable = Nest.StatelessVariable if stateless else Nest.Variable
    if not isinstance(process_nest, (list, tuple, type(None))):
        process_nest = (process_nest,)
    def decorator(fun):
        signature = inspect.signature(fun)
        bound_parameter = next(iter(signature.parameters.values()))
        if bound_parameter.kind != inspect.Parameter.POSITIONAL_ONLY and (
            bound_parameter.kind != inspect.Parameter.POSITIONAL_OR_KEYWORD
            or bound_parameter.default is not inspect._empty
        ):
            raise TypeError
        signature = signature.replace(parameters=[
            inspect.Parameter(name='cls', kind=inspect.Parameter.POSITIONAL_ONLY),
            inspect.Parameter(name='nest', kind=inspect.Parameter.POSITIONAL_ONLY),
            *list(signature.parameters.values())[1:]
        ])
        def fun_(cls, nest, *args, **kwargs):
            if state is not None or exclude_state is not None:
                nest, id_mapping = _filtered_nest(nest, state, exclude_state)
                if 'NEST_CACHE' in kwargs:
                    kwargs = dict(kwargs)
                    filtered_cache = {}
                    for i, val in kwargs['NEST_CACHE'].items():
                        if not i:
                            filtered_cache[()] = val
                            continue
                        try:
                            filtered_cache[id_mapping[i[0]], *i[1:]] = val
                        except KeyError:
                            pass
                    kwargs['NEST_CACHE'] = filtered_cache
            if serialize_variables and (args or kwargs):
                variables = {_variable_id(v): Nest.VariableRef(i) for i, v in enumerate(nest[VARIABLE])}
                args, kwargs = tf.nest.map_structure(partial(_fetch_variable, variables), (args, kwargs))
            if process_nest is not None:
                for _ in process_nest:
                    nest = _(nest)
            if stateless or compile:
                nest = dict(nest)
                nest[VARIABLE] = list(map(_Variable.serialize, enumerate(nest[VARIABLE])))
            result = _fun(cls, nest, *args, **kwargs)
            if 'NEST_CACHE' in kwargs and (state is not None or exclude_state is not None):
                result, cache = result
                id_inverse_mapping = dict(map(reversed, id_mapping.items()))
                cache = {((id_inverse_mapping[i[0]], *i[1:]) if i else ()): val for i, val in cache.items()}
                result = result, cache
            return result
        def _fun(cls, nest, *args, **kwargs):
            if stateless or compile:
                nest = dict(nest)
                nest[VARIABLE] = list(map(_Variable.deserialize, nest[VARIABLE]))
            if serialize_variables and (args or kwargs):
                variables = nest[VARIABLE]
                args, kwargs = tf.nest.map_structure(
                    lambda _: variables[_.id] if isinstance(_, Nest.VariableRef) else _, 
                    (args, kwargs)
                )
            proxy = cls.spawn_from_nest(nest)
            result = fun(proxy, *args, **kwargs)
            return result
        _fun.__signature__ = fun_.__signature__ = signature
        if compile:
            compile_kwargs.setdefault('reduce_retracing', True)
            _fun = tf.function(_fun, **compile_kwargs)
        elif compile_kwargs:
            raise TypeError(set(compile_kwargs))
        return fun_
    return decorator if fun is None else decorator(fun)

def _descendant(nest, path):
    return nest if not path else _descendant(nest[CHILD][path[0]], path[1:])

_tls = threading.local()

class _META_PROPERTY:
    def __init__(self):
        self.__name__ = 'META'
    def __get__(self, obj, objtype=None):
        if objtype is None:
            objtype = type(obj)
        cls = objtype._META()
        if cls is None:
            raise AttributeError
        return cls

class NestedType(type):
    _nest_methods = dict()
    class Base:
        nest_signature = {
            META: typing.Self, 
            CHILD: dict[int, _typing.SubNest],
            VARIABLE: list[_typing.CachedVariable, ...],
            STATE: dict[_typing.Identifier, _typing.NestNode],
            SYMLINK: dict[tuple[int, ...], tuple[tuple[int, ...], ...]], 
        }
        class Proxy:
            __slots__ = ('_nest', '_children', '_VARIABLE', '_STATE', '_CHILD', '_CACHE')
            def __init__(self, cls, struct, nest=None):
                assert self.META is cls
                object.__setattr__(self, '_VARIABLE', struct[VARIABLE])
                object.__setattr__(self, '_STATE', struct[STATE])
                if nest is not None:
                    object.__setattr__(self, '_nest', nest)
            META = _META_PROPERTY()
            @property
            def nest(self):
                return self._nest
            @property
            def child(self):
                cache = self._CHILD
                return [cache[key] for key in sorted(cache)]
            @property
            def children(self):
                try:
                    return self._children
                except AttributeError:
                    cache = {(i, *j): child for i, node in self._CHILD.items() for j, child in (((), node), *node.children.items())}
                    object.__setattr__(self, '_children', cache)
                    return cache
            def _reconstruct(self, cache=None):
                cache = {} if cache is None else cache
                if id(self) in cache:
                    return cache[id(self)]
                nest = self.nest
                state = nest[STATE]
                variable = []
                assert len({id(_.value) for _ in nest[VARIABLE]}) == len(nest[VARIABLE])
                for v in nest[VARIABLE]:
                    try:
                        v_ = cache[id(v.value)]
                    except KeyError:
                        v_ = keras_backend.Variable(v.value, trainable=v.trainable, dtype=v.dtype)
                        v_.constraint = v.constraint
                        cache[id(v.value)] = v_
                    variable.append(v_)
                child = {i: child._reconstruct(cache) for i, child in self.CHILD.items()}
                state = tf.nest.map_structure(
                    lambda v: (
                        v.cls if isinstance(v, Nest.ClassRef) 
                        else child[v.id] if isinstance(v, Nest.NestRef) 
                        else variable[v.id] if isinstance(v, Nest.VariableRef)
                        else v
                    ),
                    state
                )
                obj = object.__new__(nest[META].cls)
                obj.set_state(state)
                cache[id(self)] = obj
                return obj
            def reconstruct(self):
                return self._reconstruct()
            def save(self, filepath, overwrite=True, **kwargs):
                Nest.save(self, filepath, overwrite=overwrite, **kwargs)
            @classmethod
            def load(cls, filepath):
                obj = Nest.load(filepath, **kwargs)
                if not isinstance(obj, cls):
                    raise TypeError
                return obj
            def __reduce_ex__(self, protocol):
                return identity, (Nest.serialize(self),)
            @property
            def spawn(self):
                return self
            @property
            def VARIABLE(self):
                return self._VARIABLE
            @property
            def CHILD(self):
                return self._CHILD
            @property
            def STATE(self):
                return self._STATE
            def __getattr__(self, attr):
                try:
                    value = self._STATE[attr]
                except KeyError:
                    raise AttributeError
                else:
                    return TensorScope.fetch(value)
            def __setattr__(self, attr, value):
                raise AttributeError
            def __delattr__(self, attr):
                raise AttributeError
            @property
            def variables(self):
                return list(self._VARIABLE)
            @property
            def trainable_variables(self):
                return [_ for _ in self.variables if _.trainable]
            @property
            def non_trainable_variables(self):
                return [_ for _ in self.variables if not _.trainable]
            @property
            def tensor_scope(self):
                return TensorScope(self)
            def gradient_tape(self, /, *, persistent=False, watch_accessed_variables=False):
                return type(self).GradientTape(
                    self, persistent=persistent, 
                    watch_accessed_variables=watch_accessed_variables
                )
            class GradientTape:
                __slots__ = ('_proxy', '_manager', '_enter', '_exit', '_tape')
                def __init__(self, proxy, /, **kwargs):
                    self._proxy = proxy
                    self._manager = manager = tf.GradientTape(**kwargs)
                    self._enter = type(manager).__enter__
                    self._exit = type(manager).__exit__
                @staticmethod
                def _fetch_variable(x):
                    return x.value if isinstance(x, Nest.Variable) else x
                @classmethod
                def _fetch_nested_variable(cls, x):
                    return tf.nest.map_structure(cls._fetch_variable, x)
                def watch(self, *args, **kwargs):
                    args, kwargs = type(self)._fetch_nested_variable((args, kwargs))
                    return self._tape.watch(*args, **kwargs)
                def __enter__(self):
                    if hasattr(self, '_tape'):
                        raise RuntimeError
                    self._tape = self._enter(self._manager)
                    return self
                def __exit__(self, exc_type=None, exc_value=None, traceback=None):
                    return self._exit(self._manager, exc_type, exc_value, traceback)
                def gradient(self, target, sources, **kwargs):
                    sources = type(self)._fetch_nested_variable(sources)
                    return self._tape.gradient(target, sources, **kwargs)
                def jacobian(self, target, sources, **kwargs):
                    sources = type(self)._fetch_nested_variable(sources)
                    return self._tape.jacobian(target, sources, **kwargs)
                def batch_jacobian(self, target, sources, **kwargs):
                    sources = type(self)._fetch_nested_variable(sources)
                    return self._tape.batch_jacobian(target, sources, **kwargs)
                def reset(self):
                    self._tape.reset()
                def stop_recording(self):
                    return self._tape.stop_recording()
                def watched_variables(self):
                    raise NotImplementedError
        def _process_nested_arg(self, node):
            return node.instanciate() if isinstance(node, INSTANCE) and node.__auto_init__ else node
        def _process_init_args(self, *args, **kwargs):
            if not type(self)._in_outer_init():
                return args, kwargs
            return tf.nest.map_structure(self._process_nested_arg, (args, kwargs))
        @staticmethod
        def _in_outer_init():
            return _tls.in_init == 1
        def _finalize_init(self):
            cls = type(self)
            if cls._in_outer_init():
                self._apply_state_defaults()
                if getattr(cls, 'static_build', False):
                    self.build()
        def build(self, *args, **kwargs):
            try:
                super_build = super().build
            except AttributeError:
                pass
            else:
                super_build(*args, **kwargs)
            self._cast_var_state()
            self._built = True
        def _set_default_attr(self, attr, value):
            if attr not in self.__dict__ and value is not inspect._void:
                (setattr if value is not inspect._empty else object.__setattr__)(
                    self, attr, value
                )
        def _apply_state_defaults(self):
            cls = type(self)
            defaults = cls._state_defaults
            for attr in cls._state_annotations:
                try:
                    value = defaults[attr]
                except KeyError:
                    continue
                else:
                    if attr != '__':
                        self._set_default_attr(attr, value)
                    else:
                        for attr, value in value.items():
                            self._set_default_attr(attr, value)
        def _cast_var_state(self):
            annotations = dict(type(self)._state_annotations)
            __ = annotations.pop('__', ...)
            for attr in annotations:
                if getattr(self, attr, None) is inspect._empty:
                    raise AttributeError(attr)
            if __ is not ...:
                state = self._state
                for attr in annotations:
                    state.pop(attr, None)
                state = {attr: getattr(self, attr) for attr in state}
                for attr, value in _cast_argument(type(self), state, __).items():
                    setattr(self, attr, value)
        def _build_struct(self):
            return dict()
        @classmethod
        def _spawn_from_struct(cls, struct, nest):
            return cls.Proxy(cls, struct, nest)
        @property
        @tf.autograph.experimental.do_not_convert
        def _state(self):
            _is_state_node = type(self)._is_state_node
            _attributes = getattr(type(self), '_attributes', ...)
            if _attributes is ...:
                _attributes = (...,)
            _attributes = set(_attributes)
            if ... in _attributes:
                _ignore_attributes = getattr(
                    type(self), '_ignore_attributes', (
                        'nest', '_nest', 'child', '_child', '_state', 'spawn',
                        '_children', 'children', '_proxy'
                ))
                if not isinstance(_ignore_attributes, (set, frozenset)):
                    _ignore_attributes = set(_ignore_attributes)
                explored_attributes = set(self.__dict__)
                explored_attributes.difference_update(_ignore_attributes)
                _attributes.remove(...)
                _attributes.update(
                    attr for attr in explored_attributes
                    if isinstance(attr, str) and attr.isidentifier() 
                    and self._is_state_attr(attr)
                )
                _attributes.difference_update(_ignore_attributes)
            state = {attr: getattr(self, attr) for attr in _attributes}
            assert all(map(_is_state_node, state.values())), {attr for attr, val in state.items() if not _is_state_node(val)}
            return state
        @classmethod
        def _is_state_key(cls, attr):
            return True
        def _is_state_attr(self, attr):
            return type(self)._is_state_key(attr) and type(self)._is_state_node(getattr(self, attr))
        @classmethod
        def _is_state_tensor(cls, node):
            return isinstance(node, tf.experimental.ExtensionType) or tf.is_tensor(node)
        @classmethod
        def _is_state_node(cls, node, cache=None):
            if cache is None:
                cache = dict()
            try:
                return cache[id(node)]
            except KeyError:
                pass
            cache[id(node)] = result = (
                isinstance(type(node), NestedType) or hashable(node)
            or  (isinstance(node, (tuple, list, dict))
                and all(map(partial(cls._is_state_node, cache=cache), 
                        node.values() if isinstance(node, dict) else node
                    )))
            or  cls._is_state_tensor(node)
            )
            return result
        @property
        def state(self):
            if not getattr(self, '_built', False):
                raise AttributeError
            try:
                return self._state_cache
            except AttributeError:
                state = self._state
                object.__setattr__(self, '_state_cache', state)
                return state
        @property
        def spawn(self):
            if not getattr(self, '_built', False):
                raise AttributeError
            try:
                return self._proxy
            except AttributeError:
                type(self)._compute_nest(self)
                return self._proxy
        @property
        def nest(self):
            if not getattr(self, '_built', False):
                raise AttributeError
            try:
                return self._nest
            except AttributeError:
                type(self)._compute_nest(self)
                return self._nest
        @property
        def children(self):
            try:
                return self._children
            except AttributeError:
                children = type(self)._precompute_nest(self)[1]
                del children[()]
                object.__setattr__(self, '_children', children)
                return children
        @property
        def child(self):
            return [self._children[i,] for i in sorted(self.nest[CHILD])]
        def reset_nest(self):
            try:
                children = self.children.values()
            except AttributeError:
                children = ()
            children = (self, *children)
            for child in children:
                for attr in ('_nest', '_state_cache', '_proxy', '_children'):
                    try:
                        delattr(child, attr)
                    except AttributeError:
                        pass
        def __setattr__(self, attr, value):
            cls = type(self)
            try:
                signature = cls._state_annotations[attr]
            except KeyError:
                pass
            else:
                value = _cast_argument(cls, value, signature)
            return super().__setattr__(attr, value)
        def _set_state_exclude(self):
            return set()
        def set_state(self, state):
            if getattr(self, '_built', False):
                raise RuntimeError
            for attr in set(state) - set(self._set_state_exclude()):
                setattr(self, attr, state[attr])
            self._built = True
        def save(self, filepath, overwrite=True, **kwargs):
            Nest.save(self, filepath, overwrite=overwrite, **kwargs)
        @classmethod
        def load(cls, filepath):
            obj = Nest.load(filepath, **kwargs)
            if not isinstance(obj, cls):
                raise TypeError
            return obj
        def __reduce_ex__(self, protocol):
            return identity, (Nest.serialize(self),)
    @classmethod
    def nest_method(
        meta, core_fun, *, cache=False, fuzzy_input=False, fuzzy_output=False, tensor_method=False, 
        scope=None, compile=True, serialize_variables=True, **compile_kwargs
    ):
        compile_kwargs.update(compile=compile, serialize_variables=serialize_variables)
        signature = inspect.signature(core_fun)
        method_name = compile_kwargs.pop('method_name', None)
        if scope is None:
            scope = ()
        if not isinstance(scope, (list, tuple)):
            scope = (scope,)
        scope = tuple(rpartial(getattr, _) if isinstance(_, str) else _ for _ in scope)
        signature = inspect.signature(core_fun)
        bound_parameter = next(iter(signature.parameters.values()))
        if bound_parameter.kind != inspect.Parameter.POSITIONAL_ONLY and (
            bound_parameter.kind != inspect.Parameter.POSITIONAL_OR_KEYWORD
            or bound_parameter.default is not inspect._empty
        ):
            raise TypeError
        if cache:
            compiled_signature = signature.replace(parameters=[
                *(_ for _ in signature.parameters.values() if _.kind != _.VAR_KEYWORD),
                inspect.Parameter(name='NEST_CACHE', default=inspect._void, kind=inspect.Parameter.KEYWORD_ONLY),
                *(_ for _ in signature.parameters.values() if _.kind == _.VAR_KEYWORD)
            ])
        if fuzzy_input or fuzzy_output:
            @wraps(core_fun)
            def _fun(proxy, *args, **kwargs):
                bound = signature.bind(proxy, *args, **kwargs)
                (proxy, *args), kwargs = bound.args, bound.kwargs
                if fuzzy_input:
                    args = tf.nest.map_structure(lambda x: convert_to_fuzzy(x) if tf.is_tensor(x) else x, args)
                result = core_fun(proxy, *args, **kwargs)
                if not fuzzy_output:
                    result = tf.nest.map_structure(lambda x: x.values if isinstance(x, (FuzzyTensor, SparseFuzzyTensor)) else x, result)
                return result
        else:
            _fun = core_fun
        @wraps(core_fun)
        def proxy_fun(proxy, *args, **kwargs):
            assert isinstance(proxy, meta.Base.Proxy) and isinstance(proxy.META, meta)
            _in_compile = kwargs.pop('_IN_NEST_COMPILE', False)
            if (kwargs.get('NEST_CACHE', inspect._void) is not inspect._void) != (_in_compile and cache):
                raise ValueError
            if _in_compile and cache:
                kwargs = dict(kwargs)
                Nest.set_cache_hierarchy(proxy, kwargs.pop('NEST_CACHE'))
            elif kwargs.pop('NEST_CACHE', inspect._void) is not inspect._void:
                raise ValueError
            if not compile or _in_compile or tf.executing_eagerly():
                if serialize_variables and (args or kwargs):
                    variables = {_variable_id(v): v for v in proxy.nest[VARIABLE]}
                    args, kwargs = tf.nest.map_structure(partial(_fetch_variable, variables), (args, kwargs))
                with ExitStack() as stack:
                    for context in scope:
                        stack.enter_context(context(proxy))
                    result = _fun(proxy, *args, **kwargs)
                    if _in_compile and cache:
                        result = result, Nest.cache_hierarchy(proxy, withassign=True)
                    return result
            else:
                if cache:
                    kwargs['NEST_CACHE'] = Nest.cache_hierarchy(proxy)
                result = compiled_fun(proxy.META, proxy.nest, *args, **kwargs)
                if cache:
                    result, _cache = result
                    Nest.set_cache_hierarchy(proxy, _cache)
                return result
        compiled_fun = wraps(proxy_fun)(partial(proxy_fun, _IN_NEST_COMPILE=True))
        if cache:
            compiled_fun.__signature__ = compiled_signature
        compiled_fun = wraps(core_fun)(nest_function(compiled_fun, **compile_kwargs))
        @wraps(core_fun)
        def fun(self, *args, **kwargs):
            cls = type(self)
            assert isinstance(cls, meta)
            if cache:
                if kwargs.pop('NEST_CACHE', inspect._void) is not inspect._void:
                    raise ValueError
                kwargs['NEST_CACHE'] = Nest.cache_hierarchy(self)
            result = compiled_fun(cls, self.nest, *args, **kwargs)
            if cache:
                result, _cache = result
                Nest.set_cache_hierarchy(self, _cache)
            return result
        if not compile and not compile_kwargs.get('stateless', False):
            fun = _fun
        return staticmethod(core_fun), classmethod(compiled_fun), fun, proxy_fun
    @classmethod
    def _nested_method_decorator(meta, name, method, method_name):
        if isinstance(method, staticmethod):
            return staticmethod(method.__wrapped__)
        if isinstance(method, classmethod):
            @classmethod
            @wraps(method.__wrapped__)
            def method_(cls, *args, **kwargs):
                return getattr(Nest.super(name, cls, as_type=True), method_name)(*args, **kwargs)
        elif isinstance(method, property):
            def fget(self):
                fget = getattr(Nest.super(name, self, as_type=True), method_name).fget
                if fget is None:
                    raise AttributeError
                return fget(self)
            def fset(self, value):
                fset = getattr(Nest.super(name, self, as_type=True), method_name).fset
                if fset is None:
                    raise AttributeError
                fset(self, value)
            def fdel(self):
                fdel = getattr(Nest.super(name, self, as_type=True), method_name).fdel
                if fdel is None:
                    raise AttributeError
                fdel(self)
            if method.fget is not None:
                fget = wraps(method.fget)(fget)
            if method.fset is not None:
                fset = wraps(method.fset)(fset)
            if method.fdel is not None:
                fdel = wraps(method.fdel)(fdel)
            return property(fget, fset, fdel, doc=getattr(method, '__doc__', None))
        else:
            @wraps(method)
            def method_(self, *args, **kwargs):
                return getattr(Nest.super(name, self, as_type=True), method_name)(self, *args, **kwargs)
        return method_
    @classmethod
    def _init_decorator(meta, method):
        @wraps(method)
        def __init__(self, *args, **kwargs):
            _tls.in_init = getattr(_tls, 'in_init', 0) + 1
            try:
                args, kwargs = self._process_init_args(*args, **kwargs)
                method(self, *args, **kwargs)
                self._finalize_init()
            finally:
                _tls.in_init -= 1
        return __init__
    def __new__(meta, name, bases, attrs):
        attrs = dict(attrs)
        if not any(issubclass(base, meta.Base) for base in bases):
            bases = (meta.Base, *bases)
        mro = _c3_merge(base.mro() for base in bases)
        _nest_methods = next(
            (base._nest_methods for base in mro if '_nest_methods' in vars(base)),
            meta._nest_methods
        ) if '_nest_methods' not in attrs else attrs['_nest_methods']
        proxy_attrs = dict(
            __qualname__='.'.join([attrs['__qualname__'], 'Proxy']),
            __module__=attrs['__module__']
        )
        _ignore_signature = set()
        for method_name, compile_kwargs in _nest_methods.items():
            try:
                _method = method = attrs.pop(method_name)
                assert not any('_%s_%s' % (_, method_name) in attrs for _ in ('core', 'compiled')), method_name
            except KeyError:
                _cls = next((_ for _ in mro if method_name in vars(_)), None)
                if _cls is None:
                    continue
                _method = _cls.__dict__[method_name]
                if isinstance(_cls, NestedType):
                    assert isinstance(_method, (staticmethod, classmethod, type(None))) or all(
                        hasattr(_cls, '_%s_%s' % (_, method_name)) for _ in ('core', 'compiled')
                    ), method_name
                    continue
                assert not any(hasattr(_cls, '_%s_%s' % (_, method_name)) for _ in ('core', 'compiled')), method_name
                method = meta._nested_method_decorator(attrs['__qualname__'], _method, method_name)
                _ignore_signature.add(method_name)
            if _method is None:
                continue
            if isinstance(_method, property):
                fget, fset, fdel, doc = method.fget, method.fset, method.fdel, method.__doc__
                (   attrs['_core_' + method_name], 
                    attrs['_compiled_' + method_name], 
                    fget, proxy_fget
                ) = meta.nest_method(fget, method_name=method_name, **compile_kwargs)
                attrs[method_name] = property(fget, fset, fdel, doc=doc)
                proxy_attrs[method_name] = property(proxy_fget, doc=doc)
            elif isinstance(_method, staticmethod):
                attrs[method_name] = proxy_attrs[method_name] = method
            elif isinstance(_method, classmethod):
                attrs[method_name] = classmethod(_method.__wrapped__)
                proxy_attrs[method_name] = method
            else:
                (   attrs['_core_' + method_name], 
                    attrs['_compiled_' + method_name], 
                    attrs[method_name], proxy_attrs[method_name]
                ) = meta.nest_method(method, method_name=method_name, **compile_kwargs)
        if '__init__' in attrs:
            attrs['__init__'] = meta._init_decorator(attrs.pop('__init__'))
        for method_name, method in attrs.items():
            if (method_name not in _ignore_signature and (  
                isinstance(method, (staticmethod, classmethod, property)) 
                or (callable(method) and not isinstance(method, type))
            )):
                attrs[method_name] = signature_decorator(
                    method, cls=attrs['__qualname__'], register=_nest_class_register
                )
        ProxyBase = tuple(base.Proxy for base in bases if hasattr(base, 'Proxy'))
        if 'Proxy' in attrs:
            if not isinstance(attrs['Proxy'], type):
                raise TypeError
            if attrs['Proxy'].__bases__ != (object,):
                if attrs['Proxy'].__bases__[-len(ProxyBase):] != ProxyBase:
                    raise ValueError
                ProxyBase = (attrs['Proxy'],)
            else:
                proxy_attrs.update(
                    (attr, value) for attr, value in attrs.pop('Proxy').__dict__.items()
                    if not inspect.ismemberdescriptor(value) and attr not in ('__qualname__', '__module__')
                )
        attrs['Proxy'] = type(meta.Base.Proxy).__new__(type(meta.Base.Proxy), 'Proxy', ProxyBase, proxy_attrs)
        _state_annotations = {}
        for base in reversed(mro):
            _state_annotations.update(getattr(base, '__annotations__', {}))
        _state_annotations.update(attrs.get('__annotations__', {}))
        if isinstance(_state_annotations.get('__', ...), Mapping) and set(_state_annotations['__']) & set(_state_annotations):
            raise ValueError
        _state_annotations = {attr: sgn for attr, sgn in _state_annotations.items() if sgn is not inspect._void}
        attrs['_state_annotations'] = _state_annotations
        attrs['__annotations_default__'] = {
            _: attrs.pop(_) for _ in _state_annotations if _ in attrs and not descriptor(attrs)
        } | attrs.get('__annotations_default__', {})
        _state_defaults = {}
        for base in reversed(mro):
            _state_defaults.update(getattr(base, '__annotations_default__', {}))
        _state_defaults.update(attrs['__annotations_default__'])
        for attr in set(_state_defaults) - set(_state_annotations):
            _state_defaults.pop(attr, None)
        if _state_defaults.get('__') and set(_state_defaults['__']) & set(_state_defaults):
            raise ValueError
        attrs['_state_defaults'] = _state_defaults
        cls = super().__new__(meta, name, bases, attrs)
        if '__' in cls._state_annotations and not isinstance(getattr(cls, '__', {}), Mapping):
            raise TypeError
        cls.Proxy._META = ref(cls)
        _register_nest_class(cls)
        return cls
    from .typing import validate
    validate = classmethod(validate)
    def from_nest(cls, struct, *, validate=False):
        if not issubclass(struct[META], cls):
            raise TypeError
        return cls.spawn_from_nest(struct, validate=validate).reconstruct()
    def spawn_from_nest(cls, struct, *, validate=False):
        cache = cls._spawn_from_nest(struct, validate=validate)
        for _ in cache.values():
            object.__setattr__(_, '_CHILD', {})
        for i, child in cache.items():
            if i:
                cache[i[:-1]]._CHILD[i[-1]] = child
        return cache[()]
    def _fetch_proxy_from_node(cls, obj, ref, *, cache):
        assert isinstance(type(obj), NestedType) == isinstance(ref, Nest.NestRef)
        if isinstance(ref, Nest.NestRef):
            assert ref.id not in cache
            cache[ref.id] = proxy = obj.spawn
            return proxy
        return ref
    def _assert_identical_node(cls, x, y):
        assert type(x) is type(y), type(x) is type(y)
        if isinstance(x, Nest.Ref):
            try:
                tf.nest.flatten(tf.nest.map_structure(
                    cls._assert_identical_node, x._public_dict, y._public_dict
                ))
            except AssertionError:
                raise AssertionError((x, y))
            return
        if isinstance(x, Nest.Variable):
            assert (
                (x.value is y.value) and (x.trainable == y.trainable) 
                and (x.constraint is y.constraint) and (x.id == y.id)
            ), (x, y)
            return
        if hashable(x):
            assert x == y, (x, y)
            return
        assert x is y, (type(x), type(y))
    def spawn_from_state(cls, nest, state, *, validate=False):
        if validate:
            type(cls).validate(cls, nest, cls.nest_signature)
        cache = {}
        tf.nest.map_structure(
            partial(cls._fetch_proxy_from_node, cache=cache),
            state, nest[STATE]
        )
        proxy = cls._spawn_from_cache(nest, {(i,): val for i, val in cache.items()})
        object.__setattr__(proxy, '_CHILD', cache)
        if validate:
            symlinks = set(frozenset((i, *j)) for i, j in nest[SYMLINK].items())
            children = dict(proxy.children) | {(): proxy}
            assert all(len(set(id(children[i]) for i in group)) == 1 for group in symlinks)
            proxy_test = cls.spawn_from_nest(nest, validate=False)
            for i, child in cache.items():
                try:
                    tf.nest.flatten(tf.nest.map_structure(
                        cls._assert_identical_node, child.nest, proxy_test._CHILD[i].nest
                    ))
                except ValueError:
                    raise AssertionError((child.META, proxy_test._CHILD[i].META))
        return proxy
    def fetch_from_nest(cls, struct, *args):
        pred = struct
        child = struct
        for key in args:
            child = child[key]
            if isinstance(child, Nest.NestRef):
                child = pred[CHILD][child.id]
                pred = child
        return child
    def _compute_nest(cls, self):
        struct, cache, state = cls._precompute_nest(self)
        struct = cls._populate_variable(struct)
        cls._populate_symlink(struct, cache)
        struct = _sort_nest(struct)
        del cache[()]
        proxy = cls.spawn_from_state(struct, state, validate=True)
        object.__setattr__(self, '_nest', struct)
        object.__setattr__(self, '_proxy', proxy)
        object.__setattr__(self, '_children', cache)
        if isinstance(self, (keras.Layer, tf.Module)):
            variables = struct[VARIABLE]
            variable_ids = {_variable_id(v.value): i for i, v in enumerate(variables)}
            assert all(_variable_id(v) in variable_ids for v in self.variables)
        return struct
    def _precompute_nest(cls, self):
        struct = self._build_struct()
        state = cls._populate_state(self, struct)
        struct, cache = cls._populate_child(struct)
        struct[META] = Nest.ClassRef(cls)
        cache[()] = self
        return struct, cache, state
    def _populate_state(cls, self, struct):
        assert STATE not in struct and VARIABLE not in struct and CHILD not in struct and SYMLINK not in struct
        struct[STATE] = state = self._state
        return state
    def _populate_symlink(cls, struct, cache):
        assert SYMLINK not in struct and CHILD in struct and VARIABLE in struct and STATE in struct
        ids = defaultdict(list)
        for i, v in cache.items():
            ids[id(v)].append(i)
        groups = set(frozenset(refs) for refs in ids.values() if len(refs) > 1)
        if groups:
            for group in list(groups):
                sup = tree_supremum(group)
                if any(frozenset(g[:-len(sup) + r] for g in group) in groups for r in range(len(sup))):
                    groups.remove(group)
        struct[SYMLINK] = {i: tuple(sorted(group - {i})) for group in groups for i in group}
        for i, s in _descendants(struct):
            subgroups = (tuple(k[len(i):] for k in group if k[:len(i)] == i) for group in groups)
            subgroups = {frozenset(group) for group in subgroups if len(group) > 1}
            if subgroups:
                for group in list(subgroups):
                    sup = tree_supremum(group)
                    if any(frozenset(g[:-len(sup) + r] for g in group) in subgroups for r in range(len(sup))):
                        subgroups.remove(group)
            s[SYMLINK] = {i: tuple(sorted(group - {i})) for group in subgroups for i in group}
    def _populate_variable(cls, struct):
        assert VARIABLE not in struct and STATE in struct and CHILD in struct and SYMLINK not in struct
        variables_types = (tf.Variable, keras_backend.Variable, Nest.Variable)
        variables = OrderedDict()
        for v in tf.nest.flatten(struct):
            if isinstance(v, variables_types):
                _id = _variable_id(v)
                if _id not in variables:
                    variables[_id] = v
        variable_index = dict(map(reversed, enumerate(variables)))
        variables = list(variables.values())
        struct = tf.nest.map_structure(
            lambda v: (Nest.VariableRef(variable_index[_variable_id(v)]) if isinstance(v, variables_types) else v),
            struct
        )
        struct[VARIABLE] = list(map(Nest.Variable.deserialize, map(partial(Nest.Variable.serialize, internal=False), enumerate(variables))))
        return struct
    def _populate_child(cls, struct):
        assert CHILD not in struct and STATE in struct
        flat_struct = tf.nest.flatten(struct)
        child = [(i, v) for i, v in enumerate(flat_struct) if isinstance(type(v), NestedType)]
        cache = {}
        nest_child = {}
        for i, v in child:
            sub_nest, sub_cache, _ = type(v)._precompute_nest(v)
            nest_child[i] = sub_nest
            cache.update(((i, *j), v) for j, v in sub_cache.items())
        flat_struct = [
            Nest.ClassRef(v) if isinstance(v, type)
            else Nest.NestRef(i, type(v)) if isinstance(type(v), NestedType)
            else v for i, v in enumerate(flat_struct)
        ]
        struct = tf.nest.pack_sequence_as(struct, flat_struct)
        struct[CHILD] = nest_child
        return struct, cache
    def _spawn_from_nest(cls, struct, *, cache=None, validate=False):
        if validate:
            type(cls).validate(cls, struct, cls.nest_signature)
        cache = dict(cache) if cache is not None else {}
        if () in cache:
            assert all(i in cache for i, _ in _descendants(struct))
            return {}
        initial_cache = set(cache)
        child = struct[CHILD]
        variable = struct[VARIABLE]
        for i in sorted(child):
            s = child[i]
            if i not in cache:
                sub_variables = OrderedDict()
                for v in tf.nest.flatten(s):
                    if isinstance(v,  Nest.VariableRef):
                        if v.id not in sub_variables:
                            sub_variables[v.id] = variable[v.id]
                sub_variable_id = dict(map(reversed, enumerate(sub_variables)))
                s = tf.nest.map_structure(
                    lambda v: (
                        Nest.VariableRef(sub_variable_id[v.id]) 
                        if isinstance(v, Nest.VariableRef) else v
                    ), s
                ) | {VARIABLE: [v.reindex_nest_id(_i) for _i, v in enumerate(sub_variables.values())]}
                sub_cache = {j[1:]: val for j, val in cache.items() if j[0] == i}
                new_cache = s[META].cls._spawn_from_nest(s, cache=sub_cache, validate=validate)
                new_cache = {(i, *j): val for j, val in new_cache.items()}
                cache.update(new_cache)
                for j, val in new_cache.items():
                    if j in struct[SYMLINK]:
                        for k in struct[SYMLINK][j]:
                            cache.setdefault(k, val)
                            for u, _ in _descendants(_descendant(struct, j)):
                                cache.setdefault(k + u, cache[j + u])
        assert all(i in cache for i, _ in _descendants(struct))
        cache[()] = cls._spawn_from_cache(struct, cache)
        return {i: v for i, v in cache.items() if i not in initial_cache}
    def _spawn_from_cache(cls, nest, cache):
        struct = dict(nest)
        struct.pop(CHILD)
        struct.pop(SYMLINK)
        variable = struct[VARIABLE]
        struct = tf.nest.map_structure(
            lambda v: (
                v.cls if isinstance(v, Nest.ClassRef) 
                else cache[v.id,] if isinstance(v, Nest.NestRef) 
                else variable[v.id] if isinstance(v, Nest.VariableRef)
                else v
            ),
            struct
        )
        return cls._spawn_from_struct(struct, nest)

class Nested(metaclass=NestedType):
    _attributes = ...
    _ignore_attributes = frozenset((
        'nest', '_nest', 'child', '_child', 'children', '_children', 
        '_state', 'spawn', '_proxy',
        '_built', 'built', '_nest', '_child',
        'name', '_name', 'path', '_path'
    ))

def _populate_tensor_cache(proxy, cache=None):
    if cache is None:
        cache = {}
    if isinstance(proxy, Nest.StatelessVariable):
        return tf.identity(proxy.value)
    if isinstance(proxy, (Nest.Variable, keras_backend.Variable)):
        return proxy.value.value()
    if isinstance(proxy, tf.Variable):
        return proxy.value()
    if not isinstance(proxy, TensorModule.Proxy):
        if isinstance(proxy, NestedType.Base.Proxy):
            for child in proxy.child:
                _populate_tensor_cache(child, cache)
        return proxy
    _id = id(proxy)
    try:
        return cache[_id]
    except KeyError:
        cache[_id] = tensor = proxy.META._tensor_from_state(
            tf.nest.map_structure(
                partial(_populate_tensor_cache, cache=cache), 
                proxy._STATE
            ),
            Nest.cache(proxy)
        )
        return tensor

class TensorScope:
    class _TLS(threading.local):
        def __init__(self):
            self.tensor_cache = dict()
            self.queue = list()
    _tls = _TLS()
    def __init__(self, proxy, /):
        self._proxy = proxy
    @classmethod
    def _fetch_value(cls, value):
        if not isinstance(value, TensorModule.Proxy):
            return value
        _tls = cls._tls
        if not _tls.queue:
            return value
        tensor_scope = _tls.tensor_cache
        _id = id(value)
        for scope in _tls.queue:
            try:
                return tensor_scope[id(scope)][_id]
            except KeyError:
                continue
        raise AttributeError(
            'tensor attribute not supported '
            'by active tensor scopes'
        )
    @classmethod
    def fetch(cls, /, value):
        if not cls._tls.queue:
            return value
        return tf.nest.map_structure(cls._fetch_value, value)
    def __enter__(self):
        cls = type(self)
        _tls = cls._tls
        tensor_cache, queue = _tls.tensor_cache, _tls.queue
        proxy = self._proxy
        if id(self) in tensor_cache:
            raise RuntimeError
        tensor_cache[id(self)] = cache = (
            dict(tensor_cache[id(queue[-1])]) if queue
            else dict()
        )
        tensor = _populate_tensor_cache(proxy, cache)
        queue.append(self)
        return tensor
    def __exit__(self, exc_type=None, exc_value=None, traceback=None):
        cls = type(self)
        _tls = cls._tls
        if not _tls.queue or _tls.queue.pop() is not self:
            raise RuntimeError
        del _tls.tensor_cache[id(self)]

TensorModule = None

class TensorModuleType(NestedType):
    @classmethod
    def _tensor_method_decorator(meta, method, method_name):
        if isinstance(method, property):
            @property
            @wraps(method.fget)
            def fun(self):
                return getattr(self.tensor, method_name)
        elif isinstance(method, (classmethod, staticmethod)):
            @wraps(method.__wrapped__)
            def fun(self, *args, **kwargs):
                return getattr(self._type, method_name)(*args, **kwargs)
            singature = inspect.signature(method.__wrapped__)
            fun.__signature__ = signature.replace(parameters=[
                inspect.Parameter(name='self', kind=inspect.Parameter.POSITIONAL_ONLY),
                *list(signature.parameters.values())[1:]
            ])
        else:
            @wraps(method)
            def fun(self, *args, **kwargs):
                return getattr(self.tensor, method_name)(*args, **kwargs)
        return fun
    def __new__(meta, name, bases, attrs):
        if TensorModule is not None and not any(issubclass(base, TensorModule) for base in bases):
            bases = (TensorModule, *bases)
        mro = _c3_merge(base.mro() for base in bases)
        nest_methods = next(
            (base._nest_methods for base in mro if '_nest_methods' in vars(base)), 
            meta._nest_methods
        ) if '_nest_methods' not in attrs else attrs['_nest_methods']
        tensor_type = next((base.type for base in mro if 'type' in vars(base)), None)
        if 'type' in attrs:
            if tensor_type and not attrs['type']:
                raise TypeError
            tensor_type = attrs['type']
        tensor_methods = [
            method_name for method_name, config in nest_methods.items()
            if config.get('tensor_method', False)
        ]
        if any(nest_methods[_].get('compile') for _ in tensor_methods):
            raise ValueError
        for config in (nest_methods[_] for _ in tensor_methods):
            config.setdefault('compile', False)
        if tensor_type is None and tensor_methods:
            raise ValueError
        for method_name in tensor_methods:
            method = next(filter(None.__ne__, (_.__dict__.get(method_name) for _ in tensor_type.mro())))
            attrs[method_name] = meta._tensor_method_decorator(method, method_name)
        return super().__new__(meta, name, bases, attrs)

class TensorModule(Nested, metaclass=TensorModuleType):
    type = None
    @classmethod
    def _tensor_from_state(cls, state, cache):
        raise NotImplementedError
    @classmethod
    def tensor_from_nest(cls, nest):
        return cls.spawn_from_nest(nest).tensor
    @property
    def tensor(self):
        return self.spawn.tensor
    class Proxy(Nested.Proxy):
        @property
        def tensor(self):
            _tls = TensorScope._tls
            tensor_cache = _tls.tensor_cache
            for scope in reversed(_tls.queue):
                cache = tensor_cache[id(scope)]
                try:
                    return cache[id(self)]
                except KeyError:
                    continue
            return _populate_tensor_cache(self)

class NESTED(INSTANCE):
    __meta_base__ = Nested
    def __init__(self, *args, meta=None, **kwargs):
        if isinstance(meta, str):
            meta = _nest_class_register[meta]
        super().__init__(*args, meta=meta, **kwargs)

class TENSOR_MODULE(NESTED):
    __meta_base__ = TensorModule

from . import typing as _temp_typing
for _ in ('NestedType', 'Nested', 'Nest', 'META', 'VARIABLE', 'NESTED'):
    setattr(_temp_typing, _, globals()[_])
del _temp_typing, _

from . import nest_process as _temp_nest_process
for _ in ('NestedType', 'Nested', 'Nest', 'META', 'STATE', 'VARIABLE', 'CHILD', 'SYMLINK'):
    setattr(_temp_nest_process, _, globals()[_])
del _temp_nest_process, _


