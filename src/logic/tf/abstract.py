
import tensorflow as tf, pandas as pd, numpy as np, builtins, threading, itertools, typing, weakref

from functools import wraps
from multiprocessing.util import ForkAwareThreadLock as ForkAwareLock, ForkAwareLocal
from collections import OrderedDict
from types import SimpleNamespace

from .util import _field_repr, _eager_method, Counter, IdRegister, Mapping


#
# Here we patch `_create_object_from_type_and_dict` from `tensorflow.python.framework.extension_type`
# in order to force the initialization when implemented.
#
import tensorflow.python.framework.extension_type as extension_type_module
_create_object_from_type_and_dict_old_ = extension_type_module._create_object_from_type_and_dict
def _create_object_from_type_and_dict(cls, obj_dict):
    value = _create_object_from_type_and_dict_old_(cls, obj_dict)
    if hasattr(cls, '__initialize__'):
        value.__initialize__()
    return value
extension_type_module._create_object_from_type_and_dict = _create_object_from_type_and_dict

class LocalDeque(ForkAwareLocal):
    def __init__(self):
        self._queue = OrderedDict()
    def __get__(self, obj, objtype=None):
        return self._queue

class NoDeclaredScope(Exception):
    pass

def _import_ncpu():
    from .config import ncpu
    return ncpu

class LogicalScope:
    _queue = LocalDeque()
    _default = dict(ncpu=_import_ncpu)
    _count = itertools.count()
    _lock = ForkAwareLock()
    def __init__(self, **kwargs):
        cls = type(self)
        if any(attr.startswith('_') for attr in kwargs):
            raise ValueError
        kwargs.update([(attr, val()) for attr, val in cls._default.items() if attr not in kwargs])
        for attr, val in kwargs.items():
            setattr(self, attr, val)
        self._id = next(cls._count)
    @property
    def _dict(self):
        return {
            attr: val for attr, val in self.__dict__.items() 
            if isinstance(attr, str) and not attr.startswith('_')
        }
    def __call__(self, **kwargs):
        return type(self).spawn_from_nest(self.nest | kwargs)
    @property
    def nest(self):
        return self._dict | dict(meta=type(self).__qualname__, _rng=getattr(self, '_rng', None))
    @classmethod
    def spawn_from_nest(cls, nest):
        nest = dict(nest)
        assert nest.pop('meta') == cls.__qualname__
        _rng = nest.pop('_rng', None)
        self = cls(**nest)
        if _rng is not None:
            self._rng = _rng.split(count=1)[0]
        return self
    def __enter__(self):
        cls = type(self)
        with cls._lock:
            id = self._id
            queue = cls._queue
            if id in queue:
                raise RuntimeError('LogicalScope is not recursive.')
            queue[id] = self
        return self
    def __exit__(self, exc_type, exc_value, traceback):
        cls = type(self)
        with cls._lock:
            del cls._queue[self._id]
    @classmethod
    def clear(cls):
        cls._queue.clear()
    @classmethod
    def current_scope(cls):
        try:
            return next(reversed(cls._queue.values()))
        except StopIteration:
            raise NoDeclaredScope from None
    @property
    def rng(self):
        try:
            return self._rng
        except AttributeError:
            self._rng = rng = tf.random.Generator.from_non_deterministic_state(alg='philox')
            return rng
    @rng.setter
    def rng(self, value):
        if not isinstance(value, tf.random.Generator):
            raise TypeError
        self._rng = value
    def seed(self, value):
        if value is not None:
            self.rng.reset_from_seed(value)
        else:
            try:
                del self._rng
            except AttributeError:
                pass
    seed = property(None, seed)

current_scope = LogicalScope.current_scope

def current_ncpu():
    try:
        return current_scope().ncpu
    except NoDeclaredScope:
        return LogicalScope._default['ncpu']()

def current_logic():
    try:
        return current_scope().logic
    except NoDeclaredScope:
        return LogicalScope._default['logic']()

def current_domain():
    try:
        return current_scope().domain
    except NoDeclaredScope:
        return LogicalScope._default['domain']()

def current_normalization(method):
    try:
        return current_scope().normalization[method]
    except NoDeclaredScope:
        return LogicalScope._default['normalization']()[method]

def current_rng():
    try:
        return current_scope().rng
    except NoDeclaredScope:
        return tf.random.get_global_generator()

def _register_scope(attr, default=None):
    if default is not None:
        LogicalScope._default[attr] = default
    @property
    def scope(self):
        try:
            kwargs = current_scope()._dict
        except NoDeclaredScope:
            kwargs = dict()
        kwargs[attr] = self
        return LogicalScope(**kwargs)
    return scope

class LogicalType(type(tf.experimental.ExtensionType)):
    def __new__(meta, name, bases, namespace):
        if not any(issubclass(base, tf.experimental.ExtensionType) for base in bases):
            bases = (*bases, tf.experimental.ExtensionType)
        try:
            __raw_init__ = namespace.pop('__init__')
        except KeyError:
            try:
                __raw_init__ = next(base.__raw_init__ for base in bases if isinstance(base, LogicalType))
            except StopIteration:
                __raw_init__ = None
                namespace['__raw_init__'] = staticmethod(None)
        else:
            if not callable(__raw_init__):
                raise TypeError
            namespace['__raw_init__'] = __raw_init__
        if __raw_init__ is not None:
            namespace['__init__'] = __raw_init__
        return super().__new__(meta, name, bases, namespace)

class LogicalTensor(metaclass=LogicalType):
    @classmethod
    def _as_logical_tensor(cls, x):
        if not isinstance(x, cls):
            raise TypeError
        return x

class CachedExtensionType(LogicalType):
    def __new__(meta, name, bases, namespace):
        if not any(issubclass(base, meta.Base) for base in bases):
            bases = (*bases, meta.Base)
        if not any(hasattr(base, '_id_type') for base in bases) and '_id_type' not in namespace:
            namespace['_id_type'] = ...
        if '_id_type' in namespace and not isinstance(namespace['_id_type'], staticmethod):
            namespace['_id_type'] = staticmethod(namespace['_id_type'])
        try:
            _id_type = namespace['_id_type'].__wrapped__
        except KeyError:
            _id_type = next(reversed([getattr(base, '_id_type') for base in bases]))
        if (
            _id_type is not None 
        and '_register' not in namespace
        and not any(hasattr(base, '_register') for base in bases) 
        ):
            namespace['_register'] = IdRegister()
        if '_register' in namespace and not isinstance(namespace['_register'], staticmethod):
            namespace['_register'] = staticmethod(namespace['_register'])
        return super().__new__(meta, name, bases, namespace)
    class Base(LogicalTensor):
        id: typing.Union[tf.Tensor, None]
        _id_type = staticmethod(...)
        def __initialize__(self):
            if tf.executing_eagerly():
                cls= type(self)
                id = self.id
                if id is None:
                    return
                id = id.numpy()
                id_type = type(id) if cls._id_type is ... else cls._id_type
                if not(id is None if id_type is None else isinstance(id, id_type)):
                    raise TypeError
                counter = cls._register[id]['_counter']
                counter.increment()
                weakref.finalize(self, cls._finalize, id, counter)
        def __init__(self, /, id=None, **attributes):
            cls = type(self)
            id_type = type(id) if cls._id_type is ... else cls._id_type
            if not(id is None if id_type is None else isinstance(id, id_type)):
                raise TypeError
            if isinstance(id, (int, np.integer)):
                self.id = tf.constant(id, dtype='int64')
            elif id is None:
                self.id = None
            else:
                raise NotImplementedError
            for attr, val in attributes.items():
                setattr(self, attr, val)
            self.__initialize__()
        def __repr__(self):
            return '%s(id=%s)' % (type(self).__name__, _field_repr(self.id))
        @classmethod
        @_eager_method
        def from_id(cls, id):
            if id is None:
                raise ValueError
            cache = cls._register[id]
            _cls = cache['_type']
            assert issubclass(_cls, cls)
            attributes = _cls._attributes_from_cache(cache)
            return _cls(id, **attributes)
        @classmethod
        @_eager_method
        def _id_from_py(cls, *args, **kwargs):
            pass
        @classmethod
        @_eager_method
        def from_py(cls, *args, **kwargs):
            id = cls._id_from_py(*args, **kwargs)
            if id is not None:
                return cls.from_id(id)
            cache = Mapping(cls._cache_from_py(*args, **kwargs) | dict(_type=cls))
            attributes = cls._attributes_from_cache(cache)
            return cls(cls._register.register(cache), **attributes)
        @classmethod
        @_eager_method
        def _finalize(cls, id, counter):
            count = counter.decrement()
            if count < 0:
                raise RuntimeError
            if count == 0:
                del cls._register[id]
        @classmethod
        def _attributes_from_cache(cls, cache):
            return dict()
        @classmethod
        def _cache_from_py(cls, *args, **kwargs):
            return dict(_counter=Counter(), _ref=[args, kwargs])

_api_transform = {}







