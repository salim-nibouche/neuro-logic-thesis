
import types, pickle
from weakref import ref

from .._small_functions_ import descriptor
from multiprocessing.reduction import ForkingPickler, register as _forkingpickler_register_
from multiprocessing.context import get_spawning_popen
from multiprocessing import util

from .globals import _MANAGER_REGISTER_, _REMOTE_MANAGER_REGISTER_, _SPAWNING_CACHE_
from .signature import _WRPS_ASSIGN_, _WRPS_UPDATE_, _ALLOWED_MAGIC_, ProxySignature
from .proxyclass import BaseProxy, BaseProxyInterface, BaseProxyMeta, Temp, TempProxy
from .default import _PROXY_DEFAULT_SIGNATURE_

class ProxyManagerAttribute:
    def __init__(attr, manager):
        attr._r = ref(manager)
    def __get__(attr, self, cls=None):
        return attr._r()

class ProxyCallMethod:
    def __init__(self):
        self.__name__ = '_callmethod'
    def __call__(mthd, self, name, *args):
        #d3! ('_execute', {name!r}, {self._id!r}, {args!r})
        manager = self._manager
        if manager is None:
            return
        return manager._execute(name, self, *args)
    def __get__(mthd, self, cls=None):
        return types.MethodType(mthd, (cls if self is None else self))

class ProxyMethod(ProxyCallMethod):
    def __init__(mthd, name, wrps=(), wrapped=None):
        mthd._name = name
        for info, value in wrps:
            if info in _WRPS_ASSIGN_:
                setattr(mthd, info, value)
            elif info in _WRPS_UPDATE_:
                getattr(mthd, info).update(value)
        mthd.__wrapped__ = wrapped
    def __call__(mthd, self, *args, **kwargs):
        return super().__call__(self, 'callmethod', mthd._name, args, kwargs)

class ProxyAttribute:
    def __init__(attr, name, info, wrps=None):
        attr.__doc__ = wrps
        attr.__name__ = name
        attr._get, attr._set, attr._del = info
    def __get__(attr, self, cls=None):
        if self is None:
            return attr
        if attr._get:
            return self._callmethod('callmethod', '__getattr__', (attr.__name__,), {})
        else:
            raise AttributeError('cannot read attribute %r on %r instance' % (attr.__name__, cls))
    def __set__(attr, self, value):
        if attr._set:
            self._callmethod('callmethod', '__setattr__', (attr.__name__, value), {})
        else:
            raise AttributeError('cannot write attribute %r on %r instance' % (attr.__name__, self.__class__))
    def __delete__(attr, self):
        if attr._del:
            self._callmethod('callmethod', '__delattr__', (attr.__name__,), {})
        else:
            raise AttributeError('cannot delete attribute %r on %r instance' % (attr.__name__, self.__class__))

class ProxyType(BaseProxy, type):
    def __new__(meta, sgn, manager):
        if sgn is Temp:
            sgn = ProxySignature(sgn, mthd={name:True for name in _ALLOWED_MAGIC_})
        elif isinstance(sgn, (str, type)) and sgn in _PROXY_DEFAULT_SIGNATURE_:
            sgn = _PROXY_DEFAULT_SIGNATURE_[sgn]
        elif not isinstance(sgn, ProxySignature):
            sgn = ProxySignature.inspect(sgn)
        elif isinstance(sgn.id, str) and sgn.id in _PROXY_DEFAULT_SIGNATURE_ and sgn != _PROXY_DEFAULT_SIGNATURE_[sgn.id]:
            raise KeyError
        if sgn.id in manager:
            if isinstance(sgn.id, type):
                return manager._get_class(sgn.id)
            else:
                raise KeyError
        try:
            ForkingPickler.dumps(sgn)
        except BaseException as e:
            #d3! While creating Proxy({sgn.id}):
            #d3! {e}
            raise pickle.PickleError
        if sgn.id is object:
            name = "Proxy_object"
            bases = (BaseProxy,)
        elif sgn.id is type:
            name = "Proxy_type"
            bases = (BaseProxyMeta,)
        elif sgn.id is Temp:
            name = "TempProxy"
            bases = (TempProxy,)
        elif isinstance(sgn.id, type):
            name = "Proxy_" + sgn.id.__name__
            bases = tuple(meta.__new__(meta, base, manager) for base in sgn.id.__bases__)
        else:
            name = "InterfaceProxy_"+str(sgn.id)
            bases = (BaseProxyInterface,)
        __dict__ = {
            '__qualname__': "Manager_%s.%s" % (manager._qualname, name),
            '_sgn': sgn,
            '_id': sgn.id,
            '_manager': ProxyManagerAttribute(manager),
            '__proxyclass__': sgn.id if isinstance(sgn.id, type) else None,
            '__doc__': sgn.id.__doc__ if isinstance(sgn.id, type) else None,
            '__module__': meta.__module__,
            '_callmethod': ProxyCallMethod(),
        }
        __dict__.update(
            (
                name, 
                (
                    sgn.mthd[name] 
                    if callable(sgn.mthd[name]) 
                    else ProxyMethod(
                        name, 
                        sgn.wrps.get(name, ()),
                        wrapped=(
                            getattr(sgn.id, name, None) 
                            if isinstance(sgn.id, type) 
                            else None
                        )
                    )
                )
            )
            for name in sgn.cls_mthd
        )
        __dict__.update(
            (
                name, 
                (
                    sgn.attr[name] 
                    if descriptor(sgn.attr[name]) 
                    else ProxyAttribute(
                        name, 
                        sgn.attr[name], 
                        sgn.wrps.get(name, ())
                    )
                )
            )
            for name in sgn.cls_attr
        )
        cls = type.__new__(meta, name, bases, __dict__)
        manager._set_class(sgn.id, cls)
        return cls
    def __init__(cls, sgn, manager):
        pass
    def __call__(cls, *args, **kwargs):
        if issubclass(cls, BaseProxyInterface):
            assert len(args) == 1 and not kwargs
            return cls.__from_instance__(*args)
        else:
            return cls._callmethod('new', args, kwargs)
    def __from_instance__(cls, obj):
        if isinstance(obj, BaseProxy):
            return cls.__new__(cls, obj._id, obj._rigid, obj._returns, obj)
        return cls._callmethod('register', obj)
    def __reduce_ex__(cls, protocol=None):
        #d3! {cls!r}.__reduce_ex__({protocol})
        id, manager = cls._sgn.id if isinstance(cls._sgn.id, type) else cls._sgn, cls._manager
        if manager is None:
            raise AttributeError
        if get_spawning_popen() is not None:
            #d3!     sending reducer __from_state_spawning__({id!r}, {manager!r})
            return ProxyType.__from_state_spawning__, (id, manager)
        elif getattr(manager._tls, 'pipe_status', None) is not None:
            #d3!     sending reducer __from_state_id__({id!r}, {manager._id!r})
            return ProxyType.__from_state_id__, (id, manager._id)
        else:
            #d3!     sending reducer __from_state__({id!r}, {manager._id!r})
            return ProxyType.__from_state__, (id, manager)
    @classmethod
    def __from_state_id__(meta, sgn, id):
        #d3! {meta!r}.__from_state_id__({sgn!r}, {id!r})
        try:
            manager = _REMOTE_MANAGER_REGISTER_[id]
        except KeyError:
            manager = _MANAGER_REGISTER_[id]
        return manager[sgn]
    @classmethod
    def __from_state__(meta, sgn, manager):
        #d3! {meta!r}.__from_state__({sgn!r}, {manager!r})
        return manager[sgn]
    @classmethod
    def __from_state_spawning__(meta, sgn, manager):
        #d3! {meta!r}.__from_state_spawning__({sgn!r}, {manager!r})
        if not _SPAWNING_CACHE_['new_managers']:
            _SPAWNING_CACHE_['managers'].clear()
            _SPAWNING_CACHE_['new_managers'] = True
        _SPAWNING_CACHE_['managers'][id(manager)] = manager
        return manager[sgn]

_forkingpickler_register_(ProxyType, ProxyType.__reduce_ex__)
