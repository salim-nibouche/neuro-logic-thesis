#
# Reimplementation of and Additions to CPython 3.12 (https://github.com/python/cpython/blob/3.12/Lib/multiprocessing/managers.py)
# Copyright (c) 2006-2008, R Oudkerk
# Licensed to PSF under a Contributor Agreement.
# Copyright (c) 2001-2023 Python Software Foundation; All Rights Reserved
# Licensed under the PSF License Version 2 (see LICENSE-PSF).
#
# Modifications and Additions Copyright (c) 2026 Salim Nibouche
# Licensed under the MIT License
#
# Summary of changes:
# -------------------
# This file is based on `3.12/Lib/multiprocessing/managers.py`:
# - Imports:
#    - `signal`, `rocessError`, `RemoteError`, `State`, `format_exc`, `listener_client`, 
#      `connection`, `util`, `Token` were imported as is.
#    - `SyncManager` is imported as `_SyncManager` ; `Server` as `_Server`.
#   The use of the imports above, and more generally the use of `multiprocessing.connection`,
#   is mostly done the same way as in `3.12/Lib/multiprocessing/managers.py`.
# - The structure of the code of `3.12/Lib/multiprocessing/managers.py` was kept: main classes (Server, Manager),
#   as well as their methods. Much of their code has been copied and adapted.
# - The additional features, methods, and functionalities involve the use of `Proxy` objects,
#   a replacement of `multiprocessing.managers.Proxy`, 
#   implemented in the files `./proxyclass.py` and `./proxymetaclass.py`.
#   - Mainly, the `ProxyType` metaclass allows to create `Proxy` types encapsulating classes, 
#     assuming a valid signature is provided.
#   - Mainly, `Manager` instances allow to send/receive `Proxy` instances through pipes, accross processes:
#     and allow "from a distance" to call methods, create proxy instances, etc.
#



import sys, threading, types, pickle, warnings, traceback, gc, socket
from functools import wraps, partial
from io import BytesIO

from multiprocessing.managers import (
    SyncManager as _SyncManager, Server as _Server, signal,
    ProcessError, RemoteError, State, format_exc, 
    listener_client, connection, util, Token
)
from multiprocessing.context import get_spawning_popen
from multiprocessing.process import current_process, AuthenticationString
from multiprocessing.reduction import ForkingPickler
from multiprocessing.connection import SocketListener
from .._multiprocessing_.context import get_context, BaseContext
from ..idmanager import IdRegister
from ..resource import resource_tid, resource_id, time_ns
from ..identifier import encode as identifier_encode

from .globals import _MANAGER_REGISTER_, _REMOTE_MANAGER_REGISTER_, _CLASS_REGISTER_
from .default import _PROXY_DEFAULT_INTERFACE_, _PROXY_DEFAULT_SIGNATURE_, _PROXY_BUILTIN_CLASS_, _PROXY_BUILTIN_METHOD_, _PROXY_BUILTIN_TUPLE_METHOD_, _PROXY_CONTEXT_CLASS_, _RIGID_CLASS_
from .signature import ProxySignature
from .proxyclass import BaseProxy, ShallowProxy, BaseProxyInterface, BaseProxyMeta, TempProxy, Temp, LazyScope
from .proxymetaclass import ProxyType

def debug_info():
    s = ''.join('\tid=%s\t%s\n' % tuple(map(repr, item)) for item in _MANAGER_REGISTER_.items())
    s += '\t~~~\n'
    s += ''.join('\tid=%s\t%s\n' % tuple(map(repr, item)) for item in _REMOTE_MANAGER_REGISTER_.items())
    print(s)

class RemoteKeyError(KeyError):
    def __init__(self, arg):
        self._remote_msg = arg
    def __str__(self):
        return self._remote_msg

def convert_to_error(kind, result):
    if kind == '#ERROR':
        cls, msg, tr = result
        if not (isinstance(msg, str) and isinstance(tr, str)):
            raise TypeError
        if issubclass(cls, KeyError):
            return RemoteKeyError('%s: %s\nRemoteTraceback:\n%s' % (cls.__name__, msg, tr))
        return cls('%s: %s\nRemoteTraceback:\n%s' % (cls.__name__, msg, tr))
    elif kind in ('#TRACEBACK', '#UNSERIALIZABLE'):
        if not isinstance(result, str):
            raise TypeError
        if kind == '#UNSERIALIZABLE':
            return RemoteError('Unserializable message: %s\n' % result)
        else:
            return RemoteError(result)
    else:
        return ValueError('Unrecognized message type {!r}'.format(kind))

class ProxyError(Exception):
    def __init__(self, e):
        self._error = e

def _read_request(request):
    request = BytesIO(request)
    while True:
        try:
            yield True, pickle.load(request)
        except EOFError:
            break
        except Exception as e:
            yield False, (type(e), str(e), format_exc())

class ManagerProxyClass:
    def __init__(self, name, cls):
        self.__name__ = name
        self.__doc__ = getattr(cls, '__doc__', None)
        self._cls = cls
    def __call__(self, manager, *args, **kwargs):
        return manager[self._cls](*args, **kwargs)
    def __get__(self, manager, manager_cls):
        if manager is None:
            return self
        return types.MethodType(self, manager)

class ManagerProxyMethod:
    def __init__(self, name, func):
        self.__name__ = name
        self.__doc__ = getattr(func, '__doc__', None)
        self._func = func
    def __call__(self, manager, *args, **kwargs):
        return manager.call(self._func, *args, **kwargs)
    def __get__(self, manager, manager_cls):
        if manager is None:
            return self
        return types.MethodType(self, manager)

class ManagerProxyTupleMethod:
    def __init__(self, name, func):
        self.__name__ = name
        self.__doc__ = getattr(func, '__doc__', None)
        self._func = func
    def __call__(self, manager, *args, **kwargs):
        return manager.call_tuple(self._func, *args, **kwargs)
    def __get__(self, manager, manager_cls):
        if manager is None:
            return self
        return types.MethodType(self, manager)

class ManagerProxyContextClass:
    def __init__(self, name):
        self.__name__ = name
    def __call__(self, manager, *args, **kwargs):
        return manager.call(getattr(manager._ctx, self.__name__), *args, **kwargs)
    def __get__(self, manager, manager_cls):
        if manager is None:
            return self
        return types.MethodType(self, manager)

class BaseManager:
    
    public = {
        'callmethod' : (True,True), 'new' : (True,True), 
        'register' : (True,True), 'registerinterface' : (False,False), 
        'update' : (False,True), 'self' : (True,True), 
        'newref' : (False,True), 'delref' : (False,True), 
        'call' : (True,False), 'call_tuple' : (True,False), 
        'run' : (False,False), 'run_async': (False,False), 'run_daemon': (False, False),
        'exec' : (False,False), 'eval' : (True,False), 
        'lazyexec' : (False,False), 'lazyeval' : (True,False),
        'import_as' : (True,False), 'from_import' : (True,False),
        'debug_info' : (True,False), 'number_of_objects' : (True,False), 'none': (True, False)
    }
    
    def __init__(self, id=None):
        self._id = resource_tid() if id is None else id
        self.__remote__ = self.__remoteclass__(self)
        assert self._id not in _MANAGER_REGISTER_
        _MANAGER_REGISTER_[self._id] = self
    
    def __getitem__(self, item):
        return self.__remote__[item]
    
    def __call__(self, *args, **kwargs):
        return self.__remote__(*args, **kwargs)
    
    def __reduce_ex__(self, protocol):
        raise pickle.PickleError
    
    class __remoteclass__:
        
        _attr=('_id', '_qualname')
        
        def _finalize_new(self):
            self._tls = threading.local()
            self._mutex = threading.RLock()
            self._finalizer = util.Finalize(
                self, type(self)._finalize,
                args=(self._id,),
                exitpriority=-1
            )
        
        def __new__(cls, other):
            id = other._id
            try:
                self = _REMOTE_MANAGER_REGISTER_[id]
                assert isinstance(self, cls)
                return self
            except KeyError:
                pass
            self = object.__new__(cls)
            for key in cls._attr:
                if key != '_qualname':
                    setattr(self, key, getattr(other, key))
            if '_qualname' in cls._attr:
                try:
                    self._qualname = other._qualname
                except AttributeError:
                    self._qualname = identifier_encode(self._id)
            self._finalize_new()
            util.register_after_fork(self, cls._finalize_new)
            _REMOTE_MANAGER_REGISTER_[id] = self
            return self
        
        @classmethod
        def _finalize(cls, id):
            for key in [(_id, cls_id) for _id, cls_id in _CLASS_REGISTER_ if _id == id]:
                _CLASS_REGISTER_.pop(key, None)
        
        def __reduce_ex__(self, protocol):
            raise pickle.PickleError
        
        def is_local(self):
            return self._id in _MANAGER_REGISTER_
        
        @property
        def __self__(self):
            try:
                return _MANAGER_REGISTER_[self._id]
            except KeyError:
                raise AttributeError
        
        def _remote_execute(self, name, *args):
            raise NotImplementedError
        
        def _execute(self, *args):
            if (
                not (is_local := self.is_local()) 
            and (operation_queue := self._tls.__dict__.get('_operation_queue')) is not None
            ):
                ProxyTemp = self[Temp]
                temp = ProxyTemp.__new__(ProxyTemp, args)
                operation_queue.append(temp)
                return temp
            execute = self.__self__._execute if is_local else self._remote_execute
            return execute(*args)
        
        def __getitem__(self, item):
            if isinstance(item, tuple):
                if len(item) == 1:
                    return self[item[0]]
                return self[ProxySignature(*item)]
            if isinstance(item, ProxySignature):
                if not isinstance(item.id, str):
                    return self[item.id]
                with self._mutex:
                    try:
                        return self._get_class(item.id)
                    except KeyError:
                        pass
                    if not self.is_local():
                        self._remote_execute('registerinterface', item)
                    return ProxyType(item, self)
            if isinstance(item, type):
                try:
                    return self._get_class(item)
                except KeyError:
                    pass
                with self._mutex:
                    try:
                        return self._get_class(item)
                    except KeyError:
                        pass
                    try:
                        return ProxyType(item, self)
                    except pickle.PickleError:
                        #d2! Attempting to default to a proxy interface
                        pass
                    for test, name in _PROXY_DEFAULT_INTERFACE_:
                        if test(item):
                            cls = self[_PROXY_DEFAULT_SIGNATURE_[name]]
                            self._set_class(item, cls)
                            #d2! Default proxy interface {name!r} assigned to {item}
                            return cls
                raise NotImplementedError(str(item))
            if isinstance(item, str):
                try:
                    return self[_PROXY_DEFAULT_SIGNATURE_[item]]
                except KeyError:
                    return self._get_class(item)
            raise TypeError(repr(item))

        def __call__(self, *args, **kwargs):
            indices = [i for i,arg in enumerate(args) if arg is ...]
            if not indices or indices[0] == 0:
                assert len(args) == 1 and not kwargs
                obj, = args
                return self[obj.__class__]._callmethod('register', obj)
            if len(indices) == 1:
                i, = indices
                return self[args[:i]](*args[i+1:], **kwargs)
            if len(indices) == 2:
                i, j = indices
                interface, cls = self[args[:i]], self[args[i+1:j]]
                assert isinstance(interface._id, str) and isinstance(cls._id, type)
                return interface(cls(*args[j+1:], **kwargs))
            raise ValueError
        
        def __contains__(self, id):
            assert isinstance(id, (type, str))
            return (self._id, id) in _CLASS_REGISTER_
        
        def _get_class(self, id):
            assert isinstance(id, (type, str))
            return _CLASS_REGISTER_[self._id, id]
        
        def _set_class(self, id, cls):
            assert isinstance(id, (type, str))
            if (self._id, id) in _CLASS_REGISTER_:
                raise KeyError
            _CLASS_REGISTER_[self._id, id] = cls
        
        for name, cls in _PROXY_BUILTIN_CLASS_.items():
            locals()[name] = ManagerProxyClass(name, cls)
        for name, f in _PROXY_BUILTIN_METHOD_.items():
            locals()[name] = ManagerProxyMethod(name, f)
        for name, f in _PROXY_BUILTIN_TUPLE_METHOD_.items():
            locals()[name] = ManagerProxyTupleMethod(name, f)
        for name in _PROXY_CONTEXT_CLASS_:
            locals()[name] = ManagerProxyContextClass(name)
        del name, f, cls
        
        def exec(self, exec=None, eval=None, **kwargs):
            return self._execute('exec' if eval is None else 'eval', (exec,eval), kwargs)
        
        def call(self, func, *args, **kwargs):
            return self._execute('call', func, args, kwargs)
        
        def call_tuple(self, func, *args, **kwargs):
            return self._execute('call_tuple', func, args, kwargs)
        
        def import_as(self, name):
            return self._execute('import_as', name)
        
        def from_import(self, name, *args):
            return self._execute('from_import', name, args)
        
        def run(self, func, *args, **kwargs):
            return self._execute('run', func, args, kwargs)
        
        def run_async(self, func, *args, **kwargs):
            return self._execute('run_async', func, args, kwargs)
        
        def run_daemon(self, func, *args, **kwargs):
            return self._execute('run_daemon', func, args, kwargs)
        
        def lazy_scope(self, mode='auto'):
            return LazyScope(self, mode)
        
        def number_of_objects(self):
            return self._execute('number_of_objects')
        
        def debug_info(self):
            s = self._execute('debug_info')
            s += '\nregister: (local)\n'
            s += '---------\n'
            s += ''.join('\tid=%s\t%s\n' % tuple(map(repr, item)) for item in _MANAGER_REGISTER_.items())
            s += '\t~~~\n'
            s += ''.join('\tid=%s\t%s\n' % tuple(map(repr, item)) for item in _REMOTE_MANAGER_REGISTER_.items())
            print(s)
            
BaseManager.__remoteclass__.public = BaseManager.public

class BaseServer(BaseManager):
    
    server_public = {
        'accept_connection' : True, 'dummy' : True, 'shutdown' : True, 'silence' : False
    }
    
    class __remoteclass__(BaseManager.__remoteclass__):
        
        _attr=('_id', '_qualname', '_address', '_authkey', '_serializer')
        
        def _finalize_new(self):
            super()._finalize_new()
            if self._authkey is None:
                util.info('attempting to retrieve authkey')
                global _authkey
                self._authkey = _authkey
            self._Listener, self._Client = listener_client[self._serializer]
        
        @classmethod
        def _dispatch(cls, c, methodname, *args):
            returns = cls.server_public[methodname]
            util.info('sending %r request' % methodname)
            c.send((methodname, args))
            if returns:
                kind, result = c.recv()
                if kind == '#RETURN':
                    return result
                raise convert_to_error(kind, result)
        
        def __enter__(self):
            return self
        
        def __exit__(self, exc_type, exc_val, exc_tb):
            self.close()
        
        def close(self):
            util.info('sending shutdown message to manager')
            try:
                conn = self._Client(self._address, authkey=self._authkey)
                try:
                    type(self)._dispatch(conn, 'shutdown')
                finally:
                    conn.close()
            except Exception:
                pass
        
        def __reduce_ex__(self, protocol):
            cls = self.__class__
            namespace = types.SimpleNamespace(**{key:getattr(self,key) for key in self._attr})
            if get_spawning_popen() is None:
                namespace._authkey = None
            return (cls, (namespace,))
        
        def _connect(self):
            util.debug('making connection to manager')
            name = current_process().name
            if threading.current_thread().name != 'MainThread':
                name += '|' + threading.current_thread().name
            conn = self._Client(self._address, authkey=self._authkey)
            type(self)._dispatch(conn, 'accept_connection', name)
            self._tls.connection = conn
        
        @property
        def _connection(self):
            try:
                return self._tls.connection
            except AttributeError:
                util.debug(
                    'thread %r does not own a connection',
                    threading.current_thread().name
                )
                self._connect()
                return self._tls.connection
        
        def _remote_execute(self, name, *args):
            returns, has_id = type(self).public[name]
            if name == 'callmethod':
                item, method, _args, _kwargs = args
                returns = (
                    (
                        item._sgn.mthd.get(method, True) 
                        if method not in ('__getattr__', '__setattr__', '__delattr__')
                        else method == '__getattr__'
                    )
                    if item._returns == ...
                    else item._returns
                )
            if has_id:
                item, *args = args
                id = getattr(item, '_id', item)
                args = (id, *args)
            tls = self._tls
            conn = self._connection
            msg = (name, args, bool(returns))
            #>1> remote send
            tls.pipe_status = 'remote_send'
            try:
                msg = b''.join(map(ForkingPickler.dumps, msg))
                conn.send_bytes(msg)
            except BrokenPipeError:
                self._connect()
                conn = self._connection
                conn.send_bytes(msg)
            finally:
                tls.pipe_status = None
                #<1<
            if returns:
                try:
                    ##>>1>> local recv
                    tls.pipe_status = 'remote_recv'
                    kind, result = conn.recv()
                finally:
                    tls.pipe_status = None
                    ##<<1<<
                if kind == '#RETURN':
                    return result
                raise convert_to_error(kind, result)
        
        def is_alive(self):
            connected = False
            try:
                conn = self._Client(self._address, authkey=self._authkey)
                connected = True
                type(self)._dispatch(conn, 'dummy')
            except Exception:
                return False
            else:
                return True
            finally:
                if connected:
                    conn.close()
                
        def silence_stderr(self):
            conn = self._Client(self._address, authkey=self._authkey)
            try:
                return type(self)._dispatch(conn, 'silence', 'stderr')
            finally:
                conn.close()
        
        def silence_stdout(self):
            conn = self._Client(self._address, authkey=self._authkey)
            try:
                return type(self)._dispatch(conn, 'silence', 'stdout')
            finally:
                conn.close()
        
BaseServer.__remoteclass__.server_public = BaseServer.server_public

class LocalManager(BaseManager):
    
    IdRegister = IdRegister
    
    def __init__(self, id=None):
        super().__init__(id=id)
        self.mutex = threading.Lock()
        self.id_to_obj = type(self).IdRegister(lock=self.mutex)
        self.id_to_refcount = {}
    
    def _execute(self, name, *args):
        public = type(self).public
        assert name in public or (
            name[:1] == '_' and name[-1:] == '_' and public.get(name[1:-1], (False,False))[1]
        ), '%r unrecognized' % name
        if public.get(name, (False,False))[1]:
            item, *args = args
            args = (item if name == 'delref' and isinstance(item, int) else item._id, *args)
        func = getattr(self, name)
        try:
            result = func(*args)
        except ProxyError as e:
            raise convert_to_error('#ERROR', (type(e._error), str(e._error), format_exc()))
        except Exception:
            raise convert_to_error('#TRACEBACK', format_exc())
        else:
            return result
    
    def _format_result(self, item):
        if self.__remote__._tls.__dict__.get('unpickling_lazy_scope'):
            return item
        if not(isinstance(item, (BaseProxy, type))) and any(cls in _RIGID_CLASS_ for cls in item.__class__.mro()):
            cls = self[item.__class__]
            item = cls.__new__(cls, self.id_to_obj.register(item))
        return item
    
    def _callmethod_(self, obj, method, args, kwargs):
        if method == '__getattr__':
            assert not kwargs
            return getattr(obj, *args)
        elif method == '__setattr__':
            assert not kwargs
            return setattr(obj, *args)
        elif method == '__delattr__':
            assert not kwargs
            return delattr(obj, *args)
        else:
            return getattr(obj, method)(*args, **kwargs)
    
    def callmethod(self, id, method, args, kwargs):
        if isinstance(id, int):
            obj = self.id_to_obj[id]
        else:
            obj = self[id].__proxyclass__
            if obj is None:
                raise TypeError(id)
        try:
            result = self._callmethod_(obj, method, args, kwargs)
        except Exception as e:
            raise ProxyError(e)
        return self._format_result(result)
    
    def _new_(self, cls, args, kwargs):
        return cls.__new__(cls, self.id_to_obj.register(cls.__proxyclass__(*args, **kwargs)))
    
    def new(self, id, args, kwargs):
        cls = self[id]
        return self._new_(cls, args, kwargs)
    
    def _register_(self, cls, arg):
        return cls.__new__(cls, self.id_to_obj.register(arg))
    
    def register(self, id, arg):
        cls = self[id]
        return self._register_(cls, arg)
    
    def registerinterface(self, id):
        assert isinstance(id, ProxySignature) and isinstance(id.id, str)
        return self[id]
    
    def _update_(self, obj, arg):
        assert isinstance(obj, BaseProxy)
        id = obj._id
        return self.update(id, arg)
    
    def update(self, id, arg):
        self.id_to_obj[id] = arg
        return
    
    def _self_(self, obj):
        assert isinstance(obj, BaseProxy)
        id = obj._id
        return self.self(id)
    
    def self(self, id):
        return self.id_to_obj[id]
    
    def _newref_(self, obj):
        assert isinstance(obj, BaseProxy)
        id = obj._id
        return self.newref(id)
    
    def newref(self, id):
        id_to_refcount = self.id_to_refcount
        with self.mutex:
            id_to_refcount[id] = id_to_refcount.get(id, 0) + 1
    
    def _delref_(self, obj):
        assert isinstance(obj, BaseProxy)
        id = obj._id
        return self.delref(id)
    
    def delref(self, id):
        id_to_refcount = self.id_to_refcount
        with self.mutex:
            id_to_refcount[id] = count = id_to_refcount[id] - 1
            if not count:
                del self.id_to_obj[id], id_to_refcount[id]
    
    def call(self, id, args, kwargs):
        return self._format_result(id(*args, **kwargs))
    run = call
    
    def call_tuple(self, id, args, kwargs):
        return tuple(map(self._format_result, id(*args, **kwargs)))
    
    def run_async(self, id, args, kwargs):
        threading.Thread(target=partial(id, *args, **kwargs), daemon=False).start()
    
    def run_daemon(self, id, args, kwargs):
        threading.Thread(target=partial(id, *args, **kwargs), daemon=True).start()
    
    def exec(self, args, kwargs):
        ex, ev = args
        if ex is not None:
            exec(ex, kwargs)
        if ev is not None:
            return self._format_result(eval(ev, kwargs))
        return
    eval = exec
    
    def lazyexec(self, args):
        queue, variables = args
        tls = self.__remote__._tls
        tls.pipe_status = 'unpickling_lazy_scope'
        try:
            queue = ForkingPickler.loads(queue)
        finally:
            tls.pipe_status = None
        return {var: self._format_result(queue[index]) for var, index in variables.items()} if variables else variables
    lazyeval = lazyexec
    
    def import_as(self, name):
        level = 0
        while name[:1] == '.':
            name = name[1:]
            level += 1
        return self._format_result(__import__(name, level=level, globals=globals(), locals=locals(), fromlist=(None,)))
    
    def from_import(self, name, args):
        level = 0
        while name[:1] == '.':
            name = name[1:]
            level += 1
        module = __import__(name, level=level, globals=globals(), locals=locals(), fromlist=args)
        return [self._format_result(getattr(module, arg)) for arg in args]
    
    def debug_info(self):
        s = ''
        with self.mutex:
            dic = dict(self.id_to_obj.items())
            refcount = dict(self.id_to_refcount.items())
            s += 'objects:\n'
            s += '--------\n'
            s += ''.join('\tid=%scount=%sobj=%s\n' % (str(i).ljust(8), str(refcount[i]).ljust(8), repr(dic[i])) for i in sorted(dic))
            s += ''.join('\tid=%scount=%s\n' % (str(i).ljust(8), str(refcount[i]).ljust(8)) for i in sorted(refcount) if i not in dic)
            s += 'register:\n'
            s += '---------\n'
            s += ''.join('\tid=%s\t%s\n' % tuple(map(repr, item)) for item in _MANAGER_REGISTER_.items())
            s += '\t~~~\n'
            s += ''.join('\tid=%s\t%s\n' % tuple(map(repr, item)) for item in _REMOTE_MANAGER_REGISTER_.items())
        return s
    
    def number_of_objects(self):
        return len(self.id_to_obj)
    
    def none(self):
        pass

class Server(BaseServer, LocalManager):
    '''
    Inspired from multiprocessing.managers.Server
    '''
    
    def __init__(self, address, authkey, serializer):
        if not isinstance(authkey, bytes):
            raise TypeError(
                "Authkey {0!r} is type {1!s}, not bytes".format(
                    authkey, type(authkey)))
        self._authkey = AuthenticationString(authkey)
        self._serializer = serializer
        Listener, Client = listener_client[serializer]
        _id = ('server', address)
        # do authentication later
        self._listener = Listener(address=address, backlog=16)
        if isinstance(self._listener._listener, SocketListener):
            self._listener._listener._socket.settimeout(1e-2)
        self._address = self._listener.address
        if _id != ('server', self._address):
            _id = ('server', self._address, time_ns())
        super().__init__(id=_id)
        
        self.id_to_local_proxy_obj = {}
    
    def serve_forever(self):
        '''
        Run the server forever
        '''
        self._stop_event = threading.Event()
        try:
            accepter = threading.Thread(target=self.accepter, daemon=True)
            accepter.start()
            try:
                while not self._stop_event.is_set():
                    self._stop_event.wait(1)
            except (KeyboardInterrupt, SystemExit):
                pass
            finally:
                self._listener.close()
        finally:
            # if sys.stdout != sys.__stdout__: # what about stderr?
            #     util.debug('resetting stdout, stderr')
            #     sys.stdout = sys.__stdout__
            #     sys.stderr = sys.__stderr__
            sys.exit(0)
    
    def accepter(self):
        stop_event = self._stop_event
        accept = self._listener.accept
        while not stop_event.is_set():
            try:
                c = accept()
            except (OSError, socket.timeout):
                continue
            except:
                stop_event.set()
                raise
            threading.Thread(target=self.handle_request, args=(c,), daemon=True).start()
            del c
    
    def _handle_request(self, c):
        #
        request = returns = msg = None
        # name = None
        #
        try:
            connection.deliver_challenge(c, self._authkey)
            connection.answer_challenge(c, self._authkey)
            #
            request = c.recv()
            funcname, args = request
            assert funcname in self.server_public, '%r unrecognized' % funcname
            func = getattr(self, funcname)
            returns = self.server_public[funcname]
            # name = c.recv()
            #
        except Exception:
            msg = ('#TRACEBACK', format_exc())
        else:
            try:
                #
                result = func(c, *args)
                # if name is not None:
                #     self.accept_connection(c, name)
                #
            except Exception:
                msg = ('#TRACEBACK', format_exc())
            else:
                msg = ('#RETURN', result)
                # msg = ('#RETURN', None)
                #
        if returns:
            try:
                c.send(msg)
            except Exception as e:
                try:
                    c.send(('#TRACEBACK', format_exc()))
                except Exception:
                    pass
                util.info('Failure to send message: %s', msg)
                util.info(' ... request was %s', request)
                util.info(' ... exception was %s: %s', (e.__class__.__name__, e))
            else:
                util.info('request %r successfully handeled' % funcname)
        elif request is None:
            util.debug('invalid request: %s' % msg)
        elif msg[0] != '#RETURN':
            util.info('exception handeling request %s' % request)
            util.info(' ... message was %s', msg)
    
    def handle_request(self, conn):
        '''
        Handle a new connection
        '''
        try:
            self._handle_request(conn)
        except SystemExit:
            # Server.serve_client() calls sys.exit(0) on EOF
            pass
        finally:
            conn.close()
    
    def _at_task_start(self):
        pass
    
    def _at_task_end(self):
        pass
    
    def _at_task_success(self):
        pass
    
    def serve_client(self, conn):
        '''
        Handle requests from the proxies in a particular process/thread
        '''
        util.debug('starting server thread to service %r',
                   threading.current_thread().name)
        
        recv = conn.recv_bytes
        send = conn.send
        id_to_obj = self.id_to_obj
        
        #
        public = type(self).public
        cache = self.id_to_local_proxy_obj
        tls = self.__remote__._tls
        tls.pipe_status = None
        tls.temp_cache = {}
        
        task_start = self._at_task_start
        task_end = self._at_task_end
        task_success = self._at_task_success
        #
        
        while not self._stop_event.is_set():
            request = request_success = funcname = args = returns = func = result = msg = None
            task_started = task_failed = False
            try:
                try:
                    # methodname = obj = None
                    tls.pipe_status = 'local_recv'
                    try:
                        request_success, request = zip(*_read_request(recv()))
                    finally:
                        tls.pipe_status = None
                    
                    task_start()
                    task_started = True
                    if len(request) != 3 or len(request_success) != 3:
                        raise ProcessError(
                            'received a request of wrong size (got %r != 3)' 
                        %   {len(request), len(request_success)}
                        )
                    
                    elif not request_success[2]:
                        msg = ('#ERROR', request[2])
                    
                    elif not request_success[0]:
                        funcname, args, returns = request
                        msg = ('#ERROR', funcname)
                    
                    elif not request_success[1]:
                        funcname, args, returns = request
                        msg = ('#ERROR', args)
                    
                    else:
                        funcname, args, returns = request
                        assert funcname in public, '%r unrecognized' % funcname
                        func = getattr(self, funcname)
                        #

                        #>1> local execute
                        try:
                            result = func(*args)
                        except ProxyError as e:
                            msg = ('#ERROR', (type(e._error), str(e._error), format_exc()))
                        except Exception:
                            msg = ('#TRACEBACK', format_exc())
                        else:
                            msg = ('#RETURN', result)
                        #<1<

                        if funcname == 'newref':
                            cache.pop(args[0], None)
                        elif funcname in ('lazyeval', 'lazyexec'):
                            tls.temp_cache.clear()

                    if returns and msg[0] == '#RETURN':
                        if isinstance(result, BaseProxy) and result._manager._id == self._id:
                            cache[result._id] = result
                        if funcname == 'call_tuple':
                            cache.update([
                                (x._id, x) for x in result
                                if isinstance(x, BaseProxy) and x._manager._id == self._id
                            ])
                        if funcname == 'lazyeval' and isinstance(result, dict):
                            cache.update([
                                (x._id, x) for x in result.values() 
                                if isinstance(x, BaseProxy) and x._manager._id == self._id
                            ])
                    #

                except EOFError:
                    util.debug('got EOF -- exiting thread serving %r',
                               threading.current_thread().name)
                    sys.exit(0)

                except Exception:
                    msg = ('#TRACEBACK', format_exc())

                if returns:
                    try:
                        #>1> local send
                        tls.pipe_status = 'local_send'
                        try:
                            send(msg)
                        except Exception:
                            if msg[0] == '#RETURN':
                                result = self[result.__class__].__from_instance__(result)
                                cache[result._id, '#newref'] = result
                                msg = ('#RETURN', result)
                            else:
                                msg = ('#UNSERIALIZABLE', format_exc())
                            send(msg)
                            # send(('#UNSERIALIZABLE', format_exc()))
                        finally:
                            tls.pipe_status = None
                            #<1<
                    except Exception as e:
                        util.info('exception in thread serving %r', threading.current_thread().name)
                        util.info(' ... message was %s', msg)
                        util.info(' ... exception was %s: %s', (e.__class__.__name__, e))
                        conn.close()
                        sys.exit(1)
                elif request is None:
                    util.debug('invalid request -- exiting thread serving %r', threading.current_thread().name)
                    util.info(' ... message was %s', msg)
                    conn.close()
                    sys.exit(0)
                elif msg[0] != '#RETURN':
                    util.info('exception in thread serving %r', threading.current_thread().name)
                    util.info(' ... message was %s', msg)
            except:
                task_failed = True
                raise
            finally:
                if task_started:
                    if task_failed:
                        task_fail()
                    else:
                        task_success()
                    task_end()
    def accept_connection(self, c, name):
        '''
        Spawn a new thread to serve this connection
        '''
        threading.current_thread().name = name
        c.send(('#RETURN', None))
        self.serve_client(c)
    
    def dummy(self, c):
        pass
    
    def silence(self, c, arg):
        import os, sys
        setattr(sys, arg, open(os.devnull, 'w'))
        return
    
    def shutdown(self, c):
        '''
        Shutdown this process
        '''
        try:
            util.debug('manager received shutdown message')
            if c is not None:
                c.send(('#RETURN', None))
        except:
            import traceback
            traceback.print_exc()
        finally:
            self._stop_event.set()


class Manager(Server.__remoteclass__):
    '''
    Inspired from multiprocessing.managers.BaseManager
    '''
    class __serverbase__:
        __remoteclass__ = Server.__remoteclass__
    @classmethod
    def __serverclass__(cls):
        if (base := cls.__serverbase__) is not Manager.__serverbase__:
            class Server_(base, Server):
                pass
            return Server_
        else:
            return Server
    @property
    def __processclass__(self):
        return self._ctx.Process
    def __new__(cls, address=None, authkey=None, serializer='pickle', ctx=None):
        if authkey is None:
            authkey = current_process().authkey
        self = object.__new__(cls)
        self._address = address     # XXX not final address if eg ('', 0)
        self._authkey = AuthenticationString(authkey)
        self._state = State()
        self._state.value = State.INITIAL
        self._serializer = serializer
        self._ctx = ctx if isinstance(ctx, BaseContext) else get_context(ctx)
        return self
    
    def __reduce_ex__(self, protocol):
        if self._state.value != State.STARTED:
            raise pickle.PickleError
        namespace = types.SimpleNamespace(**{key:getattr(self,key) for key in self._attr})
        if get_spawning_popen() is None:
            namespace._authkey = None
        return (self.__class__.__serverbase__.__remoteclass__, (namespace,))
    
    def get_server(self):
        '''
        Return server object with serve_forever() method and address attribute
        '''
        if self._state.value != State.INITIAL:
            if self._state.value == State.STARTED:
                raise ProcessError("Already started server")
            elif self._state.value == State.SHUTDOWN:
                raise ProcessError("Manager has shut down")
            else:
                raise ProcessError("Unknown state {!r}".format(self._state.value))
        return self.__class__.__serverclass__()(self._address, self._authkey, self._serializer)
    
    def connect(self):
        '''
        Connect manager object to the server process
        '''
        Listener, Client = listener_client[self._serializer]
        conn = Client(self._address, authkey=self._authkey)
        type(self)._dispatch(conn, 'dummy')
        self._state.value = State.STARTED
    
    def _finalize_start(self, reader):
        
        self._id = reader.recv()
        reader.close()
        self._address = self._id[1]
        
        self._qualname = identifier_encode(self._id)
        self._finalize_new()
        util.register_after_fork(self, type(self)._finalize_new)
        
        self.shutdown = util.Finalize(
            self, type(self)._finalize_manager,
            args=(
                self._process, self._address, self._authkey,
                self._state, self._Client
            ),
            exitpriority=0
        )
        _REMOTE_MANAGER_REGISTER_[self._id] = self
        
        self._state.value = State.STARTED
    
    def start(self, initializer=None, initargs=()):
        '''
        Spawn a server process for this manager object
        '''
        if self._state.value != State.INITIAL:
            if self._state.value == State.STARTED:
                raise ProcessError("Already started server")
            elif self._state.value == State.SHUTDOWN:
                raise ProcessError("Manager has shut down")
            else:
                raise ProcessError("Unknown state {!r}".format(self._state.value))
        
        if initializer is not None and not callable(initializer):
            raise TypeError('initializer must be a callable')
        
        reader, writer = connection.Pipe(duplex=False)
        
        self._process = self.__processclass__(
            target=type(self)._run_server,
            args=(
                self._address, self._authkey,
                self._serializer, writer, initializer, initargs
            ),
            daemon=True
        )
        ident = ':'.join(str(i) for i in self._process._identity)
        self._process.name = type(self).__name__  + '-' + ident
        self._process.start()
        
        writer.close()
        
        return self._finalize_start(reader)
    
    @classmethod
    def _run_server(cls, address, authkey, serializer, writer,
                    initializer=None, initargs=()):
        '''
        Create a server, report its address and run it
        '''
        # bpo-36368: protect server process from KeyboardInterrupt signals
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        
        global _authkey
        _authkey = authkey
        if initializer is not None:
            initializer(*initargs)

        # create server
        server = cls.__serverclass__()(address, authkey, serializer)

        # inform parent process of the server's address
        writer.send(server._id)
        writer.close()
        
        try:
            from .pool import _namespace
        except ImportError:
            pass
        else:
            if not hasattr(_namespace, 'manager'):
                _namespace.manager = server
            del _namespace
        
        # run the manager
        util.info('manager serving at %s', repr(server._address))
        server.serve_forever()

    def join(self, timeout=None):
        '''
        Join the manager process (if it has been spawned)
        '''
        if self._process is not None:
            self._process.join(timeout)
            if not self._process.is_alive():
                self._process = None

    def __enter__(self):
        if self._state.value == State.INITIAL:
            self.start()
        if self._state.value != State.STARTED:
            if self._state.value == State.INITIAL:
                raise ProcessError("Unable to start server")
            elif self._state.value == State.SHUTDOWN:
                raise ProcessError("Manager has shut down")
            else:
                raise ProcessError(
                    "Unknown state {!r}".format(self._state.value))
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.shutdown()

    @classmethod
    def _finalize_manager(cls, process, address, authkey, state, _Client):
        '''
        Shutdown the manager process; will be registered as a finalizer
        '''
        if process.is_alive():
            util.info('sending shutdown message to manager')
            try:
                conn = _Client(address, authkey=authkey)
                try:
                    cls._dispatch(conn, 'shutdown')
                finally:
                    conn.close()
            except Exception:
                pass

            process.join(timeout=1.0)
            if process.is_alive():
                util.info('manager still alive')
                if hasattr(process, 'terminate'):
                    util.info('trying to `terminate()` manager process')
                    process.terminate()
                    process.join(timeout=0.1)
                    if process.is_alive():
                        util.info('manager still alive after terminate')

        state.value = State.SHUTDOWN

    @property
    def address(self):
        return self._address

    def close(self):
        self.shutdown()


