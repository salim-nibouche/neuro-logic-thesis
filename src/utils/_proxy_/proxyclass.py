
import pickle
from types import SimpleNamespace
from weakref import ref

from multiprocessing import util
from multiprocessing.context import get_spawning_popen
from multiprocessing.reduction import ForkingPickler
from .globals import _MANAGER_REGISTER_, _REMOTE_MANAGER_REGISTER_, _SPAWNING_CACHE_
from .globals import _SPAWNING_CACHE_

class BaseProxy:
    def __new__(cls, id, rigid=False, returns=..., ref=None):
        if issubclass(cls, type):
            raise NotImplementedError
        self = object.__new__(cls)
        self._id = id
        self._rigid = rigid
        self._returns = returns
        self._ref = ref
        if ref is None:
            self._manager = cls._manager
            type(self)._at_fork_reinit(self)
        elif ref is ...:
            self._manager = cls._manager
        else:
            self._manager = ref._manager
        return self
    @classmethod
    def _finalize(cls, manager, id):
        try:
            manager._execute('delref', id)
        except (BrokenPipeError, OSError, EOFError):
            pass
    @classmethod
    def _at_fork_reinit(cls, self):
        self._callmethod('newref')
        self._finalizer = util.Finalize(
            self, type(self)._finalize,
            args=(self._manager, self._id,),
            exitpriority=5
        )
        util.register_after_fork(self, type(self)._at_fork_reinit)
    @staticmethod
    def __new_spawning__(cls, *args):
        self = cls.__new__(cls, *args, ref=...)
        _SPAWNING_CACHE_['new_instances'].append(self)
        return self
    @staticmethod
    def __authorize_reduce__(self):
        pass
    @staticmethod
    def __new_local__(id, manager_id):
        return _MANAGER_REGISTER_[manager_id].id_to_obj[id]
    __new_remote__ = __new__
    @classmethod
    def __new_remote_args__(cls, self):
        return (cls, self._id, self._rigid, self._returns)
    def __reduce_ex__(self, protocol):
        cls = self.__class__
        cls.__authorize_reduce__(self)
        match getattr(self._manager._tls, 'pipe_status', None):
            case 'remote_send' | 'pickling_lazy_scope' if not self._rigid:
                #d3!     sending reducer __new_local__({self._id!r}, {self._manager._id!r})
                return cls.__new_local__, (self._id, self._manager._id)
            case None if get_spawning_popen() is not None:
                #d3!     sending reducer __new_spawning__({cls!r}, {self._id!r}, {self._rigid!r}, {self._returns!r})
                return cls.__new_spawning__, (cls, self._id, self._rigid, self._returns)
            case 'remote_send' | 'pickling_lazy_scope' | 'local_send' | None:
                #d3!     sending reducer __new_remote__({cls!r}, {self._id!r}, {self._rigid!r}, {self._returns!r})
                return cls.__new_remote__, cls.__new_remote_args__(self)
            case _:
                raise
    # def __del__(self): #TODO
    #     if not isinstance(self, type) and self._ref is None:
    #         try:
    #             self._callmethod('delref')
    #         except (BrokenPipeError, OSError):
    #             pass
    # def _finalize(self):
    #     if not isinstance(self, type) and self._ref is None:
    #         self._callmethod('delref')
    def __getself__(self):
        return self._callmethod('self')
    def __setself__(self, value):
        return self._callmethod('update', value)
    __self__=property(__getself__, __setself__)
    @property
    def __rigid__(self):
        if self._rigid:
            return self
        cls = self.__class__
        return cls.__new__(cls, self._id, True, self._returns, self)
    @property
    def __flex__(self):
        if not self._rigid:
            return self
        cls = self.__class__
        return cls.__new__(cls, self._id, False, self._returns, self)
    @property
    def __eval__(self):
        if self._returns == True:
            return self
        cls = self.__class__
        return cls.__new__(cls, self._id, self._rigid, True, self)
    @property
    def __exec__(self):
        if not self._returns:
            return self
        cls = self.__class__
        return cls.__new__(cls, self._id, self._rigid, False, self)
    @property
    def __autoeval__(self):
        if not self._returns:
            return self
        cls = self.__class__
        return cls.__new__(cls, self._id, self._rigid, ..., self)
    @property
    def __shallow__(self):
        if self._rigid or isinstance(self, type):
            return self
        return ShallowProxy.__new__(ShallowProxy, self._id)
    def __repr__(self):
        manager = self._manager
        manager_adress = 'NaN' if manager is None else '0x%x' % id(manager)
        if isinstance(self, TempProxy):
            return "<%s at manager %s>" % (self.__class__.__name__, manager_adress)
        if isinstance(self, type):
            return "<class %s(%r) at manager %s>" % (self.__class__.__name__, self._id, manager_adress)
        else:
            return "<proxy %s at manager %s | id=%d>" % (self.__class__._id.__name__, manager_adress, self._id)
    @property
    def __proxydir__(self):
        return self._callmethod('callmethod', '__dir__', (), {})
    @property
    def __proxydict__(self):
        return self._callmethod('callmethod', '__getattr__', ('__dict__',), {})
    def __getattr__(self, attr):
        if not attr.isidentifier() or attr[:1] == '_' or attr in self._sgn:
            if isinstance(self, type):
                return type.__getattribute__(self, attr)
            return object.__getattribute__(self, attr)
        else:
            return self._callmethod('callmethod', '__getattr__', (attr,), {})
    def __setattr__(self, attr, value):
        if not attr.isidentifier() or attr[:1] == '_' or attr in self._sgn.attr:
            if isinstance(self, type):
                type.__setattr__(self, attr, value)
            object.__setattr__(self, attr, value)
        elif attr in self._sgn.mthd:
            raise AttributeError
        else:
            self._callmethod('callmethod', '__setattr__', (attr, value), {})
    def __delattr__(self, attr):
        if not attr.isidentifier() or attr[:1] == '_' or attr in self._sgn.attr:
            if isinstance(self, type):
                type.__delattr__(self, attr)
            object.__delattr__(self, attr)
        elif attr in self._sgn.mthd:
            raise AttributeError
        else:
            self._callmethod('callmethod', '__delattr__', (attr,), {})

class ShallowProxy(int):
    pass

class BaseProxyInterface(BaseProxy):
    pass

class BaseProxyMeta(BaseProxy):
    pass

class Temp:
    pass

class ShallowTempProxy(Temp, SimpleNamespace):
    pass

def _temp_proxy_execute(temp, manager, cache):
    name, *args = temp
    _, has_id = manager.public[name]
    if has_id:
        item, *args = args
        id = getattr(item, '_id', item)
        args = (id, *args)
    return manager._execute(name, *args)

class TempProxy(Temp, BaseProxy):
    def __new__(cls, op, rigid=False, returns=..., ref=...):
        assert ref is not None
        if returns is ...:
            name, *args = op
            returns, _ = cls._manager.public[name]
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
        return BaseProxy.__new__(cls, op, rigid, returns, ref)
    
    @staticmethod
    def __new_local__(op, manager_id):
        manager = _MANAGER_REGISTER_[manager_id]
        tls = manager.__remote__._tls
        name, *args = op
        _, has_id = manager.public[name]
        if has_id:
            name = '_' + name + '_'
        try:
            tls.unpickling_lazy_scope = True
            self = manager._execute(name, *args)
        finally:
            tls.unpickling_lazy_scope = False
        tls.temp_cache[id(self)] = self
        return self
    @staticmethod
    def __authorize_reduce__(self):
        assert self._manager._tls.pipe_status == 'pickling_lazy_scope'
    @classmethod
    def __new_remote_args__(cls, self):
        return (self._manager._id, self._id, self._rigid, self._returns, self._ref)
    @staticmethod
    def __new_remote__(manager_id, op, rigid, returns, ref):
        manager = _MANAGER_REGISTER_[manager_id]
        cache = manager.__remote__._tls.temp_cache
        ref_id = id(ref)
        try:
            ref = cache[ref_id, 'proxy']
            cls = ref.__class__
        except KeyError:
            ref = cache[ref_id]
            assert not isinstance(ref, BaseProxy)
            cls = manager[ref.__class__]
            ref = cache[ref_id, 'proxy'] = manager._register_(cls, ref)
        return cls.__new__(cls, ref._id, rigid, returns, ref)
    @property
    def __rigid__(self):
        result = super().__rigid__
        if result is not self:
            self._manager._tls._operation_queue.append(result)
        return result
    @property
    def __flex__(self):
        result = super().__flex__
        if result is not self:
            self._manager._tls._operation_queue.append(result)
        return result
    @property
    def __eval__(self):
        result = super().__eval__
        if result is not self:
            self._manager._tls._operation_queue.append(result)
        return result
    @property
    def __exec__(self):
        result = super().__exec__
        if result is not self:
            self._manager._tls._operation_queue.append(result)
        return result
    @property
    def __autoeval__(self):
        result = super().__autoeval__
        if result is not self:
            self._manager._tls._operation_queue.append(result)
        return result
    @property
    def __shallow__(self):
        self = ShallowTempProxy(**self.__dict__)
        del self._manager
        return self
    def __getattr__(self, attr):
        if not attr.isidentifier() or attr[:1] == '_':
            if isinstance(self, type):
                return type.__getattribute__(self, attr)
            return object.__getattribute__(self, attr)
        else:
            return self._callmethod('callmethod', '__getattr__', (attr,), {})
    def __setattr__(self, attr, value):
        if not attr.isidentifier() or attr[:1] == '_':
            if isinstance(self, type):
                type.__setattr__(self, attr, value)
            object.__setattr__(self, attr, value)
        else:
            self._callmethod('callmethod', '__setattr__', (attr, value), {})
    def __delattr__(self, attr):
        if not attr.isidentifier() or attr[:1] == '_':
            if isinstance(self, type):
                type.__delattr__(self, attr)
            object.__delattr__(self, attr)
        else:
            self._callmethod('callmethod', '__delattr__', (attr,), {})

class LazyScope: #TODO fix depth : dependent on the scope
    def __init__(self, manager, mode):
        assert mode in ('eval', 'exec', 'auto')
        object.__setattr__(self, '_manager', manager)
        object.__setattr__(self, '_active', not manager.is_local())
        object.__setattr__(self, '_tls', manager._tls.__dict__)
        object.__setattr__(self, '_mode', mode)
        object.__setattr__(self, '_modified', set())
    @classmethod
    def _isidentifier(cls, name):
        return name.isidentifier() and name[:1] != '_'
    def __setattr__(self, attr, value):
        if not type(self)._isidentifier(attr):
            raise AttributeError('Only public attribute assignments are allowed.')
        if not self._tls.get('_operation_context_depth'):
            raise AttributeError('Assignment only allowed inside of scope.')
        object.__setattr__(self, attr, value)
        self._modified.add(attr)
    def __iter__(self):
        if self._tls.get('_operation_context_depth'):
            raise TypeError('Operations not executed yet: only use outside of scope.')
        isidentifier = type(self)._isidentifier
        for attr, value in self.__dict__.items():
            if isidentifier(attr):
                yield (attr, value)
    def __enter__(self):
        #>1> enter
        if self._active:
            tls = self._tls
            if '_operation_queue' in tls:
                tls['_operation_context_depth'] += 1
            else:
                tls['_operation_queue'] = []
                tls['_operation_context_depth'] = 1
                # #>1> assert
                # assert not any(isinstance(var, TempProxy) for var in self.__dict__.values())
                # #<1<
        #<1> compile
        return self
    def __exit__(self, type_, value, traceback):
        #<1<
        if self._active:
            #>1> __exit__
            tls = self._tls
            tls['_operation_context_depth'] = depth = tls['_operation_context_depth'] - 1
            if depth:
                return
            queue = tls['_operation_queue']
            del tls['_operation_queue']
            #<1<
            variables = {
                attr : value
                for attr, value in self.__dict__.items()
                if type(self)._isidentifier(attr) and attr in self._modified
            }
            if variables:
                queue.extend(value for value in variables.values() if not isinstance(value, TempProxy))
            if not queue:
                return
            #>1> __init_message__
            mode = self._mode
            if mode == 'auto':
                mode = 'eval' if variables or any(temp._returns for temp in queue if isinstance(value, TempProxy)) else 'exec'
            if mode == 'eval':
                # queue_ids = list(map(id, queue))
                queue_id_to_index = {id(value) : i for i, value in enumerate(queue)}
                variables = {
                    # var : queue_ids.index(id(temp)) 
                    # for var,temp in self.__dict__.items() 
                    # if isinstance(temp, TempProxy)
                    var : queue_id_to_index[id(value)]
                    for var, value in variables.items()
                }
                args = (variables,)
            else:
                # variables = [
                #     var 
                #     for var,temp in self.__dict__.items() 
                #     if isinstance(temp, TempProxy)
                # ]
                args = (None,)
            tls['pipe_status'] = 'pickling_lazy_scope'
            try:
                args = (ForkingPickler.dumps(queue).tobytes(), *args)
            finally:
                tls['pipe_status'] = None
            #<1> remote_execute
            results = self._manager._remote_execute('lazy' + mode, args)
            #<1> update variable values 
            if mode == 'exec':
                assert results is None
                for var in variables:
                    setattr(self, var, None)
            else:
                assert isinstance(results, dict) and set(results) == set(variables)
                self.__dict__.update(results)
            self._modified.clear()
            # #<1> release temp instances and keep weak refs release temp instances and keep weak refs
            # ref_dict = WeakValueDictionary((id(temp), temp) for temp in queue)
            # del args, variables, results, queue
            # #<1> check for not collected temp instances
            # if not all(getrefcount(temp) == 1 for temp in ref_dict.values()):
            #     warnings.warn(
            #         'LazyScopeWarning: %d TempProxy instances not garbage collected after lazy computation.' 
            #         % sum(getrefcount(temp)-1 for temp in ref_dict.values())
            #     )
            #<1<
