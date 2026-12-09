#
# Alternative implementation of CPython 3.12 (https://github.com/python/cpython/blob/3.12/Lib/multiprocessing/pool.py)
# `Manager`-based reimplementation of the basic functionalities of `multiprocessing.Pool`,
# with additional proxy functionalities.
#

import threading, sys, pickle

from itertools import count as _count_, chain
from types import SimpleNamespace
from queue import Empty, Full, Queue
from time import perf_counter
from multiprocessing.pool import TimeoutError, ApplyResult as _ApplyResult
from multiprocessing.context import get_spawning_popen

from .manager import (
    Manager, Server, BaseProxy, convert_to_error, format_exc, util, ProcessError, 
    State, current_process, AuthenticationString
)
from .default import _PROXY_BUILTIN_CLASS_

from .._small_functions_ import batch_generator as _batch_generator, rpartial, partial
from ..tqdm import tqdm, Tqdm
from ..threading import all_event, SkipItem, PutBackItem

_job_counter = _count_()

def batch_generator(iterable, chunksize):
    from pandas import Index
    from numpy import ndarray
    if isinstance(iterable, (list, tuple, range, Index, ndarray)):
        for i in range(0, len(iterable), chunksize):
            yield iterable[i: i + chunksize]
    else:
        yield from _batch_generator(iterable, chunksize)

def _list_chunk_func(chunk, values, *, filter_func=None):
    return (
        list(values) 
        if filter_func is None 
        else list(filter(filter_func, values))
    )

def _dict_chunk_func(chunk, values, *, filter_func=None):
    return (
        list(zip(chunk, values, strict=True)) 
        if filter_func is None
        else [(item, value) for item, value in zip(chunk, values, strict=True) if filter_func(value)]
    )

def _set_chunk_func(chunk, values, *, filter_func=None):
    return set(values) if filter_func is None else set(filter(filter_func, values))

def _numpy_chunk_func(chunk, values, *, filter_func=None, dtype=None):
    from numpy import array
    return array(list(values), dtype=dtype) if filter_func is None else array(list(filter(filter_func, values)), dtype=dtype) 

def _series_chunk_func(chunk, values, *, filter_func=None, dtype=None):
    from pandas import Series
    if filter_func is None:
        return Series(list(values), index=chunk, dtype=dtype)
    else:
        index, vals = [], []
        for item, value in zip(chunk, values, strict=True):
            if filter_func(value):
                index.append(item)
                vals.append(value)
        return Series(vals, index=index, dtype=dtype)

def _row_worker_wrap(func, item, *args, **kwargs):
    key, value = item
    return func(value, *args, **kwargs)

def _dataframe_process_iterable(iterable, axis, index, columns, items):
    from pandas import DataFrame, Series
    match axis:
        case 0:
            if items and columns is not None:
                raise ValueError
            if isinstance(iterable, DataFrame):
                if index is None:
                    index = iterable.index
                if not items:
                    iterable = (
                        list(iterable.items()) if columns is None 
                        else [(key, col) for key, (_, col) in zip(columns, iterable.items())]
                    )
            elif isinstance(iterable, Series) and not items:
                iterable = (
                    list(iterable.items()) if columns is None 
                    else list(zip(columns, iterable))
                )
            elif not items:
                iterable = list(enumerate(iterable)) if columns is None else list(zip(columns, iterable))
            keys = index
        case 1:
            if items and index is not None:
                raise ValueError
            if isinstance(iterable, DataFrame):
                if columns is None:
                    columns = iterable.columns
                if not items:
                    iterable = (
                        list(iterable.iterrows()) if index is None 
                        else [(key, col) for key, (_, col) in zip(index, iterable.iterrows())]
                    )
            elif isinstance(iterable, Series) and not items:
                iterable = (
                    list(iterable.items()) if index is None 
                    else list(zip(index, iterable))
                )
            elif not items:
                iterable = list(enumerate(iterable)) if index is None else list(zip(index, iterable))
            keys = columns
        case _:
            raise ValueError
    return iterable, keys

def _dataframe_chunk_func(chunk, values, *, axis=0, keys=None, filter_func=None, dtype=None):
    from pandas import DataFrame
    if filter_func is None:
        chunk = [key for key, _ in chunk]
        match axis:
            case 0:
                return DataFrame(dict(zip(chunk, values, strict=True)), index=keys, dtype=dtype)
            case 1:
                return DataFrame(list(values), index=chunk, columns=keys, dtype=dtype)
            case _:
                raise RuntimeError
    else:
        index, vals = [], []
        for item, value in zip(chunk, values, strict=True):
            if filter_func(value):
                index.append(item[0])
                vals.append(value)
        match axis:
            case 0:
                return DataFrame(dict(zip(index, vals)), index=keys, dtype=dtype)
            case 1:
                return DataFrame(list(vals), index=index, columns=keys, dtype=dtype)
            case _:
                raise RuntimeError

class AsyncResult(_ApplyResult):
    def __init__(
        self, pool, callback=None, error_callback=None, 
        transform=None, finally_callback=None, *, parent=None
    ):
        self._pool = pool
        self._event = threading.Event()
        self._job = next(_job_counter)
        self._cache = pool._cache
        self._callback = callback
        self._error_callback = error_callback
        self._transform = transform
        self._finally_callback = finally_callback
        self._cache[self._job] = self
        self._parent = parent
    def wait(self, timeout=None):
        return self._event.wait(timeout)
    def _get(self):
        if self._success:
            return self._value
        else:
            raise self._value
    def get(self, timeout=None):
        if timeout is not None:
            self.wait(timeout)
        else:
            while True:
                if self.wait(1.):
                    break
                if (pool := self._pool) is not None:
                    for manager in pool._pool:
                        if not manager.is_alive() and not self.ready():
                            raise ProcessError
                del pool
        if not self.ready():
            raise TimeoutError
        return self._get()
    def _set(self, i, obj):
        self._success, self._value = obj
        if self._callback and self._success:
            self._callback(self._value)
        if self._error_callback and not self._success:
            self._error_callback(self._value)
        if self._transform and self._success:
            self._value = self._transform(self._value)
        if self._finally_callback:
            self._finally_callback()
        self._event.set()
        del self._cache[self._job]
        self._pool = None
        if self._parent is not None:
            self._cache[self._parent].put(self)
    def __repr__(self):
        return "<%s at 0x%x>" % (type(self).__name__, id(self))

class AsyncNode(AsyncResult):
    def __init__(
        self, pool, callback=None, error_callback=None, 
        transform=None, finally_callback=None, *, childs=None, parent=None
    ):
        super().__init__(pool, callback, error_callback, transform, finally_callback, parent=parent)
        self._childs = childs if isinstance(childs, list) else list(childs) if childs is not None else []
    def _extend_nodes(self, nodes):
        self._childs.extend(nodes)
    def ready(self):
        return all(child.ready() for child in self._childs)
    def successful(self):
        return all(child.successful() for child in self._childs)
    def wait(self, timeout=None):
        if timeout is None:
            for child in self._childs:
                child.wait(timeout)
            return True
        else:
            for child in self._childs:
                t = perf_counter()
                if not child.wait(timeout):
                    return False
                timeout -= perf_counter() - t
            return True
    def _set_(self):
        try:
            results = [child._get() for child in self._childs]
        except Exception as e:
            self._set(None, (False, e))
        else:
            self._set(None, (True, results))
    @property
    def _success(self):
        try:
            return self._success_
        except AttributeError:
            self._set_()
            return self._success_
    @_success.setter
    def _success(self, value):
        self._success_ = value
    @property
    def _value(self):
        try:
            return self._value_
        except AttributeError:
            self._set_()
            return self._value_
    @_value.setter
    def _value(self, value):
        self._value_ = value
    def __repr__(self):
        return "<%s at 0x%x | childs=%d>" % (type(self).__name__, id(self), len(self._childs))
    def __str__(self):
        return "%s(%s)" % (type(self).__name__, ', '.join(map(repr, self._childs)))

class AsyncList(AsyncNode):
    def __getitem__(self, i):
        return self._childs[i]
    def __iter__(self):
        return iter(self._childs)
    def __len__(self):
        return len(self._childs)
    def __repr__(self):
        return "<%s at 0x%x | len=%d>" % (type(self).__name__, id(self), len(self._childs))
    def __str__(self):
        return "%s(%r)" % (type(self).__name__, self._childs)

class TqdmContext:
    from ..tqdm import Tqdm as tqdm
    _process_print_step_ = tqdm._process_print_step_
    @classmethod
    def _process_chunksize_(cls, iterable, processes, chunksize, kwargs, verbose):
        if chunksize is None:
            try:
                total = kwargs['total']
            except KeyError:
                try:
                    total = len(iterable)
                except TypeError:
                    iterable = list(iterable)
                    total = len(iterable)
                finally:
                    if verbose:
                        kwargs['total'] = total
            chunksize, extra = divmod(total, processes * 4)
            if extra:
                chunksize += 1
        else:
            try:
                kwargs.setdefault('total', len(iterable))
            except TypeError:
                pass
        return iterable, chunksize
    @classmethod
    def process_args(cls, iterable, processes, chunksize, verbose, kwargs):
        if verbose > 0:
            iterable, chunksize = TqdmContext._process_chunksize_(
                iterable, processes, chunksize, kwargs, verbose
            )
            TqdmContext._process_print_step_(iterable, kwargs)
            count_step = max(1, kwargs['print_step'] // processes)
        else:
            iterable, chunksize = TqdmContext._process_chunksize_(
                iterable, processes, chunksize, kwargs, verbose
            )
            count_step = 1
        return iterable, chunksize, count_step
    def __init__(self, *args):
        self._args = args
    @property
    def _map_args(self):
        pool, count_step, _, verbose = self._args[:4]
        if verbose > 0:
            tqdm_id = self._tqdm_id
            try:
                tqdm_id_array = self._tqdm_id_array
            except AttributeError:
                return ((self._tqdm_manager, (tqdm_id,), count_step),) * pool._processes
            else:
                return tuple((self._tqdm_manager, (tqdm_id, i), count_step) for i in tqdm_id_array)
        else:
            return ((None, None, None),) * pool._processes
    def __enter__(self):
        pool, _, iterable, verbose, kwargs, mode = self._args
        if verbose > 0:
            self._tqdm_manager = pool._tqdm_manager
            try:
                kwargs.setdefault('total', len(iterable))
            except TypeError:
                pass
            self._tqdm_id = self._tqdm_manager.open(**kwargs)
            if verbose > 1:
                kwargs = kwargs.copy()
                if mode == 'relative':
                    if 'total' in kwargs:
                        kwargs['total'] //= pool._processes
                    kwargs['adjust'] = True
                desc = kwargs.pop('desc') + '-%d' if 'desc' in kwargs else '%d'
                self._tqdm_id_array = tuple(
                    self._tqdm_manager.open(desc=desc % i, **kwargs) for i in range(pool._processes)
                )
        return self
    def __exit__(self, exc_type, exc_value, traceback):
        _, count_step, _, verbose, _, _ = self._args
        if verbose > 0:
            if (
                (task_counts := getattr(self, '_task_counts', None)) 
            and (n := sum(c % count_step for c in task_counts))
            ):
                self._tqdm_manager.update(self._tqdm_id, n)
                if verbose > 1:
                    for i, c in zip(self._tqdm_id_array, task_counts):
                        self._tqdm_manager.update(i, c % count_step)
            self._tqdm_manager.close(self._tqdm_id)
            if verbose > 1:
                for i in self._tqdm_id_array:
                    self._tqdm_manager.close(i)

class PoolManager(Manager):
    def _finalize_start(self, reader):
        thread = threading.Thread(target=Manager._finalize_start, args=(self, reader))
        thread.start()
        return thread

class PoolProxy:
    def __init__(self, pool, proxy_array):
        assert all(
            isinstance(proxy, BaseProxy) and manager._id == proxy._manager._id 
            for manager, proxy in zip(pool._pool, proxy_array, strict=True)
        )
        self._pool = pool
        self._proxy = tuple(proxy.__flex__ for proxy in proxy_array)
    def __getitem__(self, item):
        return self._proxy[item]
    def __call__(self, *args, **kwargs):
        return type(self)(self._pool, [proxy(*args, **kwargs) for proxy in self._proxy])
    def __len__(self):
        return len(self._proxy)
    def __iter__(self):
        return iter(self._proxy)
    @classmethod
    def _call_wrap(cls, obj, method, args, kwargs):
        match method:
            case '__getattr__':
                assert not kwargs
                return getattr(obj, *args)
            case '__setattr__':
                assert not kwargs
                return setattr(obj, *args)
            case '__delattr__':
                assert not kwargs
                return delattr(obj, *args)
            case '#self':
                assert not args and not kwargs
                return obj
            case _:
                return getattr(obj, method)(*args, **kwargs)
    def map_call(self, name, *args, **kwargs):
        return self._pool.applymap(type(self)._call_wrap, args=(self, name, args, kwargs))
    def map_call_async(self, name, *args, **kwargs):
        return self._pool.applymap_async(type(self)._call_wrap, args=(self, name, args, kwargs))
    @property
    def values(self):
        return self.map_call_async('#self').get()
    @values.setter
    def values(self, values):
        for proxy, value in zip(self._proxy, values, strict=True):
            proxy.__self__ = value
    def __str__(self):
        return '[%s]' % ', '.join(map(str, self._proxy))
    def __repr__(self):
        classes = tuple(proxy.__class__._id.__name__ for proxy in self._proxy)
        classes = '(%s,)*%d' % (classes[0], len(classes)) if len(set(classes)) == 1 else '(%s)' % ','.join(classes)
        ids = tuple(proxy._id for proxy in self._proxy)
        return "<proxy %s at pool 0x%x | id=%r>" % (classes, id(self._pool), ids)
    def __reduce_ex__(self, protocol):
        active = [
            i for i, proxy in enumerate(self._proxy)
            if getattr(proxy._manager._tls, 'pipe_status', None) is not None
        ]
        match len(active):
            case 1:
                active = active[0]
                proxy = self._proxy[active]
                if proxy._manager._tls.pipe_status != 'remote_send':
                    raise pickle.PickleError
                return proxy.__reduce_ex__(protocol)
            case 0 if get_spawning_popen() is not None:
                return type(self), (self._proxy,)
            case _:
                raise pickle.PickleError

class ManagerPoolProxyMethod:
    def __init__(self, name):
        self.__name__ = name
        self.__doc__ = None
    def __call__(self, pool, *args, **kwargs):
        return PoolProxy(pool, tuple(getattr(manager, self.__name__)(*args, **kwargs) for manager in pool._pool))
    from .._small_functions_ import method_getter as __get__

class ManagerPool:
    def __init__(self, processes, address, authkey, serializer, ctx):
        if not isinstance(processes, int) or processes <= 0:
            raise TypeError
        if isinstance(address, (str, bytes)):
            raise TypeError
        if address is None:
            address = [None] * processes
        if len(address) != processes:
            raise ValueError
        if authkey is None:
            authkey = current_process().authkey
        authkey = AuthenticationString(authkey)
        self._processes = processes
        self._pool = tuple(
            PoolManager(address=adr, authkey=authkey, serializer=serializer, ctx=ctx) 
            for adr in address
        )
        self._authkey = authkey
        self._serializer = serializer
        self._ctx = ctx
        self._state = State()
        self._state.value = State.INITIAL
        self._task_queue = self._ctx.Queue()
        self._mutex = threading.RLock()
        self._cache = {}
        self._is_local = True
        util.register_after_fork(self, type(self)._at_fork_reinit)
    @property
    def server(self):
        with self._mutex:
            self._assert_running()
            try:
                server = self._server
            except AttributeError:
                self.__server_init__()
                server = self._server
            else:
                if server._stop_event.is_set():
                    self.__server_init__()
        return server.__remote__
    @property
    def _tqdm_manager(self):
        with self._mutex:
            try:
                return self._tqdm_manager_
            except AttributeError:
                self._tqdm_manager_ = tqdm_manager = self.server.tqdm_manager()
                return tqdm_manager
    def _assert_running(self):
        if self._state.value != State.STARTED:
            raise ValueError("Pool not running")
    def __server_init__(self):
        cls = type(self)
        self._server = server = Server(None, self._authkey, self._serializer)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        set_result = server('executable', ..., self._set_result)
        events = [threading.Event() for _ in range(self._processes)]
        proxy_events = [server(event) for event in events]
        for manager, proxy_event in zip(self._pool, proxy_events):
            manager.run(cls._task_queue_initializer, set_result, proxy_event)
        if not all_event(events, timeout=1.).wait(timeout=1.):
            raise TimeoutError
        self.shutdown_server = util.Finalize(
            self, cls._finalize_server,
            args=(self._pool, server, self._mutex),
            exitpriority=3
        )
    @classmethod
    def _finalize_server(cls, managers, server, mutex):
        with mutex:
            events = [threading.Event() for _ in range(len(managers))]
            proxy_events = [server(event) for event in events]
            for manager, proxy_event in zip(managers, proxy_events):
                manager.run(cls._task_queue_finalizer, server._id, proxy_event)
            all_event(events, timeout=1.).wait(timeout=1.)
            server._stop_event.set()
    @classmethod
    def _at_fork_reinit(cls, self):
        self._mutex = threading.RLock()
        self._cache = {}
        self._is_local = False
        for attr in ('_server', 'shutdown_server'):
            try:
                delattr(self, attr)
            except AttributeError:
                pass
    @classmethod
    def _task_queue_initializer(cls, set_result, event):
        global _namespace
        server = set_result._manager
        _namespace.server[server._id] = server
        _namespace.set_result[server._id] = set_result
        if _namespace.start_task_queue.acquire(blocking=False):
            threading.Thread(target=cls._start_task_queue, daemon=True).start()
        event.set()
    @classmethod
    def _task_queue_finalizer(cls, id, event):
        global _namespace
        del _namespace.server[id]
        del _namespace.set_result[id]
        event.set()
    @classmethod
    def _reconstruct(cls, *state):
        self = object.__new__(cls)
        (
            self._processes, self._pool, self._authkey, self._serializer, 
            self._ctx, self._state, self._task_queue
        ) = state
        self._mutex = threading.RLock()
        self._cache = {}
        self._is_local = False
        return self
    def __reduce_ex__(self, protocol):
        if get_spawning_popen() is None:
            raise pickle.PickleError('Can only pickle ManagerPool during child process spawning.')
        return type(self)._reconstruct, (
            self._processes, self._pool, self._authkey, self._serializer, 
            self._ctx, self._state, self._task_queue
        )
    def __getitem__(self, item):
        return self._pool[item]
    def __iter__(self):
        return iter(self._pool)
    def __len__(self):
        return self._processes
    def __call__(self, *args):
        return PoolProxy(self, [manager(*args) for manager in self._pool])
    def __enter__(self):
        if self._is_local:
            with self._mutex:
                if self._state.value == State.INITIAL:
                    self._start()
        if self._state.value != State.STARTED:
            if self._state.value == State.INITIAL:
                raise ProcessError("Unable to start server")
            elif self._state.value == State.SHUTDOWN:
                raise ProcessError("Manager has shut down")
            else:
                raise ProcessError("Unknown state {!r}".format(self._state.value))
        return self
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
    def close(self):
        with self._mutex:
            if (shutdown_server := getattr(self, 'shutdown_server', None)) is not None:
                shutdown_server()
            self.shutdown()
    def join(self, timeout=None):
        for manager in self._pool:
            manager.join(timeout=timeout)
    class _initializer:
        def __init__(self, initializer, initargs, namespace):
            self._initializer = initializer
            self._args = initargs
            self._namespace = namespace
        def __call__(self):
            global _namespace
            _namespace = self._namespace
            _namespace.start_task_queue = threading.BoundedSemaphore(1)
            if (initialize := self._initializer):
                initialize(*self._args)
    @classmethod
    def _finalizer(cls, managers, state, mutex):
        with mutex:
            for manager in managers:
                manager.shutdown()
            state.value = State.SHUTDOWN
    def start(self, initializer=None, initargs=(), globals=()):
        if not self._is_local:
            raise ProcessError("Cannot start ManagerPool from a different process")
        with self._mutex:
            self._start(initializer, initargs, globals)
    def _start(self, initializer=None, initargs=(), globals=()):
        if self._state.value != State.INITIAL:
            if self._state.value == State.STARTED:
                raise ProcessError("Already started ManagerPool")
            elif self._state.value == State.SHUTDOWN:
                raise ProcessError("ManagerPool has shut down")
            else:
                raise ProcessError("Unknown state {!r}".format(self._state.value))
        namespace_dict = dict(
            globals=tuple(globals),
            task_queue=self._task_queue, 
            server={}, 
            set_result={},
            map_cache={}
        )
        start_threads = [
            manager.start(initializer=type(self)._initializer(
                initializer, initargs, SimpleNamespace(**namespace_dict, id=id)
            ))
            for id, manager in enumerate(self._pool)
        ]
        for thread in start_threads:
            thread.join()
        self.shutdown = util.Finalize(
            self, type(self)._finalizer,
            args=(self._pool, self._state, self._mutex),
            exitpriority=2
        )
        self._state.value = State.STARTED
    def _set_result(self, job, msg):
        success, value = msg
        if success:
            self._cache[job]._set(None, (True, value))
        else:
            self._cache[job]._set(None, (False, convert_to_error(*value)))
    @classmethod
    def _start_task_queue(cls):
        _task_queue = _namespace.task_queue
        _set_result = _namespace.set_result
        while True:
            f = args = kwargs = job = id = msg = None
            try:
                f, args, kwargs, job, id = _task_queue.get()
            except Exception as e:
                if id is None:
                    util.debug('task queue got %s -- exiting' % e.__class__.__name__)
                    return
                _set_result[id](job, (False, ('#ERROR', (type(e), str(e), format_exc()))))
            else:
                try:
                    _set_result[id](job, (True, f(*args, **kwargs)))
                except Exception as e:
                    _set_result[id](job, (False, ('#ERROR', (type(e), str(e), format_exc()))))
    def applymap(self, f, args=(), kwds={}, varargs=None, varkwds=None):
        self._assert_running()
        if varargs is None:
            varargs = (() for _ in range(self._processes))
        if varkwds is None:
            varkwds = ({} for _ in range(self._processes))
        return [
            manager.call(f, *a, *args, **k, **kwds) 
            for manager, a, k in zip(self._pool, varargs, varkwds, strict=True)
        ]
    @classmethod
    def _manager_apply(cls, manager, f, args, kwds, result):
        try:
            value = manager.call(f, *args, **kwds)
        except Exception as e:
            result._set(None, (False, e))
        else:
            result._set(None, (True, value))
    @classmethod
    def _manager_apply_async_wrap(cls, f, args, kwds, id, job):
        _set_result = _namespace.set_result
        try:
            _set_result[id](job, (True, f(*args, **kwds)))
        except Exception as e:
            _set_result[id](job, (False, ('#ERROR', (type(e), str(e), format_exc()))))
    @classmethod
    def _manager_apply_async(cls, server, manager, f, args, kwds, result):
        manager.run(cls._manager_apply_async_wrap, f, args, kwds, server._id, result._job)
    def applymap_async(self, f, args=(), kwds={}, varargs=None, varkwds=None, callback=None, error_callback=None):
        cls = type(self)
        server = self.server
        if varargs is None:
            varargs = (() for _ in range(self._processes))
        if varkwds is None:
            varkwds = ({} for _ in range(self._processes))
        results = [AsyncResult(self, callback, error_callback) for _ in range(self._processes)]
        result = AsyncList(self, callback, error_callback, childs=results)
        for manager, r, a, k in zip(self._pool, results, varargs, varkwds, strict=True):
            cls._manager_apply_async(server, manager, f, (*a, *args), {**k, **kwds}, r)
        return result
    @classmethod
    def _get_globals(cls):
        try:
            return _namespace.proxy_globals
        except AttributeError:
            _namespace.proxy_globals = globals = tuple(_namespace.manager(obj) for obj in _namespace.globals)
            return globals
    @property
    def globals(self):
        return tuple(PoolProxy(self, proxies) for proxies in zip(*self.applymap_async(type(self)._get_globals).get()))
    def apply_async(self, f, args=(), kwds={}, callback=None, error_callback=None):
        server = self.server
        result = AsyncResult(self, callback, error_callback)
        self._task_queue.put((f, args, kwds, result._job, server._id))
        return result
    def apply(self, f, args=(), kwds={}):
        return self.apply_async(f, args, kwds).get()
    @classmethod
    def _map_initialize(cls, func, chunk_func, job, tqdm_manager, tqdm_id, count_step):
        counter = _count_() if tqdm_manager is not None else None
        _namespace.map_cache[job] = (
            func, chunk_func, tqdm_manager, tqdm_id, count_step, counter
        )
    @classmethod
    def _map_worker_generator(cls, chunk, func, tqdm_manager, tqdm_id, count_step, counter):
        if tqdm_manager is None or not tqdm_id:
            yield from map(func, chunk)
            return
        elif count_step == 1:
            for item in chunk:
                yield func(item)
                for i in tqdm_id:
                    tqdm_manager.update(i)
            return
        else:
            for item in chunk:
                yield func(item)
                if not ((next(counter) + 1) % count_step):
                    for i in tqdm_id:
                        tqdm_manager.update(i, count_step)
            return
    @classmethod
    def _map_worker(cls, chunk, job):
        (
            func, chunk_func, tqdm_manager, tqdm_id, count_step, counter
        ) = _namespace.map_cache[job]
        values = cls._map_worker_generator(
            chunk, func, tqdm_manager, tqdm_id, count_step, counter
        )
        return chunk_func(chunk, values)
    @classmethod
    def _map_finalize(cls, job):
        return next(_namespace.map_cache.pop(job)[-1])
    @classmethod
    def _map_result_transform(cls, value):
        return list(chain.from_iterable(value))
    class _map_context:
        def __init__(self, pool, func, chunk_func, job, tqdm_contex):
            self._args = pool, func, chunk_func, job, tqdm_contex
        def start(self):
            pool, func, chunk_func, job, tqdm_contex = self._args
            tqdm_contex.__enter__()
            pool.applymap_async(type(pool)._map_initialize, varargs=(
                (func, chunk_func, job, *tqdm_args) for tqdm_args in tqdm_contex._map_args
            )).get()
        def __enter__(self):
            self.start()
            return self
        def __exit__(self, exc_type, exc_val, exc_tb):
            pool, func, chunk_func, job, tqdm_contex = self._args
            try:
                tqdm_contex._task_counts = pool.applymap_async(type(pool)._map_finalize, (job,)).get()
            finally:
                return tqdm_contex.__exit__(exc_type, exc_val, exc_tb)
        def close(self):
            self.__exit__(None, None, None)
    def map_async(
        self, func, iterable, const_args=(), const_kwargs={}, *, filter=None, chunksize=None, 
        callback=None, error_callback=None, verbose=0, **kwargs
    ):
        cls = type(self)
        server = self.server
        iterable, chunksize, count_step = TqdmContext.process_args(
            iterable, self._processes, chunksize, verbose, kwargs
        )
        if const_args or const_kwargs:
            func = rpartial(func, *const_args, **const_kwargs)
        result = AsyncNode(
            self, callback, error_callback, 
            cls._map_result_transform
        )
        job = result._job
        tqdm_contex = TqdmContext(
            self, count_step, iterable, 
            verbose, kwargs, kwargs.pop('mode', 'absolute')
        )
        chunk_func = partial(_list_chunk_func, filter_func=filter)
        scope = cls._map_context(self, func, chunk_func, job, tqdm_contex)
        scope.start()
        try:
            results = [
                self.apply_async(cls._map_worker, args=(chunk, job)) 
                for chunk in batch_generator(iterable, chunksize)
            ]
        except:
            scope.close()
            raise
        else:
            result._extend_nodes(results)
            result._finally_callback = scope.close
            return result
    def map(self, func, iterable, const_args=(), const_kwargs={}, *, filter=None, chunksize=None, verbose=0, **kwargs):
        return self.map_async(
            func, iterable, const_args=const_args, const_kwargs=const_kwargs, filter=filter,
            chunksize=chunksize, verbose=verbose, **kwargs
        ).get()
    def imap(self, func, iterable, const_args=(), const_kwargs={}, *, filter=None, chunksize=1, verbose=0, **kwargs):
        cls = type(self)
        server = self.server
        iterable, chunksize, count_step = TqdmContext.process_args(
            iterable, self._processes, chunksize, verbose, kwargs
        )
        if const_args or const_kwargs:
            func = rpartial(func, *const_args, **const_kwargs)
        job = next(_job_counter)
        tqdm_contex = TqdmContext(
            self, count_step, iterable, 
            verbose, kwargs, kwargs.pop('mode', 'absolute')
        )
        chunk_func = partial(_list_chunk_func, filter_func=filter)
        with cls._map_context(self, func, chunk_func, job, tqdm_contex):
            results = [
                self.apply_async(cls._map_worker, args=(chunk, job)) 
                for chunk in batch_generator(iterable, chunksize)
            ]
            for result in results:
                yield from result.get()
    def imap_unordered(self, func, iterable, const_args=(), const_kwargs={}, *, filter=None, chunksize=1, verbose=0, **kwargs):
        cls = type(self)
        server = self.server
        iterable, chunksize, count_step = TqdmContext.process_args(
            iterable, self._processes, chunksize, verbose, kwargs
        )
        if const_args or const_kwargs:
            func = rpartial(func, *const_args, **const_kwargs)
        job = next(_job_counter)
        self._cache[job] = queue = Queue()
        tqdm_contex = TqdmContext(
            self, count_step, iterable, 
            verbose, kwargs, kwargs.pop('mode', 'absolute')
        )
        chunk_func = partial(_list_chunk_func, filter_func=filter)
        with cls._map_context(self, func, chunk_func, job, tqdm_contex):
            num_chunks = 0
            for chunk in batch_generator(iterable, chunksize):
                result = AsyncResult(self, parent=job)
                self._task_queue.put((cls._map_worker, (chunk, job), {}, result._job, server._id))
                num_chunks += 1
            for _ in range(num_chunks):
                yield from queue.get().get()
    class _star_wrap:
        def __init__(self, f):
            self._f = f
        def __call__(self, item, *args, **kwargs):
            return self._f(*item, *args, **kwargs)
    def starmap_async(self, func, iterable, const_args=(), const_kwargs={}, *, filter=None, chunksize=None, verbose=0, **kwargs):
        func = type(self)._star_wrap(func)
        return self.map_async(
            func, iterable, const_args=const_args, const_kwargs=const_kwargs, filter=filter,
            chunksize=chunksize, verbose=verbose, **kwargs
        )
    def starmap(self, func, iterable, const_args=(), const_kwargs={}, *, filter=None, chunksize=None, verbose=0, **kwargs):
        return self.starmap_async(
            func, iterable, const_args=const_args, const_kwargs=const_kwargs, filter=filter,
            chunksize=chunksize, verbose=verbose, **kwargs
        ).get()
    def starimap(self, func, iterable, const_args=(), const_kwargs={}, *, filter=None, chunksize=None, verbose=0, **kwargs):
        func = type(self)._star_wrap(func)
        yield from self.imap(
            func, iterable, const_args=const_args, const_kwargs=const_kwargs, filter=filter,
            chunksize=chunksize, verbose=verbose, **kwargs
        )
    def dictmap(self, func, iterable, const_args=(), const_kwargs={}, *, filter=None, chunksize=1, verbose=0, **kwargs):
        cls = type(self)
        server = self.server
        iterable, chunksize, count_step = TqdmContext.process_args(
            iterable, self._processes, chunksize, verbose, kwargs
        )
        if const_args or const_kwargs:
            func = rpartial(func, *const_args, **const_kwargs)
        job = next(_job_counter)
        tqdm_contex = TqdmContext(
            self, count_step, iterable, 
            verbose, kwargs, kwargs.pop('mode', 'absolute')
        )
        chunk_func = partial(_list_chunk_func if filter is None else _dict_chunk_func, filter_func=filter)
        with cls._map_context(self, func, chunk_func, job, tqdm_contex):
            results = [
                self.apply_async(cls._map_worker, args=(chunk, job)) 
                for chunk in batch_generator(iterable, chunksize)
            ]
            if filter is None:
                return dict(zip(iterable, chain.from_iterable(result.get() for result in results)))
            else:
                return dict(chain.from_iterable(result.get() for result in results))
    def setmap(self, func, iterable, const_args=(), const_kwargs={}, *, filter=None, chunksize=1, verbose=0, **kwargs):
        cls = type(self)
        server = self.server
        iterable, chunksize, count_step = TqdmContext.process_args(
            iterable, self._processes, chunksize, verbose, kwargs
        )
        if const_args or const_kwargs:
            func = rpartial(func, *const_args, **const_kwargs)
        job = next(_job_counter)
        tqdm_contex = TqdmContext(
            self, count_step, iterable, 
            verbose, kwargs, kwargs.pop('mode', 'absolute')
        )
        chunk_func = partial(_set_chunk_func, filter_func=filter)
        with cls._map_context(self, func, chunk_func, job, tqdm_contex):
            results = [
                self.apply_async(cls._map_worker, args=(chunk, job)) 
                for chunk in batch_generator(iterable, chunksize)
            ]
            return set(chain.from_iterable(result.get() for result in results))
    def numpymap(self, func, iterable, const_args=(), const_kwargs={}, *, filter=None, dtype=None, chunksize=1, verbose=0, **kwargs):
        cls = type(self)
        server = self.server
        iterable, chunksize, count_step = TqdmContext.process_args(
            iterable, self._processes, chunksize, verbose, kwargs
        )
        if const_args or const_kwargs:
            func = rpartial(func, *const_args, **const_kwargs)
        job = next(_job_counter)
        tqdm_contex = TqdmContext(
            self, count_step, iterable, 
            verbose, kwargs, kwargs.pop('mode', 'absolute')
        )
        chunk_func = partial(_numpy_chunk_func, dtype=dtype, filter_func=filter)
        with cls._map_context(self, func, chunk_func, job, tqdm_contex):
            results = [
                self.apply_async(cls._map_worker, args=(chunk, job)) 
                for chunk in batch_generator(iterable, chunksize)
            ]
            from numpy import concatenate
            return concatenate([result.get() for result in results])
    def seriesmap(self, func, iterable, const_args=(), const_kwargs={}, *, filter=None, dtype=None, chunksize=1, verbose=0, **kwargs):
        cls = type(self)
        server = self.server
        iterable, chunksize, count_step = TqdmContext.process_args(
            iterable, self._processes, chunksize, verbose, kwargs
        )
        if const_args or const_kwargs:
            func = rpartial(func, *const_args, **const_kwargs)
        job = next(_job_counter)
        tqdm_contex = TqdmContext(
            self, count_step, iterable, 
            verbose, kwargs, kwargs.pop('mode', 'absolute')
        )
        chunk_func = partial(_numpy_chunk_func if filter is None else _series_chunk_func, dtype=dtype, filter_func=filter)
        with cls._map_context(self, func, chunk_func, job, tqdm_contex):
            results = [
                self.apply_async(cls._map_worker, args=(chunk, job)) 
                for chunk in batch_generator(iterable, chunksize)
            ]
            if filter is None:
                from numpy import concatenate
                from pandas import Series
                return Series(concatenate([result.get() for result in results]), index=iterable)
            else:
                from pandas import concat
                return concat([result.get() for result in results])
    def dataframemap(
        self, func, iterable, const_args=(), const_kwargs={}, *, 
        index=None, columns=None, items=False, axis=0, filter=None, dtype=None, chunksize=1, verbose=0, **kwargs
    ):
        iterable, keys = _dataframe_process_iterable(iterable, axis, index, columns, items)
        cls = type(self)
        server = self.server
        iterable, chunksize, count_step = TqdmContext.process_args(
            iterable, self._processes, chunksize, verbose, kwargs
        )
        if not items:
            func = partial(_row_worker_wrap, func)
        if const_args or const_kwargs:
            func = rpartial(func, *const_args, **const_kwargs)
        job = next(_job_counter)
        tqdm_contex = TqdmContext(
            self, count_step, iterable, 
            verbose, kwargs, kwargs.pop('mode', 'absolute')
        )
        chunk_func = partial(_dataframe_chunk_func, axis=axis, keys=keys, dtype=dtype, filter_func=filter)
        with cls._map_context(self, func, chunk_func, job, tqdm_contex):
            results = [
                self.apply_async(cls._map_worker, args=(chunk, job)) 
                for chunk in batch_generator(iterable, chunksize)
            ]
            from pandas import concat
            return concat([result.get() for result in results], axis=1 - axis)
    @classmethod
    def _qmap_(cls, task, queue, out_queue, stop_event, semaphore, timeout, tqdm_manager, tqdm_id, count_step):
        counter = _count_() if tqdm_manager is not None else None
        closed = False
        if out_queue is None:
            while True:
                try:
                    if semaphore is not None:
                        if not semaphore.acquire(timeout=timeout):
                            continue
                    item = queue.get(not closed, timeout)
                except Empty:
                    if closed or stop_event.is_set():
                        if not closed:
                            closed = True
                            continue
                        if counter and (remain := next(counter) % count_step):
                            for i in tqdm_id:
                                tqdm_manager.update(i, remain)
                        break
                except Exception as e:
                    import warnings
                    warnings.warn('Exception occured when trying to get an item from the queue : ' + repr(e))
                    raise e
                else:
                    try:
                        task(item)
                    except PutBackItem:
                        queue.put(item)
                    except SkipItem:
                        pass
                    except Exception as e:
                        import warnings
                        warnings.warn('Exception occured when trying to apply task to item : ' + repr(e))
                        raise e
                    else:
                        if counter and not ((next(counter) + 1) % count_step):
                            for i in tqdm_id:
                                tqdm_manager.update(i, count_step)
                finally:
                    if semaphore is not None:
                        semaphore.release()
        else:
            while True:
                try:
                    if semaphore is not None:
                        if not semaphore.acquire(timeout=timeout):
                            continue
                    item = queue.get(not closed, timeout)
                except Empty:
                    if closed or stop_event.is_set():
                        if not closed:
                            closed = True
                            continue
                        if counter and (remain := next(counter) % count_step):
                            for i in tqdm_id:
                                tqdm_manager.update(i, remain)
                        break
                else:
                    try:
                        out_queue.put(task(item))
                    except PutBackItem:
                        queue.put(item)
                    except SkipItem:
                        pass
                    else:
                        if counter and not ((next(counter) + 1) % count_step):
                            for i in tqdm_id:
                                tqdm_manager.update(i, count_step)
                finally:
                    if semaphore is not None:
                        semaphore.release()
    class _QApply_:
        def __init__(self, pool, tqdm_context, args):
            _, queue, out_queue, stop_event, semaphore, _ = args
            self._pool = pool
            self._tqdm_context = tqdm_context
            self._args = args
            if isinstance(queue, BaseProxy) and queue._manager.is_local():
                queue = queue.__self__
            self._queue = queue
            if out_queue is not None:
                if isinstance(out_queue, BaseProxy) and out_queue._manager.is_local():
                    out_queue = out_queue.__self__
                self._out_queue = out_queue
            if semaphore is not None:
                if isinstance(semaphore, BaseProxy) and semaphore._manager.is_local():
                    semaphore = semaphore.__self__
                self._semaphore = semaphore
            if stop_event is not None:
                if isinstance(stop_event, BaseProxy) and stop_event._manager.is_local():
                    stop_event = stop_event.__self__
                self._stop_event = stop_event
        @property
        def input(self):
            return self._queue
        @property
        def output(self):
            return self._out_queue
        @property
        def semaphore(self):
            return self._semaphore
        @property
        def stop_event(self):
            return self._stop_event
        def put(self, item, block=True, timeout=None):
            if not block or timeout is not None:
                try:
                    self._queue.put(item, block, timeout)
                except Full:
                    if self.ready() and not self.successful():
                        self.join()
                    else:
                        raise Full from None
            else:
                while not self.ready():
                    try:
                        self._queue.put(item, True, 1.)
                    except Full:
                        pass
                    else:
                        break
                else:
                    if self.successful():
                        raise RuntimeError
                    else:
                        self.join()
        def get(self, block=True, timeout=None):
            if not hasattr(self, '_task'):
                return self._out_queue.get(block, timeout)
            if not block or timeout is not None:
                try:
                    return self._out_queue.get(block, timeout)
                except Empty:
                    if self.ready() and not self.successful():
                        self.join()
                    else:
                        raise Empty from None
            else:
                while True:
                    try:
                        return self._out_queue.get(True, 1.)
                    except Empty:
                        if self.ready() and not self.successful():
                            self.join()
        def fetch(self, size=None, *, block=True, timeout=None, raise_empty=False):
            if size is None:
                size = float('inf')
                raise_empty=False
            result = []
            if not block or (size == float('inf') and timeout is None):
                while len(result) < size:
                    try:
                        result.append(self.get(False))
                    except Empty:
                        break
            elif timeout is None:
                for _ in range(size):
                    result.append(self.get(True))
            else:
                t0 = perf_counter()
                while len(result) < size and (t := timeout - perf_counter() + t0) > 0:
                    try:
                        result.append(self.get(True, t))
                    except Empty:
                        break
            if raise_empty and len(result) < size:
                raise Empty
            return result
        def fetch_all(self):
            self.close()
            result = []
            while not self.ready():
                result.extend(self.fetch(timeout=1.))
            result.extend(self.fetch())
            return result
        def acquire(self, block=True, timeout=None):
            return self._semaphore.acquire(block, timeout)
        def release(self, block=True, timeout=None):
            return self._semaphore.release(block, timeout)
        def __enter__(self):
            pool = self._pool
            server = pool.server
            args = self._args
            self._tqdm_context.__enter__()
            self._task = pool.applymap_async(type(pool)._qmap_, varargs=[
                (*args, *tqdm_args) for tqdm_args in self._tqdm_context._map_args
            ])
            self._task._finally_callback = lambda: self._tqdm_context.__exit__(None, None, None)
        def close(self):
            if hasattr(self, '_stop_event'):
                self._stop_event.set()
                del self._queue, self._stop_event
                if hasattr(self, '_semaphore'):
                    del self._semaphore
        def join(self):
            if hasattr(self, '_task'):
                self._task.get()
        def ready(self):
            return self._task.ready() if hasattr(self, '_task') else self._ready
        def successful(self):
            return self._task.successful() if hasattr(self, '_task') else self._successful
        def __exit__(self, exc_type, exc_value, traceback):
            self.close()
            self.join()
            self._ready = True
            self._successful = self._task.successful()
            del self._tqdm_context, self._args, self._task
    def qmap(
        self, func, queue=None, const_args=(), const_kwargs={}, *, out_queue=None, 
        semaphore=None, stop_event=None, timeout=1e-2, verbose=0, **kwargs
    ):
        server = self.server
        _, _, count_step = TqdmContext.process_args(
            None, self._processes, 1, verbose, kwargs
        )
        if const_args or const_kwargs:
            func = rpartial(func, *const_args, **const_kwargs)
        queue = (
            server.Queue() if queue is None 
            else server.Queue(queue) if isinstance(queue, int)
            else server(queue) if isinstance(queue, Queue) 
            else queue
        )
        out_queue = (
            server.Queue() if out_queue is True
            else server(out_queue) if isinstance(out_queue, Queue)
            else out_queue
        )
        semaphore = (
            server.BoundedSemaphore(semaphore) 
            if isinstance(semaphore, int) and semaphore > 0 
            else server(semaphore) if isinstance(semaphore, threading.Semaphore)
            else semaphore
        )
        stop_event = (
            server.Event() if stop_event is None
            else server(stop_event) if isinstance(stop_event, threading.Event)
            else stop_event
        )
        args = (func, queue, out_queue, stop_event, semaphore, timeout)
        tqdm_context = TqdmContext(
            self, count_step, None, 
            verbose, kwargs, kwargs.pop('mode', 'absolute')
        )
        return type(self)._QApply_(self, tqdm_context, args)
    for name in set(_PROXY_BUILTIN_CLASS_) - {'map'}:
        locals()[name] = ManagerPoolProxyMethod(name)
    del name

