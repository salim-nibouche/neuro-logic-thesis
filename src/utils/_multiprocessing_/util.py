
import sys, weakref, threading, itertools
from functools import update_wrapper
from multiprocessing.util import ForkAwareThreadLock as ForkAwareLock, ForkAwareLocal, register_after_fork, info

from ..resource import ncpu

_is_child = False

_afterspawn_registry = weakref.WeakValueDictionary()
_afterspawn_counter = itertools.count()

def _run_after_spawners(process, start_method):
    try:
        afterspawn_registry = process._afterspawn_registry
    except AttributeError:
        assert start_method != 'spawn'
        return
    else:
        assert start_method == 'spawn'
        del process._afterspawn_registry
    items = list(afterspawn_registry.items())
    items.sort()
    for (index, ident, func), obj in items:
        try:
            func(obj)
        except Exception as e:
            info('after spawner raised exception %s', e)

def register_after_spawn(obj, func):
    _afterspawn_registry[(next(_afterspawn_counter), id(obj), func)] = obj

_lock_ = ForkAwareLock()
_at_start_registry = []
_at_end_registry = []

def register_at_start(*args):
    with _lock_:
        _at_start_registry.extend(args)

def register_at_end(*args):
    with _lock_:
        _at_end_registry.extend(args)

def get_starters():
    with _lock_:
        return list(_at_start_registry)

def get_finalizers():
    with _lock_:
        return list(_at_end_registry)

def __PROCESS_INIT__(process):
    global _is_child, ncpu
    _is_child = True
    ncpu = 1
    from .context import get_context
    start_method = get_context(process._start_method)._name
    for callback in _at_start_registry:
        callback(process, start_method)

def __PROCESS_DEL__(process):
    from .context import get_context
    start_method = get_context(process._start_method)._name
    for callback in _at_end_registry:
        callback(process, start_method)

register_at_start(_run_after_spawners)

class ForkAwareRLock(object):
    def __init__(self):
        self._lock = threading.RLock()
        self.acquire = self._lock.acquire
        self.release = self._lock.release
        register_after_fork(self, ForkAwareRLock._at_fork_reinit)
    def _at_fork_reinit(self):
        self._lock._at_fork_reinit()
    def __enter__(self):
        return self._lock.__enter__()
    def __exit__(self, *args):
        return self._lock.__exit__(*args)

class Counter:
    def __init__(self, ctx, start):
        self._lock = ctx.Lock()
        self._value = ctx.Value('I', start, lock=False)
    def increment(self, step=1):
        _value = self._value
        with self._lock:
            _value.value += step
    def decrement(self, step=1):
        _value = self._value
        with self._lock:
            _value.value -= step
    def increment_return(self, step=1):
        _value = self._value
        with self._lock:
            _value.value = (value := _value.value) + step
        return value
    def decrement_return(self, step=1):
        _value = self._value
        with self._lock:
            _value.value = value = _value.value - step
        return value
    def get(self):
        with self._lock:
            return self._value.value
    def set(self, value):
        with self._lock:
            self._value.value = value
    def __repr__(self):
        return '%s(%r)' % (self.__class__.__name__, self.value)
    value = property(get, set)

class EventArray:
    def __init__(self, ctx, size):
        self._ctx = ctx
        self._size = size
        self._false = [ctx.BoundedSemaphore(1) for _ in range(size)]
        self._true = [ctx.BoundedSemaphore(1) for _ in range(size)]
        self._locked = [ctx.BoundedSemaphore(1) for _ in range(size)]
        for id in range(size):
            self._true[id].acquire()
            self._locked[id].acquire()
    def __getitem__(self, id):
        if isinstance(id, int):
            return None if self._locked[id].get_value() else self._true[id].get_value()
        else:
            return [None if self._locked[i].get_value() else self._true[i].get_value() for i in range(self._size)[id]]
    def __setitem__(self, id, bool):
        if bool is None:
            raise ValueError
        set = (self.set if bool else self.clear)
        if isinstance(id, int):
            set(id)
        else:
            for i in range(self._size)[id]:
                set(i)
    def set(self, id=0, block=False, timeout=None):
        if self._locked[id].get_value():
            self._true[id].release()
            self._locked[id].acquire()
        else:
            if self._false[id].acquire(block=block, timeout=timeout):
                self._true[id].release()
    def clear(self, id=0, block=False, timeout=None):
        if self._locked[id].get_value():
            self._false[id].release()
            self._locked[id].acquire()
        else:
            if self._true[id].acquire(block=block, timeout=timeout):
                self._false[id].release()
    def wait(self, id=0, timeout=None):
        if self._true[id].acquire(timeout=timeout):
            self._true[id].release()
            return True
        return False
    def wait_false(self, id=0, timeout=None):
        if self._false[id].acquire(timeout=timeout):
            self._false[id].release()
            return True
        return False
    def acquire_true(self, id=0, block=True, timeout=None):
        bool = self._true[id].acquire(block=block, timeout=timeout)
        if bool:
            self._locked[id].release()
        return bool
    def acquire_false(self, id=0, block=True, timeout=None):
        bool = self._false[id].acquire(block=block, timeout=timeout)
        if bool:
            self._locked[id].release()
        return bool
    def acquire(self, id=0, block=True, timeout=None):
        if self._true[id].acquire(block=block, timeout=timeout):
            self._false[id].release()
            return True
        return False
    def release(self, id=0, block=True, timeout=None):
        if self._false[id].acquire(block=block, timeout=timeout):
            self._true[id].release()
            return True
        return False


def _set_stdout_(stdout, process, start_method):
    if start_method == 'spawn':
        if isinstance(stdout, str):
            stdout = open(stdout, 'a')
        sys.stdout = stdout

def _set_stderr_(stderr, process, start_method):
    if start_method == 'spawn':
        if isinstance(stderr, str):
            stderr = open(stderr, 'a')
        sys.stderr = stderr

def set_stdout(stdout):
    from functools import partial
    _set_stdout_(stdout, None, 'spawn')
    register_at_start(partial(_set_stdout_, stdout))

def set_stderr(stderr):
    from functools import partial
    _set_stderr_(stderr, None, 'spawn')
    register_at_start(partial(_set_stderr_, stderr))
