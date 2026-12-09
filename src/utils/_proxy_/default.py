
import types, threading, builtins, collections, queue, array
import multiprocessing
import multiprocessing.synchronize as mp_synchronize

from .._small_functions_ import identity, method_getter, iterable
from multiprocessing.managers import Value
from ..threading import Counter
from ..tqdm import LockedTqdm, TqdmManager
from ..data import save, load

from .._multiprocessing_ import process as mp_process
from .._multiprocessing_ import map as mp_map

from .signature import ProxySignature

class Rigid:
    pass

class _PipeEnd(Rigid):
    def __init__(self, sendqueue, recvqueue):
        self._sendqueue = sendqueue
        self._recvqueue = recvqueue
    def send(self, item):
        self._sendqueue.put(item)
    def recv(self):
        return self._recvqueue.get()
    def poll(self, timeout=None):
        from time import sleep, perf_counter
        if timeout is None:
            while self._recvqueue.empty():
                sleep(1e-7)
            return True
        else:
            if not isinstance(timeout, float) and timeout >= 0:
                raise TypeError
            t0 = perf_counter()
            while self._recvqueue.empty():
                if perf_counter() - t0 > timeout:
                    return False
                sleep(1e-7)
            return True

def _Pipe():
    parent, child = queue.Queue(), queue.Queue()
    return _PipeEnd(parent, child), _PipeEnd(child, parent)

Lock = type(threading.Lock())
RLock = type(threading.RLock())

_PROXY_DEFAULT_INTERFACE_=(
    (
        lambda t: issubclass(t, Lock) or set(dir(t)) >= {'acquire', 'release', '__enter__', '__exit__'},
        'lock'
    ),
    (
        # lambda t: issubclass(t, (
        #     types.FunctionType, types.LambdaType, types.MethodType, types.MethodWrapperType,
        #     types.BuiltinFunctionType, types.BuiltinMethodType, types.WrapperDescriptorType, 
        #     types.MethodDescriptorType, types.ClassMethodDescriptorType
        # )), 
        lambda t: '__call__' in dir(t),
        'callable'
    ),
    (
        lambda t: issubclass(t, (types.ModuleType,)),
        'module'
    ),
    (
        lambda t: issubclass(t, (types.GeneratorType,)),
        'generator'
    ),
    (
        lambda t: '__next__' in dir(t),
        'iterator'
    ),
    (
        lambda t: '__iter__' in dir(t),
        'iterable'
    ),
    (
        lambda t: bool({'__get__', '__set__', '__delete__'} & set(dir(t))),
        'descriptor'
    ),
    (
        lambda t: True,
        'instance'
    ),
)

_PROXY_DEFAULT_SIGNATURE_={
    'value': ({'value': (True, True, False)},),
    'callable': ({}, {'__call__':True, '__get__': method_getter}),
    'executable': ({}, {'__call__':False, '__get__': method_getter}),
    'module': ({}, {}),
    'iterator': ({}, {'__next__':True, '__iter__':identity}),
    'iterable': ({}, {'__iter__':True}),
    'descriptor': ({}, {'__get__':True, '__set__':True, '__delete__':True}),
    'lock': (
        {}, 
        {
            'acquire':True, 'release':False, '__enter__':True, '__exit__':False
        }
    ),
    'instance': ({}, {}),
    'generator': (
        {
            'gi_code':(True,False,False), 'gi_frame':(True,False,False), 
            'gi_running':(True,False,False), 'gi_yieldfrom':(True,False,False),
        }, 
        {
            '__next__':True, '__iter__':identity, 'close':True, 'send':True, 'throw':True,
        }
    ),
    'io': ({}, {'write': False, 'flush': False, 'clear': False}),
    list: (
        {},
        {
            mthd: False for mthd in (
                '__iadd__', '__imul__', 'append', 'clear', 'extend', 'reverse', 'sort', 'insert', 
                #'__setitem__', 'remove', 
            )
        }
    ),
    dict: (
        {},
        {
            mthd: False for mthd in (
                '__setitem__', 'clear',  'update', #'__delitem__', 'setdefault',
            )
        }
    ),
    set: (
        {},
        {
            mthd: False for mthd in (
                '__iand__', '__ior__', '__isub__', '__ixor__',
                'difference_update', 'intersection_update', 'symmetric_difference_update',
                'add', 'clear', 'discard', 'update', # 'delete'
            )
        }
    ),
    collections.deque: (
        {},
        {
            mthd: False for mthd in (
                'append', 'appendleft', 'clear', 'extend', 'extendleft', 'insert', 
                '__iadd__', '__imul__',  'reverse', 'rotate'
            )
        }
    ),
    collections.defaultdict: (
        {},
        {
            mthd: False for mthd in (
                '__setitem__', 'clear', 'update', #'__delitem__', 'setdefault',
            )
        }
    ),
    LockedTqdm: (
        {},
        {
            '__enter__': identity,
            '__iter__': identity,
            **{
                mthd: False for mthd in (
                    'update', 'close', '__exit__'
                )
            }
        }
    ),
    TqdmManager: (
        {},
        {
            **{
                mthd: False for mthd in (
                    'update', 'close'
                )
            }
        }
    ),
    Counter : (
        {},
        {
            mthd: False for mthd in (
                'increment', 'decrement'
            )
        }
    ),
    threading.Event : (
        {},
        {
            mthd: False for mthd in (
                'set', 'clear'
            )
        }
    ),
    RLock : (
        {}, 
        {
            mthd: False for mthd in (
                'release', '__exit__'
            )
        }
    ),
    threading.Condition : (
        {},
        {
            'acquire': True,
            **{
                mthd: False for mthd in (
                    'notify', 'notifyAll', 'notify_all', '__exit__', 'release'
                )
            }
        }
    ),
    threading.Semaphore : (
        {
            '_value': (True, False, False)
        }, 
        {
            mthd: False for mthd in (
                'release', '__exit__'
            )
        }
    ),
    threading.Barrier : (
        {}, 
        {
            mthd: False for mthd in (
                'reset', 'abort'
            )
        }
    ),
    _PipeEnd : (
        {}, 
        {
            'send': False
        }
    ),
}
_PROXY_DEFAULT_SIGNATURE_ = {
    name: ProxySignature(name, *args) for name, args in _PROXY_DEFAULT_SIGNATURE_.items()
}
for key, default_sgn in list(_PROXY_DEFAULT_SIGNATURE_.items()):
    if isinstance(key, type):
        sgn = ProxySignature.inspect(key)
        sgn.attr.update(default_sgn.attr)
        sgn.mthd.update(default_sgn.mthd)
        sgn.wrps.update(default_sgn.wrps)
        _PROXY_DEFAULT_SIGNATURE_[key] = sgn
del key, default_sgn, sgn

_PROXY_BUILTIN_CLASS_={
    name: getattr(builtins, name) for name in (
        'bool', 'bytearray', 'bytes', 'classmethod', 'complex',
        'dict', 'enumerate', 'filter', 'float', 'frozenset', 'int',
        'list', 'map', 'memoryview', 'object', 'property', 'range',
        'reversed', 'set', 'slice', 'staticmethod', 'str', 'super',
        'tuple', 'type', 'zip'
    )
}
_PROXY_BUILTIN_CLASS_.update({
    name: getattr(threading, name) for name in (
        'Event', 'Semaphore', 
        'BoundedSemaphore', 'Condition', 'Barrier', 
    )
})
_PROXY_BUILTIN_CLASS_['RLock'] = RLock
_PROXY_BUILTIN_CLASS_.update({
    name: getattr(collections, name) for name in (
        'deque', 'defaultdict'
    )
})
_PROXY_BUILTIN_CLASS_.update({
    'Queue': queue.Queue, 'JoinableQueue': queue.Queue, 'Array': array.array, 
    'Value': Value, 'Namespace': types.SimpleNamespace, 'Counter': Counter,
    'tqdm': LockedTqdm, 'tqdm_manager': TqdmManager, 'Thread': threading.Thread,
})

_PROXY_BUILTIN_METHOD_={
    'Lock': threading.Lock, 'save': save, 'load': load
}
_PROXY_BUILTIN_METHOD_.update({
    name: getattr(mp_map, name) for name in (
        'mp_imap_unordered', 'mp_imap', 'mp_map', 'mp_starmap', 'mp_starimap', 'mp_qmap'
    )
})

_PROXY_BUILTIN_TUPLE_METHOD_={
    'Pipe': _Pipe
}

_PROXY_CONTEXT_CLASS_={
    'Pool', 'Process', 'OrphanProcess', 'NoDaemonProcess'
}

_RIGID_CLASS_={
    Rigid,
    LockedTqdm, TqdmManager, Value, Counter, Lock, RLock, 
    queue.Queue, array.array, types.GeneratorType, types.ModuleType,
    multiprocessing.pool.Pool, multiprocessing.process.BaseProcess,
    mp_process.BaseOrphanProcess, mp_process.BaseNoDaemonProcess,
    multiprocessing.pool.ApplyResult,
    *(
        getattr(threading, name) for name in (
            'Thread', 'Event', 'Semaphore', 
            'BoundedSemaphore', 'Condition', 'Barrier', 
        )
    ),
    *(
        getattr(mp_synchronize, name) for name in (
            'Event', 'Semaphore', 'SemLock', 'Lock', 'RLock',
            'BoundedSemaphore', 'Condition', 'Barrier', 
        )
    ),
    *(
        getattr(collections, name) for name in (
            'deque', 'defaultdict'
        )
    )
}

