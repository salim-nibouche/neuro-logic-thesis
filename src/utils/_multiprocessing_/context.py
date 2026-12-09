#
# Adapted from CPython 3.12 (https://github.com/python/cpython/blob/3.12/Lib/multiprocessing/context.py)
# Copyright (c) 2001-2023 Python Software Foundation; All Rights Reserved
# Licensed under the PSF License Version 2 (see LICENSE-PSF).
#
# Reimplementation and Additions Copyright (c) 2026 Salim Nibouche
# Licensed under the MIT License
#
# Summary of changes:
# -------------------
# This file is a patch of `3.12/Lib/multiprocessing/context.py`:
# - The original library was imported as `_context`.
# - `BaseContext` was subclassed: some methods have been patched with different methods; some new methods were added.
# - `Process` was copied without `_after_fork`.
# - `DefaultContext` was subclassed.
# - The code lines for creating `_concrete_contexts` (depending on distribution) were adapted.
# - `_force_start_method` was copied.
#


import sys, platform

import multiprocessing.context as _context
from . import process
from .util import ncpu

class BaseContext(_context.BaseContext):
    def BuiltinPool(self, processes=ncpu, initializer=None, initargs=(), globals=(), 
            init_global_args=(), init_global_kwargs=(), maxtasksperchild=None):
        assert not globals and not init_global_args and not init_global_kwargs
        from multiprocessing.pool import Pool
        return Pool(processes=processes, initializer=initializer, initargs=initargs,
            maxtasksperchild=maxtasksperchild, context=self.get_context())
    def ProcessPool(self, processes=ncpu, initializer=None, initargs=(), globals=(), 
            init_global_args=(), init_global_kwargs=(), maxtasksperchild=None):
        from .pool import Pool
        return Pool(processes=processes, initializer=initializer, initargs=initargs, globals=globals, 
            init_global_args=init_global_args, init_global_kwargs=init_global_kwargs, 
            maxtasksperchild=maxtasksperchild, context=self.get_context())
    def SyncManager(self):
        from multiprocessing.managers import SyncManager
        m = SyncManager(ctx=self.get_context())
        m.start()
        return m
    def LocalManager(self):
        from .._proxy_.manager import LocalManager
        return LocalManager()
    def Server(self, address=None, authkey=None, serializer='pickle'):
        from .._proxy_.manager import Server
        from multiprocessing.process import current_process, AuthenticationString
        from threading import Thread
        if authkey is None:
            authkey = current_process().authkey
        authkey = AuthenticationString(authkey)
        server = Server(address, authkey, serializer)
        Thread(target=server.serve_forever, daemon=True).start()
        return server.__remote__
    def Manager(self, address=None, authkey=None, serializer='pickle', initializer=None, initargs=()):
        from .._proxy_.manager import Manager
        m = Manager(address=address, authkey=authkey, serializer=serializer, ctx=self.get_context())
        m.start(initializer=initializer, initargs=initargs)
        return m
    def ManagerPool(self, processes=ncpu, address=None, authkey=None, serializer='pickle', initializer=None, initargs=(), globals=()):
        from .._proxy_.pool import ManagerPool
        pool = ManagerPool(processes, address, authkey, serializer, ctx=self.get_context())
        pool.start(initializer=initializer, initargs=initargs, globals=globals)
        return pool
    Pool = ManagerPool
    def Counter(self, start=0):
        from .util import Counter
        return Counter(self.get_context(), start)
    def EventArray(self, size=1):
        from .util import EventArray
        return EventArray(self.get_context(), size)
    def get_context(self, method=None):
        if method is None:
            return self
        try:
            ctx = _concrete_contexts[method]
        except KeyError:
            raise ValueError('cannot find context for %r' % method) from None
        ctx._check_available()
        return ctx

class Process(process.BaseProcess):
    _start_method = None
    @staticmethod
    def _Popen(process_obj):
        return _default_context.get_context().Process._Popen(process_obj)

class DefaultContext(_context.DefaultContext, BaseContext):
    Process=Process
    class NoDaemonProcess(process.BaseNoDaemonProcess, Process):
        pass
    class OrphanProcess(process.BaseOrphanProcess):
        __processclass__=Process

#
# Context types for fixed start method
#

if sys.platform != 'win32':

    class ForkProcess(process.BaseProcess):
        _start_method = 'fork'
        @staticmethod
        def _Popen(process_obj):
            from multiprocessing.popen_fork import Popen
            return Popen(process_obj)

    class SpawnProcess(process.BaseProcess):
        _start_method = 'spawn'
        @staticmethod
        def _Popen(process_obj):
            from multiprocessing.popen_spawn_posix import Popen
            return Popen(process_obj)

    class ForkServerProcess(process.BaseProcess):
        _start_method = 'forkserver'
        @staticmethod
        def _Popen(process_obj):
            from multiprocessing.popen_forkserver import Popen
            return Popen(process_obj)
    
    class NoDaemonForkProcess(process.BaseNoDaemonProcess, ForkProcess):
        pass
    class NoDaemonSpawnProcess(process.BaseNoDaemonProcess, SpawnProcess):
        pass
    class NoDaemonForkServerProcess(process.BaseNoDaemonProcess, ForkServerProcess):
        pass
    
    class OrphanForkProcess(process.BaseOrphanProcess):
        __processclass__=ForkProcess
    class OrphanSpawnProcess(process.BaseOrphanProcess):
        __processclass__=SpawnProcess
    class OrphanForkServerProcess(process.BaseOrphanProcess):
        __processclass__=ForkServerProcess
    
    class ForkContext(BaseContext):
        _name = 'fork'
        Process = ForkProcess
        NoDaemonProcess = NoDaemonForkProcess
        OrphanProcess = OrphanForkProcess

    class SpawnContext(BaseContext):
        _name = 'spawn'
        Process = SpawnProcess
        NoDaemonProcess = NoDaemonSpawnProcess
        OrphanProcess = OrphanSpawnProcess

    class ForkServerContext(BaseContext):
        _name = 'forkserver'
        Process = ForkServerProcess
        NoDaemonProcess = NoDaemonForkServerProcess
        OrphanProcess = OrphanForkServerProcess
        def _check_available(self):
            if not _context.reduction.HAVE_SEND_HANDLE:
                raise ValueError('forkserver start method not available')

    _concrete_contexts = {
        'fork': ForkContext(),
        'spawn': SpawnContext(),
        'forkserver': ForkServerContext(),
    }
    if sys.platform == 'darwin':
        # bpo-33725: running arbitrary code after fork() is no longer reliable
        # on macOS since macOS 10.14 (Mojave). Use spawn by default instead.
        _default_context = DefaultContext(_concrete_contexts['spawn'])
    else:
        _default_context = DefaultContext(_concrete_contexts['fork'])

else:

    class SpawnProcess(process.BaseProcess):
        _start_method = 'spawn'
        @staticmethod
        def _Popen(process_obj):
            from multiprocessing.popen_spawn_win32 import Popen
            return Popen(process_obj)

    class NoDaemonSpawnProcess(process.BaseNoDaemonProcess, SpawnProcess):
        pass
    
    class OrphanSpawnProcess(process.BaseOrphanProcess):
        __processclass__=SpawnProcess
    
    class SpawnContext(BaseContext):
        _name = 'spawn'
        Process = SpawnProcess
        NoDaemonProcess = NoDaemonSpawnProcess
        OrphanProcess = OrphanSpawnProcess

    _concrete_contexts = {
        'spawn': SpawnContext(),
    }
    _default_context = DefaultContext(_concrete_contexts['spawn'])

class FileContext:
    _name = 'file'
    from ..file_lock import SimpleLock, Lock, RLock
    def _check_available(self):
        pass

_concrete_contexts['file'] = FileContext()

#
# Force the start method
#

def _force_start_method(method):
    _default_context._actual_context = _concrete_contexts[method]

get_context = _default_context.get_context
