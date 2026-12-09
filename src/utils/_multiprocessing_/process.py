
from threading import Thread
import multiprocessing.process as mp_process

from .util import __PROCESS_INIT__, __PROCESS_DEL__

class BaseNoDaemonProcess:
    def _get_daemon(self):
        return False
    def _set_daemon(self, value):
        pass
    daemon = property(_get_daemon, _set_daemon)

class BaseProcess(mp_process.BaseProcess):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        from .context import get_context
        if get_context(self._start_method)._name == 'spawn':
            from .util import _afterspawn_registry
            self._afterspawn_registry = dict(_afterspawn_registry)
    def run(self):
        __PROCESS_INIT__(self)
        try:
            super().run()
        finally:
            __PROCESS_DEL__(self)
    def _protect_cache(self, cache):
        self.join()
    def start(self):
        cache = (self._target, self._args, self._kwargs)
        super().start()
        Thread(target=self._protect_cache, args=(cache,), daemon=True).start()

class BaseOrphanProcess:
    __processclass__=BaseProcess
    def __init__(self, *args, **kwargs):
        assert not kwargs.pop('daemon', False)
        self._args = args
        self._kwargs = kwargs
    def _spawn_orphan(self):
        p = self.__processclass__(*self._args, **self._kwargs, daemon=False)
        p.start()
        self._child_pipe.send((p.name, p.pid, p.sentinel))
    def _spawn_parent(self):
        self._parent_pipe, self._child_pipe = get_context(self.__processclass__._start_method).Pipe()
        p = self.__processclass__(target=self._spawn_orphan, daemon=False)
        p.start()
        self.name, self.pid, self.sentinel = self._parent_pipe.recv()
        p.terminate()
        del self._parent_pipe, self._child_pipe, self._args, self._kwargs
    def _not_implemented(self):
        raise NotImplementedError
    start=_spawn_parent
    daemon=False
    join=is_alive=terminate=kill=close=_not_implemented
    exitcode=property(_not_implemented)
