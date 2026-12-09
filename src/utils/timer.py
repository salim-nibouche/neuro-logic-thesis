
from time import perf_counter, monotonic
from threading import local as ThreadLocal

class BaseTimer:
    def _new_deque(self, type):
        raise NotImplementedError
    def _pop_deque(self, deque):
        raise NotImplementedError
    def _append_deque(self, deque, value):
        raise NotImplementedError
    def _peek_deque(self, deque):
        raise NotImplementedError
    def _assign_deque(self, deque, value):
        raise NotImplementedError
    def _len_deque(self, deque):
        raise NotImplementedError
    def _verbose_compatible(self):
        raise NotImplementedError
    def _recursive(self):
        raise NotImplementedError
    def __init__(self):
        self._t = self._new_deque(float)
    def begin(self):
        self._append_deque(self._t, perf_counter())
    def end(self):
        return perf_counter() - self._pop_deque(self._t)
    def checkpoint(self):
        t = perf_counter() - self._peek_deque(self._t)
        self._assign_deque(self._t, perf_counter())
        return t
    def current():
        return perf_counter() - self._peek_deque(self._t)
    
class LocalTimer(BaseTimer, ThreadLocal):
    _context = 'local'
    def _new_deque(self, type):
        return []
    def _pop_deque(self, deque):
        return deque.pop()
    def _append_deque(self, deque, value):
        deque.append(value)
    def _peek_deque(self, deque):
        return deque[-1]
    def _assign_deque(self, deque, value):
        deque[-1] = value
    def _len_deque(self, deque):
        return len(deque)
    def _verbose_compatible(self):
        return True
    def _recursive(self):
        return True

class GlobalTimer(BaseTimer):
    _context = 'global'
    def _new_deque(self, type):
        return []
    def _pop_deque(self, deque):
        return deque.pop()
    def _append_deque(self, deque, value):
        if deque:
            raise
        deque.append(value)
    def _peek_deque(self, deque):
        return deque[-1]
    def _assign_deque(self, deque, value):
        deque[-1] = value
    def _len_deque(self, deque):
        return len(deque)
    def _verbose_compatible(self):
        return True
    def _recursive(self):
        return False

class ProcessTimer(BaseTimer):
    def __init__(self, *args, ctx=None, **kwargs):
        if ctx is None or isinstance(ctx, (int, str)):
            from .multiprocessing import get_context
            ctx = get_context(ctx)
        self._ctx = ctx
        self._context = ctx._name
        super().__init__(*args, **kwargs)
    def _new_deque(self, type):
        if type == float:
            return self._ctx.Value('d'), self._ctx.Semaphore(1)
        if type == str:
            return self._ctx.Array('c', 100), self._ctx.Semaphore(1)
        return None
    def _pop_deque(self, deque):
        x, semaphore = deque
        value = x.value
        semaphore.release()
        if isinstance(value, bytes):
            return value.decode()
        return value
    def _append_deque(self, deque, value):
        x, semaphore = deque
        semaphore.acquire()
        x.value = value.encode() if isinstance(value, str) else value
    def _peek_deque(self, deque):
        x, semaphore = deque
        value = x.value
        if isinstance(value, bytes):
            return value.decode()
        return value
    def _assign_deque(self, deque, value):
        x, semaphore = deque
        x.value = value.encode() if isinstance(value, str) else value
    def _len_deque(self, deque):
        x, semaphore = deque
        return 1 - semaphore.get_value()
    def _verbose_compatible(self):
        return False
    def _recursive(self):
        return False

class Context:
    def __init__(self, ctx):
        self._name = ctx
        if ctx in ('local',):
            self.timer = LocalTimer()
        elif ctx in ('global',):
            self.timer = GlobalTimer()
        elif ctx in ('process', 'spawn', 'fork', 'forkserver'):
            if ctx == 'process':
                ctx = None
            self.timer = ProcessTimer(ctx=ctx)
        else:
            raise
class ContextRegister:
    def __getattribute__(self, attr):
        if attr in ('local', 'global', 'process', 'spawn', 'fork', 'forkserver'):
            try:
                return _context_register_dict_[attr]
            except KeyError:
                pass
            try:
                _context_register_dict_[attr] = ctx = Context(attr)
                return ctx
            except:
                raise AttributeError(attr)
        else:
            return object.__getattribute__(self, attr)

_context_register_dict_ = {}
_context_register = ContextRegister()

def get_context(ctx):
    return getattr(_context_register, ctx)

timer = _context_register.local.timer
globals().update((mthd, getattr(_context_register.local.timer, mthd)) for mthd in ('begin', 'end', 'checkpoint', 'current'))
