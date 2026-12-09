
from threading import local
from weakref import WeakValueDictionary
from collections import deque
from multiprocessing import util

from .._multiprocessing_.util import register_at_start, register_at_end

_MANAGER_REGISTER_ = WeakValueDictionary()
_REMOTE_MANAGER_REGISTER_ = WeakValueDictionary()
_CLASS_REGISTER_ = dict()
_SPAWNING_CACHE_ = {'new_instances':deque(), 'managers':{}, 'new_managers':False}

util.register_after_fork(_MANAGER_REGISTER_, WeakValueDictionary.clear)

def __PROCESS_INIT__(process, start_method):
    if start_method == 'spawn':
        _SPAWNING_CACHE_['new_managers'] = False
        new_instances = _SPAWNING_CACHE_['new_instances']
        while new_instances:
            self = new_instances.popleft()
            assert self._ref is ...
            type(self)._at_fork_reinit(self)
            self._ref = None

register_at_start(__PROCESS_INIT__)
