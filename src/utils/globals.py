
from itertools import chain
from multiprocessing.util import ForkAwareThreadLock

_LOCK_ = ForkAwareThreadLock()
_GLOBAL_ = {}
_COUNT_ = {}

def is_global(x):
    with _LOCK_:
        return id(x) in _GLOBAL_

def get_global(id):
    with _LOCK_:
        return _GLOBAL_[id]

def get_globals(*ids, **kwids):
    with _LOCK_:
        return tuple(_GLOBAL_[id] for id in ids), {key:_GLOBAL_[id] for key,id in kwids.items()}

def set_global(arg):
    with _LOCK_:
        _GLOBAL_[id(arg)] = arg
        _COUNT_[id(arg)] = _COUNT_.pop(id(arg), 0) + 1
    return id(arg)

def set_globals(*args, **kwargs):
    with _LOCK_:
        _GLOBAL_.update((id(arg),arg) for arg in chain(args, kwargs.values()))
        for arg in chain(args, kwargs.values()):
            _COUNT_[id(arg)] = _COUNT_.pop(id(arg), 0) + 1
    return tuple(id(arg) for arg in args), {key:id(val) for key,val in kwargs.items()}

def unset_globals(*ids, **kwids):
    with _LOCK_:
        for id in chain(ids, kwids.values()):
            _COUNT_[id] -= 1
            if _COUNT_[id] == 0:
                del _COUNT_[id]
                del _GLOBAL_[id]

def clear(*args):
    global _GLOBAL_
    with _LOCK_:
        _GLOBAL_ = {i : _GLOBAL_[i] for i in map(id,args)}
        _COUNT_ = {i : _COUNT_[i] for i in map(id,args)}

def set_global_keys(*items, **kwargs):
    with _LOCK_:
        _GLOBAL_.update(items)
        _GLOBAL_.update(kwargs)
    return [value for key, value in items], kwargs

def unset_global_keys(*keys):
    with _LOCK_:
        for key in keys:
            _GLOBAL_.pop(key, None)

def get_global_key(key):
    with _LOCK_:
        return _GLOBAL_[key]

def get_global_keys(*keys):
    with _LOCK_:
        return [_GLOBAL_[key] for key in keys]

class GlobalTemp:
    def __init__(self, *args, **kwargs):
        self.args = args
        self.kwargs = kwargs
    def __enter__(self):
        self.ids, self.kwids = set_globals(*self.args, **self.kwargs)
        if len(self.ids) == 1 and len(self.kwids) == 0:
            return self.ids[0]
        elif len(self.ids) > 0 and len(self.kwids) == 0:
            return self.ids
        elif len(self.ids) == 0 and len(self.kwids) > 0:
            return self.kwids
        else:
            return self.ids, self.kwids
    def __exit__(self, exc_type, exc_value, traceback):
        unset_globals(*self.ids, **self.kwids)

class GlobalKeyTemp:    
    def __init__(self, **kwargs):
        self.kwargs = kwargs
    def __enter__(self):
        set_global_keys(**self.kwargs)
    def __exit__(self, exc_type, exc_value, traceback):
        unset_global_keys(**self.kwargs)
