
import threading
from collections import deque

class SimpleIdManager:
    def __init__(self):
        self._max = -1
    def __next__(self):
        self._max = id = self._max + 1
        return id
    def __delitem__(self, id):
        raise NotImplementedError

class IdManager:
    def __init__(self, lock=None):
        super().__init__()
        self._available_ids = deque()
        self._max = -1
        self._lock = threading.Lock() if lock is None else lock
    def __next__(self):
        try:
            return self._available_ids.popleft()
        except IndexError:
            with self._lock:
                self._max = id = self._max + 1
            return id
    def pop(self, id, lock=True):
        if lock:
            with self._lock:
                if self._max < id:
                    self._available_ids.extend(range(self._max + 1, id))
                    self._max = id
                else:
                    self._available_ids.remove(id)
        elif self._max < id:
            self._available_ids.extend(range(self._max + 1, id))
            self._max = id
        else:
            self._available_ids.remove(id)
    def nextleft(self, lock=True):
        try:
            return self._available_ids.popleft()
        except IndexError:
            if lock:
                with self._lock:
                    self._max = id = self._max + 1
            else:
                self._max = id = self._max + 1
            return id
    def nextright(self, lock=True):
        try:
            return self._available_ids.pop()
        except IndexError:
            if lock:
                with self._lock:
                    self._max = id = self._max + 1
            else:
                self._max = id = self._max + 1
            return id
    def __iter__(self):
        return self
    def __delitem__(self, id):
        self._available_ids.append(id)

class IdRegister(IdManager):
    def __init__(self, lock=None):
        super().__init__(lock)
        self._dict = {}
    def verify(self, obj):
        pass
    def register(self, obj):
        self.verify(obj)
        id = super().__next__()
        self._dict[id] = obj
        return id
    def __next__(self):
        raise NotImplementedError
    def __iter__(self):
        raise NotImplementedError
    def __len__(self):
        return len(self._dict)
    def __getitem__(self, id):
        return self._dict[id]
    def __setitem__(self, id, obj):
        assert id in self._dict
        self._dict[id] = obj
    def __delitem__(self, id):
        del self._dict[id]
        super().__delitem__(id)
    def keys(self):
        return list(self._dict.keys())
    def values(self):
        return list(self._dict.values())
    def items(self):
        return list(self._dict.items())
    def __str__(self):
        return str(self._dict)
    def __repr__(self):
        return '%s(%s)'%(self.__class__.__name__, repr(self._dict))

class IdHash(IdRegister):
    def __init__(self, lock=None, key=None):
        super().__init__(lock)
        self._id_dict = {}
        if key is not None:
            self.key = key
    @staticmethod
    def key(obj):
        return obj
    def id_from_key(self, key):
        return self._id_dict[key]
    def has_key(self, key):
        return key in self._id_dict
    def id(self, obj):
        return self.id_from_key(self.key(obj))
    def has_id(self, obj):
        return self.has_key(self.key(obj))
    def register(self, obj):
        key = self.key(obj)
        if key in self._id_dict:
            raise KeyError
        self._id_dict[key] = id = super().register(obj)
        return id
    def __setitem__(self, id, obj):
        raise NotImplementedError
    def __delitem__(self, id):
        del self._id_dict[self.key(self[id])]
        super().__delitem__(id)

class SimpleIdRegister:
    def __init__(self):
        self._list = []
    def verify(self, obj):
        pass
    def register(self, obj):
        self.verify(obj)
        id = len(self._list)
        self._list.append(obj)
        return id
    def __next__(self):
        raise NotImplementedError
    def __getitem__(self, id):
        return self._list[id]
    def __setitem__(self, id, obj):
        self._list[id] = obj
    def __delitem__(self, id):
        raise NotImplementedError
    def __str__(self):
        return str(self._list)
    def __repr__(self):
        return '%s(%s)'%(self.__class__.__name__, repr(self._list))

class IdGraphRegister:
    def __init__(self):
        self._graph = {}
        self._register = {}
    def __contains__(self, item):
        return id(item) in self._register
    def __getitem__(self, item):
        return list(map(self._register.__getitem__, self._graph[id(item)]))
    def register(self, item):
        item_id = id(item)
        if item_id not in self._register:
            self._register[item_id] = item
            self._graph[item_id] = set()
        return item_id
    def __setitem__(self, parent, child):
        self._graph[self.register(parent)].add(self.register(child))
    def __delitem__(self, item):
        (parent, child) = item
        self._graph[id(parent)].remove(id(child))
    def __str__(self):
        return '%s(%s)'%(self.__class__.__name__, repr((self._register, self._graph)))
    def __repr__(self):
        return '%s(%d nodes, %d edges)'%(self.__class__.__name__, len(self._register), sum(map(len, self._graph.values())))

class RegexRegister(IdRegister):
    from re import compile
    compile = staticmethod(compile)
    _group_name_='CASE_%d'
    _group_pattern_=compile(r'CASE_(?P<id>\d+)')
    def __init__(self, lock=None, flags=0):
        from collections import OrderedDict
        super().__init__()
        self._reg_lock = lock if lock is not None else threading.Lock()
        self._id = {}
        self._regex = OrderedDict()
        self._flags = flags
        self._pattern = None
    @property
    def pattern(self):
        if self._pattern:
            return self._pattern
        else:
            with self._reg_lock:
                pattern = self._pattern = self.compile(
                    '|'.join(p.pattern for p in reversed(self._regex.values())), 
                    flags=self._flags
                )
            return pattern
    def pattern_values(self):
        with self._reg_lock:
            return list(reversed(self._regex.values()))
    def pattern_items(self):
        with self._reg_lock:
            return list(reversed(self._regex.items()))
    def match(self, arg):
        pattern = self.pattern
        return pattern.pattern and pattern.match(arg)
    def findmatch(self, arg):
        try:
            return next(self.findall(arg))
        except StopIteration:
            return
    def findall(self, arg):
        for id, pattern in self.pattern_items():
            if pattern.match(arg):
                yield self._dict[id]
    def verify(self, obj):
        assert isinstance(obj, str)
    def register(self, obj):
        self.verify(obj)
        with self._reg_lock:
            try:
                return self._id[obj]
            except KeyError:
                id = super().register(obj)
                self._set(id, obj)
                return id
    def __getitem__(self, id):
        return self._dict[id] if isinstance(id, int) else self._id[obj]
    def __setitem__(self, id, obj):
        raise NotImplementedError
    def __delitem__(self, id):
        with self._reg_lock:
            self._pattern = None
            id = self._pop_id(id)
            del self._regex[id]
            super().__delitem__(id)
    def _set(self, id, obj):
        self._pattern = None
        self._id[obj] = id
        self._regex[id] = self.compile('(?P<%s>%s)' % (self._group_name_ % id, obj), flags=self._flags)
    def _pop_id(self, item):
        if isinstance(item, str):
            return self._id.pop(item)
        else:
            del self._id[self._dict[item]]
            return item
