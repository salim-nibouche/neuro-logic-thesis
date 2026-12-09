
import os, threading, warnings, traceback, pickle, inspect
from builtins import open
from time import sleep as _sleep_, perf_counter, time
from queue import Empty
from datetime import datetime
from contextlib import nullcontext
from itertools import chain
from functools import wraps, partial
from .resource import resource_id

_DEFAULT_DIR_ = os.path.expanduser("~/.lock")

class _TimeoutThread(threading.Thread):
    def __init__(self, timeout):
        super().__init__(daemon=True)
        self._timeout = timeout
        self._stop_bool = False
    def run(self):
        _sleep_(self._timeout)
        self._stop_bool = True
    def __bool__(self):
        return self._stop_bool
    def __enter__(self):
        if self._timeout is not None:
            self.start()
        return self
    def __exit__ (self, type, value, tb):
        pass

class _LifespanThread(threading.Thread):
    def __init__(self, lock, lifespan):
        super().__init__(daemon=True)
        self._lock = lock
        self._stop_bool = False
    def run(self):
        lifespan, last_modified, sleep = (
            self._lock._lifespan, self._last_modified, self._lock._sleep
        )
        while not self._stop_bool and lifespan > (time() - last_modified):
            _sleep_(sleep)
        if not self._stop_bool and self._lock.dead():
            self._lock.release_dead()
    def __enter__(self):
        if (    self._lock._lifespan is not None
            and (last_modified := self._lock.last_modified())
            ):
            self._last_modified = last_modified
            self.start()
        return self
    def __exit__ (self, type, value, tb):
        self._stop_bool = True

class BaseLock:
    _attr = ('_path', '_sleep', '_lifespan')
    _config_attr = ('_path', '_sleep', '_lifespan')
    def __init__(self, *args):
        items = list(zip(self.__class__._attr, args, strict=True))
        for name, value in items:
            setattr(self, name, value)
        if not isinstance(self, (_Config, _Scope)) and not (self._path and not os.path.isdir(self._path)):
            items = [('class', self.__class__)] + [(name[1:], getattr(self, name)) for name in self.__class__._config_attr]
            self._path, self._config = _Config.from_dir(self._path, items)
    def __reduce_ex__(self, protocol):
        return self.__class__, tuple(self.__dict__[attr] for attr in self._attr)
    def log(self, message):
        now = datetime.utcfromtimestamp(time())
        message = '\n'.join('%s %s' % (str(now), line) for line in message.split('\n'))
        with open(self._path + '.log', 'a') as file:
            file.write(message + '\n')
    def _read(self):
        with open(self._path, 'r') as file:
            return file.read()
    def locked(self):
        return os.path.isfile(self._path)
    def last_modified(self):
        try:
            return os.path.getmtime(self._path)
        except FileNotFoundError:
            return None
    def dead(self):
        if self._lifespan is None:
            return False
        if last_modified := self.last_modified():
            return self._lifespan < time() - last_modified
        return False
    @property
    def _scope(self):
        return _Scope(self)
    def release_dead(self):
        if (release_scope := self._scope).acquire(block=False):
            try:
                if self.dead():
                    try:
                        os.remove(self._path)
                    except BaseException as e:
                        warnings.warn("unable to release deadlock %s: <%s> %s" % (repr(self), e.__class__.__name__, str(e)))
                    else:
                        warnings.warn('dead lock %s released' % self)
            finally:
                release_scope.release()
    @staticmethod
    def _lock_method(method):
        return method
    def _acquire(self):
        raise NotImplementedError
    @_lock_method
    def acquire(self, block=True, timeout=None):
        if not block:
            if self.dead():
                self.release_dead()
            return self._acquire()
        with _TimeoutThread(timeout) as timeout, _LifespanThread(self, self._lifespan):
            while not self._acquire():
                _sleep_(self._sleep)
                if timeout:
                    return False
            return True
    @_lock_method
    def release(self):
        raise NotImplementedError
    def __enter__(self):
        return self.acquire(block=True, timeout=None)
    def __exit__ (self, type, value, tb):
        self.release()
    def __repr__(self):
        return "<%s %s at 0x%x | path=%s>" % (
            "locked" if self.locked() else "unlocked", 
            type(self).__name__, id(self), self._path
        )

class _Scope(BaseLock):
    _lifespan = 5
    _sleep = 1e-4
    _suffix = '.lock'
    _attr = ('_path',)
    _config_attr = None
    @classmethod
    def _get_path(cls, path):
        return path + cls._suffix
    def __init__(self, lock):
        self._path = self._get_path(lock._path)
    def __reduce_ex__(self, protocol):
        from pickle import PickleError
        raise PickleError('%s instances are not picklable' % self.__class__.__name__)
    def _acquire(self):
        try:
            with open(self._path, 'x') as file:
                #e1! self.log('acquired')
                return True
        except FileExistsError:
            return False
    def release(self):
        try:
            #e1! self.log('release')
            os.remove(self._path)
        except BaseException as e:
            warnings.warn("unable to release scope %s: <%s> %s" % (repr(self), e.__class__.__name__, str(e)))

class SimpleLock(BaseLock):
    _attr = ('_path', '_sleep')
    _config_attr = ('_path', '_sleep')
    _lifespan = None
    def __init__(self, path=None, sleep=1e-4):
        super().__init__(path, sleep)
    def _acquire(self):
        try:
            with open(self._path, 'x') as file:
                #e1! self.log('acquired')
                return True
        except FileExistsError:
            return False
    @BaseLock._lock_method
    def release(self):
        try:
            #e1! self.log('release')
            os.remove(self._path)
        except FileNotFoundError:
            raise RuntimeError('%s is not acquired' % self)

class Lock(BaseLock):
    def __init__(self, path=None, sleep=1e-4, lifespan=60):
        super().__init__(path, sleep, lifespan)
    def _acquire(self):
        try:
            with open(self._path, 'x') as file:
                #e1! self.log('acquired')
                return True
        except FileExistsError:
            return False
    @BaseLock._lock_method
    def release(self):
        with self._scope:
            try:
                #e1! self.log('release')
                os.remove(self._path)
            except FileNotFoundError:
                raise RuntimeError('%s is not acquired' % self)

class SimpleRLock(BaseLock):
    _attr=('_path', '_id', '_sleep', '_lifespan')
    def __init__(self, path=None, id=None, sleep=1e-4, lifespan=60):
        super().__init__(path, id, sleep, lifespan)
    @property
    def id(self):
        return self._id if self._id is not None else ' '.join(map(str, reversed((threading.get_ident(),) + resource_id())))
    @property
    def _increment_scope(self):
        return nullcontext() if self._id is None else self._scope
    def log(self, message):
        now = datetime.utcfromtimestamp(time())
        message = '\n'.join('%s %s %s' % (str(now), self.id, line) for line in message.split('\n'))
        with open(self._path + '.log', 'a') as file:
            file.write(message + '\n')
    def _assert_id(self, id):
        if id != self.id:
            raise RuntimeError('%r is not acquired' % self)
    def _apply(self, func=None):
        with open(self._path, 'r+') as file:
            lines = file.read().split('\n')
            if len(lines) != 2:
                raise RuntimeError('%r file corrupted: %r' % (self, '\t'.join(lines)))
            id, count = lines
            self._assert_id(id)
            if '_' not in count:
                raise RuntimeError('%r file corrupted: %r' % (self, '\t'.join(lines)))
            count = int(count.split('_', 1)[0])
            if func is not None:
                buffer = func(id, count)
                file.seek(0)
                file.write(buffer)
                file.flush()
                file.truncate()
        return id, count
    @staticmethod
    def _increment_func(id, count):
        return '%s\n%d_' % (id, count + 1)
    @staticmethod
    def _decrement_func(id, count):
        if count < 1:
            raise RuntimeError('%r cannot be further released (count=%d)' % (self, count))
        return '%s\n%d_' % (id, count - 1)
    def _acquire(self):
        try:
            with open(self._path, 'x') as file:
                file.write(self.id + '\n1_')
            #e1! self.log('acquired')
            return True
        except FileExistsError:
            with self._increment_scope:
                try:
                    id, count = self._apply(self._increment_func)
                    #e1! self.log('increment %d' % count)
                    return True
                except (FileNotFoundError, RuntimeError):
                    return False
                except MemoryError:
                    warnings.warn('MemoryError while acquiring %r'%self)
                    return False
    def acquired(self):
        try:
            id, count = self._apply()
            return count
        except (FileNotFoundError, RuntimeError):
            return 0
        except MemoryError:
            warnings.warn('MemoryError while inspecting %r'%self)
            return 0
    def _release_condition(self, id, count):
        return count <= 1
    @BaseLock._lock_method
    def release(self):
        with self._scope:
            while True:
                try:
                    id, count = self._apply(self._decrement_func)
                    #e1! self.log('decrement %d' % count)
                    if not self._release_condition(id, count):
                        return
                    break
                except FileNotFoundError:
                    raise RuntimeError('%s is not acquired' % self)
                except MemoryError:
                    warnings.warn('MemoryError while releasing %r'%self)
                    _sleep_(self._sleep)
            try:
                #e1! self.log('release')
                os.remove(self._path)
            except BaseException as e:
                warnings.warn("unable to release %s: <%s> %s" % (repr(self), e.__class__.__name__, str(e)))
    def __repr__(self):
        return "<%s %s at 0x%x | path=%s, id=%r>" % (
            "locked" if self.locked() else "unlocked", 
            type(self).__name__, id(self), self._path, self.id
        )

# Priority Lock way more reliable

PRIORITY, ID, MODIFIED_TIME, DEPTH = range(4)
SUBMIT_TIME = DEPTH

def PRIORITY_KEY(queue, id):
    item = queue[id]
    return (item[PRIORITY], item[SUBMIT_TIME])

class Timeout(Exception):
    pass

class SleepException(Exception):
    def __init__(self, sleep):
        super().__init__()
        self._sleep = sleep

class ThreadTID(threading.local):
    def __init__(self):
        self._id = time()
    @property
    def id(self):
        return self._id
_tls = ThreadTID()

class RLock(BaseLock):
    _attr=('_path', '_id', '_priority', '_sleep', '_lifespan', '_adaptative')
    def __init__(self, path=None, id=None, priority=0, sleep=1e-4, lifespan=60, adaptative=True):
        super().__init__(path, id, priority, sleep, lifespan, adaptative)
    @property
    def id(self):
        return self._id if self._id is not None else self.thread_id
    @property
    def thread_id(self):
        return ' '.join(map(str, reversed((_tls.id, threading.get_ident()) + resource_id())))
    @property
    def _increment_scope(self):
        return nullcontext() if self._id is None else self._scope
    def log(self, message):
        now = datetime.utcfromtimestamp(time())
        message = '\n'.join('%s %s %s' % (str(now), self.id, line) for line in message.split('\n'))
        with open(self._path + '.log', 'a') as file:
            file.write(message + '\n')
    @BaseLock._lock_method
    def acquire(self, block=True, timeout=None):
        if not block:
            return self._acquire(block=False)
        while True:
            if self._adaptative:
                self._rank = None
            try:
                if self._acquire(timeout=timeout):
                    return True
            except Timeout:
                return False
            sleep = self._sleep
            if self._adaptative:
                if (rank := self._rank) is not None:
                    sleep *= rank + 1
                    if (lifespan := self._lifespan) is not None:
                        sleep = min(sleep, lifespan / 2)
            _sleep_(sleep)
    def _acquire(self, block=True, timeout=None):
        try:
            with open(self._path, 'bx') as file:
                file.write(pickle.dumps([
                    {'priority': self._priority, 'id': self.id, 'depth': 1},
                    {self.thread_id: [self._priority, self.id, time(), 1]}, 
                    {}
                ]))
            #e1! self.log('acquired')
            return True
        except FileExistsError:
            _item = _priority, _thread_id, _id = self._priority, self.thread_id, self.id
            _lifespan = self._lifespan
            with self._scope._scope, self._scope:
            # with self._scope:
                try:
                    with open(self._path, 'br+') as file:
                        write = False
                        try:
                            try:
                                info, locked, queue = pickle.loads(file.read())
                            except (EOFError, pickle.UnpicklingError) as e:
                                try:
                                    last_modified = os.path.getmtime(self._path)
                                except FileNotFoundError:
                                    return False
                                else:
                                    if _Scope._lifespan < time() - last_modified:
                                        warnings.warn(
                                            'resetting corrupted lock %r: %s: %s' 
                                        %   (self, e.__class__.__name__, e)
                                        )
                                        info, locked, queue = {'depth': 0}, {}, {}
                                        write = True
                                    else:
                                        return False
                            if _lifespan is not None:
                                for thread_id, item in list(locked.items()):
                                    if _lifespan < time() - item[MODIFIED_TIME]:
                                        del locked[thread_id]
                                        info['depth'] -= item[DEPTH]
                                        write = True
                                        warnings.warn(
                                            'dead lock (priority=%r|thread=%r|id=%r) released' 
                                        %   (item[PRIORITY], thread_id, item[ID])
                                        )
                                for thread_id, item in list(queue.items()):
                                    if _lifespan < time() - item[MODIFIED_TIME]:
                                        del queue[thread_id]
                                        write = True
                                        warnings.warn(
                                            'lock died waiting (priority=%r|thread=%r|id=%r) removed from queue' 
                                        %   (item[PRIORITY], thread_id, item[ID])
                                        )
                            if not locked:
                                if 'priority' in info or 'id' in info:
                                    write = True
                                info.clear()
                                info['depth'] = 0
                            abortable = False
                            if _thread_id not in locked:
                                if _thread_id in queue:
                                    item = queue[_thread_id]
                                    if item[PRIORITY] != _priority or item[ID] != _id:
                                        raise RuntimeError('different lock already in queue in current thread')
                                    item[MODIFIED_TIME] = time()
                                    write = True
                                    if timeout is not None and item[MODIFIED_TIME] - item[SUBMIT_TIME] > timeout:
                                        del queue[_thread_id]
                                        raise Timeout
                                else:
                                    queue[_thread_id] = item = [_priority, _id, time(), time()]
                                    write = True
                                    abortable = True
                                while len(queue):
                                    next_id = min(queue, key=partial(PRIORITY_KEY, queue))
                                    item = queue[next_id]
                                    if not locked:
                                        locked[next_id] = item
                                        item[DEPTH] = 0
                                        del queue[next_id]
                                        info['priority'] = item[PRIORITY]
                                        info['id'] = item[ID]
                                    elif info['priority'] == item[PRIORITY] and info['id'] == item[ID]:
                                        locked[next_id] = item
                                        item[DEPTH] = 0
                                        del queue[next_id]
                                    else:
                                        break
                            if _thread_id in locked:
                                item = locked[_thread_id]
                                if item[PRIORITY] != _priority or item[ID] != _id:
                                    raise RuntimeError('different lock already acquired in current thread')
                                item[DEPTH] += 1
                                info['depth'] += 1
                                item[MODIFIED_TIME] = time()
                                write = True
                                return True
                            else:
                                if not block and abortable:
                                    del queue[_thread_id]
                                elif self._adaptative:
                                    prio = PRIORITY_KEY(queue, _thread_id)
                                    self._rank = sum(PRIORITY_KEY(queue, x) < prio for x in queue)
                                return False
                        finally:
                            if write:
                                file.seek(0)
                                file.truncate()
                                file.write(pickle.dumps([info, locked, queue]))
                except FileNotFoundError:
                    return False
                except MemoryError:
                    warnings.warn('MemoryError while acquiring %r' % self)
                    return False
    def acquired(self):
        _priority, _thread_id, _id = self._priority, self.thread_id, self.id
        try:
            with open(self._path, 'rb') as file:
                info, locked, queue = pickle.loads(file.read())
            return locked[_thread_id][DEPTH] if _thread_id in locked else 0
        except (FileNotFoundError, EOFError):
            return 0
    @BaseLock._lock_method
    def release(self):
        _priority, _thread_id, _id = self._priority, self.thread_id, self.id
        with self._scope:
            try:
                with open(self._path, 'br+') as file:
                    info, locked, queue = pickle.loads(file.read())
                    if _thread_id not in locked:
                        raise RuntimeError('%s is not acquired' % self)
                    item = locked[_thread_id]
                    depth = item[DEPTH]
                    if depth < 1:
                        raise RuntimeError('%r cannot be further released (depth=%d)' % (self, depth))
                    item[DEPTH] = depth = depth - 1
                    info['depth'] -= 1
                    if not depth:
                        del locked[_thread_id]
                        if not locked:
                            if not queue:
                                raise Empty
                            info.clear()
                            info['depth'] = 0
                    else:
                        item[MODIFIED_TIME] = time()
                    file.seek(0)
                    file.truncate()
                    file.write(pickle.dumps([info, locked, queue]))
                #e1! self.log('decrement %d' % depth)
            except FileNotFoundError:
                raise RuntimeError('%s is not acquired: file deleted' % self)
            except EOFError:
                warnings.warn('EOFError while releasing %r' % self)
            except Empty:
                try:
                    #e1! self.log('release')
                    os.remove(self._path)
                except Exception as e:
                    warnings.warn("unable to remove %s: <%s> %s" % (repr(self), e.__class__.__name__, str(e)))
    def __repr__(self):
        return "<%s at 0x%x | path=%s, id=%r, priority=%r>" % (
            type(self).__name__, id(self), self._path, self.id, self._priority
        )
    def last_modified(self):
        _priority, _thread_id, _id = self._priority, self.thread_id, self.id
        try:
            with open(self._path, 'rb') as file:
                try:
                    info, locked, queue = pickle.loads(file.read())
                except EOFError:
                    return os.path.getmtime(self._path)
            return min((item[MODIFIED_TIME] for item in locked.values()), default=0)
        except (FileNotFoundError, EOFError):
            return None
    def dead(self):
        if self._lifespan is None:
            return False
        if last_modified := self.last_modified():
            return self._lifespan < time() - last_modified
        return False
    def locked(self):
        _priority, _thread_id, _id = self._priority, self.thread_id, self.id
        try:
            with open(self._path, 'rb') as file:
                info, locked, queue = pickle.loads(file.read())
            return info['depth'] > 0
        except FileNotFoundError:
            return False
        except EOFError:
            return True
    def release_dead(self):
        _priority, _thread_id, _id = self._priority, self.thread_id, self.id
        _lifespan = self._lifespan
        if (release_scope := self._scope).acquire(block=False):
            try:
                try:
                    last_modified = os.path.getmtime(self._path)
                except FileNotFoundError:
                    pass
                else:
                    if _lifespan < time() - last_modified:
                        try:
                            os.remove(self._path)
                        except Exception as e:
                            warnings.warn(
                                "unable to release deadlock %s: <%s> %s"
                            %   (repr(self), e.__class__.__name__, str(e))
                            )
                        else:
                            warnings.warn('dead lock %s released' % self)
                        return
                with open(self._path, 'rb+') as file:
                    try:
                        info, locked, queue = pickle.loads(file.read())
                    except (EOFError, pickle.UnpicklingError):
                        warnings.warn('resetting corrupted lock %r' % self)
                        info, locked, queue = {'depth': 0}, {}, {}
                    else:
                        if _lifespan is not None:
                            for thread_id, item in list(locked.items()):
                                if _lifespan < time() - item[MODIFIED_TIME]:
                                    del locked[thread_id]
                                    info['depth'] -= item[DEPTH]
                                    warnings.warn(
                                        'dead lock (priority=%r|thread=%r|id=%r) released' 
                                    %   (item[PRIORITY], thread_id, item[ID])
                                    )
                            for thread_id, item in list(queue.items()):
                                if _lifespan < time() - item[MODIFIED_TIME]:
                                    del queue[thread_id]
                                    warnings.warn(
                                        'timeout: lock (priority=%r|thread=%r|id=%r) removed from queue' 
                                    %   (item[PRIORITY], thread_id, item[ID])
                                    )
                        if not locked:
                            info.clear()
                            info['depth'] = 0
                    file.seek(0)
                    file.truncate()
                    file.write(pickle.dumps([info, locked, queue]))
            except FileNotFoundError:
                pass
            finally:
                release_scope.release()

class _Config(SimpleRLock):
    _lifespan = 3600
    _sleep = 1e-4
    _timeout = 1
    _suffix = '.config'
    _attr = ('_path', '_config')
    _config_attr = None
    @classmethod
    def _get_path(cls, path):
        return path + cls._suffix
    def __init__(self, path, config):
        BaseLock.__init__(self, self._get_path(path), dict(config))
        self._config_state = ' '.join(map('%s=%r'.__mod__, config))
    @classmethod
    def from_dir(cls, dir, config):
        if not dir:
            try:
                os.mkdir(_DEFAULT_DIR_)
            except FileExistsError:
                pass
            dir = _DEFAULT_DIR_
        for i in range(10**6):
            try:
                path = os.path.join(dir, '%d.lock' % i)
                config_path = cls._get_path(path)
                if os.path.isfile(config_path) and time() - os.path.getmtime(config_path) < cls._lifespan:
                    continue
                config_ = [(name, value) if name != 'path' else (name, path) for name, value in config]
                self = cls(path, config_)
                self.create()
                return path, self
            except:
                pass
        raise RuntimeError('Unavailable lock at directory `%s`' % dir)
    def __reduce_ex__(self, protocol):
        from pickle import PickleError
        raise PickleError('%s instances are not picklable' % self.__class__.__name__)
    @property
    def id(self):
        return self._config_state
    def _assert_id(self, id):
        if id != self.id:
            raise RuntimeError('%r wrong configuration: found `%s`' % (self, id))
    def _create(self):
        with open(self._path, 'x') as file:
            file.write(self.id + '\n1_')
        #e1! self.log('acquired')
    def _acquire(self):
        try:
            self._create()
            return True
        except FileExistsError:
            with self._scope:
                id, count = self._apply(self._increment_func)
                #e1! self.log('increment %d' % count)
                return True
    def create(self):
        with _TimeoutThread(self._timeout) as timeout, _LifespanThread(self, self._lifespan):
            while True:
                try:
                    self._create()
                    return
                except:
                    if timeout:
                        raise
                _sleep_(self._sleep)
    def acquire(self):
        with _TimeoutThread(self._timeout) as timeout, _LifespanThread(self, self._lifespan):
            while True:
                try:
                    self._acquire()
                    return
                except:
                    if timeout:
                        raise
                _sleep_(self._sleep)
    def _release_condition(self, id, count):
        assert count >= 1
        return count == 1 and not os.path.isfile(self._config['path'])
    def release(self):
        try:
            super().release()
        except BaseException as e:
            try:
                tr = traceback.format_exc()
                warnings.warn(tr)
            except:
                warnings.warn('%s: %s' % (e.__class__.__name__, str(e)))
    def __repr__(self):
        return "<%s object path=%s config=(%s) at %s>" % (
            self.__class__.__name__,
            self._path,
            self.id,
            hex(id(self))
        )

def file_op(key='path', lock=True, id=None, priority=0, sleep=1e-4, lifespan=60, transfer_args=False):
    def file_op_(f):
        @wraps(f)
        def f_(*args, **kwargs):
            get = kwargs.get if transfer_args else kwargs.pop
            _lock = get('lock', lock)
            if _lock:
                _id = get('id', id)
                _priority = get('priority', priority)
                _sleep = get('sleep', sleep)
                _lifespan = get('lifespan', lifespan)
                if isinstance(key, int):
                    path = args[key]
                else:
                    try:
                        path = kwargs[key]
                    except KeyError:
                        path = inspect.signature(f).bind(*args, **kwargs).arguments[key]
                with RLock(path + '.lock', id=_id, sleep=_sleep, lifespan=_lifespan, priority=_priority):
                    return f(*args, **kwargs)
            else:
                return f(*args, **kwargs)
        return f_
    return file_op_
