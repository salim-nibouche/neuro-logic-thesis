#
# Alternative implementation of CPython 3.12 (https://github.com/python/cpython/blob/3.12/Lib/multiprocessing/pool.py)
# Subclasses `multiprocessing.Pool`.
#

import multiprocessing.pool as mp_pool

from time import sleep, perf_counter
from queue import Empty
from functools import partial
from collections import defaultdict

from multiprocessing.pool import mapstar, starmapstar, ApplyResult, IMapIterator, IMapUnorderedIterator, TimeoutError

from ..threading import all_event as threading_all_event, SkipItem, PutBackItem
from ..globals import (
    get_global, get_globals, set_globals, unset_globals, 
    set_global_keys, get_global_key, get_global_keys, _LOCK_ as global_lock
)
from .util import ncpu
from .._small_functions_ import none, all_referents, Counter as SimpleCounter

_callable_ = callable
_timeout_ = 0.3 #0xfff

class Task:
    task_counter = 0
    def __init__(self, callable, global_args=(), global_kwargs=(), count=False, tqdm=0, count_step=1, global_space=None):
        with global_lock:
            self.task_id = Task.task_counter
            Task.task_counter += 1
        if not _callable_(callable):
            raise TypeError
        self.callable = callable
        self.ids = tuple(map(id, global_args))
        self.kwids = {key:id(val) for key,val in dict(global_kwargs).items()}
        self.count = bool(count)
        if self.count:
            global_space['task_counter', self.task_id] = global_space._manager.Counter().__rigid__
        self.tqdm = tqdm
        self.update_n = self.count or self.tqdm
        self.count_step = count_step
        if self.update_n and self.count_step == 1:
            self._n = SimpleCounter()
    @property
    def n(self):
        try:
            return self._n.value
        except AttributeError:
            self._n = n = get_global_key('local_task_counter')[self.task_id]
            return n.value
    @n.setter
    def n(self, value):
        self._n.value = value
    @staticmethod
    def _retrieve_task_count(task_id):
        local_task_counter = get_global_key('local_task_counter')
        try:
            return local_task_counter.pop(task_id).value
        except KeyError:
            return 0
    @property
    def space(self):
        try:
            return self._space
        except AttributeError:
            self._space = space = get_global_key('global_space')
            return space
    @property
    def process_num(self):
        try:
            return self._process_num
        except AttributeError:
            self._process_num = process_num = get_global_key('process_num')
            return process_num
    @property
    def counter(self):
        try:
            return self._counter
        except AttributeError:
            self._counter = counter = self.space['task_counter', self.task_id]
            return counter
    @property
    def tqdm_manager(self):
        try:
            return self._tqdm_manager
        except AttributeError:
            self._tqdm_manager = tqdm_manager = self.space['tqdm']
            return tqdm_manager
    def __call__(self, *args, **kwargs):
        global_args, global_kwargs = get_globals(*self.ids, **self.kwids)
        args += global_args
        kwargs.update(global_kwargs)
        result = self.callable(*args, **kwargs)
        if self.update_n:
            self.n += 1
            if self.n >= self.count_step:
                self.n -= self.count_step
                if self.count:
                    self.counter.increment(self.count_step)
                if self.space.get(('task_alive', self.task_id)):
                    if self.tqdm > 0:
                        self.tqdm_manager.update(self._tqdm_id, self.count_step)
                    if self.tqdm > 1:
                        self.tqdm_manager.update(
                            self.space['tqdm_id', self.task_id, self.process_num], 
                            self.count_step
                        )
        return result

class Initializer(Task):
    def __init__(self, initializer, global_args=(), global_kwargs=()):
        if initializer is None:
            initializer = none
        super().__init__(initializer, global_args=global_args, global_kwargs=global_kwargs)
    def __call__(self, space, *args, **kwargs):
        set_global_keys(
            global_space=space, 
            process_num=space['process_num_counter'].increment_return(),
            local_task_counter=defaultdict(SimpleCounter)
        )
        return super().__call__(*args, **kwargs)

class SpawnInitializer(Initializer):
    def __init__(self, processes, initializer, global_args=(), global_kwargs=()):
        super().__init__(initializer, global_args, global_kwargs)
        self.processes = processes
    def __call__(self, globals, space, *args, **kwargs):
        set_global_keys(*globals.items())
        result = super().__call__(space, *args, **kwargs)
        process_num_counter = get_global_key('global_space')['process_num_counter']
        while process_num_counter.value < self.processes:
            sleep(1e-3)
        return result

class ApplymapTask(Task):
    def __init__(self, callable, processes, sleep=1e-3, timeout=float('inf'), **kwargs):
        super().__init__(callable, count=True, **kwargs)
        self.sleep = sleep
        self.timeout = timeout
        self.processes = processes
    def __call__(self, *args, **kwargs):
        start_time = perf_counter()
        counter = self.counter
        while counter.value != self.process_num:
            if perf_counter() - start_time > self.timeout:
                raise TimeoutError
            sleep(self.sleep)
        result = super().__call__(*args, **kwargs)
        while counter.value < self.processes:
            if perf_counter() - start_time > self.timeout:
                raise TimeoutError
            sleep(self.sleep)
        return result

class ApplymapAsyncTask(Task):
    def __init__(self, callable, processes, sleep=1e-3, timeout=float('inf'), **kwargs):
        super().__init__(callable, count=True, **kwargs)
        self.sleep = sleep
        self.timeout = timeout
        self.processes = processes
    def __call__(self, *args, **kwargs):
        start_time = perf_counter()
        counter = self.counter
        result = super().__call__(*args, **kwargs)
        while counter.value < self.processes:
            if perf_counter() - start_time > self.timeout:
                raise TimeoutError
            sleep(self.sleep)
        return result

class TqdmContext:
    from ..tqdm import Tqdm as tqdm
    _process_print_step_=tqdm._process_print_step_
    def __init__(self, pool, *args):
        self.pool = pool
        self.space = pool.space
        self.applymap = pool.applymap
        self.applymap_async = pool.applymap_async
        self._processes_ = pool._processes_
        self.args = args
    def __enter__(self):
        task, iterable, verbose, kwargs, mode = self.args
        if verbose > 0:
            try:
                kwargs.setdefault('total', len(iterable))
            except TypeError:
                pass
            self._tqdm_id = task._tqdm_id = self.space['tqdm'].open(**kwargs)
            if verbose > 1:
                kwargs = kwargs.copy()
                if mode == 'relative':
                    if 'total' in kwargs:
                        kwargs['total'] //= self._processes_
                    kwargs['adjust'] = True
                desc = kwargs.pop('desc') + '-%d' if 'desc' in kwargs else '%d'
                for i in range(self._processes_):
                    self.space['tqdm_id', task.task_id, i] = self.space['tqdm'].open(desc=desc%i, **kwargs)
        self.space['task_alive', task.task_id] = True
    def __exit__(self, exc_type, exc_value, traceback):
        task, _, verbose, _, _ = self.args
        del self.space['task_alive', task.task_id]
        if task.update_n and task.count_step != 1:
            task_counts = self.applymap(task._retrieve_task_count, args=(task.task_id,), timeout=30)
            if n := sum(task_counts):
                if task.count:
                    self.space['task_counter', task.task_id].increment(n)
                if verbose > 0:
                    self.space['tqdm'].update(self._tqdm_id, n)
                    if verbose > 1:
                        for i in range(self._processes_):
                            self.space['tqdm'].update(self.space['tqdm_id', task.task_id, i], task_counts[i])
        if task.count:
            del self.space['task_counter', task.task_id]
        if verbose > 0:
            self.space['tqdm'].close(self._tqdm_id)
            if verbose > 1:
                for i in range(self._processes_):
                    self.space['tqdm'].close(self.space['tqdm_id', task.task_id, i])
                    del self.space['tqdm_id', task.task_id, i]

def _qapply_(task, queue_id, task_id, timeout):
    queue = get_global(queue_id)
    global_space = get_global_key('global_space')
    qmap_stop_event = global_space['qmap_stop_event', task_id]
    qmap_semaphore = global_space['qmap_semaphore', task_id]
    while True:
        try:
            if qmap_semaphore is not None:
                qmap_semaphore.acquire()
            item = queue.get(True, timeout)
        except Empty:
            if qmap_stop_event.is_set():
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
        finally:
            if qmap_semaphore is not None:
                qmap_semaphore.release()

def _qmap_(task, queue_id, out_queue_id, task_id, timeout):
    queue = get_global(queue_id)
    out_queue = get_global(out_queue_id)
    global_space = get_global_key('global_space')
    qmap_stop_event = global_space['qmap_stop_event', task_id]
    qmap_semaphore = global_space['qmap_semaphore', task_id]
    while True:
        try:
            if qmap_semaphore is not None:
                qmap_semaphore.acquire()
            item = queue.get(True, timeout)
        except Empty:
            if qmap_stop_event.is_set():
                break
        else:
            try:
                out_queue.put(task(item))
            except PutBackItem:
                queue.put(item)
            except SkipItem:
                pass
        finally:
            if qmap_semaphore is not None:
                qmap_semaphore.release()

class _QApply_:
    def __init__(self, apply, func, processes, tqdm_context, args, global_space, use_semaphore):
        self.space = global_space
        self.task_id = args[0].task_id
        self.tqdm_context = tqdm_context
        self.tqdm_context.__enter__()
        self.stop_event = self.space._manager.Event()
        self.space['qmap_stop_event', self.task_id] = self.stop_event.__rigid__
        from .._proxy_.manager import BaseProxy
        self.space['qmap_semaphore', self.task_id] = (
            use_semaphore 
            if (
                isinstance(use_semaphore, BaseProxy) 
            and use_semaphore._manager._id == self.space._manager._id
            )
            else self.space._manager.BoundedSemaphore(use_semaphore).__rigid__
            if use_semaphore>0 
            else None
        )
        self.tasks = [apply(func, args=args) for _ in range(processes)]
        if True:
            self.done_event = self.space._manager._ctx.Event()
            threading_all_event([task._event for task in self.tasks], self.done_event)
    def close(self):
        self.stop_event.set()
    def join(self):
        for task in self.tasks:
            task.wait()
        self.tqdm_context.__exit__(None, None, None)
        del self.space['qmap_stop_event', self.task_id]
        del self.space['qmap_semaphore', self.task_id]
        del self.stop_event
    def __enter__(self):
        return self
    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
        self.join()

class Pool(mp_pool.Pool):
    TqdmContext=TqdmContext
    def set_tqdm_context(self, tqdm_context):
        self.TqdmContext = tqdm_context
    def __init__(self, processes=ncpu, initializer=None, initargs=(), globals=(), 
            init_global_args=(), init_global_kwargs=(), maxtasksperchild=None, 
            context=None, manager=None):
        self._processes_ = processes
        self.context = context
        if manager is None:
            manager = context.Manager()
        self.space = manager.dict()
        if context._name != 'spawn':
            self._set_globals_(globals, manager)
            initializer = Initializer(initializer, global_args=init_global_args, 
                global_kwargs=init_global_kwargs)
            initargs = (self.space, *initargs)
        else:
            self._set_globals_((), manager)
            initializer = SpawnInitializer(processes, initializer, global_args=init_global_args, 
                global_kwargs=init_global_kwargs)
            initargs = ({id(x):x for x in globals}, self.space, *initargs)
        super().__init__(processes=processes, initializer=initializer, initargs=initargs, 
                maxtasksperchild=maxtasksperchild, context=context)
    def _set_globals_(self, globals, manager):
        self._global_ids_,_ = set_globals(*globals)
        self.space['stdout_lock'] = manager.RLock().__rigid__
        self.space['process_num_counter'] = manager.Counter().__rigid__
        self.space['task_counter'] = manager.Counter().__rigid__
        self.space['tqdm'] = manager.tqdm_manager().__rigid__
        self._globals_ = True
    @staticmethod
    def _clear_globals():
        from ..globals import clear
        clear()
    def _unset_globals_(self):
        if self.context._name == 'spawn':
            self.applymap_async(self._clear_globals)
        if self._globals_:
            unset_globals(*self._global_ids_)
            manager = self.space._manager
            del self.space
            self._globals_ = False
            return manager
    def close(self):
        manager = self._unset_globals_()
        super().close()
        self.join()
        if manager is not None:
            manager.close()
    def terminate(self):
        manager = self._unset_globals_()
        super().terminate()
        self.join()
        if manager is not None:
            manager.close()
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.terminate()
    def _generator_wrap(self, g):
        tr = None
        try:
            yield from g
        except Exception:
            import traceback
            tr = traceback.format_exc()
        if tr:
            import re
            match = re.match(r'RemoteTraceback\(((?:.|\n)*)\)multiprocessing\.pool\.RemoteTraceback:((?:.|\n)*)', tr)
            if match:
                tr = str(match.group(2))
            raise mp_pool.RemoteTraceback(tr)
    class _async_wrap:
        def __init__(self, pool, item):
            self._pool = pool
            self._item = item
            self._event = item._event
        def _call_async_method(self, name, *args, **kwargs):
            tr = None
            try:
                return getattr(self._item, name)(*args, **kwargs)
            except Exception:
                import traceback
                tr = traceback.format_exc()
            if tr:
                import re
                tr = re.match(r'RemoteTraceback\(((?:.|\n)*)\)multiprocessing\.pool\.RemoteTraceback:((?:.|\n)*)', tr)
                if match:
                    tr = str(match.group(2))
                raise mp_pool.RemoteTraceback(tr)
        from functools import wraps
        @wraps(mp_pool.ApplyResult.get)
        def get(self, *args, **kwargs):
            return self._call_async_method('get', *args, **kwargs)
        @wraps(mp_pool.ApplyResult.get)
        def wait(self, *args, **kwargs):
            return self._call_async_method('wait', *args, **kwargs)
        @wraps(mp_pool.ApplyResult.get)
        def ready(self, *args, **kwargs):
            return self._call_async_method('ready', *args, **kwargs)
        @wraps(mp_pool.ApplyResult.get)
        def successful(self, *args, **kwargs):
            return self._call_async_method('successful', *args, **kwargs)
        del wraps
    @staticmethod
    def _pool_method(method):
        from functools import wraps
        @wraps(method)
        def _method(self, *args, **kwargs):
            tr = None
            try:
                result = method(self, *args, **kwargs)
                if isinstance(result, type((_ for _ in ()))):
                    result = self._generator_wrap(result)
                if isinstance(result, mp_pool.ApplyResult):
                    result = self._async_wrap(self, result)
                return result
            except:
                import traceback
                tr = traceback.format_exc()
            if tr:
                raise mp_pool.RemoteTraceback(tr)
        return _method
    @_pool_method
    def applymap(self, func, args=(), kwargs=(), global_args=(), global_kwargs=(), 
            sleep=1e-3, timeout=float('inf')):
        task = ApplymapTask(func, self._processes_, global_args=global_args, 
            global_kwargs=global_kwargs, sleep=sleep, timeout=timeout, global_space=self.space)
        _apply_async_ = super().apply_async
        results = [_apply_async_(task, args=args, kwds=dict(kwargs)) 
                    for _ in range(self._processes_)]
        results = [result.get() for result in results]
        del self.space['task_counter', task.task_id]
        return results
    @_pool_method
    def applymap_async(self, func, args=(), kwargs=(), global_args=(), global_kwargs=(), 
            sleep=1e-3, timeout=float('inf')):
        task = ApplymapAsyncTask(func, self._processes_, global_args=global_args, 
            global_kwargs=global_kwargs, sleep=sleep, timeout=timeout, global_space=self.space)
        _apply_async_ = super().apply_async
        results = [_apply_async_(task, args=args, kwds=dict(kwargs)) 
                   for _ in range(self._processes_)]
        results = [result.get() for result in results]
        del self.space['task_counter', task.task_id]
        return results
    @_pool_method
    def apply(self, func, args=(), kwds={}, global_args=(), global_kwargs=()):
        task = Task(func, global_args=global_args, global_kwargs=global_kwargs)
        return super().apply(task, args=args, kwds=kwds)
    @_pool_method
    def apply_async(self, func, args=(), kwds={}, global_args=(), global_kwargs=(),
            callback=None, error_callback=None):
        task = Task(func, global_args=global_args, global_kwargs=global_kwargs)
        return super().apply_async(task, args=args, kwds=kwds, 
                    callback=callback, error_callback=error_callback)
    @_pool_method
    def map(self, func, iterable, global_args=(), global_kwargs=(), chunksize=None, 
            verbose=0, **kwargs):
        if verbose>0:
            self.TqdmContext._process_print_step_(iterable, kwargs)
            count_step = max(1,kwargs['print_step']//self._processes_)
        else:
            count_step = 1
        task = Task(
            func, global_args=global_args, global_kwargs=global_kwargs,
            tqdm=verbose, count_step=count_step, global_space=self.space
        )
        with self.TqdmContext(self, task, iterable, verbose, kwargs, kwargs.pop('mode', 'absolute')):
            return super().map(task, iterable, chunksize=chunksize)
    @_pool_method
    def map_async(self, func, iterable, global_args=(), global_kwargs=(), chunksize=None, 
            callback=None, error_callback=None):
        task = Task(func, global_args=global_args, global_kwargs=global_kwargs)
        return super().map_async(task, iterable, chunksize=chunksize, 
                    callback=callback, error_callback=error_callback)
    @_pool_method
    def imap(self, func, iterable, global_args=(), global_kwargs=(), chunksize=1, 
            verbose=0, **kwargs):
        if verbose>0:
            self.TqdmContext._process_print_step_(iterable, kwargs)
            count_step = max(1,kwargs['print_step']//self._processes_)
        else:
            count_step = 1
        task = Task(
            func, global_args=global_args, global_kwargs=global_kwargs,
            tqdm=verbose, count_step=count_step, global_space=self.space
        )
        with self.TqdmContext(self, task, iterable, verbose, kwargs, kwargs.pop('mode', 'absolute')):
            yield from super().imap(task, iterable, chunksize=chunksize)
    @_pool_method
    def imap_unordered(self, func, iterable, global_args=(), global_kwargs=(), chunksize=1,
            verbose=0, **kwargs):
        if verbose>0:
            self.TqdmContext._process_print_step_(iterable, kwargs)
            count_step = max(1,kwargs['print_step']//self._processes_)
        else:
            count_step = 1
        task = Task(
            func, global_args=global_args, global_kwargs=global_kwargs,
            tqdm=verbose, count_step=count_step, global_space=self.space
        )
        with self.TqdmContext(self, task, iterable, verbose, kwargs, kwargs.pop('mode', 'absolute')):
            yield from super().imap_unordered(task, iterable, chunksize=chunksize)
    def qmap(self, func, queue, global_args=(), global_kwargs=(), out_queue=None, use_semaphore=False,
            timeout=0.1, verbose=0, **kwargs):
        if verbose>0:
            self.TqdmContext._process_print_step_(queue, kwargs)
            count_step = max(1,kwargs['print_step']//self._processes_)
        else:
            count_step = 1
        task = Task(
            func, global_args=global_args, global_kwargs=global_kwargs,
            tqdm=verbose, count_step=count_step, global_space=self.space
        )
        func = _qapply_ if out_queue is None else _qmap_
        args = ((task, id(queue), task.task_id, timeout) if out_queue is None
               else (task, id(queue), id(out_queue), task.task_id, timeout))
        tqdm_context = self.TqdmContext(self, task, queue, verbose, kwargs, kwargs.pop('mode', 'absolute'))
        return _QApply_(partial(self._pool_method(mp_pool.Pool.apply_async), self), func, self._processes_, tqdm_context, args, self.space, use_semaphore)
    @_pool_method
    def starmap(self, func, iterable, global_args=(), global_kwargs=(), chunksize=None,
            verbose=0, **kwargs):
        if verbose>0:
            self.TqdmContext._process_print_step_(iterable, kwargs)
            count_step = max(1,kwargs['print_step']//self._processes_)
        else:
            count_step = 1
        task = Task(
            func, global_args=global_args, global_kwargs=global_kwargs,
            tqdm=verbose, count_step=count_step, global_space=self.space
        )
        with self.TqdmContext(self, task, iterable, verbose, kwargs, kwargs.pop('mode', 'absolute')):
            return super().starmap(task, iterable, chunksize=chunksize)
    @_pool_method
    def starmap_async(self, func, iterable, global_args=(), global_kwargs=(), chunksize=None, 
            callback=None, error_callback=None):
        task = Task(func, global_args=global_args, global_kwargs=global_kwargs)
        return super().starmap_async(task, iterable, chunksize=chunksize, 
                    callback=callback, error_callback=error_callback)
