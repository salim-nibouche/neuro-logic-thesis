
from itertools import starmap

from .context import get_context
from .._small_functions_ import rpartial, partial
from ..tqdm import tqdm

_pool_keys_ = {'processes', 'initializer', 'initargs'}
_tqdm_keys_ = {'verbose', 'print_step', 'mininterval', 'total', 'leave', 'ncols', 'unit', 'mode', 'desc', 'position', 'file'}

_filter_ = filter

def _mp_process_args_(func, iterable, const_args, const_kwargs, kwargs):
    if const_args or const_kwargs:
        func = rpartial(func, *const_args, **const_kwargs)
    pool_kwargs = {key : kwargs.pop(key) for key in _pool_keys_ & set(kwargs)}
    tqdm_kwargs = {key : kwargs.pop(key) for key in _tqdm_keys_ & set(kwargs)}
    if len(kwargs) > 0:
        raise KeyError(kwargs)
    pool_kwargs['globals'] = (func,)
    if pool_kwargs.get('processes', ...) is ...:
        from .util import ncpu
        pool_kwargs['processes'] = ncpu
    tqdm_kwargs.setdefault('verbose', 0)
    try:
        tqdm_kwargs.setdefault('total', len(iterable))
    except TypeError:
        pass
    return func, pool_kwargs, tqdm_kwargs

def _get_len_(iterable, chunksize=None):
    try:
        size = len(iterable)
    except TypeError:
        return None
    return size if chunksize is None else size // chunksize

def mp_map(
    func, iterable, const_args=(), const_kwargs={}, *, 
    filter=None, chunksize=None, method=None, force=False, **kwargs
):
    func, pool_kwargs, tqdm_kwargs = _mp_process_args_(func, iterable, const_args, const_kwargs, kwargs)
    if force or (pool_kwargs['processes'] != 1 and _get_len_(iterable, chunksize) not in {0,1}):
        with get_context(method).Pool(**pool_kwargs) as pool:
            func, = pool.globals
            return pool.map(
                func, iterable, filter=filter,
                chunksize=chunksize, **tqdm_kwargs
            )
    else:
        if 'initializer' in pool_kwargs:
            pool_kwargs.setdefault('initargs', ())
            pool_kwargs['initializer'](*pool_kwargs['initargs'])
        with tqdm(callable=func, **tqdm_kwargs) as func:
            return list(map(func, iterable)) if filter is None else list(_filter_(filter, map(func, iterable)))

def mp_imap(
    func, iterable, const_args=(), const_kwargs={}, *, 
    filter=None, chunksize=1, method=None, force=False, **kwargs
):
    func, pool_kwargs, tqdm_kwargs = _mp_process_args_(func, iterable, const_args, const_kwargs, kwargs)
    if force or (pool_kwargs['processes'] != 1 and _get_len_(iterable, chunksize) not in {0,1}):
        with get_context(method).Pool(**pool_kwargs) as pool:
            func, = pool.globals
            yield from pool.imap(
                func, iterable, filter=filter,
                chunksize=chunksize, **tqdm_kwargs
            )
    else:
        if 'initializer' in pool_kwargs:
            pool_kwargs.setdefault('initargs', ())
            pool_kwargs['initializer'](*pool_kwargs['initargs'])
        with tqdm(callable=func, **tqdm_kwargs) as func:
            yield from map(func, iterable) if filter is None else _filter_(filter, map(func, iterable))

def mp_imap_unordered(
    func, iterable, const_args=(), const_kwargs={}, *, 
    filter=None, chunksize=1, method=None, force=False, **kwargs
):
    func, pool_kwargs, tqdm_kwargs = _mp_process_args_(func, iterable, const_args, const_kwargs, kwargs)
    if force or (pool_kwargs['processes'] != 1 and _get_len_(iterable, chunksize) not in {0,1}):
        with get_context(method).Pool(**pool_kwargs) as pool:
            func, = pool.globals
            yield from pool.imap_unordered(
                func, iterable, filter=filter,
                chunksize=chunksize, **tqdm_kwargs
            )
    else:
        if 'initializer' in pool_kwargs:
            pool_kwargs.setdefault('initargs', ())
            pool_kwargs['initializer'](*pool_kwargs['initargs'])
        with tqdm(callable=func, **tqdm_kwargs) as func:
            yield from map(func, iterable) if filter is None else _filter_(filter, map(func, iterable))

def mp_starmap(
    func, iterable, const_args=(), const_kwargs={}, *, 
    filter=None, chunksize=None, method=None, force=False, **kwargs
):
    func, pool_kwargs, tqdm_kwargs = _mp_process_args_(func, iterable, const_args, const_kwargs, kwargs)
    if force or (pool_kwargs['processes'] != 1 and _get_len_(iterable, chunksize) not in {0,1}):
        with get_context(method).Pool(**pool_kwargs) as pool:
            func, = pool.globals
            return pool.starmap(
                func, iterable, filter=filter,
                chunksize=chunksize, **tqdm_kwargs
            )
    else:
        if 'initializer' in pool_kwargs:
            pool_kwargs.setdefault('initargs', ())
            pool_kwargs['initializer'](*pool_kwargs['initargs'])
        with tqdm(callable=func, **tqdm_kwargs) as func:
            return list(starmap(func, iterable)) if filter is None else list(_filter_(filter, starmap(func, iterable)))

def mp_starimap(
    func, iterable, const_args=(), const_kwargs={}, *, 
    filter=None, chunksize=1, method=None, force=False, **kwargs
):
    func, pool_kwargs, tqdm_kwargs = _mp_process_args_(func, iterable, const_args, const_kwargs, kwargs)
    if force or (pool_kwargs['processes'] != 1 and _get_len_(iterable, chunksize) not in {0,1}):
        with get_context(method).Pool(**pool_kwargs) as pool:
            func, = pool.globals
            yield from pool.starimap(
                func, iterable, filter=filter,
                chunksize=chunksize, **tqdm_kwargs
            )
    else:
        if 'initializer' in pool_kwargs:
            pool_kwargs.setdefault('initargs', ())
            pool_kwargs['initializer'](*pool_kwargs['initargs'])
        with tqdm(callable=func, **tqdm_kwargs) as func:
            yield from starmap(func, iterable) if filter is None else _filter_(filter, starmap(func, iterable))

def mp_dictmap(
    func, iterable, const_args=(), const_kwargs={}, *,
    filter=None, chunksize=1, method=None, force=False, **kwargs
):
    func, pool_kwargs, tqdm_kwargs = _mp_process_args_(func, iterable, const_args, const_kwargs, kwargs)
    if force or (pool_kwargs['processes'] != 1 and _get_len_(iterable, chunksize) not in {0,1}):
        with get_context(method).Pool(**pool_kwargs) as pool:
            func, = pool.globals
            return pool.dictmap(
                func, iterable, filter=filter, dtype=dtype,
                chunksize=chunksize, **tqdm_kwargs
            )
    else:
        if 'initializer' in pool_kwargs:
            pool_kwargs.setdefault('initargs', ())
            pool_kwargs['initializer'](*pool_kwargs['initargs'])
        with tqdm(callable=func, **tqdm_kwargs) as func:
            if filter is None:
                return {item: func(item) for item in iterable}
            else:
                return {item: func(item) for item in iterable if filter(item)}

def mp_setmap(
    func, iterable, const_args=(), const_kwargs={}, *, 
    filter=None, chunksize=1, method=None, force=False, **kwargs
):
    func, pool_kwargs, tqdm_kwargs = _mp_process_args_(func, iterable, const_args, const_kwargs, kwargs)
    if force or (pool_kwargs['processes'] != 1 and _get_len_(iterable, chunksize) not in {0,1}):
        with get_context(method).Pool(**pool_kwargs) as pool:
            func, = pool.globals
            return pool.setmap(
                func, iterable, filter=filter,
                chunksize=chunksize, **tqdm_kwargs
            )
    else:
        if 'initializer' in pool_kwargs:
            pool_kwargs.setdefault('initargs', ())
            pool_kwargs['initializer'](*pool_kwargs['initargs'])
        with tqdm(callable=func, **tqdm_kwargs) as func:
            return set(map(func, iterable)) if filter is None else set(_filter_(filter, map(func, iterable)))

def mp_numpymap(
    func, iterable, const_args=(), const_kwargs={}, *, dtype=None,
    filter=None, chunksize=1, method=None, force=False, **kwargs
):
    func, pool_kwargs, tqdm_kwargs = _mp_process_args_(func, iterable, const_args, const_kwargs, kwargs)
    if force or (pool_kwargs['processes'] != 1 and _get_len_(iterable, chunksize) not in {0,1}):
        with get_context(method).Pool(**pool_kwargs) as pool:
            func, = pool.globals
            return pool.numpymap(
                func, iterable, filter=filter, dtype=dtype,
                chunksize=chunksize, **tqdm_kwargs
            )
    else:
        if 'initializer' in pool_kwargs:
            pool_kwargs.setdefault('initargs', ())
            pool_kwargs['initializer'](*pool_kwargs['initargs'])
        with tqdm(callable=func, **tqdm_kwargs) as func:
            from numpy import array
            values = list(map(func, iterable)) if filter is None else list(_filter_(filter, map(func, iterable)))
            return array(values, dtype=dtype)

def mp_seriesmap(
    func, iterable, const_args=(), const_kwargs={}, *, dtype=None,
    filter=None, chunksize=1, method=None, force=False, **kwargs
):
    func, pool_kwargs, tqdm_kwargs = _mp_process_args_(func, iterable, const_args, const_kwargs, kwargs)
    if force or (pool_kwargs['processes'] != 1 and _get_len_(iterable, chunksize) not in {0,1}):
        with get_context(method).Pool(**pool_kwargs) as pool:
            func, = pool.globals
            return pool.seriesmap(
                func, iterable, filter=filter, dtype=dtype,
                chunksize=chunksize, **tqdm_kwargs
            )
    else:
        if 'initializer' in pool_kwargs:
            pool_kwargs.setdefault('initargs', ())
            pool_kwargs['initializer'](*pool_kwargs['initargs'])
        with tqdm(callable=func, **tqdm_kwargs) as func:
            from pandas import Series
            if filter is None:
                return pd.Series(list(map(func, iterable)), index=iterable, dtype=dtype)
            else:
                index, values = [], []
                for item in iterable:
                    value = func(item)
                    if filter(value):
                        index.append(item)
                        values.append(value)
                return pd.Series(values, index=index, dtype=dtype)

def mp_dataframemap(
    func, iterable, const_args=(), const_kwargs={}, *, axis=0, index=None, columns=None, items=False, dtype=None,
    filter=None, chunksize=1, method=None, force=False, **kwargs
):
    from pandas import DataFrame
    iterable_ = (
        (iterable.index if axis == 1 else iterable.columns) if isinstance(iterable, DataFrame)
        else iterable
    )
    func, pool_kwargs, tqdm_kwargs = _mp_process_args_(func, iterable_, const_args, const_kwargs, kwargs)
    if force or (pool_kwargs['processes'] != 1 and _get_len_(iterable_, chunksize) not in {0,1}):
        with get_context(method).Pool(**pool_kwargs) as pool:
            func, = pool.globals
            return pool.dataframemap(
                func, iterable, axis=axis, index=index, columns=columns, items=items, filter=filter, dtype=dtype,
                chunksize=chunksize, **tqdm_kwargs
            )
    else:
        if 'initializer' in pool_kwargs:
            pool_kwargs.setdefault('initargs', ())
            pool_kwargs['initializer'](*pool_kwargs['initargs'])
        with tqdm(callable=func, **tqdm_kwargs) as func:
            from .._proxy_.pool import _dataframe_process_iterable, _row_worker_wrap
            iterable, keys = _dataframe_process_iterable(iterable, axis, index, columns, items)
            if not items:
                func = partial(_row_worker_wrap, func)
            if filter is None:
                index = [key for key, _ in iterable]
                match axis:
                    case 0:
                        return DataFrame(dict(zip(index, map(func, iterable))), index=keys, dtype=dtype)
                    case 1:
                        return DataFrame(list(map(func, iterable)), index=index, columns=keys, dtype=dtype)
                    case _:
                        raise RuntimeError
            else:
                index, values = [], []
                for item in iterable:
                    value = func(item)
                    if filter(value):
                        index.append(item[0])
                        values.append(value)
                match axis:
                    case 0:
                        return DataFrame(dict(zip(index, values)), index=keys, dtype=dtype)
                    case 1:
                        return DataFrame(values, index=index, columns=keys, dtype=dtype)
                    case _:
                        raise RuntimeError

class QMapScope:
    def __init__(
        self, create_queue, create_out_queue, create_semaphore,
        qmap_kwargs, pool_kwargs, 
        method, timeout, tqdm_kwargs
    ):
        self._kwargs = qmap_kwargs, pool_kwargs, tqdm_kwargs
        self._method = method
        self._timeout = timeout
        self._create_queue = create_queue
        self._create_out_queue = create_out_queue
        self._create_semaphore = create_semaphore
    def __enter__(self):
        qmap_kwargs, pool_kwargs, tqdm_kwargs = self._kwargs
        self._pool = pool = get_context(self._method).Pool(**pool_kwargs)
        pool.__enter__()
        try:
            *qmap_kwargs_values, func = pool.globals
            qmap_kwargs = dict(zip(qmap_kwargs.keys(), qmap_kwargs_values))
            if self._create_queue is not None:
                qmap_kwargs['queue'] = self._create_queue
            if self._create_out_queue:
                qmap_kwargs['out_queue'] = True
            if self._create_semaphore is not None:
                qmap_kwargs['semaphore'] = self._create_semaphore
            self._scope = scope = pool.qmap(
                func, timeout=self._timeout, 
                **qmap_kwargs, **tqdm_kwargs
            )
            scope.__enter__()
        except Exception:
            pool.__exit__(None, None, None)
            raise
        return scope
    def __exit__(self, exc_type, exc_value, traceback):
        try:
            return self._scope.__exit__(exc_type, exc_value, traceback)
        finally:
            pool = self._pool
            del self._scope, self._pool
            pool.__exit__(None, None, None)

def mp_qmap(
    func, queue=None, const_args=(), const_kwargs={}, *, out_queue=None, 
    semaphore=None, stop_event=None, timeout=1e-2, method=None, **kwargs
):
    if const_args or const_kwargs:
        func = rpartial(func, *const_args, **const_kwargs)
    pool_kwargs = {key : kwargs.pop(key) for key in _pool_keys_ & set(kwargs)}
    tqdm_kwargs = {key : kwargs.pop(key) for key in _tqdm_keys_ & set(kwargs)}
    qmap_kwargs = {
        key: value for key, value in (
            ('queue', queue), ('out_queue', out_queue), 
            ('semaphore', semaphore), ('stop_event', stop_event)
        )
        if value is not None and not isinstance(value, int)
    }
    if len(kwargs) > 0:
        raise KeyError(kwargs)
    pool_kwargs['globals'] = tuple(qmap_kwargs.values()) + (func,)
    tqdm_kwargs.setdefault('verbose', 0)
    return QMapScope(
        queue if isinstance(queue, int) else None,
        out_queue is True, semaphore if isinstance(semaphore, int) else None,
        qmap_kwargs, pool_kwargs, method, timeout, tqdm_kwargs
    )



