
import os, numpy as np, pandas as pd, re, time, threading, sqlite3

from itertools import chain, filterfalse
from collections import defaultdict
from collections.abc import Sequence
from contextlib import nullcontext
from glob import glob
from datetime import datetime

from ..collection import SortedSet
from ..data import save, load
from ..file_lock import RLock

class TIDError(Exception):
    pass

def _get_default_lock_kwargs():
    import inspect
    signature = inspect.signature(RLock.__init__)
    return {
        k: v.default
        for k, v in signature.parameters.items()
        if v.default is not inspect.Parameter.empty and k != 'path'
    }
_default_lock_kwargs = {'lock': False} | _get_default_lock_kwargs()

def locked_method(**defaults):
    from functools import wraps
    def decorator(method):
        @wraps(method)
        def method_(*args, **kwargs):
            kwargs = (_default_lock_kwargs | defaults) | kwargs
            return method(*args, **kwargs)
        return method_
    return decorator

def get_lock(path, lock=False, **lock_kwargs):
    return RLock(path + '.lock', **lock_kwargs) if lock else nullcontext()

class SQLConnect:
    def __init__(self, path, detect_types=sqlite3.PARSE_DECLTYPES):
        self._path = path
        self._sqlkwargs = {'detect_types': detect_types}
    @property
    def lock(self):
        return self._lock
    def commit(self):
        return self._con.commit()
    class _Transaction_:
        def __init__(self, con, commit, lock):
            self._con = con
            self._commit = commit
            self._lock = lock
        def execute(self, *args, **kwargs):
            return self._cursor.execute(*args, **kwargs)
        def executemany(self, *args, **kwargs):
            return self._cursor.executemany(*args, **kwargs)
        def __enter__(self):
            self._cursor = self._con._con.cursor()
            self._lock.__enter__()
            return self
        def __exit__(self, type, value, tb):
            try:
                if self._commit:
                    self._con.commit()
            finally:
                self._lock.__exit__(type, value, tb)
                self._cursor.close()
                del self._cursor
    def transaction(self, *, commit=False, lock=None):
        if lock is None or lock is False:
            lock = nullcontext()
        return type(self)._Transaction_(self, commit, lock)
    def __enter__(self):
        self._con = sqlite3.connect(self._path, **self._sqlkwargs)
        return self
    def __exit__(self, type, value, tb):
        self._con.close()
        del self._con

class TIDGenerator:
    def __init__(self, start=0, ctx='threading'):
        if ctx == 'threading':
            from ..threading import Counter
            self._counter = Counter(start=start)
        else:
            from ..multiprocessing import get_context
            self._counter = get_context(ctx).Counter(start=start)
    def __iter__(self):
        return self
    def __next__(self):
        return self._counter.increment_return()

class FileTIDGenerator:
    def __init__(self, path, **lock_kwargs):
        self._path = path
        self._lock = RLock(path + '.lock', **lock_kwargs)
    def __iter__(self):
        return self
    def __next__(self):
        path = self._path
        with self._lock:
            try:
                tid = load(path)
            except FileNotFoundError:
                tid = 0
            save(tid + 1, path)
        return tid

class SQLTIDGenerator:
    def __init__(self, path, **lock_kwargs):
        self._path = path
        self._lock = RLock(path + '.lock', **lock_kwargs)
    def __iter__(self):
        return self
    def next(self, cursor):
        (tid,), = cursor.execute('SELECT "next_tid" FROM "_globals"').fetchall()
        cursor.execute('UPDATE "_globals" SET next_tid = next_tid + 1')
        return tid
    def __next__(self):
        con = sqlite3.connect(self._path, detect_types=sqlite3.PARSE_DECLTYPES)
        cursor = con.cursor()
        with self._lock:
            try:
                tid = self.next(cursor)
                con.commit()
                return tid
            finally:
                cursor.close()
                con.close()


from pandas import isna as _isnan_
_nan_ = float('nan')

def _record_(x):
    return [] if _isnan_(x) else [x]

def _index_(x):
    return [] if x == -1 else [x]

def _pop_(x):
    try:
        return x[0]
    except IndexError:
        return _nan_

def _pop_int_(x):
    try:
        return x[0]
    except IndexError:
        return -1

def _rows_(vals, running):
    t = datetime.utcfromtimestamp(time.time())
    return dict(
        _result={'status': 'running' if running else 'new'}, 
        _info={'book_time': t, 'refresh_time': t}, 
        _vals=vals
    )

def _tid_to_index_(_tid):
    if _tid and len(range(_tid._list[0], _tid._list[-1] + 1)) > len(_tid):
        return pd.Index(_tid, name='tid')
    elif _tid:
        return pd.RangeIndex(_tid._list[0], _tid._list[-1] + 1, name='tid')
    else:
        return pd.RangeIndex(0, name='tid')

def _fill_value_(dtype):
    try:
        return dtype.na_value 
    except AttributeError:
        try:
            return dtype.type(None)
        except TypeError:
            return np.nan

def is_str(x):
    return isinstance(x, (str, np.str_))

def is_number(x):
    return isinstance(x, (int, float, np.number))

def is_int(x):
    return isinstance(x, (int, np.integer)) or (isinstance(x, (float, np.number)) and x == round(x))

def is_int_sequence(x):
    return (
        (isinstance(x, (np.ndarray, pd.Index)) and x.dtype.name.startswith('int'))
    or  (isinstance(x, (Sequence, np.ndarray, pd.Index)) and len(x) and is_int(x[0]))
    or  isinstance(x, SortedSet)
    )

def is_str_sequence(x):
    return (
        (isinstance(x, (np.ndarray, pd.Index)) and x.dtype.name.startswith('str'))
    or  (isinstance(x, (Sequence, np.ndarray, pd.Index)) and len(x) and is_str(x[0]))
    )

def _pytype_to_sqltype(t):
    if issubclass(t, (int, np.integer)):
        return 'INTEGER'
    if issubclass(t, (float, np.floating)):
        return 'REAL'
    if issubclass(t, (str, np.str_)):
        return 'TEXT'
    if issubclass(t, (datetime, np.datetime64)):
        return 'TIMESTAMP'
    if issubclass(t, bytes):
        return 'BLOB'
    return ''

def _cast_sqlite_type(x):
    if isinstance(x, (int, float, str, bytes)):
        return x
    if pd.isna(x):
        return None
    if isinstance(x, datetime):
        return x.to_pydatetime() if hasattr(x, 'to_pydatetime') else x
    if isinstance(x, np.datetime64):
        return x.astype(datetime)
    if isinstance(x, np.str_):
        return str(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        return float(x)
    if isinstance(x, np.complexfloating):
        return complex(x)
    return x

def _cast_cell_type(val, dtypes, key):
    try:
        dtype = dtypes[key]
    except KeyError:
        return val
    else:
        return dtype.na_value if hasattr(dtype, 'na_value') and pd.isna(val) else dtype.type(val)

def _cast_row_type(row, dtypes, how):
    if isinstance(row, pd.Series):
        if dtypes:
            if len(row.index) < len(dtypes):
                dtypes = {key: dtypes[key] for key in filter(dtypes.__contains__, row.index)}
            else:
                keys = set(row.index)
                dtypes = {key: dtype for key, dtype in dtypes.items() if key in keys}
            row = row.to_frame().transpose().astype(dtypes, copy=False) if dtypes else row
        match how:
            case 'split':
                return (row.index, row.values)
            case 'mapping':
                return row
            case 'generator':
                return iter(row.items())
    elif how == 'split':
        keys, values = [], []
        if dtypes:
            for key, val in row.items():
                keys.append(key)
                values.append(_cast_cell_type(val, dtypes, key))
        else:
            for key, val in row.items():
                keys.append(key)
                values.append(val)
        return keys, values
    else:
        if dtypes:
            row = ((key, _cast_cell_type(val, dtypes, key)) for key, val in row.items())
            match how:
                case 'mapping':
                    return dict(row)
                case 'generator':
                    return row
        else:
            match how:
                case 'mapping':
                    return row
                case 'generator':
                    return iter(row.items())
    raise ValueError('invalid parameter how=%r' % how)

def _update_table(table, tid, row, dtypes):
    if len(row) > 10:
        keys, values = _cast_row_type(row, dtypes, how='split')
        table.loc[tid, keys] = values
    else:
        for key, val in _cast_row_type(row, dtypes, how='generator'):
            table.loc[tid, key] = val

def _table_add_new_columns(_table, name, columns):
    table = _table[name]
    new_columns = set(filterfalse(set(table.keys()).__contains__, columns))
    if new_columns:
        _table[name] = pd.concat(
            [
                table, 
                pd.DataFrame(
                    columns=list(new_columns), 
                    index=pd.Index([], name='tid')
                )
            ],
            axis=1,
            copy=False
        )
    return new_columns
    
def _process_path(path):
    try:
        head, ext = path.rsplit('.', 1)
    except ValueError:
        raise ValueError('invalid path: %s (must end with .trials.<format>)' % path)
    if head[-len('.trials'):] != '.trials':
        raise ValueError('invalid path: %s (must end with .trials.<format>)' % path)
    head = head[:-len('.trials')]
    return head, ext

def _inspect_split_path(head, ext):
    if ext == 'db':
        return head + '.trials.' + ext
    from glob import glob
    try:
        paths = glob(head + '.trials.*.' + ext)
        if not paths:
            raise FileNotFoundError('no table file found: %r' % (head + '.trials.*.' + ext))
        try:
            return {
                re.match(r'^.*\.trials\.(\w+)\.%s$' % ext, p).group(1): p
                for p in paths
            }
        except Exception as e:
            raise FileNotFoundError('invalid paths %r : %s' % (paths, e))
    except FileNotFoundError:
        if ext in ('parquet', 'csv'):
            raise
        else:
            return head + '.trials.' + ext

class Location:
    _split_extensions = {'csv', 'parquet'}
    _nosplit_extensions = {'db'}
    def __init__(self, path, lock_if_split=False, **lock_kwargs):
        self._head, self._ext = _process_path(path)
        self._path = path
        self._lock_if_split = lock_if_split
        self._lock = get_lock(self.path, **lock_kwargs)
    @property
    def path(self):
        return self._path
    @property
    def head(self):
        return self._head
    @property
    def ext(self):
        return self._ext
    @property
    def is_split(self):
        return self._is_split
    def _fragment_path(self, name):
        return (
            '%s.trials.%s.%s.json' % (self._head, self._ext, name)
            if name in ('_signature', '_globals')
            else '%s.trials.%s.%s' % (self._head, name, self._ext)
        )
    def __getitem__(self, name):
        if not self._is_split:
            raise NotImplementedError
        return self._fragment_path(name)
    def __enter__(self):
        if hasattr(self, '_is_split'):
            raise RuntimeError('context already entered')
        ext = self._ext
        if ext in type(self)._nosplit_extensions:
            self._is_split = False
            return self
        if self._lock_if_split:
            self._lock.__enter__()
        hit_except = False
        try:
            if ext in type(self)._split_extensions or os.path.isfile(self._fragment_path('_globals')):
                self._is_split = True
                return self
            else:
                self._is_split = False
                return self
        except:
            hit_except = True
            if not self._lock.__exit__(*sys.exc_info()):
                raise
        finally:
            if not hit_except and self._lock_if_split and not getattr(self, '_is_split', False):
                self._lock.__exit__(None, None, None)
    def __exit__ (self, type, value, tb):
        if self._lock_if_split and getattr(self, '_is_split', False):
            self._lock.__exit__(type, value, tb)
        try:
            del self._is_split
        except AttributeError:
            warnings.warn('context not entered')

def pop_lock_kwargs(kwargs):
    return {key: kwargs.pop(key, default) for key, default in _default_lock_kwargs.items()}

def _update_on_file_process_args(args, kwargs):
    lock_kwargs = pop_lock_kwargs(kwargs)
    if 'tid' in kwargs:
        args = (kwargs.pop('tid'), *args)
    if not args:
        raise ValueError('empty args')
    if len(args) == 1 and isinstance(args[0], int):
        rows = {args[0] : defaultdict(dict, kwargs)}
    else:
        rows = {}
        for item in args:
            if isinstance(item, tuple) and len(item) == 2:
                tid, row = item
            elif isinstance(item, dict):
                item = dict(item)
                tid, row = item.pop('tid'), item
            else:
                rpr = repr(args)
                if len(rpr) > 300:
                    rpr = rpr[:146] + ' [...] ' + rpr[-146:]
                raise ValueError('invalid args: %s' % rpr)
            row = defaultdict(dict, {name: vals.copy() for name, vals in row.items()})
            for name, vals in kwargs.items():
                row[name].update(vals)
            rows[tid] = row
    return rows, lock_kwargs






