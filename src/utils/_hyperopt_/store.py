
import os, numpy as np, pandas as pd, re, time, threading, warnings
from json import dumps
from pandas.api.types import pandas_dtype
from itertools import chain, filterfalse
from contextlib import nullcontext
from collections import defaultdict
from datetime import datetime
from textwrap import shorten

from ..tqdm import tqdm
from ..debug import verbose_wrap

from .util import (
    SortedSet, save, load, get_lock, locked_method, SQLConnect,
    _pytype_to_sqltype, _cast_sqlite_type, _cast_row_type, _update_table, _table_add_new_columns,
    Location, _process_path, _inspect_split_path, _update_on_file_process_args
)

def _load_signature(location, **lock_kwargs):
    if not lock_kwargs:
        lock_kwargs['lock'] = False
    if location.ext == 'db':
        lock = get_lock(location.path, **lock_kwargs)
        with SQLConnect(location.path) as con, con.transaction(lock=lock) as cursor:
            return _db_fetch_signature(cursor)
    elif location.is_split:
        try:
            _signature = load(location['_signature'], lock=lock_kwargs)
        except FileNotFoundError:
            return {}
        return {
            name: {key: pandas_dtype(dtype) for key, dtype in dtypes.items()}
            for name, dtypes in _signature.items()
        }
    else:
        raise NotImplementedError

def _db_fetch_signature(cursor):
    _signature = defaultdict(dict)
    for name, key, dtype in cursor.execute('SELECT "table", "column", "dtype" FROM "_signature"'):
        _signature[name][key] = pandas_dtype(dtype)
    return _signature

def _db_create_table(cursor, name, columns, dtype=None, if_exists='replace'):
    sql_type = defaultdict(str)
    if dtype:
        sql_type.update(
            (column, _pytype_to_sqltype(dtype_.type)) 
            for column, dtype_ in dtype.items()
        )
    if 'tid' in sql_type:
        assert sql_type['tid'] == 'INTEGER'
    sql_type['tid'] = 'INTEGER PRIMARY KEY'
    columns_def = ', '.join('%s %s' % (dumps(column), sql_type[column]) for column in columns)
    match if_exists:
        case 'replace':
            cursor.execute('DROP TABLE IF EXISTS %s' % dumps(name))
            cursor.execute('CREATE TABLE %s(%s)' % (dumps(name), columns_def))
        case 'fail':
            cursor.execute('CREATE TABLE %s(%s)' % (dumps(name), columns_def))
        case 'append':
            cursor.execute('CREATE TABLE IF NOT EXISTS %s(%s)' % (dumps(name), columns_def))
        case _:
            raise ValueError('if_exists=%r' % if_exists)

def _db_insert_rows(cursor, name, data, columns=None, on_duplicate='abort'):
    if isinstance(data, pd.DataFrame):
        data, columns = ((data.values, data.columns) if columns is None else (data[columns].values, columns))
    elif columns is None:
        raise ValueError
    if on_duplicate not in ('rollback', 'abort', 'fail', 'ignore', 'replace'):
        raise ValueError
    command = 'INSERT' if on_duplicate == 'abort' else 'INSERT OR %s' % on_duplicate.upper()
    return cursor.executemany(
        '%s INTO %s(%s) VALUES (%s)' % (
            command, dumps(name), ', '.join(map(dumps, columns)), ','.join('?' * len(columns))
        ), 
        (tuple(map(_cast_sqlite_type, row)) for row in data)
    ).rowcount

def _masked_item_generator(data, mask, fill):
    for i, row in enumerate(data):
        for j, item in enumerate(row):
            if item is None:
                yield fill
                mask.append(i * len(row) + j)
            else:
                yield item

@verbose_wrap
def _db_fetch_rows(cursor, name, columns=None, dtype=None, where=None, where_args=None, verbose=0, lock=None):
    if lock is None:
        lock = nullcontext()
    if where_args is not None:
        if not where:
            raise ValueError
        where_args = (where_args,)
    else:
        where_args = ()
    verbose('fetching rows from table %r%s' % (name, ' where %s' % where if where else ''))
    df = []
    with lock:
        if not cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='%s'" % name.replace("'", "''")).fetchall():
            raise KeyError('table %r does not exist' % name)
        if columns is None:
            columns = [
                col for col, in cursor.execute('SELECT name FROM pragma_table_info(%s) ORDER BY cid' % dumps(name))
            ]
        elif 'tid' not in columns:
            columns = ['tid', *columns]
        if verbose or dtype is not None:
            count_query = 'SELECT COUNT() FROM %s' % dumps(name)
            if where:
                count_query += ' WHERE %s' % where
            ((size,),) = cursor.execute(count_query, *where_args).fetchall()
        if dtype is not None:
            if not isinstance(dtype, dict):
                dtype = {key: dtype for key in columns if key != 'tid'}
            dtype = {key: pandas_dtype(d) for key, d in dtype.items()}
            dtype_to_columns = defaultdict(list)
            object_columns = []
            for key in columns:
                if key not in dtype or not issubclass(dtype[key].type, (int, float, np.generic)):
                    object_columns.append(key)
                else:
                    dtype_to_columns[dtype[key]].append(key)
            for d, keys in dtype_to_columns.items():
                try:
                    d.type(None)
                except TypeError:
                    mask = []
                    fill = d.type()
                else:
                    mask = fill = None
                fetch_query = 'SELECT %s FROM %s' % (', '.join(map(dumps, keys)), dumps(name))
                if where:
                    fetch_query += ' WHERE %s' % where
                data = cursor.execute(fetch_query, *where_args)
                if verbose:
                    verbose.print('>> fetching columns %s of dtype %s' % (shorten(repr(keys), 50), d))
                    data = tqdm(iterable=data, verbose=bool(verbose), total=size)
                if mask is not None:
                    data = _masked_item_generator(data, mask, fill)
                else:
                    data = chain.from_iterable(data)
                data = np.fromiter(data, dtype=d if isinstance(d, np.dtype) else d.type, count=size*len(keys))
                if mask:
                    data = np.ma.array(data)
                    data[mask] = np.ma.masked
                data = data.reshape((size, len(keys)))
                df.append(dict(data=data, columns=keys) if d == data.dtype else dict(data=data, columns=keys, dtype=d))
            if object_columns:
                fetch_query = 'SELECT %s FROM %s' % (', '.join(map(dumps, object_columns)), dumps(name))
                if where:
                    fetch_query += ' WHERE %s' % where
                data = cursor.execute(fetch_query, *where_args)
                if verbose:
                    verbose.print('\tfetching columns %s' % shorten(repr(object_columns), 100))
                    data = tqdm(iterable=data, verbose=bool(verbose), total=size)
                df.append(dict(data=list(data), columns=object_columns))
        else:
            fetch_query = 'SELECT %s FROM %s' % (', '.join(map(dumps, columns)), dumps(name))
            if where:
                fetch_query += ' WHERE %s' % where
            data = cursor.execute(fetch_query, *where_args)
            if verbose:
                data = tqdm(iterable=data, verbose=bool(verbose), total=size)
            df.append(dict(data=list(data), columns=columns))
    df = [pd.DataFrame(**kwargs) for kwargs in df]
    return (pd.concat(df, axis=1) if len(df) > 1 else df.pop()).set_index('tid')

def _db_add_new_tables(cursor, names):
    all_names = {
        name for name, in cursor.execute(
            "SELECT name FROM sqlite_master WHERE type ='table' AND name NOT LIKE 'sqlite_%';"
        )
    }
    all_names.difference_update(('_signature', '_globals'))
    new_names = set(filterfalse(all_names.__contains__, names))
    if new_names:
        for name in new_names:
            cursor.execute('CREATE TABLE %s("tid" INTEGER PRIMARY KEY)' % dumps(name))
            cursor.execute('INSERT INTO %s SELECT "tid" FROM "_tid"' % dumps(name))
    all_names.update(new_names)
    return all_names

def _db_table_add_new_columns(cursor, names, columns):
    columns = defaultdict(tuple, columns)
    all_columns = {
        name: {
            col for col, in cursor.execute(
                'SELECT name FROM pragma_table_info(%s) ORDER BY cid'
            %   dumps(name)
            )
        }
        for name in names
    }
    new_columns = {
        name: set(filterfalse(
            all_columns[name].__contains__, 
            columns[name]
        ))
        for name in names
    }
    if any(new_columns.values()):
        for name, new_columns_ in new_columns.items():
            for col in new_columns_:
                cursor.execute('ALTER TABLE %s ADD COLUMN %s' % (dumps(name), dumps(col)))
            all_columns[name].update(new_columns_)
    return all_columns

def _db_update_table(cursor, name, tid, row, dtypes):
    keys, values = _cast_row_type(row, dtypes, how='split')
    query = (
        "UPDATE %s SET %s WHERE tid = ?"
    %   (dumps(name), ', '.join('%s = ?' % dumps(key) for key in keys))
    )
    data = (*map(_cast_sqlite_type, values), int(tid))
    cursor.execute(query, data)

def _db_clear(cursor):
    names = [
        name for name, in cursor.execute(
            "SELECT name FROM sqlite_master WHERE type ='table' AND name NOT LIKE 'sqlite_%';"
        )
    ]
    for name in names:
        cursor.execute('DROP TABLE %s' % dumps(name))

def _save(self, location, split=..., if_exists='replace'):
    if location.ext in type(location)._split_extensions and not split:
        raise ValueError('.%s format must be split into several files' % location.ext)
    if location.ext in type(location)._nosplit_extensions and split and split is not ...:
        raise ValueError('spliting not allowed for .%s format' % location.ext)
    if location.ext == 'db':
        if if_exists == 'fail' and os.path.isfile(location.path):
            raise FileExistsError
        with SQLConnect(location.path) as con, con.transaction(commit=True) as cursor:
            _db_clear(cursor)
            for name in self._table:
                table = self[name].reset_index()
                _db_create_table(cursor, name, table.columns, dtype=self._signature.get(name), if_exists='fail')
                _db_insert_rows(cursor, name, table)
            _db_create_table(cursor, '_tid', ['tid'], if_exists='fail')
            cursor.executemany('INSERT INTO "_tid" VALUES (?)', ((tid,) for tid in self._tid._list))
            cursor.execute('CREATE TABLE "_signature"("table" TEXT, "column" TEXT, "dtype" TEXT, UNIQUE("table", "column"))')
            cursor.executemany(
                'INSERT INTO "_signature" VALUES (?,?,?)', 
                (
                    [name, key, str(dtype)] 
                    for name, dtypes in self._signature.items() 
                    for key, dtype in dtypes.items()
                )
            )
            _db_create_table(
                cursor, '_globals', ['next_tid'], 
                dtype={'next_tid': np.dtype('int')}, if_exists='fail'
            )
            cursor.execute('INSERT INTO "_globals"("next_tid") VALUES (?)', (self._next_tid,))
    elif split:
        location._is_split = True
        for name in self._table: #VAR dynamic
            table = self[name]
            save(table.reset_index(), location[name], safe=True)
        save(pd.DataFrame({'tid': self._tid._list}), location['_tid'], safe=True)
        signature = {
            name: {key: str(dtype) for key, dtype in dtypes.items()}
            for name, dtypes in self._signature.items()
        }
        save(signature, location['_signature'], safe=True)
        try:
            _globals = load(location['_globals'])
        except FileNotFoundError:
            pass
        else:
            for name in filterfalse(self._table.__contains__, _globals['tables']):
                try:
                    os.remove(location[name])
                except FileNotFoundError:
                    warnings.warn('%s not found' % location[name])
        save({'next_tid': self._next_tid, 'tables':list(self._table)}, location['_globals'], safe=True)
    else:
        save(self, location.path, safe=True)

def _load(cls, location, tables=None, where=None, **lock_kwargs):
    if not lock_kwargs:
        lock_kwargs['lock'] = False
    if location.is_split or location.ext == 'db':
        if tables is not None:
            tables = set(cls._signature) | {'_tid', '_next_tid'} | set(tables)
        _signature = _load_signature(location, **lock_kwargs)
        _table = _load_table(location, tables, _signature=_signature, where=where, **lock_kwargs)
        _table['_tid'] = SortedSet(_table['_tid'])
        return cls(_table, signature=_signature, validate=False)
    else:
        trials = load(location.path, lock=lock_kwargs)
        if tables is not None:
            trials = trials[list(set(tables))]
        if where is not None:
            trials = trials[trials._tid & SortedSet(where)]
        return trials

def _load_table(location, names, _signature=None, where=None, **lock_kwargs):
    if not lock_kwargs:
        lock_kwargs['lock'] = False
    if isinstance(names, str):
        single_name = True
        names = {names}
    else:
        single_name = False
        if names is not None:
            names = set(names)
    _table = {}
    if not names and names is not None:
        return _table
    if names is None:
        has_tid = has_next_tid = True
    else:
        if (has_tid := '_tid' in names):
            names.discard('_tid')
        if (has_next_tid := '_next_tid' in names):
            names.discard('_next_tid')
    if location.is_split:
        _globals = load(location['_globals'], lock=lock_kwargs)
        if names is None:
            names = set(_globals['tables'])
        if has_next_tid:
            _table['_next_tid'] = _globals['next_tid']
        if has_tid or where is not None or len(names) > 1:
            _table['_tid'] = _tid_array = (
                load(location['_tid'], lock=lock_kwargs)['tid'].values
                if where is None
                else np.asarray(where)
            )
            _tid = SortedSet(_tid_array)
        if names and _signature is None:
            _signature = _load_signature(location, **lock_kwargs)
        for name in names:
            if name not in _globals['tables']:
                raise KeyError('table %r not found among tables %r' % (name, _globals['tables']))
            _table[name] = load(location[name], lock=lock_kwargs).set_index('tid')
        if '_tid' in _table:
            if not has_tid:
                del _table['_tid']
            delete = False
            for name in names:
                table = _table[name]
                if delete or len(table) != len(_tid_array) or not (table.index == _tid_array).all():
                    try:
                        _table[name] = table.loc[_tid._list]
                    except KeyError:
                        _tid &= SortedSet(table.index)
                        delete = True
                        _table[name] = table.loc[_tid._list]
            if delete:
                for name in names:
                    table = _table[name]
                    if len(table) > len(_tid):
                        _table[name] = table.loc[_tid._list]
        if names:
            for name, dtypes in _signature.items():
                if name in names:
                    _table[name] = _table[name].astype(dtypes, copy=False)
    elif location.ext == 'db':
        lock = get_lock(location.path, **lock_kwargs)
        with SQLConnect(location.path) as con, con.transaction() as cursor:
            if where is not None:
                where_kwargs = {
                    'where': 'tid IN (%s)' % ','.join('?'*len(where)),
                    'where_args': tuple(where)
                }
            else:
                where_kwargs = {}
            if names is None or has_tid or has_next_tid or where is not None or len(names) > 1 or (names and _signature is None):
                with lock:
                    if names is None:
                        names = {
                            name for name, in cursor.execute(
                                "SELECT name FROM sqlite_master WHERE type ='table' AND name NOT LIKE 'sqlite_%';"
                            )
                        }
                        names.difference_update(('_tid', '_signature', '_globals'))
                    if has_next_tid:
                        (_table['_next_tid'],), = cursor.execute('SELECT "next_tid" FROM "_globals"').fetchall()
                    if has_tid or where is not None or len(names) > 1:
                        _table['_tid'] = _tid_array = (
                            np.array([tid for tid, in cursor.execute('SELECT "tid" FROM "_tid"')])
                            if where is None
                            else np.asarray(where)
                        )
                        _tid = SortedSet(_tid_array)
                    if names and _signature is None:
                        _signature = _db_fetch_signature(cursor)
            for name in names:
                _table[name] = _db_fetch_rows(cursor, name, dtype=_signature.get(name), lock=lock, **where_kwargs)
        if '_tid' in _table:
            if not has_tid:
                del _table['_tid']
            delete = False
            for name in names:
                table = _table[name]
                if delete or len(table) != len(_tid_array) or not (table.index == _tid_array).all():
                    try:
                        _table[name] = table.loc[_tid._list]
                    except KeyError:
                        _tid &= SortedSet(table.index)
                        delete = True
                        _table[name] = table.loc[_tid._list]
            if delete:
                for name in names:
                    table = _table[name]
                    if len(table) > len(_tid):
                        _table[name] = table.loc[_tid._list]
    else:
        trials = load(location.path, lock=lock_kwargs)
        if names is None:
            names = set(trials._table)
        if has_next_tid:
            _table['_next_tid'] = trials._next_tid
        for name in names:
             _table[name] = trials._table[name]
        if names:
            if _signature is None:
                _signature = trials._signature
            for name, dtypes in _signature.items():
                if name in names:
                    _table[name] = _table[name].astype(dtypes, copy=False)
        if has_tid or where is not None:
            _tid = trials._tid 
            if where is not None:
                _tid = _tid & SortedSet(where)
            if has_tid:
                _table['_tid'] = np.array(_tid._list)
            if where is not None: 
                for name in names:
                    _table[name] = _table[name].loc[_tid._list]
    if single_name:
        return _table['_tid' if has_tid else '_next_tid' if has_next_tid else names.pop()]
    return _table

def _exists(location):
    if location.ext == 'db':
        return os.path.getsize(location.path)
    if location.is_split:
        return os.path.isfile(location['_globals'])
    return os.path.isfile(location.path)

@locked_method(priority=-1)
def save_(self, path, split=..., if_exists='replace', **lock_kwargs):
    with Location(path) as location:
        with get_lock(location.path, **lock_kwargs):
            match if_exists:
                case 'replace':
                    pass
                case 'abort':
                    if _exists(location):
                        return
                case 'fail':
                    if _exists(location):
                        raise FileExistsError
                case _:
                    raise ValueError
            _save(self, location, split=split)

@classmethod
@locked_method(id='read')
def load_(cls, path, tables=None, where=None, **lock_kwargs):
    global_lock_kwargs = lock_kwargs | {'id': 'local'}
    with Location(path, lock_if_split=True, **global_lock_kwargs) as location:
        return _load(cls, location, tables=tables, where=where, **lock_kwargs)

@locked_method(id='read')
def load_table(name, path, where=None, **lock_kwargs):
    global_lock_kwargs = lock_kwargs | {'id': 'local'}
    with Location(path, lock_if_split=True, **global_lock_kwargs) as location:
        return _load_table(location, name, where=where, **lock_kwargs)

def _update_on_file(cls, location, rows, lock_kwargs):
    if location.is_split:
        for row in rows.values():
            if 'refresh_time' not in (row_info := row['_info']):
                row_info['refresh_time'] = datetime.utcfromtimestamp(time.time())
        names = set(name for row in rows.values() for name in row.keys())
        _tid = pd.Index(_load_table(location, '_tid', **lock_kwargs), name='tid')
        _signature = _load_signature(location, **lock_kwargs)
        _globals = load(location['_globals'], lock=lock_kwargs)
        tables = set(_globals['tables'])
        new_tables = False
        for name in names:
            if name not in tables:
                new_tables = True
            with get_lock(location[name], **lock_kwargs):
                try:
                    table = _load_table(location, name, _signature=_signature)
                except KeyError:
                    if name in tables:
                        warnings.warn('file %s has been deleted by another thread' % location[name])
                    table = pd.DataFrame(index=_tid)
                columns = set(table.keys())
                vals_ = {tid: row[name] for tid, row in rows.items()}
                new_columns = set(filterfalse(
                    set(table.keys()).__contains__, 
                    chain(*(vals.keys() for vals in vals_.values()))
                ))
                table = pd.concat(
                    [
                        table, 
                        pd.DataFrame(
                            columns=list(new_columns), 
                            index=pd.Index([], name='tid')
                        )
                    ],
                    axis=1
                )
                for tid, vals in vals_.items():
                    if len(vals):
                        _update_table(table, tid, vals, None)
                if name in _signature:
                    table = table.astype(_signature[name], copy=False)
                save(table.reset_index(), location[name], safe=True)
        if new_tables:
            with get_lock(location['_globals'], **lock_kwargs):
                _globals = load(location['_globals'])
                _globals['tables'].extend(filterfalse(set(_globals['tables']).__contains__, names))
                save(_globals, location['_globals'], safe=True)
    elif location.ext == 'db':
        for row in rows.values():
            if 'refresh_time' not in (row_info := row['_info']):
                row_info['refresh_time'] = datetime.utcfromtimestamp(time.time())
        lock = get_lock(location.path, **lock_kwargs)
        with SQLConnect(location.path) as con, con.transaction(commit=True, lock=lock) as cursor:
            names = _db_add_new_tables(cursor, (name for row in rows.values() for name in row.keys()))
            columns = defaultdict(list)
            for row in rows.values():
                for name, vals in row.items():
                    columns[name].append(vals.keys())
            columns = {name: chain(*keys) for name, keys in columns.items()}
            columns = _db_table_add_new_columns(cursor, names, columns)
            _signature = _db_fetch_signature(cursor)
            for tid, row in rows.items():
                for name, vals in row.items():
                    _db_update_table(cursor, name, tid, vals, _signature.get(name))
    else:
        with get_lock(location.path, **lock_kwargs):
            trials = _load(cls, location)
            for tid, row in rows.items():
                trials.update(tid, **row)
            _save(trials, location, split=False)

@classmethod
@locked_method()
def update_on_file(cls, path, *args, **kwargs):
    rows, lock_kwargs = _update_on_file_process_args(args, kwargs)
    global_lock_kwargs = lock_kwargs | {'id': 'local'}
    with Location(path, lock_if_split=True, **global_lock_kwargs) as location:
        _update_on_file(cls, location, rows, lock_kwargs)

def _append_to_file_db(self, con, ignore_index, commit, lock):
    _table = self._table
    _signature = self._signature
    _tid = self._tid
    with con.transaction(commit=commit, lock=lock) as cursor:
        names = _db_add_new_tables(cursor, _table)
        columns = {name: table.keys() for name, table in _table.items()}
        columns = _db_table_add_new_columns(cursor, names, columns)
    if ignore_index:
        with con.transaction(commit=commit, lock=lock) as cursor:
            (i0,), = cursor.execute('SELECT "next_tid" FROM "_globals"').fetchall()
            cursor.execute('UPDATE "_globals" SET next_tid = next_tid + ?', (len(_tid),))
        for table in self._table.values():
            table.index = table.index + i0
        _tid._list = [i + i0 for i in _tid._list]
        self._next_tid += i0
        duplicated = SortedSet()
    else:
        with con.transaction(commit=commit, lock=lock) as cursor:
            (next_tid,), = cursor.execute('SELECT "next_tid" FROM "_globals"').fetchall()
            if (_next_tid := self._next_tid) > next_tid:
                cursor.execute('UPDATE "_globals" SET next_tid = ?', (_next_tid,))
            duplicated = _tid & SortedSet(i for i, in cursor.execute('SELECT "tid" FROM "_tid"'))
            if commit and duplicated:
                cursor.execute(
                    'DELETE FROM "_tid" WHERE "tid" IN (%s)' % ','.join('?' * len(duplicated)), 
                    tuple(reversed(duplicated._list))
                )
    for name in names:
        if name in self._table:
            table = self[name]
            if name == '_info' and duplicated:
                table.loc[duplicated._list, 'refresh_time'] = datetime.utcfromtimestamp(time.time())
            table = table.reset_index()
            with con.transaction(commit=commit, lock=lock) as cursor:
                _db_insert_rows(cursor, name, table, on_duplicate='replace')
        else:
            try:
                fill
            except NameError:
                fill = pd.DataFrame({'tid': self._tid._list})
            with con.transaction(commit=commit, lock=lock) as cursor:
                _db_insert_rows(cursor, name, fill, on_duplicate='replace')
    with con.transaction(commit=commit, lock=lock) as cursor:
        cursor.executemany('INSERT OR REPLACE INTO "_tid" VALUES (?)', ((tid,) for tid in _tid._list))
        cursor.executemany(
            'INSERT OR REPLACE INTO "_signature" VALUES (?,?,?)', 
            (
                (name, key, str(dtype))
                for name, dtypes in _signature.items() 
                for key, dtype in dtypes.items()
            )
        )

def _append_to_file_split(self, location, ignore_index, lock_kwargs):
    _table = self._table
    _signature = self._signature
    _tid = self._tid
    if ignore_index:
        with get_lock(location['_globals'], **lock_kwargs):
            try:
                _globals = load(location['_globals'])
            except FileNotFoundError:
                _globals = {'next_tid': 0, 'tables': []}
            _globals['next_tid'] = (i0 := _globals['next_tid']) + len(_tid)
            save(_globals, location['_globals'], safe=True)
        for table in self._table.values():
            table.index = table.index + i0
        _tid._list = [i + i0 for i in _tid._list]
        self._next_tid += i0
        duplicated = set()
        if (new_tables := list(filterfalse((tables:=set(_globals['tables'])).__contains__, _table))):
            with get_lock(location['_globals'], **lock_kwargs):
                _globals = load(location['_globals'])
                if (new_tables := list(filterfalse((tables:=set(_globals['tables'])).__contains__, _table))):
                    with get_lock(location['_tid'], **lock_kwargs):
                        try:
                            fill1 = load(location['_tid'])
                        except FileNotFoundError:
                            fill1 = pd.DataFrame({'tid': []})
                            save(fill1, location['_tid'], safe=True)
                        for name in new_tables:
                            table = pd.concat([fill1, self[name].reset_index()], copy=False)
                            if name in _signature:
                                table = table.astype(_signature[name], copy=False)
                            with get_lock(location[name], **lock_kwargs): 
                                save(table, location[name], safe=True)
                    _globals['tables'].extend(new_tables)
                    save(_globals, location['_globals'], safe=True)
    else:
        with get_lock(location['_globals'], **lock_kwargs):
            save_globals = False
            try:
                _globals = load(location['_globals'])
            except FileNotFoundError:
                _globals = {'next_tid': 0, 'tables': []}
                save_globals = True
            if self._next_tid > _globals['next_tid']:
                _globals['next_tid'] = self._next_tid
                save_globals = True
            tables = set(_globals['tables'])
            new_tables = list(filterfalse(tables.__contains__, _table))
            with get_lock(location['_tid'], **lock_kwargs):
                save_tid = False
                try:
                    fill1 = load(location['_tid'])
                except FileNotFoundError:
                    fill1 = pd.DataFrame({'tid': []})
                    save_tid = True
                tid = SortedSet(fill1['tid'])
                if (duplicated := tid & _tid):
                    tid = tid - duplicated
                    fill1 = pd.DataFrame({'tid': tid._list})
                    save_tid = True
                if save_tid:
                    save(fill1, location['_tid'], safe=True)
                if new_tables:
                    for name in new_tables:
                        table = pd.concat([fill1, self[name].reset_index()], copy=False)
                        if name in _signature:
                            table = table.astype(_signature[name], copy=False)
                        with get_lock(location[name], **lock_kwargs): 
                            save(table, location[name], safe=True)
            if new_tables:
                _globals['tables'].extend(new_tables)
                save_globals = True
            if save_globals:
                save(_globals, location['_globals'], safe=True)
    with get_lock(location['_signature'], **lock_kwargs):
        signature = defaultdict(dict, _load_signature(location))
        for name, dtypes in _signature.items():
            signature[name].update(dtypes)
        save(
            {
                name: {key: str(dtype) for key, dtype in dtypes.items()}
                for name, dtypes in signature.items()
            }, 
            location['_signature'], safe=True
        )
    for name in tables:
        if name in _table:
            table2 = self[name].reset_index() 
        else:
            try:
                table2 = fill2
            except NameError:
                table2 = fill2 = pd.DataFrame({'tid': _tid._list})
        with get_lock(location[name], **lock_kwargs):
            table1 = load(location[name])
            table = pd.concat([table1, table2], copy=False)
            if (_duplicated := table['tid'].duplicated(keep='last')).any():
                if (_duplicated_values:=set(table.loc[_duplicated, 'tid'].values)) != duplicated:
                    warnings.warn('unexpected duplicates')
                table = table[~_duplicated]
                if name == '_info':
                    table.loc[table['tid'].apply(_duplicated_values.__contains__).values, 'refresh_time'] = datetime.utcfromtimestamp(time.time())
            if name in signature:
                table = table.astype(signature[name], copy=False)
            save(table, location[name], safe=True)
    with get_lock(location['_tid'], **lock_kwargs):
        tid_ = SortedSet(load(location['_tid'])['tid'])
        if tid_ & _tid:
            warnings.warn('unexpected duplicates')
        save(pd.DataFrame({'tid': (tid_ | _tid)._list}), location['_tid'], safe=True)

@locked_method()
def append_to_file(self, path, ignore_index=True, **lock_kwargs):
    cls = type(self)
    global_lock_kwargs = lock_kwargs | {'id': 'local'}
    with Location(path, lock_if_split=True, **global_lock_kwargs) as location:
        if location.ext == 'db':
            lock = get_lock(location.path, **lock_kwargs)
            if ignore_index:
                self = self.reindex()
            if not os.path.isfile(location.path):
                with get_lock(location.path, **lock_kwargs):
                    if not os.path.isfile(location.path):
                        _save(self, location)
            elif len(self) <= 1000:
                with SQLConnect(location.path) as con, lock:
                    _append_to_file_db(self, con, ignore_index, commit=False, lock=None)
                    con.commit()
            else:
                with SQLConnect(location.path) as con:
                    _append_to_file_db(self, con, ignore_index, commit=True, lock=lock)
            return SortedSet(self._tid)
        elif location.is_split:
            if ignore_index:
                self = self.reindex()
            _append_to_file_split(self, location, ignore_index, lock_kwargs)
            return SortedSet(self._tid)
        else:
            with get_lock(location.path, **lock_kwargs):
                try:
                    trials = _load(cls, location)
                except FileNotFoundError:
                    trials = self if not ignore_index else self.reindex()
                else:
                    trials = cls.concat([trials, self], ignore_index=ignore_index)
                _save(trials, location, split=False)
            return SortedSet(trials._table['_info'].index[-len(self):])

@locked_method(id='read')
def refresh_from_file(self, path, tables=None, **lock_kwargs):
    if tables is None:
        tables = set(self._table)
    else:
        tables = set(tables) | {'_info'}
    if not tables <= set(self._table):
        raise KeyError
    global_lock_kwargs = lock_kwargs | {'id': 'local'}
    with Location(path, **global_lock_kwargs) as location:
        if location.ext == 'db':
            lock = get_lock(location.path, **lock_kwargs)
            with SQLConnect(location.path) as con, con.transaction() as cursor:
                with lock:
                    _tid = np.array([tid for tid, in cursor.execute('SELECT "tid" FROM "_tid"')])
                refresh_time = _db_fetch_rows(
                    cursor, '_info', columns=['refresh_time'], 
                    dtype=self._signature['_info'].get('refresh_time'), lock=lock
                )
                if len(refresh_time) != len(_tid) or not (refresh_time.index == _tid).all():
                    refresh_time = refresh_time.loc[_tid]
                _info = self['_info'][['refresh_time']].rename(columns={'refresh_time': 'last_refresh_time'})
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", category=FutureWarning)
                    _info = pd.concat([_info, refresh_time], axis=1)
                refresh = SortedSet(_info.index[_info['refresh_time'] != _info['last_refresh_time']])
                no_refresh = self._tid - refresh
                if refresh:
                    _table = self._table
                    _refresh_table = _load_table(
                        location, tables | {'_tid', '_next_tid'}, _signature=self._signature, where=refresh, **lock_kwargs
                    )
                    _tid = no_refresh | _refresh_table['_tid']
                    _tid_array = np.array(_tid._list)
                    for name in tables:
                        with warnings.catch_warnings():
                            warnings.filterwarnings("ignore", category=FutureWarning)
                            _table[name] = pd.concat([_table[name].loc[no_refresh._list], _refresh_table[name]], copy=False)
                    if (no_refresh_tables:=list(filterfalse(tables.__contains__, _table))):
                        for name in no_refresh_tables:
                            _table[name] = self[name].reindex(_tid_array)
                    self._tid_offset = 0
                    for name in _table:
                        assert (_table[name].index.sort_values() == _tid_array).all(), name
                    self._tid = _tid
                    self._next_tid = _refresh_table['_next_tid']
        elif location.is_split:
            _table = self._table
            tables = _load_table(location, tables | {'_tid', '_next_tid'}, _signature=self._signature, **lock_kwargs)
            if hasattr(self, '_hyperopt_trials'):
                _info = self['_info'][['refresh_time']].rename(columns={'refresh_time': 'last_refresh_time'})
                _info = pd.concat([_info, tables['_info'][['refresh_time']]], axis=1)
                refresh = SortedSet(_info.index[_info['refresh_time'] != _info['last_refresh_time']])
            _tid_array = tables.pop('_tid')
            _tid = SortedSet(_tid_array)
            _next_tid = tables.pop('_next_tid')
            _table.update(tables)
            if (no_refresh_tables:=list(filterfalse(tables.__contains__, _table))):
                for name in no_refresh_tables:
                    _table[name] = self[name].reindex(_tid_array)
            self._tid_offset = 0
            for name in _table:
                assert (_table[name].index.sort_values() == _tid_array).all(), name
            self._tid = _tid
            self._next_tid = _next_tid
        else:
            other = load(location.path, lock=lock_kwargs)
            tables = {name: other[name] for name in tables}
            if hasattr(self, '_hyperopt_trials'):
                _info = self['_info'][['refresh_time']].rename(columns={'refresh_time': 'last_refresh_time'})
                _info = pd.concat([_info, tables['_info'][['refresh_time']]], axis=1)
                refresh = SortedSet(_info.index[_info['refresh_time'] != _info['last_refresh_time']])
            _tid = other._tid
            _table = self._table
            _table.update(tables)
            if (no_refresh_tables:=list(filterfalse(tables.__contains__, _table))):
                for name in no_refresh_tables:
                    _table[name] = self[name].reindex(_tid._list)
            self._tid_offset = 0
            self._tid = _tid
            self._next_tid = other._next_tid
    if hasattr(self, '_hyperopt_trials'):
        _hyperopt_trials = self._hyperopt_trials
        for i in refresh:
            try:
                trial = self[i]
            except KeyError:
                del _hyperopt_trials[i]
            else:
                _hyperopt_trials[i] = type(self)._compile_hyperopt_trial(**trial)

def _suggest_from_suspended(self, location, running, results, lock_kwargs, read_kwargs):
    if location.ext == 'db':
        lock = get_lock(location.path, **lock_kwargs)
        with SQLConnect(location.path) as con, con.transaction(lock=lock) as cursor:
            suspended =  list(i for i, in cursor.execute(
                'SELECT tid FROM "_result" WHERE "status" == ?',
                ('suspended',)
            ))
            keys = ['_info', '_result', '_vals']
            if cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='_activation'").fetchall():
                keys.append('_activation')
            keys = {
                name: [
                    col for col, in cursor.execute(
                        'SELECT name FROM pragma_table_info("%s") ORDER BY cid'
                    )
                ]
                for name in keys
            }
            while suspended and size:
                tid = suspended.pop()
                cursor.execute(
                    'UPDATE "_result" SET "status" = ? WHERE tid = ?', 
                    ('running', tid)
                )
                cursor.execute(
                    'UPDATE "_info" SET "refresh_time" = ? WHERE tid = ?', 
                    (datetime.utcfromtimestamp(time.time()), tid)
                )
                trial = {}
                for name, columns in keys.items():
                    values, = cursor.execute('SELECT * FROM %s WHERE tid = ?' % dumps(name), (tid,)).fetchall()
                    trial[name] = dict(zip(columns, values))
                results.append((tid, self.eval(trial['_vals']), trial))
                size -= 1
            if results:
                con.commit()
    elif location.is_split:
        _signature = _load_signature(location, **read_kwargs)
        _globals = load(location['_globals'], lock=read_kwargs)
        keys = ['_info', '_result', '_vals']
        if '_activation' in _globals['tables']:
            keys.append('_activation')
        with get_lock(location['_result'], **lock_kwargs), get_lock(location['_info'], **lock_kwargs):
            _table = _load_table(location, ['_result', '_info'], _signature=_signature)
            _result = _table['_result']
            _info = _table['_info']
            suspended = _result.index[_result['status'] == 'suspended'].tolist()
            _tid = []
            while suspended and size:
                tid = suspended.pop()
                _result.loc[tid, 'status'] = 'running'
                _info.loc[tid, 'refresh_time'] = datetime.utcfromtimestamp(time.time())
                _tid.append(tid)
                size -= 1
            if _tid:
                save(_result, location['_result'], safe=True)
                save(_info, location['_info'], safe=True)
        if _tid:
            _table = _load_table(location, keys, _signature=_signature, **read_kwargs)
            for tid in _tid:
                trial = {
                    name: _table[name].loc[tid].to_dict()
                    for name in keys
                }
                results.append((tid, self.eval(trial['_vals']), trial))
    else:
        with get_lock(location.path, **lock_kwargs):
            trials = load(location.path)
            _result = trials.result
            suspended = _result.index[_result['status'] == 'suspended'].tolist()
            while suspended and size:
                tid = suspended.pop()
                trials.update(tid, _result={'status' : 'running'})
                results.append((tid, self.eval(trials.vals.loc[tid]), trials[tid]))
                size -= 1

@locked_method()
def suggest_from_file(self, path, size=None, window_callback=None, running=True, cache=None, **lock_kwargs):
    Trials = type(self).Trials
    global_lock_kwargs = lock_kwargs | {'id': 'local'}
    read_kwargs = lock_kwargs | {'id': 'read'}
    if size is None:
        size = 1
        single_result = True
    else:
        assert isinstance(size, int) and size > 0
        single_result = False
    size0 = size
    if cache is None:
        cache = {}
    results = []
    if running:
        with Location(path, lock_if_split=True, **global_lock_kwargs) as location:
            _suggest_from_suspended(self, location, running, results, lock_kwargs, read_kwargs)
            size -= len(results)
        if window_callback is not None:
            results[:] = [(*result, None) for result in results]
    if size:
        with Location(path, lock_if_split=True, **global_lock_kwargs) as location:
            try:
                trials = cache['trials']
            except KeyError:
                cache['trials'] = trials = _load(Trials, location, tables={'_info', '_result', '_vals'}, **read_kwargs)
            else:
                trials.refresh_from_file(location.path, tables={'_info', '_result', '_vals'}, **read_kwargs)
            trials = trials.copy()
        window = None if window_callback is None else window_callback(trials)
        suggest = self().suggest if window_callback is None else self(**window).suggest
        i0 = trials._next_tid
        new_results = [suggest(trials, running) for _ in range(size)]
        new_trials = trials[i0:]
        assert new_trials._tid._list == [i for i,_,_ in new_results] == list(range(i0, i0 + size))
        new_trials = new_trials.reindex()
        new_tids = append_to_file(new_trials, path, ignore_index=True, **lock_kwargs)._list
        window_ = (window,) if window_callback else ()
        results.extend((i, x, trial, *window_) for i, (_, x, trial) in zip(new_tids, new_results))
    assert len(results) == size0
    return results.pop() if single_result else results
