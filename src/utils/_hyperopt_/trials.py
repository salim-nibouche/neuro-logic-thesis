
import os, numpy as np, pandas as pd, re, time, threading, warnings
from collections import defaultdict
from itertools import chain, filterfalse
from datetime import datetime

from ..collection import SortedSet

from .util import (
    is_str, is_int, is_str_sequence, TIDError,
    _pop_, _record_, _index_, _tid_to_index_,
    _cast_row_type, _update_table, _table_add_new_columns
)

class Trials:
    
    _signature = {
        '_result': {
            'status': pd.StringDtype(),
            'loss': np.dtype('float64'),
            'raise': pd.StringDtype(),
            'time': np.dtype('float32')
        },
        '_info': {
            'book_time': np.dtype('datetime64[ns]'),
            'refresh_time': np.dtype('datetime64[ns]')
        },
        '_vals': {}
    }
    
    def __init__(self, data=None, validate=True, signature=None):
        cls = type(self)
        _signature = {name: dtype.copy() for name, dtype in cls._signature.items()}
        if signature is not None:
            for name, dtypes in signature.items():
                try:
                    dtypes_ = _signature[name]
                except KeyError:
                    _signature[name] = dtypes_ = {}
                dtypes_.update(dtypes)
        _table = {} if data is None else dict(data)
        _tid = (
            _table.pop('_tid') if '_tid' in _table 
            else SortedSet(_table[next(iter(tables))].index) if (tables:=set(_table)-{'_next_tid'}) 
            else SortedSet()
        )
        _next_tid = (
            _table.pop('_next_tid') if '_next_tid' in _table 
            else _tid._list[-1] + 1 if len(_tid) 
            else 0
        )
        for name, dtypes in _signature.items():
            if name not in _table:
                try:
                    _index
                except NameError:
                    _index = _tid_to_index_(_tid)
                _table[name] = pd.DataFrame(index=_index)
        for name, dtypes in _signature.items():
            _table_add_new_columns(_table, name, dtypes)
            _table[name] = _table[name].astype(dtypes, copy=False)
        self._signature, self._table, self._tid, self._next_tid = _signature, _table, _tid, _next_tid
        if '_hyperopt_trials' in _table:
            self._hyperopt_trials = _table.pop('_hyperopt_trials')
        self._tid_lock = threading.Lock()
        self._tid_offset = 0
        if validate:
            if not all(isinstance(name, str) for name in _table):
                raise ValueError('table names must be of type `str`: %r' % list(_table))
            if not all(name.isidentifier() for name in _table):
                raise ValueError('table names must be identifiers: %r' % list(_table))
            if not isinstance(_tid, SortedSet):
                raise TIDError('`tid` attribute must be a SortedSet instance')
            self._validate_tid()
    
    @property
    def tid(self):
        return self._tid
    
    def _insert_tid(self, tid):
        if not isinstance(tid, int):
            raise TypeError
        if tid < -1:
            raise ValueError
        with self._tid_lock:
            if tid in self._tid:
                raise IndexError
            if tid == -1:
                self._next_tid = (tid := self._next_tid) + 1
                _tid_list = self._tid._list
                assert not _tid_list or _tid_list[-1] < tid
                _tid_list.append(tid)
            else:
                assert tid < self._next_tid
                self._tid.add(tid)
        return tid
    
    def _increment_next_tid(self):
        with self._tid_lock:
            self._next_tid = (tid := self._next_tid) + 1
        return tid
    
    @property
    def info(self):
        return self['_info']
    
    @property
    def vals(self):
        return self['_vals']
    
    @property
    def result(self):
        return self['_result']
    
    @property
    def all(self):
        offset = self._tid_offset
        _table = self._table
        concat = pd.concat([_table[name] for name in sorted(_table)], axis=1)
        return concat.iloc[:-offset] if offset else concat
    
    def _compile_hyperopt(self):
        tid = self._tid._list
        if not tid:
            self._hyperopt_trials = trials = {}
            return trials
        trials = self._table['_info'].loc[tid, ['book_time', 'refresh_time']]
        trials['tid'] = trials.index.values
        trials['state'] = 2
        trials['spec'] = None
        trials['exp_key'] = None
        trials['owner'] = None
        trials['version'] = 0
        misc = pd.DataFrame({'tid': tid})
        misc['cmd'] = [('domain_attachment', 'FMinIter_Domain')] * len(misc)
        misc['workdir'] = None
        vals = self._table['_vals'].loc[tid]
        misc['vals'] = vals.applymap(_record_).to_dict('records')
        idxs = vals.apply(lambda x: x.index)
        idxs[vals.isna()] = -1
        misc['idxs'] = idxs.applymap(_index_).to_dict('records')
        trials['misc'] = misc.to_dict('records')
        trials['result'] = self._table['_result'].loc[tid, ['loss', 'status']].to_dict('records')
        trials = trials.to_dict('index')
        self._hyperopt_trials = trials
        return trials
    
    @staticmethod
    def _compile_hyperopt_trial(tid, **kwargs):
        trial = kwargs['_info']
        trial = {key: trial[key] for key in ('book_time', 'refresh_time')}
        trial.update({
            'tid': tid,
            'state': 2,
            'spec': None,
            'exp_key': None,
            'owner': None,
            'version': 0
        })
        vals = {key: _record_(val) for key, val in kwargs['_vals'].items()}
        idxs = {key: [tid] if len(val) else [] for key, val in vals.items()}
        misc = {
            'tid': tid,
            'cmd': ('domain_attachment', 'FMinIter_Domain'),
            'workdir': None,
            'vals': vals,
            'idxs': idxs
        }
        trial['misc'] = misc
        result = kwargs['_result']
        result = {'loss': result.get('loss', float('nan')), 'status': result['status']}
        trial['result'] = result
        return trial
    
    @property
    def hyperopt(self):
        try:
            trials = self._hyperopt_trials
        except AttributeError:
            trials = self._compile_hyperopt()
        from .hyperopt import trials_from_docs
        return trials_from_docs(list(trials.values()), validate=False)
    
    @classmethod
    def from_hyperopt(cls, trials):
        from .hyperopt import Trials_
        if isinstance(trials, Trials_):
            trials = trials._trials
        if not trials:
            return cls()
        info = pd.DataFrame(trials)
        misc = pd.DataFrame(info.pop('misc').tolist())
        vals = pd.DataFrame(misc.pop('vals').tolist()).applymap(_pop_)
        result = pd.DataFrame(info.pop('result').tolist())
        info = info[['tid', 'book_time', 'refresh_time']].set_index('tid')
        tid = info.index
        vals = vals.set_index(tid, append=False)
        result = result.set_index(tid, append=False)
        _table = {'_info': info, '_vals': vals, '_result': result}
        if '_table' in info.keys():
            _table_rows = pd.DataFrame(info.pop('_table').tolist())
            for name, table in _table_rows.items():
                _table[name] = pd.DataFrame(table.tolist()).set_index(tid, append=False)
        _table['_hyperopt_trials'] = {trial['tid']: trial for trial in trials}
        return cls(_table, validate=False)
    
    def __len__(self):
        return len(self._tid)
    
    def keys(self):
        return self._table.keys()
    
    def __iter__(self):
        for tid in self._tid:
            yield self[tid]
    
    def __repr__(self):
        return "<%s at 0x%x | len=%d>" % (type(self).__name__, id(self), len(self))
    
    def __getitem__(self, item):
        if is_str(item):
            offset = self._tid_offset
            return self._table[item].iloc[:-offset] if offset else self._table[item]
        if is_int(item):
            if not isinstance(item, int):
                item = int(item)
            if item not in self._tid:
                raise KeyError
            return {'tid': item} | {name: table.loc[item] for name, table in self._table.items()}
        if is_str_sequence(item):
            cls = type(self)
            names = set(item) | set(cls._signature)
            _signature = {name: dtypes for name, dtypes in self._signature.items() if name in names}
            _table = {name: self[name].copy() for name in names}
            _table['_tid'] = SortedSet(self._tid)
            _table['_next_tid'] = self._next_tid
            return cls(_table, signature=_signature, validate=False)
        if isinstance(item, np.ndarray) and item.dtype.name == 'bool':
            item = pd.Series(item, index=self._tid._list)
            item.index.name = 'tid'
        if isinstance(item, pd.Series) and item.dtype.name == 'bool' and item.index.name != 'tid':
            raise TypeError('invalid index for filter: must index by tid')
        tid = self._tid._list
        _table = {name: self[name].loc[item].copy() for name in self._table}
        if hasattr(self, '_hyperopt_trials'):
            _tid = SortedSet(_table['_info'].index)
            _table['_tid'] = _tid
            _hyperopt_trials = self._hyperopt_trials
            _table['_hyperopt_trials'] = {i : _hyperopt_trials[i] for i in _tid}
        return type(self)(_table, signature=self._signature, validate=False)
    
    def __getstate__(self):
        return self._signature, {name: self[name] for name in self._table}, self._tid, self._next_tid
    
    def __setstate__(self, state):
        if isinstance(state, tuple) and len(state) == 4:
            self._signature, self._table, self._tid, self._next_tid = state
            self._tid_lock = threading.Lock()
            self._tid_offset = 0
        elif isinstance(state, dict) and '_trials' in state:
            temp = type(self).from_hyperopt(state['_trials'])
            self.__dict__.update(temp.__dict__)
        else:
            raise TypeError
    
    @property
    def best(self):
        return self[self.best_tid]
    
    @property
    def best_loss(self):
        return self.result['loss'].min()
    
    @property
    def best_tid(self):
        return self.result['loss'].idxmin()
    
    @property
    def best_val(self):
        return self.vals.loc[self.best_tid]
    
    def dropna(self, timeout=None):
        result = self.result
        info = self.info
        if timeout is not None:
            from ..parse import parse_timedelta
            timeout = parse_timedelta(timeout)
        nowtime = datetime.utcfromtimestamp(time.time())
        isok = (
            result['status'].apply({"new", "suspended"}.__contains__)
        |   (
                result['status'] == "running"
                if timeout is None
                else (
                    (result['status'] == "running") 
                &   (info['refresh_time'].fillna(nowtime) + timeout >= nowtime)
                )
            )
        |   (
                (result['status'] == 'ok')
            &   ~result['loss'].isna()
            &   np.isfinite(result['loss'])
            )
        )
        return self[isok]
    
    def hasna(self):
        losses = self.result['loss']
        return (losses.isna() | ~np.isfinite(losses)).any()
    
    def _validate_tid(self):
        tid = self._tid
        for name in self._table.keys():
            table = self[name]
            if 'tid' in table.keys():
                raise TIDError('incorrect column name "tid" in table %r ; name reserved for index' % name)
            if table.index.name != 'tid':
                raise TIDError('incorrect index name %r in table %r: must be "tid"' % (table.index.name, name))
            if set(table.index) != tid:
                raise TIDError('incorrect tids in table %r' % name)
            if len(table) != len(tid):
                raise TIDError('duplicated tids in table %r' % name)
    
    @staticmethod
    def _reindex_hyperopt_trials(trials, tid):
        result = {}
        for trial in trials.values():
            trial = dict(trial)
            trial['tid'] = i = tid[trial['tid']]
            trial['misc'] = misc = dict(trial['misc'])
            misc['tid'] = i
            vals = misc['vals']
            misc['idxs'] = {
                key: [i] if len(vals[key]) else []
                for key, _ in misc['idxs'].items()
            }
            result[i] = trial
        return result
    
    def reindex(self):
        tid = self._tid._list
        _table = {
            name: table.loc[tid].reset_index(drop=True).rename_axis('tid', axis='index')
            for name, table in self._table.items()
        }
        if hasattr(self, '_hyperopt_trials'):
            tid = dict(map(reversed, enumerate(tid)))
            _table['_hyperopt_trials'] = type(self)._reindex_hyperopt_trials(self._hyperopt_trials, tid)
        return type(self)(_table, signature=self._signature, validate=False)
    
    @classmethod
    def concat(cls, objs, ignore_index=True, hyperopt='if_all'):
        objs = list(objs)
        if not objs:
            return cls()
        _table = defaultdict(dict)
        for i, obj in enumerate(objs):
            for name, table in obj._table.items():
                _table[name][i] = table
        hyperopt = (
            all(hasattr(obj, '_hyperopt_trials') for obj in objs)
            if hyperopt == 'if_all'
            else any(hasattr(obj, '_hyperopt_trials') for obj in objs)
            if hyperopt == 'if_any'
            else bool(hyperopt)
        )
        if hyperopt:
            _hyperopt_trials = {}
            for i, obj in enumerate(objs):
                try:
                    _hyperopt_trials[i] = obj._hyperopt_trials
                except AttributeError:
                    _hyperopt_trials[i] = obj._compile_hyperopt()
        tid = {i: obj._tid for i, obj in enumerate(objs)}
        signature = defaultdict(dict)
        for obj in objs:
            for name, dtypes in obj._signature.items():
                signature[name].update(dtypes)
        if ignore_index:
            tid0 = 0
            for i in range(len(objs)):
                tid1 = tid0 + len(tid[i])
                for name, tables in _table.items():
                    if i in tables:
                        tables[i] = tables[i].loc[tid[i]._list].set_index(
                            pd.RangeIndex(tid0, tid1, name='tid')
                        )
                    else:
                        tables[i] = pd.DataFrame(
                            index=pd.RangeIndex(tid0, tid1, name='tid')
                        )
                tid0 = tid1
            if hyperopt:
                tid0 = 0
                for i in range(len(objs)):
                    tid1 = tid0 + len(tid[i])
                    repl = dict(zip(tid[i], range(tid0, tid1)))
                    _hyperopt_trials[i] = cls._reindex_hyperopt_trials(_hyperopt_trials[i], repl)
                    tid0 = tid1
        else:
            offset = {i: obj._tid_offset for i, obj in enumerate(objs)}
            for i in range(len(objs)):
                for name, tables in _table.items():
                    if i not in tables:
                        tables[i] = pd.DataFrame(
                            index=pd.Index(tid[i]._list, name='tid')
                        )
                    elif offset[i]:  #VAR dynamic
                        tables[i] = tables[i].iloc[:-offset[i]]
        _table = {
            name: pd.concat([tables[i] for i in sorted(tables.keys())])
            for name, tables in _table.items()
        }
        if hyperopt:
            _hyperopt_trials_ = {}
            for i in range(len(objs)):
                _hyperopt_trials_.update(_hyperopt_trials[i])
            _hyperopt_trials = _hyperopt_trials_
        if not ignore_index:
            _table = {
                name: table[~table.index.duplicated(keep='last')]
                for name, table in _table.items()
            }
        if hyperopt:
            _table['_hyperopt_trials'] = _hyperopt_trials
        return cls(_table, signature=signature, validate=False)
    
    def append(self, *other, ignore_index=True, inplace=False):
        result = type(self).concat([self, *other], ignore_index=ignore_index)
        if inplace:
            self.__dict__.update(result.__dict__)
            return self
        return result
    
    def copy(self):
        #VAR dynamic
        _table = {name: self[name].copy() for name in self._table}
        if hasattr(self, '_hyperopt_trials'):
            _table['_hyperopt_trials'] = dict(self._hyperopt_trials)
        _table['_tid'] = SortedSet(self._tid)
        _table['_next_tid'] = self._next_tid
        return type(self)(_table, signature=self._signature, validate=False)
    
    def _setdefault_table(self, name):
        _table = self._table
        try:
            return _table[name]
        except KeyError:
            _table[name] = table = pd.DataFrame(index=pd.Index(self._tid._list, name='tid'))
            return table
    
    def update(self, tid, **kwargs):
        if tid not in self._tid:
            raise IndexError
        cls = type(self)
        _table = self._table
        _signature = self._signature
        for name, row in kwargs.items():
            self._setdefault_table(name)
            if len(row):
                new_columns = _table_add_new_columns(_table, name, row.keys())
                _update_table(_table[name], tid, row, _signature.get(name))
        if '_info' not in kwargs or 'refresh_time' not in kwargs['_info']:
            _table['_info'].loc[tid, 'refresh_time'] = datetime.utcfromtimestamp(time.time())
        if hasattr(self, '_hyperopt_trials'):
            _hyperopt_trials = self._hyperopt_trials
            _hyperopt_trials[tid] = trial = dict(_hyperopt_trials[tid])
            trial['result'] = _table['_result'].loc[tid, ['loss', 'status']].to_dict()
            trial.update(_table['_info'].loc[tid, ['book_time', 'refresh_time']].to_dict())
    
    def assign(self, tid, **kwargs):
        result = self.copy()
        result.update(tid, **kwargs)
        return result
    
    def insert(self, tid, **kwargs):
        if not all(name in self._table for name in kwargs):
            raise KeyError
        #>1> defaultdict
        kwargs = defaultdict(dict, kwargs)
        #<1> insert_tid
        tid = self._insert_tid(tid)
        #<1<
        _table = self._table
        _signature = self._signature
        offset = self._tid_offset
        cls = type(self)
        if offset:
            for name in set(chain(_table, kwargs)):
                #>1> get table {name}
                self._setdefault_table(name)
                row = kwargs[name]
                if len(row):
                    #<1> add new columns to {name}
                    new_columns = _table_add_new_columns(_table, name, row.keys())
                table = _table[name]
                #<1> iloc in {name}
                table.iloc[-offset] = _cast_row_type(row, _signature.get(name), how='mapping')
                #<1> reindex offset in {name}
                if table.index[-offset] != tid:
                    table.index[-offset:] = np.arange(tid, len(table))
                #<1<
            self._tid_offset = offset - 1
        else:
            offset = max(len(self._tid) // 10, 10)
            offset_df = pd.DataFrame(index=pd.RangeIndex(tid + 1, tid + offset + 1, name='tid'))
            for name in set(chain(_table, kwargs)):
                dtypes = _signature.get(name)
                #>1> get table {name}
                table = self._setdefault_table(name)
                row = pd.DataFrame([kwargs[name]], index=pd.Index([tid], name='tid'))
                if dtypes:
                    #<1> astype {name}
                    if len(row.columns) < len(dtypes):
                        dtypes = {key: dtypes[key] for key in filter(dtypes.__contains__, row.columns)}
                    else:
                        keys = kwargs[name] if isinstance(kwargs[name], dict) else set(row.columns)
                        dtypes = {key: dtype for key, dtype in dtypes.items() if key in keys}
                    row = row.astype(dtypes, copy=False)
                #<1> concat in {name}
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", category=FutureWarning)
                    _table[name] = pd.concat([table, row, offset_df])
                #<1<
            self._tid_offset = offset
        #>1> insert hyperopt trial
        if hasattr(self, '_hyperopt_trials'):
            self._hyperopt_trials[tid] = type(self)._compile_hyperopt_trial(tid, **kwargs)
        #<1<
        return tid
    
    from .store import save_ as save, load_ as load, load_table, update_on_file, append_to_file, refresh_from_file
    
