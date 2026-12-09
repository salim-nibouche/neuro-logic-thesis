
import os, pickle, json
import numpy as np, pandas as pd
from ._small_functions_ import iterable

ROOT_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))
DATA_PATH = os.path.join(ROOT_PATH, 'data')

_how_dict_ = {
    'pkl': 'pickle',
    'npy': 'numpy',
    'txt': 'text'
}

def _yield_from_text_file_(path):
    with open(path, 'r') as file:
        yield from file

def _yield_from_tsv_vec_file_(path):
    with open(path, 'r', encoding='utf-8') as file:
        for vec in file:
            if vec != '':
                yield np.array(list(map(float,vec[:-1].split('\t'))))

def _yield_from_tsv_meta_file_(path):
    with open(path, 'r', encoding='utf-8') as file:
        meta_keys = file.readline()[:-1].split('\t')
        for m in file:
            if m != '':
                m[:-1].split('\t')
                yield dict(zip(meta_keys, meta))

def save(obj, path, how=None, safe=False, lock=False, **kwargs):
    
    if (not isinstance(lock, dict) and lock) or (isinstance(lock, dict) and lock.get('lock', True)):
        from .file_lock import RLock
        lock = (
            {'path': path + '.lock'} | lock 
            if isinstance(lock, dict) 
            else {'path': lock if isinstance(lock, str) else path + '.lock'}
        )
        lock.pop('lock', None)
        with RLock(**lock):
            save(obj, path, how=how, safe=safe, lock=False, **kwargs)
    
    if safe:
        head, tail = os.path.split(path)
        tail = tail.rsplit('.', 1)
        if len(tail) == 2:
            tail = '.temp.'.join(tail)
        else:
            tail = tail[0]+'.temp'
        temp_path = os.path.join(head, tail)
        save(obj, temp_path, how=how, safe=False, **kwargs)
        os.replace(temp_path, path)
        return None
    
    if path[0] != '/':
        path = os.path.join(ROOT_PATH, path)
    
    if how is None:
        head, tail = os.path.split(path)
        name, ext = tail.rsplit('.', 1)
        how = _how_dict_.get(ext, ext)
    
    if how == 'pickle':
        with open(path, 'wb') as file:
            pickle.dump(obj, file, **kwargs)
    elif how == 'json':
        with open(path, 'w') as file:
            json.dump(obj, file, **kwargs)
    elif how == 'parquet':
        if isinstance(obj, (pd.DataFrame, pd.Series)):
            obj.to_parquet(path, **kwargs)
        elif isinstance(obj, np.ndarray):
            pd.DataFrame(obj).rename(columns=str).to_parquet(path, **kwargs)
        else:
            raise NotImplementedError
    elif how == 'csv':
        if isinstance(obj, (pd.DataFrame, pd.Series)):
            if tuple(obj.index.names) == (None,):
                kwargs.setdefault('index', False)
            obj.to_csv(path, **kwargs)
        else:
            raise NotImplementedError
    elif how == 'text':
        if isinstance(obj, str):
            with open(path, 'w') as file:
                file.write(obj, **kwargs)
        elif iterable(obj):
            with open(path, 'w') as file:
                for item in obj:
                    file.write(item, **kwargs)
        else:
            raise NotImplementedError
    elif how == 'tsv':
        if hasattr(obj, 'keys'):
            obj = dict(obj)
            with open(path, 'w', encoding='utf-8') as file:
                file.write('\t'.join(map(str,obj.keys())) + '\n')
                for m in zip(*obj.values()):
                    file.write('\t'.join(map(str,m)) + '\n')
        else:
            with open(path, 'w', encoding='utf-8') as file:
                for vec in obj:
                    file.write('\t'.join(str(x) for x in vec) + '\n')
    else:
        raise NotImplementedError


def load(path, how=None, generator=False, lock=False, **kwargs):
    
    if (not isinstance(lock, dict) and lock) or (isinstance(lock, dict) and lock.get('lock', True)):
        from .file_lock import RLock
        lock = (
            {'id': 'read', 'path': path + '.lock'} | lock 
            if isinstance(lock, dict) 
            else {'id': 'read', 'path': lock if isinstance(lock, str) else path + '.lock'}
        )
        lock.pop('lock', None)
        with RLock(**lock):
            return load(path, how=how, generator=generator, lock=False, **kwargs)
    
    if path[0] != '/':
        path = os.path.join(ROOT_PATH, path)
    
    if how is None:
        head, tail = os.path.split(path)
        name, ext = tail.rsplit('.', 1)
        how = _how_dict_.get(ext, ext)
    
    if generator:
        assert how in {'text', 'tsv', 'csv'}
    
    if how == 'pickle':
        try:
            with open(path, 'rb') as file:
                return pickle.load(file, **kwargs)
        except Exception as e:
            pandas_pickle = True
            try:
                return (obj := pd.read_pickle(path, **kwargs))
            except Exception:
                pandas_pickle = False
                raise
            finally:
                if pandas_pickle:
                    import warnings, time
                    from .file_lock import RLock
                    temp_path = '%s.%s.temp' % (path, time.strftime("%Y-%m-%d_%H-%M-%S"))
                    if (update_lock := RLock(path + '.update.lock')).acquire(block=False):
                        try:
                            warnings.warn(
                                'PerformanceWarning: %s: %s\n%r ' % (e.__class__.__name__, e, path) 
                            +   'could not be unpickled at first attempt, '
                            +   'duplicating into temporary file %r ' % temp_path
                            +   'and resaving to increase performance'
                            )
                            save(obj, path + '.update.temp', how=how)
                            os.replace(path, temp_path)
                            os.replace(path + '.update.temp', path)
                        finally:
                            update_lock.release()
    elif how == 'json':
        with open(path, 'r') as file:
            return json.load(file, **kwargs)
    elif how == 'parquet':
        return pd.read_parquet(path, **kwargs)
    elif how == 'csv':
        if generator:
            raise NotImplementedError
        return pd.read_csv(path, **kwargs)
    elif how == 'xls' or how == 'xlsx':
        return pd.read_excel(path, **kwargs)
    elif how == 'text':
        if generator:
            return _yield_from_text_file_(path)
        else:
            with open(path, 'r') as file:
                return file.read(**kwargs)
    elif how == 'tsv':
        try:
            if generator:
                return _yield_from_tsv_vec_file_(path)
            else:
                with open(path, 'r', encoding='utf-8') as file:
                    vecs = [list(map(float,vec[:-1].split('\t'))) for vec in file if vec != '']
                return np.array(vecs)
        except:
            if generator:
                return _yield_from_tsv_meta_file_(path)
            else:
                with open(path, 'r', encoding='utf-8') as file:
                    meta_keys = file.readline()[:-1].split('\t')
                    meta = [m[:-1].split('\t') for m in file if m != '']
                return dict(zip(meta_keys, map(list, zip(*meta))))
    else:
        raise NotImplementedError

def get_sample(data, sample):
    if (sample is None or sample == '' 
        or (isinstance(sample, int) and sample >= len(data))
        or (isinstance(sample, float) and sample * len(data) > len(data)-1)):
        return data
    if not isinstance(data, (pd.Series, pd.DataFrame)):
        try:
            data = pd.Series(data)
        except:
            data = pd.Series(list(data))
    if not isinstance(sample, (int, float)):
        try:
            sample = int(sample)
        except:
            try:
                sample = float(sample)
            except:
                raise ValueError
    if isinstance(sample, int):
        return data.sample(n=sample)
    elif isinstance(sample, float):
        return data.sample(frac=sample)
    else:
        raise TypeError

def even_split(data, n, method='linear'):
    if method == 'linear':
        chunksize = len(data)//n
        chunks = [list(data[i*chunksize:(i+1)*chunksize]) for i in range(n)]
        if len(data) > n*chunksize:
            for i, item in enumerate(data[n*chunksize:(n+1)*chunksize]):
                chunks[i].append(item)
        return chunks
    else:
        try:
            data = pd.Series(data)
        except:
            data = pd.Series(iter(data))
        arange = np.arange(int(np.ceil(len(data)/n))) * n
        indexes = [arange+i for i in range(n)]
        return [data[i[i < len(data)]] for i in indexes] 

class pandas_state:
    def __new__(cls, obj):
        if isinstance(obj, pd.DataFrame):
            return cls.PandasDataFrameState(obj)
        if isinstance(obj, pd.Series):
            return cls.PandasSeriesState(obj)
        if isinstance(obj, pd.Index):
            return cls.PandasIndexState(obj)
        return obj
    class PandasIndexState:
        def __init__(self, index):
            if isinstance(index, pd.MultiIndex):
                self.type = 'multi_index'
                self.state = (index.tolist(), index.names)
            elif isinstance(index, pd.RangeIndex):
                self.type = 'range'
                self.state = (
                    range(index.start, index.stop, index.step),
                    index.dtype, index.name
                )
            elif isinstance(index, pd.Index):
                self.type = 'index'
                self.state = (index.tolist(), index.dtype, index.name)
            else:
                raise NotImplementedError
        @classmethod
        def _from_state(cls, type, *state):
            match type:
                case 'multi_index':
                    data, names = state
                    return pd.MultiIndex.from_tuples(data, names=names)
                case 'range':
                    range, dtype, name = state
                    return pd.RangeIndex.from_range(range, dtype=dtype, name=name)
                case 'index':
                    data, dtype, name = state
                    return pd.Index(data=data, dtype=dtype, name=name)
                case _:
                    raise NotImplementedError
        def __reduce_ex__(self, protocol):
            return type(self)._from_state, (self.type, *self.state)
    class PandasDataFrameState:
        def __init__(self, df):
            from collections import OrderedDict
            self.data = OrderedDict((column, series.values) for column, series in df.items())
            self.index = pandas_state.PandasIndexState(df.index)
        @classmethod
        def _from_state(cls, data, index):
            return pd.DataFrame(data, index=index)
        def __reduce_ex__(self, protocol):
            return type(self)._from_state, (self.data, self.index)
    class PandasSeriesState:
        def __init__(self, series):
            self.data = series.values
            self.index = pandas_state.PandasIndexState(series.index)
        @classmethod
        def _from_state(cls, data, index):
            return pd.Series(data, index=index)
        def __reduce_ex__(self, protocol):
            return type(self)._from_state, (self.data, self.index)

