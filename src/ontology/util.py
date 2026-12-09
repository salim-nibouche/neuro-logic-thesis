
import warnings
import numpy as np, pandas as pd
from collections import defaultdict
from datetime import datetime, timedelta
from functools import partial, reduce
from ..utils import iterable

_default_ = defaultdict(str)
_default_.update([
    ('f', float('nan')),
    ('c', complex('nan')),
    ('S', b''),
    (tuple, ()), 
    (list, []), 
    (dict, {}), 
    (set, set()), 
    (np.ndarray, np.array([], dtype=object)), 
    (pd.core.arrays.ExtensionArray, pd.array([], dtype=object)), 
    (pd.DataFrame, pd.DataFrame(dtype=object)), 
    (pd.Series, pd.Series(dtype=object)),
])

def element_or_tuple(x):
    if len(x) == 1:
        return x[0]
    else:
        return tuple(x)

def isna(item):
    try:
        return item == '' or np.isnan(item)
    except TypeError:
        return False

def notna(item):
    try:
        return item != '' and not np.isnan(item)
    except TypeError:
        return True

def fillna(fill, item):
    try:
        return fill if item == '' or np.isnan(item) else item
    except TypeError:
        return item

def _fillna_(fill, item):
    return fill if item is np.nan else item

def get_dtype(data, filter_na=True):
    if not len(data):
        return None
    if isinstance(data, (np.ndarray, pd.Series)):
        if (dtype := data.dtype.kind) != 'O':
            return dtype
        if isinstance(data, np.ndarray):
            data = pd.Series(data)
        if filter_na:
            array_type = (pd.Series, pd.DataFrame, pd.core.arrays.ExtensionArray, pd.Index, np.ndarray)
            types = data[data.apply(lambda x: isinstance(x, array_type) or not (pd.isna(x) or (isinstance(x, str) and x == '')))].apply(type).unique()
        else:
            types = data.apply(type).unique()
    else:
        types = set(map(type, filter(notna, data))) if filter_na else set(map(type, data))
    if not len(types):
        return None
    dtypes = {np.dtype(t).kind for t in types}
    if len(dtypes) == 1 and (dtype := dtypes.pop()) != 'O':
        return dtype
    mro = [set(t.mro()) for t in types]
    common = set.intersection(*mro)
    t = max(common, key=lambda x: len(x.mro()))
    return t

def _series_from_column_filters_(df, filters):
    for col, value in filters:
        if col in df.keys():
            yield (
                df[col].apply(set(value).__contains__)
                if isinstance(value, (set,list,tuple))
                else df[col]==value
            )
        elif col in df.index.names:
            yield pd.Series(
                (
                    df.index.get_level_values(col).map(set(value).__contains__).values
                    if isinstance(value, (set,list,tuple))
                    else df.index.get_level_values(col)==value
                ),
                index=df.index
            )
        else:
            raise KeyError

def dataframe_filter(dataframe, *args, **kwargs):
    filters = []
    items = list(kwargs.items())
    for arg in args:
        if isinstance(arg, pd.Series):
            if arg.index.names != dataframe.index.names:
                raise TypeError
            filters.append(arg)
        elif isinstance(arg, (tuple, list)):
            if len(arg) != 2:
                raise ValueError
            items.append(arg)
        elif isinstance(arg, dict):
            items.extend(arg.items())
        else:
            raise TypeError
    filters.extend(_series_from_column_filters_(dataframe, items))
    if not filters:
        return pd.Series(np.ones((len(dataframe),), dtype='bool'), index=dataframe.index)
    series = reduce(pd.Series.__and__, filters)
    if len(series) != len(dataframe):
        raise TypeError
    if not (series.index == dataframe.index).all():
        series = series.loc[dataframe.index]
    return series

def ontology_filter(self, filters):
    vfilt = []
    efilt = []
    kwargs = {}
    for p in filters:
        if isinstance(p, dict):
            kwargs.update(p)
        elif p.index.nlevels == 1:
            vfilt.append(p)
        elif p.index.nlevels == 3:
            efilt.append(p)
        else:
            raise KeyError
    if len(efilt)>0:
        efilt = reduce(pd.Series.__and__, efilt)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            e = self.e[efilt]
    else:
        e = self.e.copy()
    if len(vfilt)>0:
        vfilt = reduce(pd.Series.__and__, vfilt)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            v = self.v[vfilt]
    else:
        v = self.v.copy()
    return v, e, kwargs

def outer_merge(df1, df2, dtype1, dtype2):
    if df1 is df2 and dtype1 == dtype2:
        return df1, dtype1
    assert sorted(df1.index.names) == sorted(df2.index.names)
    df1_keys, df2_keys = set(df1.keys()), set(df2.keys())
    inner_keys = df1_keys & df2_keys
    index1, index2 = set(df1.index), set(df2.index)
    inner_index = list(index1 & index2)
    if not (df1.loc[inner_index, list(inner_keys)] == df2.loc[inner_index, list(inner_keys)]).all().all():
        warnings.warn('inner merge: incompatible attributes:\n%s\n%s' % (
            df1.loc[inner_index, list(inner_keys)], df2.loc[inner_index, list(inner_keys)]
        ))
    dtype = {}
    assign1 = {}
    assign2 = {}
    for key in df1_keys & df2_keys:
        if dtype1[key] is None and dtype2[key] is None:
            dtype[key] = None
        elif dtype2[key] is None or dtype1[key] == dtype2[key]:
            dtype[key] = dtype1[key]
        elif dtype1[key] is None:
            dtype[key] = dtype2[key]
        else:
            dtype[key] = 'O'
    for key in df1_keys - df2_keys:
        dtype[key] = dtype1[key]
        default = _default_[dtype[key]]
        if isinstance(default, (float, complex)) and np.isnan(default):
            continue
        assign2[key] = default if isinstance(default, str) or not iterable(default) else [default] * (len(df2) - len(inner_index))
    for key in df2_keys - df1_keys:
        dtype[key] = dtype2[key]
        default = _default_[dtype[key]]
        if isinstance(default, (float, complex)) and np.isnan(default):
            continue
        assign1[key] = default if isinstance(default, str) or not iterable(default) else [default] * len(df1)
    df1 = df1.assign(**assign1)
    if len(inner_index) and len(new_keys := list(df2_keys - df1_keys)):
        df1.loc[inner_index, new_keys] = df2.loc[inner_index, new_keys].values
    df2 = df2[~df2.index.map(index1.__contains__).values]
    df2 = df2.assign(**assign2)
    return pd.concat([df1, df2]), dtype

def inner_merge(df1, df2, dtype1, dtype2):
    if df1 is df2 and dtype1 == dtype2:
        return df1, dtype1
    assert sorted(df1.index.names) == sorted(df2.index.names)
    df1_keys, df2_keys = set(df1.keys()), set(df2.keys())
    keys = df1_keys & df2_keys
    df = df1.merge(df2, on=df1.index.names, how='inner', sort=False, suffixes=('', '##r'))
    if not len(df):
        return pd.DataFrame({key: [] for key in df1.index.names}).set_index(df1.index.names), {}
    for key in keys:
        if not (df[key] == df[key + '##r']).all():
            warnings.warn('inner merge: incompatible attributes:\n%s' % df[[key, key + '##r']])
        del df[key + '##r']
    df = df.rename(columns={key + '##r' : key for key in df2_keys - df1_keys})
    if not ({dtype1[key] for key in keys} == {dtype2[key] for key in keys}):
        warnings.warn('inner merge: incompatible dtypes:\n%r\n%r' % (dtype1, dtype2))
    dtype = dtype1 | dtype2
    return df, dtype

def vsummary(self, attr, groupby=None):
    if groupby is not None:
        if not isinstance(groupby, list):
            groupby = [groupby]
        return (
            self.v.groupby(groupby)[attr].apply(lambda x: x.value_counts())
            .reset_index(name='count').rename(columns={attr+'_1':attr})
            .set_index([*groupby, attr])
        )
    else:
        return (
            self.v[attr].value_counts()
            .reset_index(name='count').rename(columns={'index':attr})
            .set_index(attr)
        )

def esummary(self, attr, groupby=None):
    temp = self.e[([] if groupby is None else groupby if isinstance(groupby, list) else [groupby])]
    temp = temp.reset_index('tag')
    temp['_index_'] = np.arange(len(temp))
    attr_source = self.v.loc[temp.index.get_level_values('source').tolist(), attr].apply(str)
    attr_target = self.v.loc[temp.index.get_level_values('target').tolist(), attr].apply(str)
    tag = temp['tag'].apply(str)
    attr_source = attr_source.str.ljust(attr_source.apply(len).max()).tolist()
    attr_target = attr_target.str.ljust(attr_target.apply(len).max()).tolist()
    tag = tag.str.ljust(tag.apply(len).max()).tolist()
    if groupby is not None:
        return (
            temp.groupby(groupby).apply(
                lambda y: 
                    y['_index_'].apply(
                        lambda i: '%s: %s -> %s'%(tag[i],attr_source[i],attr_target[i])
                    )
                    .value_counts().reset_index(name='count').rename(columns={'index':'predicate'})
                    .set_index(['predicate'])
            )
        )
    else:
        return (
            temp['_index_'].apply(
                lambda i: '%s: %s -> %s'%(tag[i],attr_source[i],attr_target[i])
            )
            .value_counts().reset_index(name='count').rename(columns={'index':'predicate'})
            .set_index(['predicate'])
        )


def _str_item_format(item, width):
    if isinstance(item, (float, np.floating)):
        s = '%.5f' % item if 1e-3 <= item <= 1e3 else '%.3e' % item
    elif isinstance(item, (int, np.integer)):
        s = '%d' % item
        if len(s) > width:
            s = '%.5e' % item
    else:
        s = str(item)
    return s

def _str_item_adjust(s, width):
    if len(s) <= width:
        return s.ljust(width)
    i = (width-3) // 2
    j = i + (width-3) % 2
    return s[:i] + '[…]' + s[-j:]

def _str_row_format(row, width):
    return '  '.join(_str_item_adjust(item, w) for item, w in zip(row, width))

def _str_header_format(row, width):
    return '\n'.join((
        _str_row_format(row, width),
        _str_row_format(['─'* w for w in width], width)
    ))

def _str_end_format(message, width):
    linewidth = sum(width) + 2 * (len(width)-1)
    return '┈' * linewidth + '\n' + message[:linewidth].ljust(linewidth)

def _str_data_format(rows, width, height, min_width):
    if height is None or len(rows) <= height:
        if isinstance(width, (int, float, np.number)):
            rows = [[_str_item_format(item, width) for item in row] for row in rows]
            width = np.minimum(
                np.max([[len(item) for item in row] for row in rows], axis=0),
                width
            )
            width = np.maximum(width, min_width)
        if height is not None and len(rows) < height:
            rows = list(rows) + [('',) * width.shape[1]] * height - len(rows)
        return width, '\n'.join(_str_row_format(row, width) for row in rows)
    else:
        height1 = height // 2
        height2 = height1 + height % 2 - 1
        rows1, rows2 = rows[:height1], rows[-height2:]
        if isinstance(width, (int, float, np.number)):
            rows1 = [[_str_item_format(item, width) for item in row] for row in rows1]
            rows2 = [[_str_item_format(item, width) for item in row] for row in rows2]
            width = np.minimum(width, np.maximum(
                np.max([[len(item) for item in row] for row in rows1], axis=0), 
                np.max([[len(item) for item in row] for row in rows2], axis=0)
            ))
            width = np.maximum(width, min_width)
        _, str1 = _str_data_format(rows1, width, None, None)
        _, str2 = _str_data_format(rows2, width, None, None)
        sep = _str_row_format(['...'.ljust(w) for w in width], width)
        return width, '\n'.join((str1, sep, str2))
    
def str_format(rows, header, end, width, height):
    width, string = _str_data_format(rows, width, height, [max(len(item), 3) for item in header])
    assert string.count('\n') == height-1
    header = _str_header_format(header, width)
    end = _str_end_format(end, width)
    return '\n'.join((header, string, end))

# Referential Utils

def _df_filt_(df, **kwargs):
    return tuple(
        (
            df[key].apply(value.__contains__) if isinstance(value, set) 
            else df[key] == value
        )
        for key,value in kwargs.items()
    )

def _row_filt_(row, **kwargs):
    return all(
        (
            row[key] in value if isinstance(value, set)
            else row[key] == value
        )
        for key,value in kwargs.items()
    )

def _cross_level_depth_first_pre_order_with_repetition_(ref, root, max_depth=float('inf')):
    queue = deque()
    queue.append((
        0,
        root, 
        {ref.v.loc[root, 'level']}, 
        iter(sorted((n for n in ref._adj[root] if ref._level[n] != ref.v.loc[root, 'level']), key=ref._level_index.__getitem__))
    ))
    yield (0,root)
    while len(queue):
        depth, node, levels, childs = queue[-1]
        try:
            child = next(childs)
        except StopIteration:
            queue.pop()
        else:
            if depth+1 < max_depth:
                new_levels = levels | {ref.v.loc[child, 'level']}
                queue.append((
                    depth+1,
                    child,
                    new_levels,
                    iter(sorted((n for n in ref._adj[child] if ref._level[n] not in new_levels), key=ref._level_index.__getitem__))
                ))
            yield (depth+1,child)

def _tab_(s, t):
    return '\n'.join('| ' + ' ' * (4 * t) + line for line in s.split('\n'))

def _underline_(s, c='-'):
    size = max(len(line) for line in s.split('\n'))
    return s.rstrip()+'\n'+c*size


