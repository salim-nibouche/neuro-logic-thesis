
import numpy as np, pandas as pd, warnings
from inspect import signature
from itertools import chain
from functools import wraps

from ._small_functions_ import recursive_search, partial, rpartial, hashable

def _list_children_(x):
    return iter(x) if isinstance(x, (list, tuple)) else iter(())

recursive_search = rpartial(recursive_search, _list_children_, (list, tuple))

def _index_filter(x, x0, y0):
    return x[:len(x0)] == x0 or x[-len(y0):] == y0

def _temp_fill(dtype, values):
    return (
        None if not pd.isna(dtype.fill_value) and dtype.fill_value == 0
        else dtype.fill_value if not pd.isna(dtype.fill_value) and np.isfinite(dtype.fill_value)
        else values[np.isfinite(values)].min() - 1 if (values == 0).any() 
        else 0
    )

def is_sparse(x):
    return (
        (isinstance(x, (pd.Series, pd.core.arrays.ExtensionArray)) and isinstance(x.dtype, pd.SparseDtype))
    or  (isinstance(x, pd.DataFrame) and x.dtypes.apply(rpartial(isinstance, pd.SparseDtype)).all())
    )

def sp_values(x):
    if isinstance(x, pd.Series):
        return x.values.sp_values
    if isinstance(x, pd.DataFrame):
        return np.concatenate([series.values.sp_values for _, series in x.items()])
    raise TypeError

def sp_index(x):
    if isinstance(x, pd.Series):
        return x.index[x.values.sp_index.indices]
    if isinstance(x, pd.DataFrame):
        index = [series.index.values[series.values.sp_index.indices] for _, series in x.items()]
        columns = x.columns.repeat(list(map(len, index)))
        index = np.concatenate(index)
        index = pd.Index(index, name=x.index.name) if x.index.nlevels == 1 else pd.MultiIndex.from_tuples(index, names=x.index.names)
        names = [*x.index.names, *x.columns.names]
        index = [*(index.get_level_values(name) for name in x.index.names), *(columns.get_level_values(name) for name in x.columns.names)]
        return pd.MultiIndex.from_arrays(index, names=names)
    raise TypeError

def sp_series(frame):
    index, values, size = [], [], []
    for _, series in frame.items():
        index.append(series.index.values[(series_values := series.values).sp_index.indices])
        values.append(sp_values := series_values.sp_values)
        size.append(len(sp_values))
    index = np.concatenate(index)
    index = pd.Index(index, name=frame.index.name) if frame.index.nlevels == 1 else pd.MultiIndex.from_tuples(index, names=frame.index.names)
    columns = frame.columns.repeat(size)
    names = [*frame.index.names, *frame.columns.names]
    index = [*(index.get_level_values(name) for name in frame.index.names), *(columns.get_level_values(name) for name in frame.columns.names)]
    values = np.concatenate(values)
    return pd.Series(values, index=pd.MultiIndex.from_arrays(index, names=names))

def sp_min(x, ignore=None):
    global cache
    if isinstance(x, pd.DataFrame):
        cache = []
        for _, series in x.items():
            sp_values = (values := series.values).sp_values
            cache.append(sp_values)
            if len(sp_values) < len(series):
                cache.append([values.fill_value])
        sp_values = np.concatenate(cache)
    else:
        sp_values = (values := x.values).sp_values
        if len(sp_values) < len(x):
            sp_values = np.append(sp_values, values.fill_value)
    if ignore is not None:
        sp_values = sp_values[sp_values != ignore] if hashable(ignore) else sp_values[~np.vectorize(ignore.__contains__)(sp_values)]
    return np.min(sp_values)

def sp_max(x, ignore=None):
    global cache
    if isinstance(x, pd.DataFrame):
        cache = []
        for _, series in x.items():
            sp_values = (values := series.values).sp_values
            cache.append(sp_values)
            if len(sp_values) < len(series):
                cache.append([values.fill_value])
        sp_values = np.concatenate(cache)
    else:
        sp_values = (values := x.values).sp_values
        if len(sp_values) < len(x):
            sp_values = np.append(sp_values, values.fill_value)
    if ignore is not None:
        sp_values = sp_values[sp_values != ignore] if hashable(ignore) else sp_values[~np.vectorize(ignore.__contains__)(sp_values)]
    return np.max(sp_values)

def _sparse_replace(series, a, b):
    values = series.values
    sp_values = values.sp_values
    sp_values[(sp_values == a) if not (a_isnan := np.isnan(a)) else np.isnan(sp_values)] = b
    if (a_isnan and np.isnan(values.fill_value)) or values.fill_value == a:
        values.fill_value = b

def sp_replace(x, a, b, inplace=False):
    if isinstance(x, pd.Series):
        if not inplace:
            x = x.copy()
        _sparse_replace(x, a, b)
        return x
    if isinstance(x, pd.DataFrame):
        if not inplace:
            x = x.copy()
        for _, s in x.items():
            _sparse_replace(s, a, b)
        return x
    raise TypeError

def sparse_from_series(series, index=None, columns=None, dtype=None, fill_value=None):
    if not isinstance(series.index, pd.MultiIndex) or series.index.nlevels < 2:
        raise ValueError
    dtype = pd.SparseDtype(series.dtype if dtype is None else dtype, fill_value=fill_value)
    if index is None and columns is None:
        *index, columns = series.index.names
    elif columns is None:
        columns = list(series.index.names)
        for name in ([index] if hashable(index) else index.names if isinstance(index, pd.Index) else index):
            columns.remove(name)
    elif index is None:
        index = list(series.index.names)
        for name in ([columns] if hashable(columns) else columns.names if isinstance(columns, pd.Index) else columns):
            index.remove(name)
    if not isinstance(index, pd.Index):
        index = [index] if hashable(index) else list(index)
        index = (
            series.index.get_level_values(index[0]) if len(index) == 1 else
            pd.MultiIndex.from_arrays([series.index.get_level_values(name) for name in index])
        ).unique()
    if not isinstance(columns, pd.Index):
        columns = [columns] if hashable(columns) else list(columns)
        columns = (
            series.index.get_level_values(columns[0]) if len(columns) == 1 else
            pd.MultiIndex.from_arrays([series.index.get_level_values(name) for name in columns])
        ).unique()
    if len(index_names := set(index.names)) != len(index.names) or len(column_names := set(columns.names)) != len(columns.names):
        raise ValueError
    if len(index_names & column_names) or not(index_names | column_names <= (names := set(series.index.names))):
        raise ValueError
    if not index.is_unique or not columns.is_unique:
        raise ValueError
    series = series.droplevel(list(names - (index_names | column_names))).reorder_levels([*index.names, *columns.names])
    x0, y0 = index[0] if index.nlevels > 1 else (index[0],), columns[0] if columns.nlevels > 1 else (columns[0],)
    not_empty_index = set(filter(rpartial(_index_filter, x0, y0), series.index))
    empty_index = pd.Index.append(
        pd.MultiIndex.from_frame(index.to_frame().assign(**dict(zip(columns.names, y0)))[series.index.names]),
        pd.MultiIndex.from_frame(columns[1:].to_frame().assign(**dict(zip(index.names, x0)))[series.index.names])
    )
    empty_index = empty_index[~empty_index.map(not_empty_index.__contains__).values]
    series = pd.concat([series.astype(dtype.type), pd.Series(np.full(len(empty_index), dtype.fill_value, dtype=dtype.type), index=empty_index)])
    temp_fill = _temp_fill(dtype, series.values)
    series = series.astype(dtype)
    if temp_fill is not None and temp_fill != 0:
        series = series - temp_fill
    matrix, index_, columns_ = series.sparse.to_coo(index.names, columns.names)
    index_ = pd.MultiIndex.from_tuples(index_, names=index.names)
    columns_ = pd.MultiIndex.from_tuples(columns_, names=columns.names)
    if index.nlevels == 1:   index_   = index_.get_level_values(index.names[0])
    if columns.nlevels == 1: columns_ = columns_.get_level_values(columns.names[0])
    matrix = pd.DataFrame.sparse.from_spmatrix(matrix, index=index_, columns=columns_)
    if temp_fill is not None:
        if temp_fill != 0:
            matrix += temp_fill
        if temp_fill != dtype.fill_value or np.isnan(dtype.fill_value):
            sp_replace(matrix, temp_fill, dtype.fill_value, inplace=True)
    assert not any(len(i.symmetric_difference(j)) for i, j in ((index, index_), (columns, columns_))) and all(i.is_unique for i in (index, index_, columns, columns_))
    return matrix.reindex(index=index, columns=columns)

def sp_transpose(frame):
    if len(frame.shape) == 1:
        return frame
    dtypes = frame.dtypes
    if len(dtypes.apply(lambda dtype: dtype.fill_value).unique()) != 1:
        raise ValueError
    if len(dtypes.apply(lambda dtype: dtype.type).unique()) != 1:
        raise ValueError
    dtype = frame.dtypes.iloc[0]
    temp_fill = _temp_fill(dtype, sp_values(frame))
    if temp_fill is not None and temp_fill != 0:
        frame = frame - temp_fill
    if not np.isfinite(dtype.fill_value):
        frame = frame.astype(pd.SparseDtype(dtype.type, fill_value=0))
    frame = pd.DataFrame.sparse.from_spmatrix(frame.sparse.to_coo().transpose(), index=frame.columns, columns=frame.index)
    if temp_fill is not None:
        if temp_fill != 0:
            frame += temp_fill
        if temp_fill != dtype.fill_value or np.isnan(dtype.fill_value):
            sp_replace(frame, temp_fill, dtype.fill_value, inplace=True)
    return frame

def align_frames(x, y, /, *, broadcast=True, return_frame=True, axis_name=False, axis=0):
    match x, y:
        case (pd.Series() , pd.Series()) | (pd.DataFrame(), pd.DataFrame()):
            index_name = x.index.name if x.index.name == y.index.name else None
            columns_name = x.columns.name if len(x.shape) == 2 and x.columns.name == y.columns.name else None
            rename = True
            x, y = x.align(y)
            index = x.index.rename(index_name)
            columns = x.columns.rename(columns_name) if len(x.shape) == 2 else None
            if not return_frame:
                x, y = x.values, y.values
        case pd.Series(), pd.DataFrame():
            index_name, columns_name = y.index.name, y.columns.name
            rename = not broadcast
            if broadcast and axis_name:
                match (x.index.name == index_name), (x.index.name == columns_name):
                    case True, False:
                        y, x = y.align(x, axis=0)
                        if not return_frame: x = x.values[:, None]
                    case False, True:
                        y, x = y.align(x, axis=1)
                        if not return_frame: x = x.values[None, :]
                    case _:
                        raise ValueError
            elif broadcast:
                if axis not in (0, 1):
                    raise ValueError
                y, x = y.align(x, axis=axis)
                if not return_frame: x = x.values[:, None] if axis == 0 else x.values[None, :]
            else:
                if axis not in (0, 1):
                    raise ValueError
                y, x = y.align(x, axis=axis)
                if not return_frame: x = x.values
            index, columns = y.index.rename(index_name), y.columns.rename(columns_name)
            if not return_frame: y = y.values
        case pd.DataFrame(), pd.Series():
            index_name, columns_name = x.index.name, x.columns.name
            rename = not broadcast
            if broadcast and axis_name:
                match (y.index.name == index_name), (y.index.name == columns_name):
                    case True, False:
                        x, y = x.align(y, axis=0)
                        if not return_frame: y = y.values[:, None]
                    case False, True:
                        x, y = x.align(y, axis=1)
                        if not return_frame: y = y.values[None, :]
                    case _:
                        raise ValueError
            elif broadcast:
                if axis not in (0, 1):
                    raise ValueError
                x, y = x.align(y, axis=axis)
                if not return_frame: y = y.values[:, None] if axis == 0 else y.values[None, :]
            else:
                if axis not in (0, 1):
                    raise ValueError
                x, y = x.align(y, axis=axis)
                if not return_frame: y = y.values
            index, columns = x.index.rename(index_name), x.columns.rename(columns_name)
            if not return_frame: x = x.values
        case (pd.DataFrame() | pd.Series()), _:
            index, columns = x.index, (x.columns if len(x.shape) == 2 else None)
            rename = False
            if not return_frame: 
                x = x.values
            else:
                y = (
                    pd.DataFrame(y, index=index, columns=columns) if len(y.shape) == 2 
                    else pd.Series(y, index=index)
                )
        case _, (pd.DataFrame() | pd.Series()):
            index, columns = y.index, (y.columns if len(y.shape) == 2 else None)
            rename = False
            if not return_frame: 
                y = y.values
            else:
                x = (
                    pd.DataFrame(x, index=index, columns=columns) if len(x.shape) == 2 
                    else pd.Series(x, index=index)
                )
        case _:
            index, columns = None, None
    if return_frame:
        if rename:
            x, y = x.rename_axis(index_name, axis=0), y.rename_axis(index_name, axis=0)
            if isinstance(x, pd.DataFrame):
                x = x.rename_axis(columns_name, axis=1)
            if isinstance(y, pd.DataFrame):
                y = y.rename_axis(columns_name, axis=1)
        return x, y
    return x, y, index, columns

def _reindex_right_matrix(y, index):
    if not (yindex := y.index).is_(index):
        inter = index.intersection(yindex)
        if not(len(index) == len(yindex) == len(inter)):
            raise IndexError
        y = y.reindex(index=index)
    return y

def _align_right_matrix(y, index):
    if not (yindex := y.index).is_(index):
        if not(yindex.is_unique and index.is_unique):
            raise IndexError
        if len(yindex) != len(index) or len(yindex.symmetric_difference(index)):
            raise KeyError
        y = y.reindex(index=index)
    return y

def matmul_align(x, y, /):
    if not isinstance(x, (pd.Series, pd.DataFrame)):
        x = np.asarray(x)
    if not isinstance(y, (pd.Series, pd.DataFrame)):
        y = np.asarray(y)
    if len(x.shape) not in (1, 2) or len(y.shape) not in (1, 2):
        raise ValueError
    match x, y:
        case pd.DataFrame(), (pd.DataFrame() | pd.Series()):
            return x, _align_right_matrix(y, x.columns)
        case pd.Series(), (pd.DataFrame() | pd.Series()):
            return x, _align_right_matrix(y, x.index)
        case (_, (pd.DataFrame() | pd.Series())) | ((pd.DataFrame() | pd.Series()), _):
            raise ValueError
        case _:
            if x.shape[-1] != y.shape[0]:
                raise ValueError
            return x, y

def index_align(x, y, /):
    if not isinstance(x, (pd.Series, pd.DataFrame)):
        x = np.asarray(x)
    if not isinstance(y, (pd.Series, pd.DataFrame)):
        y = np.asarray(y)
    if len(x.shape) not in (1, 2) or len(y.shape) not in (1, 2):
        raise ValueError
    match x, y:
        case pd.DataFrame(), (pd.DataFrame() | pd.Series()):
            return x, _align_right_matrix(y, x.index)
        case pd.Series(), (pd.DataFrame() | pd.Series()):
            return x, _align_right_matrix(y, x.index)
        case (_, (pd.DataFrame() | pd.Series())) | ((pd.DataFrame() | pd.Series()), _):
            raise ValueError
        case _:
            if x.shape[0] != y.shape[0]:
                raise ValueError
            return x, y

class MultidimFrame:
    def __init__(self, arg, /, *, fill_value=0, cache=None):
        if isinstance(arg, MultidimFrame):
            for attr in ('_values', '_levels', '_split', '_shape', '_iaxis'):
                setattr(self, getattr(other, attr))
            return
        self._values, levels = multidim_frame_concat(arg, fill_value=fill_value, cache=cache)
        self._levels, self._split = levels, split = pd.Series(sum(levels, ())), (0, *np.cumsum(list(map(len, levels))))
        levels.index = levels.apply(lambda level: level.name).values
        arange = np.arange(len(levels))
        shape_index = (arange >= split[1]).astype('int') + (arange >= split[2]).astype('int')
        self._shape = pd.Series(self._values.shape, index=shape_index)
        nrange, irange, crange = map(pd.Series, (arange[:split[1]], arange[split[1]:split[2]], arange[split[2]:]))
        self._iaxis = pd.concat([
            pd.Series(arange, index=arange - 1j),
            pd.Series(arange, index=np.flip(-arange - 1) - 1j),
            pd.Series(arange, index=arange),
            pd.Series(nrange.values, index=np.flip(-nrange.index - 1)),
            pd.Series(irange.values, index=irange.index + 1j),
            pd.Series(irange.values, index=np.flip(-irange.index - 1) + 1j),
            pd.Series(crange.values, index=crange.index + 2j),
            pd.Series(crange.values, index=np.flip(-crange.index - 1) + 2j),
            pd.Series(arange[split[1]:], index=levels.index[split[1]:]),
            pd.Series(nrange.values, index=np.repeat('.nest', split[1])),
            pd.Series(irange.values, index=np.repeat('.index', split[2] - split[1])),
            pd.Series(crange.values, index=np.repeat('.columns', split[3] - split[2]))
        ]).reset_index().drop_duplicates().set_index('index')[0]
    @property
    def values(self):
        return self._values
    @property
    def levels(self):
        return self._levels
    @property
    def shape(self):
        return self._shape
    @property
    def dtype(self):
        return self._values.dtype
    @property
    def iaxis(self):
        return self._iaxis.loc
    def axis_to_iaxis(self, axis):
        return pd.merge(axis.rename('axis'), self._iaxis.rename('iaxis'), left_on='axis', right_index=True)['iaxis']
    @property
    def names(self):
        return self._levels.index
    @property
    def nlevels(self):
        return self._levels.iloc[:self._split[1]]
    @property
    def ilevels(self):
        return self._levels.iloc[self._split[1]:self._split[2]]
    @property
    def clevels(self):
        return self._levels.iloc[self._split[2]:]
    @property
    def index(self):
        return (
            pd.MultiIndex.from_product(levels.values, names=levels.index) 
            if len(levels := pd.concat([self.nlevels, self.ilevels])) > 1
            else levels.iloc[0]
        )
    @property
    def columns(self):
        return (
            pd.MultiIndex.from_product(levels.values, names=levels.index) 
            if len(levels := self.clevels) > 1
            else levels.iloc[0]
        )
    def to_pandas(self):
        has_block = self.shape.index.__contains__
        if has_block(2):
            shape = (self.shape.loc[list(filter(has_block, range(2)))].prod(), self.shape.loc[[2]].prod())
            return pd.DataFrame(self.values.reshape(shape), index=self.index, columns=self.columns)
        elif has_block(1):
            return pd.Series(self.values.flatten(), index=self.index)
        else:
            return self.values

class IncompatibleFrameError(Exception):
    pass

def multidim_frame_concat(args, /, *, fill_value=0, cache=None):
    if cache is None:
        cache = {}
        search = list(recursive_search(args, cache=cache, fail='if_cycle'))
    else:
        search, cache = cache
    if not all(arg for arg in search if isinstance(arg, (list, tuple))):
        raise ValueError
    leafs = [arg for arg in search if not isinstance(arg, (list, tuple))]
    series = False
    if all(isinstance(arg, pd.Series) for arg in leafs):
        series = True
    elif not all(isinstance(arg, pd.DataFrame) for arg in leafs):
        raise IncompatibleFrameError
    index = leafs[0].index
    if not series:
        columns = leafs[0].columns
    if not all(f.index.is_(index) for f in leafs[1:]):
        if len(set(f.index.nlevels for f in leafs)) > 1:
            raise IncompatibleFrameError
        index_set = (
            set(chain.from_iterable(f.index for f in leafs)) 
            if isinstance(index, pd.MultiIndex)
            else set(chain.from_iterable(f.index for f in leafs))
        )
        if len(index_set) > len(index):
            index = (
                pd.MultiIndex.from_tuples(index_set, names=index.names).sort_values()
                if isinstance(index, pd.MultiIndex) 
                else pd.Index(index_set, name=index.name)
            )
    if isinstance(index, pd.MultiIndex) and not index.equals(pd.MultiIndex.from_product(index.levels)):
        raise ValueError
    if not series and not all(f.columns.is_(columns) for f in leafs[1:]):
        if len(set(f.columns.nlevels for f in leafs)) > 1:
            raise IncompatibleFrameError
        column_set = (
            set(chain.from_iterable(f.columns for f in leafs)) 
            if isinstance(index, pd.MultiIndex)
            else set(chain.from_iterable(f.columns for f in leafs))
        )
        columns = (
            pd.MultiIndex.from_tuples(column_set, names=columns.names).sort_values()
            if isinstance(columns, pd.MultiIndex) 
            else pd.Index(column_set, name=columns.name)
        )
    if not series and isinstance(columns, pd.MultiIndex) and not columns.equals(pd.MultiIndex.from_product(columns.levels)):
        raise ValueError
    for i in map(id, search):
        cache[i] = (
            list(map(cache.__getitem__, map(id, arg)))
            if isinstance((arg := cache[i]), (list, tuple)) 
            else arg.reindex(index=index, fill_value=fill_value)
            if series
            else arg.reindex(index=index, columns=columns, fill_value=fill_value)
        )
    array = np.asarray(cache[id(args)])
    list_shape = array.shape[:-1] if series else array.shape[:-2]
    list_levels = tuple(pd.RangeIndex(dim, name=i) for i, dim in enumerate(list_shape))
    index_levels = tuple(index.levels) if isinstance(index, pd.MultiIndex) else (index,)
    index_shape = tuple(len(level) for level in index_levels)
    if not series:
        column_levels = tuple(columns.levels) if isinstance(columns, pd.MultiIndex) else (columns,)
        column_shape = tuple(len(level) for level in column_levels)
    else:
        column_levels = column_shape = ()
    return array.reshape(list_shape + index_shape + column_shape), (list_levels, index_levels, column_levels)

def _apply_by_df_levels_(fun, self, arg, axis):
    dic = dict(map(reversed, enumerate(axis)))
    axis_ = tuple(map(dic.__getitem__, list(arg.index.names) + [1] * (1 in axis)))
    shape_ = tuple(map(self.dim.__getitem__, axis_))
    if is_matrix := 1 not in axis and isinstance(arg, pd.DataFrame):
        axis_ += (len(self.dim),)
        shape_ += arg.shape[1:]
    _axis = tuple(range(len(self.dim))) + (len(self.dim),) * is_matrix
    _shape = (-1,) + arg.shape[1:] * is_matrix
    reshape = lambda x: np.moveaxis(x.values.reshape(shape_), axis_, _axis).reshape(_shape)
    return (
        pd.Series(fun(self, reshape(arg)), index=arg.columns) if is_matrix 
        else fun(self, reshape(arg))
    )

def _format_axis_element_(axis):
    match axis:
        case complex() | np.complexfloating():
            if axis.real % 1 != 0 or axis.imag not in (0, 1, 2):
                raise ValueError
            if axis.imag == 0:
                return round(axis.real)
            return complex(axis)
        case int() | float() | np.number():
            if axis % 1 != 0:
                raise ValueError
            return round(axis)
        case str():
            return axis
        case _:
            return pd.Series(list(axis))

def _format_axis_(axis):
    if axis is ...:
        return ...
    if axis is None:
        return None
    if not isinstance(axis, pd.Series):
        axis = _format_axis_element_(axis)
    if isinstance(axis, pd.Series):
        axis = axis.apply(_format_axis_element_).explode()
        if axis.hasnans or axis.apply(rpartial(isinstance, tuple)).any():
            raise ValueError
    return axis

def _format_axis_for_levels_(axis, rename):
    if axis is ...:
        return ...
    if isinstance(axis, (int, np.integer, complex, np.complexfloating)):
        axis = rename(pd.Series([axis]))
        return axis if len(axis) > 1 else axis.iloc[0]
    if isinstance(axis, str):
        return rename(pd.Series([axis]))
    axis = rename(axis)
    if not axis.is_unique:
        raise ValueError
    return axis

def _format_complex_axis_for_numpy_(axis):
    if isinstance(axis, str):
        raise ValueError
    if not isinstance(axis, (complex, np.complexfloating)):
        return axis
    if axis.imag not in (-1, 0):
        raise ValueError
    return round(axis.real)

def _format_axis_for_numpy_(axis, shape):
    if axis is ...:
        return ...
    if isinstance(axis, str) or (isinstance(axis, pd.Series) and axis.apply(rpartial(isinstance, str)).any()):
        raise ValueError
    axis = (
        axis.apply(_format_complex_axis_for_numpy_) 
        if isinstance(axis, pd.Series) 
        else _format_complex_axis_for_numpy_(axis)
    )
    if isinstance(axis, (int, np.integer)):
        if axis < 0:
            axis += len(shape)
        if axis < 0 or axis >= len(shape):
            raise ValueError
        return axis
    else:
        axis.loc[axis < 0] += len(shape)
    if ((axis < 0) | (axis >= len(shape))).any():
        raise ValueError
    if not axis.is_unique:
        raise ValueError
    return axis

def pandas_domain(exc=(), method=False, nargs=1, domain=None, keeppandas=False):
    def wrapper(fun):
        def fun_(self, arg, /, *args, **kwargs):
            axis = _format_axis_(kwargs.get('axis', ...))
            if 'axis' in kwargs:
                kwargs['axis'] = axis = _format_axis_(kwargs['axis'])
            else:
                axis = ...
            if isinstance(arg, exc):
                return fun(self, arg, *args, **kwargs)
            if axis is None:
                if isinstance(arg, (pd.Series, pd.DataFrame, MultidimFrame)):
                    return fun(self, arg.values, *args, **kwargs)
                return fun(self, _asarray(arg), *args, **kwargs)
            if isinstance(arg, MultidimFrame):
                pandas = True
            elif isinstance(arg, (list, tuple)):
                search = list(recursive_search(arg, cache=(cache := {}), fail='if_cycle'))
                if all(isinstance(x, (list, tuple, pd.DataFrame, pd.Series)) for x in search):
                    arg, pandas =  MultidimFrame(arg, cache=(search, cache)), True
                else:
                    arg, pandas = _asarray(arg), False
            elif isinstance(arg, (pd.Series, pd.DataFrame)):
                arg, pandas =  MultidimFrame(arg), True
            else:
                arg, pandas = _asarray(arg), False
            if not pandas:
                if 'axis' in kwargs:
                    kwargs['axis'] = _format_axis_for_numpy_(axis, arg.shape)
                return fun(self, arg, *args, **kwargs)
            I, split = pd.RangeIndex(len(arg.shape)), arg._split
            if len(
                ambiguity := I.intersection(arg.names[split[1]:])
                .intersection(axis.values if isinstance(axis, pd.Series) else [axis])
            ):
                if (arg.names[ambiguity].values != ambiguity).any():
                    warnings.warn('ambiguous levels for axis %s' % repr(ambiguity))
            axis = _format_axis_for_levels_(axis, arg.axis_to_iaxis)
            if 'axis' in kwargs:
                kwargs['axis'] = axis
            if (
                domain is not None and (domain_arg := kwargs.get(domain, None)) is not None 
                and isinstance(domain_arg, (pd.Series, pd.DataFrame, MultidimFrame))
            ):
                domain_arg = MultidimFrame(domain_arg)
                if (axis_ := axis) is ...:
                    axis_ = 0
                if isinstance(axis_, (int, np.integer)):
                    axis_ = pd.Series(np.arange(axis_, axis_ + len(domain_arg.levels)))
                if len(domain_arg.levels) != len(axis_):
                    raise ValueError
                domain_values = domain_arg.values
                for i in range(domain_arg._split[1], domain_arg._split[3]):
                    level = domain_arg._levels.iloc[i]
                    level_ = (
                        arg.levels.iloc[axes[0]]
                        if len(axes := axis_.loc[[i]].values) == 1
                        else pd.MultiIndex.from_product(arg.levels.iloc[axes].tolist()).to_flat_index()
                    )
                    if not level.equals(level_):
                        reindex = pd.Series(np.arange(len(level)), index=level).reindex(level_)
                        if reindex.hasnans:
                            raise ValueError
                        domain_arg._values = np.take(domain_arg._values, reindex.values, axis=i)
                        domain_arg._levels.iloc[i] = level_.rename(level.name)
                kwargs[domain] = domain_arg if keeppandas else domain_arg.values
            result = fun(self, arg if keeppandas else arg.values, *args, **kwargs)
            if axis is ...:
                axis = 0
            if isinstance(axis, (int, np.integer)):
                axis = tuple(range(axis, axis + len(arg.shape) - len(result.shape)))
            index = I[:split[2]].difference(list(axis))
            index = (
                None if len(index) == 0
                else arg.levels.iloc[index[0]] if len(index) == 1 
                else pd.MultiIndex.from_product(arg.levels.iloc[index].to_list(), names=arg.names[index])
            )
            columns = I[split[2]:].difference(list(axis))
            columns = (
                None if len(columns) == 0
                else arg.levels.iloc[columns[0]] if len(columns) == 1 
                else pd.MultiIndex.from_product(arg.levels.iloc[columns].to_list(), names=arg.names[columns])
            )
            if index is None and columns is None:
                return result
            if index is not None and columns is not None:
                return pd.DataFrame(result.reshape((len(index),len(columns))), index=index, columns=columns)
            if columns is None:
                return pd.Series(result.reshape((len(index),)), index=index)
            if index is None:
                return pd.Series(result.reshape((len(columns),)), index=columns)
            raise RuntimeError
        original_fun = fun
        if nargs is not None and not isinstance(nargs, (int, np.integer)):
            raise TypeError
        if nargs == 1:
            def _asarray(args):
                return np.asarray(args)
        else:
            def _asarray(args):
                return list(map(np.asarray, args))
        if method:
            def fun(self, arg, *args, **kwargs):
                if nargs == 1:
                    return original_fun(self, arg, *args, **kwargs)
                return original_fun(self, *arg, *args, **kwargs)
            @wraps(original_fun)
            def fun__(self, /, *args, **kwargs):
                bound = signature(original_fun).bind(self, *args, **kwargs)
                bound.apply_defaults()
                (self, *args), kwargs = bound.args, bound.kwargs
                if all(isinstance(arg, exc) for arg in args):
                    return original_fun(self, *args, **kwargs)
                n = len(args) if nargs is None else nargs
                arg, args = (args[0] if n == 1 else args[:n]), args[n:]
                return fun_(self, arg, *args, **kwargs)
        else:
            def fun(self, arg, *args, **kwargs):
                if nargs == 1:
                    return original_fun(arg, *args, **kwargs)
                return original_fun(*arg, *args, **kwargs)
            @wraps(original_fun)
            def fun__(*args, **kwargs):
                bound = signature(original_fun).bind(*args, **kwargs)
                bound.apply_defaults()
                args, kwargs = bound.args, bound.kwargs
                if all(isinstance(arg, exc) for arg in args):
                    return original_fun(*args, **kwargs)
                n = len(args) if nargs is None else nargs
                arg, args = (args[0] if n == 1 else args[:n]), args[n:]
                return fun_(None, arg, *args, **kwargs)
        return fun__
    return wrapper











