
import tensorflow as tf

from .config import ncpu

from .abstract import LogicalTensor, LogicalScope, current_scope, current_logic, current_ncpu, _api_transform, _register_scope
from .util import rpartial, _as_decorator, sparse_gather, _process_continuous_slice, _numpy_repr

class AbstractFuzzyTensor(LogicalTensor, tf.experimental.BatchableExtensionType):
    @classmethod
    def _is_convert_type(cls, obj):
        return False
    scope = _register_scope('domain', default=type(None))
    def __abs__(self):
        return _api_transform['abs'](self)
    def __invert__(self):
        return _api_transform['invert'](self)
    def __pos__(self):
        return _api_transform['positive'](self)
    def __neg__(self):
        return _api_transform['negative'](self)
    def __and__(self, other):
        return _api_transform['logical_and'](self, other)
    def __or__(self, other):
        return _api_transform['logical_or'](self, other)
    def __add__(self, other):
        return _api_transform['add'](self, other)
    def __mul__(self, other):
        return _api_transform['multiply'](self, other)
    def __truediv__(self, other):
        return _api_transform['truediv'](self, other)
    def __sub__(self, other):
        return _api_transform['subtract'](self, other)
    def __xor__(self, other):
        return _api_transform['logical_xor'](self, other)
    def __pow__(self, other):
        return _api_transform['pow'](self, other)
    def __floordiv__(self, other):
        return _api_transform['floordiv'](self, other)
    def __rshift__(self, other):
        return _api_transform['right_shift'](self, other)
    def __lshift__(self, other):
        return _api_transform['left_shift'](self, other)
    def __mod__(self, other):
        raise NotImplementedError
    def __matmul__(self, other):
        return _api_transform['matmul'](self, other)
    def __eq__(self, other):
        from .api import fuzzy_double_inclusion
        return fuzzy_double_inclusion(self, other, processes=current_ncpu())
    def __le__(self, other):
        from .api import fuzzy_inclusion
        return fuzzy_inclusion(self, other, processes=current_ncpu())
    def __ge__(self, other):
        from .api import fuzzy_inclusion
        return fuzzy_inclusion(other, self, processes=current_ncpu())
    def __ne__(self, other):
        return _api_transform['invert'](self)
    def __lt__(self, other):
        logic = current_logic()
        return logic.conjonction(self <= other, logic.negation(other <= self))
    def __gt__(self, other):
        logic = current_logic()
        return logic.conjonction(other <= self, logic.negation(self <= other))
    def __bool__(self):
        raise ValueError('The truth value of a %s object is ambiguous' % type(self).__name__)
    def __nonzero__(self):
        raise ValueError('The truth value of a %s object is ambiguous' % type(self).__name__)
    @property
    def bool(self):
        return tf.cast(self, 'bool')
    @property
    def float16(self):
        return tf.cast(self, 'float16')
    @property
    def float32(self):
        return tf.cast(self, 'float32')
    @property
    def float64(self):
        return tf.cast(self, 'float64')

class FuzzyTensor(AbstractFuzzyTensor):
    values: tf.Tensor
    @property
    def shape(self):
        return self.values.shape
    @property
    def dtype(self):
        return self.values.dtype
    class Spec:
        def __init__(self, shape, dtype=tf.float32):
            self.values = tf.TensorSpec(shape, dtype)
        def __repr__(self):
            return f"FuzzyTensor.Spec(shape={self.shape}, dtype={self.dtype})"
        dtype = property(lambda self: self.values.dtype)
        shape = property(lambda self: self.values.shape)
    def __init__(self, values):
        if isinstance(values, FuzzyTensor):
            values = values.values
        self.values = tf.convert_to_tensor(values)
    def __repr__(self):
        return '%s(values=%s, dtype=%r)' % (type(self).__name__, _numpy_repr(self.values), self.values.dtype)
    @classmethod
    def _is_convert_type(cls, obj):
        if isinstance(obj, (list, tuple, int, bool, float, tf.Tensor)):
            return True
        module = type(obj).__module__.split('.', 1)[0]
        if module == 'numpy':
            import numpy as np
            return isinstance(obj, (np.number, np.ndarray)) and obj.dtype.kind in 'fb'
        if module == 'pandas':
            import pandas as pd
            if not isinstance(obj, (pd.Series, pd.core.arrays.ExtensionArray, pd.DataFrame)):
                return False
            if ((isinstance(obj, (pd.Series, pd.core.arrays.ExtensionArray)) and isinstance(obj.dtype, pd.SparseDtype))
            or  (isinstance(obj, pd.DataFrame) and obj.dtypes.apply(rpartial(isinstance, pd.SparseDtype)).all())
            ):
                return False
            if isinstance(obj, pd.DataFrame):
                return obj.dtypes.apply(lambda _: _.kind in 'fb').all()
            return obj.dtype.kind in 'fb'
        return False
    @classmethod
    def _as_logical_tensor(cls, obj):
        if not tf.is_tensor(obj) and not isinstance(obj, tf.experimental.ExtensionType):
            obj = tf.convert_to_tensor(obj)
        if isinstance(obj, tf.Tensor):
            with tf.control_dependencies([
                tf.Assert(tf.reduce_all((obj <= 1.) & (obj >= 0.)), ('',))
            ]):
                return cls(values=obj)
        raise TypeError
    @property
    def sparse_0(self):
        indices = tf.where(self.values != 0.)
        values = tf.gather_nd(self.values, indices)
        shape = tf.shape(self.values, 'int64')
        return SparseFuzzyTensor(
            values=tf.SparseTensor(values=values, indices=indices, dense_shape=shape), 
            default_value=0.
        )
    @property
    def sparse_1(self):
        indices = tf.where(self.values != 1.)
        values = tf.gather_nd(self.values, indices)
        shape = tf.shape(self.values, 'int64')
        return SparseFuzzyTensor(
            values=tf.SparseTensor(values=values, indices=indices, dense_shape=shape), 
            default_value=1.
        )
    @property
    def sparse(self):
        return tf.cond(
            tf.reduce_sum(tf.cast(self.values < 1., self.values.dtype)) >= tf.reduce_sum(tf.cast(self.values > 0., self.values.dtype)),
            lambda: self.sparse_0,
            lambda: self.sparse_1
        )
    def numpy(self):
        return self.values.numpy()
    @property
    def T(self):
        return tf.transpose(self)
    def __getitem__(self, item):
        if not isinstance(item, tuple):
            item = item,
        values = self.values
        item = list(item)
        slices = [I if isinstance(I, slice) else slice(None) for I in item]
        if not all(I == slice(None) for I in slices):
            values = values[tuple(slices)]
        i = 0
        for I in item:
            if isinstance(I, slice):
                i += 1
            else:
                I = tf.convert_to_tensor(I)
                if len(I.shape) == 0:
                    values = values[(slice(None),) * i + (I,)]
                else:
                    values = tf.gather(values, I, axis=i)
                    i += 1
        return type(self)(values=values)

def _process_default_values(x):
    if x.dtype != 'bool':
        _0 = tf.constant(0, dtype=x.dtype)
        _1 = tf.constant(1, dtype=x.dtype)
        case0 = tf.reduce_all(x == _0)
        case1 = tf.reduce_all(x == _1)
        with tf.control_dependencies([
            tf.Assert(case0 ^ case1, ('',))
        ]):
            return tf.cast(case1, x.dtype)
    else:
        case0 = ~tf.reduce_any(x)
        case1 = tf.reduce_all(x)
        with tf.control_dependencies([
            tf.Assert(case0 ^ case1, ('',))
        ]):
            return case1

class SparseFuzzyTensor(AbstractFuzzyTensor):
    values: tf.SparseTensor
    default_value: tf.Tensor
    @property
    def shape(self):
        return self.values.dense_shape
    @property
    def dtype(self):
        return self.values.dtype
    class Spec:
        def __init__(self, shape, dtype=tf.float32):
            self.values = tf.SparseTensorSpec(shape, dtype)
            self.default_value = tf.TensorSpec([], dtype)
        def __repr__(self):
            return f"SparseFuzzyTensor.Spec(shape={self.shape}, dtype={self.dtype})"
        dtype = property(lambda self: self.values.dtype)
        shape = property(lambda self: self.values.shape)
    def __repr__(self):
        return '%s(values=%s, default_value=%s, dtype=%r)' % (type(self).__name__, _numpy_repr(self.values), _numpy_repr(self.default_value), self.values.dtype)
    def __init__(self, values, default_value=0.):
        self.values = values
        self.default_value = _process_default_values(tf.cast(default_value, values.dtype))
    def __validate__(self):
        tf.experimental.BatchableExtensionType.__validate__(self)
        assert len(self.default_value.shape) == 0
        assert self.default_value.dtype == self.values.dtype
    @classmethod
    def _is_convert_type(cls, obj):
        if isinstance(obj, tf.SparseTensor):
            return True
        if isinstance(obj, dict) and {'indices', 'values', 'dense_shape'} <= set(obj) <= {'indices', 'values', 'dense_shape', 'default_value'}:
            return True
        module = type(obj).__module__.split('.', 1)[0]
        if module == 'scipy':
            import scipy
            return scipy.sparse.issparse(obj)
        if module == 'pandas':
            import pandas as pd
            if not isinstance(obj, (pd.Series, pd.core.arrays.ExtensionArray, pd.DataFrame)):
                return False
            if not((isinstance(obj, (pd.Series, pd.core.arrays.ExtensionArray)) and isinstance(obj.dtype, pd.SparseDtype))
            or  (isinstance(obj, pd.DataFrame) and obj.dtypes.apply(rpartial(isinstance, pd.SparseDtype)).all())
            ):
                return False
            if isinstance(obj, pd.DataFrame):
                return obj.dtypes.apply(lambda _: _.kind in 'fb').all()
            return obj.dtype.kind in 'fb'
        return False
    @classmethod
    def _as_logical_tensor(cls, obj):
        if isinstance(obj, tf.SparseTensor):
            with tf.control_dependencies([
                tf.Assert(tf.reduce_all((obj.values <= 1.) & (obj.values >= 0.)), ('',))
            ]):
                return cls(values=obj)
        if isinstance(obj, dict) and {'indices', 'values', 'dense_shape'} <= set(obj) <= {'indices', 'values', 'dense_shape', 'default_value'}:
            indices, values, dense_shape = (obj[_] for _ in ('indices', 'values', 'dense_shape'))
            if not tf.is_tensor(indices):
                indices = tf.convert_to_tensor(indices, dtype='int64')
            else:
                if not indices.dtype.is_integer:
                    raise TypeError
                indices = tf.cast(indices, 'int64')
            if not tf.is_tensor(dense_shape):
                dense_shape = tf.convert_to_tensor(dense_shape, dtype='int64')
            else:
                if not dense_shape.dtype.is_integer:
                    raise TypeError
                dense_shape = tf.cast(dense_shape, 'int64')
            if not tf.is_tensor(values):
                values = tf.convert_to_tensor(values)
            if not values.dtype.is_floating:
                raise TypeError
            with tf.control_dependencies([
                tf.Assert(tf.reduce_all((values <= 1.) & (values >= 0.)), ('',))
            ]):
                return cls(tf.sparse.reorder(tf.SparseTensor(
                    values=values, indices=indices, dense_shape=dense_shape
                )), default_value=obj.get(default_value, 0.))
        module = type(obj).__module__.split('.', 1)[0]
        if module == 'scipy':
            import scipy, numpy as np
            if not scipy.sparse.issparse(obj):
                raise TypeError
            obj = obj.tocoo()
            if not ((obj.data <= 1) & (obj.data >= 0)).all():
                raise ValueError
            return cls(
                values=tf.sparse.reorder(tf.SparseTensor(
                    values=tf.constant(obj.data),
                    indices=tf.constant(np.stack(obj.coords, axis=-1), dtype='int64'),
                    dense_shape=tf.constant(obj.shape, dtype='int64')
                ))
            )
        if module == 'pandas':
            import pandas as pd, numpy as np
            if not(
                (isinstance(obj, (pd.Series, pd.core.arrays.ExtensionArray)) and isinstance(obj.dtype, pd.SparseDtype))
            or  (isinstance(obj, pd.DataFrame) and obj.dtypes.apply(rpartial(isinstance, pd.SparseDtype)).all())
            ):
                raise TypeError
            if isinstance(obj, pd.Series):
                obj = obj.values
            if isinstance(obj, pd.core.arrays.ExtensionArray):
                fill_value = obj.fill_value
                if fill_value != 0 and fill_value != 1:
                    raise ValueError
            else:
                fill_value = obj.dtypes.apply(lambda _: _.fill_value)
                if not ((fill_value == 1).all() or (fill_value == 0).all()):
                    raise ValueError
                fill_value = fill_value.iloc[0]
            values = (
                obj.sp_values if isinstance(obj, pd.core.arrays.ExtensionArray) else
                np.concatenate([series.values.sp_values for _, series in obj.items()])
            )
            if not ((values <= 1) & (values >= 0)).all():
                raise ValueError
            indices = (
                np.expand_dims(obj.sp_index.indices, 1) if isinstance(obj, pd.core.arrays.ExtensionArray) else
                np.concatenate([
                    np.stack([series.values.sp_index.indices, np.full(len(series), i)], axis=1)
                    for i, (_, series) in enumerate(obj.items())
                ], axis=0)
            )
            return cls(
                values=tf.sparse.reorder(tf.SparseTensor(
                    values=tf.constant(values),
                    indices=tf.constant(indices, dtype='int64'),
                    dense_shape=tf.constant(obj.shape, dtype='int64')
                )),
                default_value=fill_value
            )
        raise TypeError
    @property
    def dense(self):
        return FuzzyTensor(values=tf.sparse.to_dense(self.values, default_value=self.default_value))
    def numpy(self):
        return self.dense.values.numpy()
    @property
    def T(self):
        return tf.transpose(self)
    def __getitem__(self, item):
        if not isinstance(item, tuple):
            item = item,
        values = self.values
        shape = tf.shape(values)
        item = [
            (I if I.step is None or isinstance(I.step, int) and I.step == 1 else tf.range(shape[i])[I]) 
            if isinstance(I, slice) else tf.convert_to_tensor(I) 
            for i, I in enumerate(item)
        ]
        scalar = [not isinstance(I, slice) and len(I.shape) == 0 for I in item]
        item = [I if isinstance(I, slice) else slice(I, I + 1) if s else I for s, I in zip(scalar, item)]
        slices = [I if isinstance(I, slice) else slice(None) for I in item]
        if not all(I == slice(None) for I in slices):
            slices += [slice(None)] * (len(values.shape) - len(slices))
            shape = tf.shape(values, 'int64')
            start, size = zip(*(_process_continuous_slice(I, shape[i]) for i, I in enumerate(slices)))
            values = tf.sparse.slice(values, start=list(start), size=list(size))
        for i, I in enumerate(item):
            if not isinstance(I, slice):
                if len(I.shape) == 1:
                    values = sparse_gather(values, I, axis=i)
                else:
                    raise ValueError
        scalar +=  [False] * (len(values.shape) - len(scalar))
        if any(scalar):
            reshape = tf.shape(values)
            reshape = [reshape[i] for i, s in enumerate(scalar) if not s]
            values = tf.sparse.reshape(values, reshape)
        return type(self)(values=values, default_value=self.default_value)
    def transitive_closure(
        self, /, source=None, target=None, tnorm='product', 
        dense=False, kernel=None, transform=('sigmoid', 'sigmoid'),
        depth=None, sample=None, max_dist=None, max_update_size=None, epsilon=1e-2, 
        batch_size=None, processes=...
    ):
        from .algorithm import transitive_closure
        if processes is ...:
            processes=current_ncpu()
        return transitive_closure(
            self, source=source, target=target, tnorm=tnorm, 
            dense=dense, kernel=kernel, transform=transform,
            depth=depth, sample=sample, max_dist=max_dist, max_update_size=max_update_size,
            epsilon=epsilon, batch_size=batch_size, processes=processes
        )
    @property
    def ragged(self):
        from .algorithm import _sparse_to_ragged_2d
        relation = self.values
        return _sparse_to_ragged_2d(relation.values, relation.indices, relation.dense_shape)

_fuzzy_register = {
    'tensor': FuzzyTensor,
    'sparse': SparseFuzzyTensor
}

@_as_decorator(AbstractFuzzyTensor, input=None)
def as_fuzzy_tensor(*args, cls=None, **kwargs):
    if cls is None and (len(args) > 1 or kwargs):
        raise ValueError
    if cls is None:
        x, = args
        if isinstance(x, AbstractFuzzyTensor):
            return x
        try:
            cls = next(
                _ for _ in _fuzzy_register.values() 
                if _._is_convert_type(x)
            )
        except StopIteration:
            raise TypeError from None
    elif isinstance(cls, str):
        if cls not in _fuzzy_register:
            raise NotImplementedError
        cls = _fuzzy_register[cls]
    if not isinstance(cls, type):
        raise TypeError
    if not issubclass(cls, AbstractFuzzyTensor):
        raise ValueError
    if len(args) == 1 and not kwargs:
        x, = args
        if isinstance(x, cls):
            return x
        return cls._as_logical_tensor(x)
    return cls(*args, **kwargs)

def convert_to_fuzzy(arg, cls=None):
    return as_fuzzy_tensor(arg, cls=cls)

