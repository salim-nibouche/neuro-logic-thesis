
import tensorflow as tf, numpy as np, math, typing

from functools import partial, wraps
from collections import defaultdict

from .config import ncpu
from .util import _as_decorator, _groupby, _groupby_nd, _numpy_repr, _field_repr, _process_axis
from .abstract import LogicalTensor, _register_scope, current_ncpu
from .fuzzy import convert_to_fuzzy, AbstractFuzzyTensor
from .api import _fuzzy_transform
from .tnorm import AdditiveTNormTensor, as_tnorm_tensor
from .restriction import as_restriction_tensor
from .operation import relu, safe_multiply

# Implementation in tensorflow of the kernels condidered in:
# https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.KernelDensity.html
@tf.function(reduce_retracing=True)
def _kernel(x, h, k):
    if not isinstance(k, str):
        raise TypeError
    if k == 'gaussian':
        return tf.math.exp(- x**2. / h**2. / 2.)
    elif k == 'tophat':
        return tf.cast(x < h, x.dtype)
    elif k == 'epanechnikov':
        return relu(1. - x**2. / h**2.)
    elif k == 'exponential':
        return tf.math.exp(- x / h)
    elif k == 'linear':
        return relu(1. - x / h)
    elif k == 'cosine':
        return tf.where(x < h, tf.math.cos(math.pi * x / h / 2.), tf.zeros_like(x))
    else:
        raise NotImplementedError

def kernel_density_1d(values, *, kernel='gaussian', bandwidth=1., discretize=3e-1):
    with tf.control_dependencies([
        tf.Assert(tf.size(tf.shape(values)) == 1, ('',))
    ]):
        if discretize is None:
            return tf.reduce_sum(
                _kernel(
                    tf.math.abs(
                        tf.expand_dims(values, 0) 
                    -   tf.expand_dims(values, 1)
                    ), bandwidth, kernel
                ), axis=1
            )
        hash_values = tf.cast(tf.math.round(values / discretize), 'int32')
        values, hash_values, inv, counts = _groupby(values, hash_values)
        values = tf.reduce_mean(values, axis=1)
        density = tf.reduce_sum(
            tf.cast(counts, values.dtype) * _kernel(
                tf.math.abs(
                    tf.expand_dims(values, 0) 
                -   tf.expand_dims(values, 1)
                ), 
                bandwidth, kernel
            ), axis=1
        )
        return tf.gather(density, inv[:, 0])

@tf.function(reduce_retracing=True)
def _compute_density(data, *, kernel='gaussian', bandwidth=1., discretize=None, adapt=None, adaptscale=None):
    array = kernel_density_1d(data, kernel=kernel, bandwidth=bandwidth, discretize=discretize)
    array = tf.math.reciprocal(array)
    if adaptscale is not None:
        if isinstance(adaptscale, str) and adaptscale == 'min':
            array /= tf.reduce_max(array, axis=axis, keepdims=True)
        elif isinstance(adaptscale, tuple) and isinstance(adaptscale[0], str) and adaptscale[0] == 'max':
            if len(adaptscale) != 2:
                raise ValueError
            array *= adaptscale[1] / tf.reduce_max(array, axis=axis, keepdims=True)
        else:
            array *= adaptscale
    if adapt is not None:
        if not isinstance(adapt, tuple):
            adapt = ('restrict', 'exp', adapt)
        if adapt[0] == 'restrict':
            if len(adapt) != 3:
                raise ValueError
            if adapt[1] == 'exp':
                array **= (1. - adapt[-1] * tf.math.exp(-data))
            elif adapt[1] == 'tanh':
                array **= (1. - adapt[-1] + adapt[-1] * tf.math.tanh(data))
            else:
                raise ValueError
        elif adapt[0] == 'exponential':
            if len(adapt) != 2:
                raise ValueError
            array *= tf.math.exp(- adapt[-1] * data)
        elif adapt[0] == 'monomial':
            if len(adapt) != 2:
                raise ValueError
            array *= (1. + data) ** -adapt[-1]
        else:
            raise NotImplementedError
    return array


@tf.function(reduce_retracing=True)
def _density_normalization(
    data, axis, kernel, bandwidth, discretize, transform, 
    groupby, groupweight, groupnormalize, adapt, adaptscale, processes
):
    n = tf.rank(data)
    axis = _process_axis(axis, n)
    perm = tf.concat([tf.range(axis), tf.range(axis + 1, n), [axis]], 0)
    data = tf.transpose(data, perm=perm)
    shape = tf.shape(data)
    batch_shape, feature_shape = shape[:-1], shape[-1]
    if groupby is not None:
        data = tf.reshape(data, [-1])
        groupby_hash = tf.tile(groupby, [tf.reduce_prod(batch_shape)])
        batch_hash = tf.unravel_index(indices=tf.range(tf.reduce_prod(shape)), dims=shape)[:-1]
        data_hash = tf.transpose(tf.concat([batch_hash, tf.expand_dims(groupby_hash, 0)], axis=0))
        hash_shape = tf.concat([batch_shape, tf.reduce_max(groupby, keepdims=True) + 1], 0)
        data, data_hash, inv, counts = _groupby_nd(data, data_hash, hash_shape)
        data_ = data
        data = transform.g(data_)
        density = tf.map_fn(
            fn=partial(
                _compute_density, kernel=kernel, bandwidth=bandwidth, 
                discretize=discretize, adapt=adapt, adaptscale=adaptscale
            ),
            elems=data, parallel_iterations=processes,
            fn_output_signature=tf.RaggedTensorSpec(
                shape=[None], dtype=data.dtype, 
                row_splits_dtype=data.row_splits.dtype
            )
        )
        if groupweight is not None:
            density = density * tf.expand_dims(tf.gather(groupweight, data_hash[:, -1]), 1)
        if groupnormalize is not None:
            size = tf.reduce_sum(data_ * density, axis=1, keepdims=True)
            density = density * tf.math.pow(tf.maximum(size, 1.), -groupnormalize)
        density = tf.gather_nd(density, inv)
    else:
        data = tf.reshape(data, [-1, feature_shape])
        data = transform.g(data)
        density = tf.map_fn(
            fn=partial(
                _compute_density, kernel=kernel, bandwidth=bandwidth, 
                discretize=discretize, adapt=adapt, adaptscale=adaptscale
            ),
            elems=data, parallel_iterations=processes
        )
    density = tf.reshape(density, shape)
    density = tf.transpose(density, perm=tf.math.invert_permutation(perm))
    return density

def density_normalization(
    data, *, axis=-1, kernel='gaussian', bandwidth=1., discretize=None, transform='soft_product', 
    groupby=None, groupweight=None, groupnormalize=None, adapt=None, adaptscale=None,
    ord=None, pow=None, epsilon=1e-5, processes=ncpu
):
    if not isinstance(data, tf.Tensor):
        data = tf.convert_to_tensor(data)
    axis = tf.cast(axis, 'int32')
    bandwidth = tf.cast(bandwidth, data.dtype)
    transform = as_tnorm_tensor(transform)
    if discretize is not None and not tf.is_tensor(discretize):
        discretize = tf.convert_to_tensor(discretize)
    if groupby is not None and not tf.is_tensor(groupby):
        groupby = tf.convert_to_tensor(groupby)
    if groupweight is not None and not tf.is_tensor(groupweight):
        groupweight = tf.convert_to_tensor(groupweight)
    if groupnormalize is not None and not tf.is_tensor(groupnormalize):
        groupnormalize = tf.convert_to_tensor(groupnormalize)
    adapt, adaptscale = tf.nest.map_structure(
        lambda _: _ if isinstance(_, (tf.Tensor, str, type(None))) else tf.convert_to_tensor(_), 
        (adapt, adaptscale)
    )
    density = _density_normalization(
        data, axis, kernel, bandwidth, discretize, transform, 
        groupby, groupweight, groupnormalize, adapt, adaptscale, processes
    )
    if pow is not None:
        density = tf.math.pow(density, pow)
    if isinstance(ord, (float, np.floating)) and ord == np.inf:
        density = density / (tf.reduce_max(density) + tf.cast(epsilon, density.dtype))
    elif ord is not None:
        density = density / (tf.norm(density, ord=ord, axis=-1, keepdims=True) + tf.cast(epsilon, density.dtype))
    return density

@tf.function(reduce_retracing=True)
def density_normalization_1d(
    data, *, axis=-1, kernel='gaussian', bandwidth=1., discretize=None, transform='soft_product', 
    groupby=None, groupweight=None, groupnormalize=None, adapt=None, adaptscale=None,
    ord=None, pow=None, epsilon=1e-5, processes=ncpu
):
    with tf.control_dependencies([
        tf.Assert((tf.rank(data) == -1) & ((axis == 0) | (axis == -1)), ('',))
    ]):
        values, indices = (data.values, data.indices) if isinstance(data, tf.SparseTensor) else (data, None)
        if groupby is not None:
            if indices is not None:
                groupby = tf.gather(groupby, indices[:, 0])
            values, data_hash, inv, counts = _groupby(values, groupby)
            values_ = values
            values = as_tnorm_tensor(transform).g(values_)
            density = tf.map_fn(
                fn=partial(
                    _compute_density, kernel=kernel, bandwidth=bandwidth, 
                    discretize=discretize, adapt=adapt, adaptscale=adaptscale
                ), 
                elems=values, parallel_iterations=processes,
                fn_output_signature=tf.RaggedTensorSpec(
                    shape=[None], dtype=values.dtype, 
                    row_splits_dtype=values.row_splits.dtype
                )
            )
            if groupweight is not None:
                density = density * tf.expand_dims(tf.gather(groupweight, data_hash), 1)
            if groupnormalize is not None:
                size = tf.reduce_sum(values_ * density, axis=1, keepdims=True)
                density = density * tf.math.pow(tf.maximum(size, 1.), -groupnormalize)
            density = tf.gather_nd(density, inv)
        else:
            values = as_tnorm_tensor(transform).g(values)
            density = _compute_density(values, kernel=kernel, bandwidth=bandwidth, 
                discretize=discretize, adapt=adapt, adaptscale=adaptscale
            )
        if pow is not None:
            density = tf.math.pow(density, pow)
        if ord is not None:
            density = density / (tf.norm(density, ord=ord, axis=-1, keepdims=True) + epsilon)
        if indices is not None:
            density = tf.SparseTensor(values=density, indices=indices, dense_shape=tf.shape(data, 'int64'))
        return density

@tf.function(reduce_retracing=True)
def density_normalization_v2(
    data, *, axis=-1, kernel='gaussian', bandwidth=1., discretize=None, transform='soft_product', 
    groupby=None, groupweight=None, groupnormalize=None, adapt=None, adaptscale=None,
    ord=None, pow=None, epsilon=1e-5, processes=ncpu
):
    tf_ = tf.sparse if isinstance(data, tf.SparseTensor) else tf
    n = tf.rank(data)
    axis = _process_axis(axis, n)
    perm = tf.concat([tf.range(axis), tf.range(axis + 1, n), [axis]], 0)
    if axis != n - 1:
        data = tf_.transpose(data, perm=perm)
    else:
        data = data
    shape = tf.shape(data)
    batch_shape, feature_shape = shape[:-1], shape[-1]
    data = tf_.reshape(data, [-1, feature_shape])
    density = tf.map_fn(
        fn=partial(
            density_normalization_1d, 
            kernel=kernel, bandwidth=bandwidth, discretize=discretize, transform=transform, 
            groupby=groupby, groupweight=groupweight, groupnormalize=groupnormalize, 
            adapt=adapt, adaptscale=adaptscale, ord=ord, pow=pow, epsilon=epsilon
        ),
        elems=data, parallel_iterations=processes
    )
    density = tf_.reshape(density, shape)
    if axis != n - 1:
        density = tf_.transpose(density, perm=tf.math.invert_permutation(perm))
    else:
        density = density
    return density

class Normalization(LogicalTensor):
    @classmethod
    def _as_logical_tensor(cls, obj):
        return as_normalization_tensor(obj)
    def __call__(self, chi, /, *, axis=-1, restriction=None):
        cls = type(self)
        item = self.compute(chi, axis=axis)
        assert isinstance(item, cls.Item)
        return item if restriction is None else item.apply(restriction, chi)
    def compute(self, chi, /, *, axis=-1):
        raise NotImplementedError
    class Item(LogicalTensor, tf.experimental.BatchableExtensionType):
        def apply(self, restriction, chi):
            raise NotImplementedError
        def gather(self, indices):
            raise NotImplementedError
        def __getitem__(self, item):
            return self.gather(item)
        @property
        def shape(self):
            return tf.constant([], dtype='int32')
        @property
        def dtype(self):
            return None

@tf.experimental.dispatch_for_api(tf.shape)
def _fuzzy_tensor_shape_api_handler(input: Normalization.Item, out_type=None):
    return tf.cast(input.shape, out_type) if out_type is not None else input.shape

@tf.experimental.dispatch_for_api(tf.size)
def _fuzzy_tensor_size_api_handler(input: Normalization.Item, out_type=None):
    return tf.reduce_prod(tf.cast(input.shape, out_type) if out_type is not None else input.shape)

@tf.experimental.dispatch_for_api(tf.rank)
def _fuzzy_tensor_rank_api_handler(input: Normalization.Item):
    return tf.size(input.shape)

class IdentityNormalization(Normalization):
    def __repr__(self):
        return "IdentityNormalization()"
    class Item(Normalization.Item):
        def apply(self, restriction, chi):
            return convert_to_fuzzy(chi)
        def gather(self, indices):
            return self
    def compute(self, chi, /, *, axis=-1):
        return type(self).Item()

class ConstantNormalization(Normalization):
    values: AbstractFuzzyTensor
    def __repr__(self):
        return "ConstantNormalization()"
    def __init__(self, values):
        self.values = convert_to_fuzzy(values)
    class Item(Normalization.Item):
        values: AbstractFuzzyTensor
        def apply(self, restriction, chi):
            return self.values
        @property
        def shape(self):
            return tf.shape(self.values)
        @property
        def dtype(self):
            return self.values.dtype
        def gather(self, indices):
            return type(self)(values=tf.gather(self.values, indices) if not isinstance(indices, slice) else self.values[indices])
    def compute(self, chi, /, *, axis=-1):
        return type(self).Item(self.values)

class PowerNormalization(Normalization):
    p: tf.Tensor = 1.
    tnorm: AdditiveTNormTensor = 'product'
    def __repr__(self):
        return "PowerNormalization(p=%s, tnorm=%s)" % (_field_repr(self.p), _field_repr(self.tnorm))
    def __init__(self, p=1., tnorm='product'):
        self.p = p
        self.tnorm = tnorm
    class Item(Normalization.Item):
        p: tf.Tensor
        tnorm: AdditiveTNormTensor
        def apply(self, restriction, chi):
            return convert_to_fuzzy(self.tnorm.ginv(safe_multiply(self.tnorm.g(chi), relu(self.p))))
        def gather(self, indices):
            return self
        @property
        def dtype(self):
            return self.p.dtype
    def compute(self, chi, /, *, axis=-1):
        return type(self).Item(self.p, self.tnorm)

class ScalingNormalization(Normalization):
    tnorm: AdditiveTNormTensor = 'linear'
    def __repr__(self):
        return "ScalingNormalization(tnorm=%s)" % _field_repr(self.tnorm)
    def __init__(self, tnorm='linear'):
        tnorm = as_tnorm_tensor(tnorm)
        with tf.control_dependencies([tf.Assert(tf.reduce_all(tf.math.is_finite(tnorm.bound)), ('',))]):
            self.tnorm = tf.identity(tnorm)
    class Item(Normalization.Item):
        tnorm: AdditiveTNormTensor
        def apply(self, restriction, chi):
            return convert_to_fuzzy(self.tnorm.g_(chi) / self.tnorm.bound)
        def gather(self, indices):
            return self
        @property
        def dtype(self):
            return self.tnorm.dtype
    def compute(self, chi, /, *, axis=-1):
        return type(self).Item(self.tnorm)

class DensityNormalization(Normalization):
    kernel: str
    bandwidth: tf.Tensor
    discretize: typing.Union[tf.Tensor, None]
    transform: AdditiveTNormTensor
    adapt: typing.Union[None, tf.Tensor, tuple[str, tf.Tensor], tuple[str, str, tf.Tensor]]
    adaptscale: typing.Union[tf.Tensor, str, tuple[str, tf.Tensor], None]
    groupby: typing.Union[tf.Tensor, None]
    groupweight: typing.Union[tf.Tensor, None]
    groupnormalize: typing.Union[tf.Tensor, None]
    pow: typing.Union[tf.Tensor, None]
    processes: typing.Union[int, None]
    def __repr__(self):
        return """%s(
    kernel=%s,
    bandwidth=%s,
    discretize=%s,
    transform=%s,
    adapt=%s,
    adaptscale=%s,
    groupby=%s,
    groupweight=%s,
    groupnormalize=%s,
    pow=%s,
    processes=%s
)""" % ((type(self).__name__,) + tuple(
            _field_repr(field).replace('\n', '\n    ')
            for field in (
            self.kernel, self.bandwidth, self.discretize, self.transform, self.adapt, self.adaptscale, 
            self.groupby, self.groupweight, self.groupnormalize, self.pow, self.processes
        )))
    class Item(Normalization.Item):
        density: typing.Union[tf.SparseTensor, tf.Tensor, tf.RaggedTensor]
        def apply(self, restriction, chi):
            restriction = as_restriction_tensor(restriction)
            return restriction.multiply(chi, self.density)
        @property
        def shape(self):
            return tf.shape(self.density)
        @property
        def dtype(self):
            return self.density.dtype
        def gather(self, indices):
            return type(self)(density=tf.gather(self.density, indices) if not isinstance(indices, slice) else self.density[indices])
    def __init__(
        self, /, *, kernel='gaussian', bandwidth=1., discretize=None, discretize_ratio=None, transform='soft_product', 
        groupby=None, groupweight=None, groupnormalize=None, adapt=None, adaptscale=None, pow=None, processes=...
    ):
        if processes is ...:
            processes = None
        if discretize is not None and discretize_ratio is not None:
            raise ValueError
        if discretize_ratio is not None:
            discretize = bandwidth * discretize_ratio
        self.kernel, self.bandwidth, self.discretize = kernel, bandwidth, discretize
        self.transform = transform
        self.groupby, self.groupweight, self.groupnormalize = groupby, groupweight, groupnormalize
        self.adapt, self.adaptscale, self.processes = adapt, adaptscale, processes
        self.pow = pow
    @_fuzzy_transform(method=True, sparse=..., sparse_assert=lambda chi: chi.default_value == 0., compile=False)
    def _compute(self, chi, /, *, axis=-1):
        if not isinstance(chi, (tf.SparseTensor, tf.Tensor, tf.RaggedTensor)):
            raise TypeError
        processes = int(self.processes) if self.processes is not None else current_ncpu()
        axis = tf.cast(axis, 'int32')
        kwargs = dict(
            axis=axis, kernel=self.kernel, bandwidth=self.bandwidth, discretize=self.discretize, transform=self.transform, 
            groupby=self.groupby, groupweight=self.groupweight, groupnormalize=self.groupnormalize, 
            adapt=self.adapt, adaptscale=self.adaptscale, processes=processes, ord=np.inf, pow=self.pow
        )
        fun = (
            density_normalization_v2 if isinstance(chi, tf.SparseTensor) 
            else density_normalization
        )
        return fun(chi, **kwargs)
    def compute(self, chi, /, *, axis=-1):
        return type(self).Item(self._compute(chi, axis=-1).values)

_normalization_register = {
    'identity': IdentityNormalization,
    None: IdentityNormalization,
    'constant': ConstantNormalization,
    'density': DensityNormalization,
    'power': PowerNormalization,
    'scaling': ScalingNormalization,
}

@_as_decorator(Normalization, input=(str, type(None), type))
def as_normalization_tensor(name=None, **kwargs):
    if isinstance(name, str) or name is None:
        if name not in _normalization_register:
            raise NotImplementedError
        name = _normalization_register[name]
    if not isinstance(name, type):
        raise TypeError
    if not issubclass(name, Normalization):
        raise ValueError
    return name(**kwargs)




