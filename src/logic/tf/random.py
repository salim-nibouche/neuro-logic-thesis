
import tensorflow as tf

from .abstract import LogicalScope, current_rng, current_ncpu
from .fuzzy import FuzzyTensor
from .tnorm import as_tnorm_tensor
from .config import ncpu

_tnorm_names = (
    'product', 'lukasiewicz', 'schweizer-sklar', 'hamacher', 
    'frank', 'yager', 'aczel-alsina', 'dombi', 'sugeno-weber'
)

def _random_fuzzy_set_process_args(
    shape, num_batches, scale, height_scale, max_shift, 
    tnorm_names, tnorm_u, tnorm_scale, dtype, processes
):
    shape = tf.TensorShape(shape)
    num_batches = int(num_batches)
    if not(-len(shape) <= num_batches < len(shape)):
        raise ValueError
    scale = tf.cast(scale, dtype)
    with tf.control_dependencies([tf.Assert(tf.rank(scale) == 0, ('',))]):
        height_scale = tf.cast(height_scale, dtype)
    with tf.control_dependencies([tf.Assert(tf.rank(height_scale) == 0, ('',))]):
        max_shift = tf.cast(max_shift, dtype)
    with tf.control_dependencies([tf.Assert((tf.rank(max_shift) == 1) & (tf.size(max_shift) == 2), ('',))]):
        tnorm_names = tf.cast(tnorm_names, tf.string)
    with tf.control_dependencies([tf.Assert((tf.rank(tnorm_names) == 1) & (tf.size(tnorm_names) > 0), ('',))]):
        tnorm_u = tf.cast(tnorm_u, dtype)
    with tf.control_dependencies([tf.Assert((tf.rank(tnorm_u) == 1) & (tf.size(tnorm_u) == 2), ('',))]):
        tnorm_scale = tf.cast(tnorm_scale, dtype)
    with tf.control_dependencies([tf.Assert(tf.rank(tnorm_scale) == 0, ('',))]):
        processes=current_ncpu() if processes is ... else int(processes)
    return (
        shape, num_batches, scale, height_scale, max_shift, 
        tnorm_names, tnorm_u, tnorm_scale, dtype, processes
    )

@tf.function(reduce_retracing=True)
def _random_fuzzy_set(
    rng, shape, num_batches, scale, height_scale, max_shift, 
    tnorm_names, tnorm_u, tnorm_scale, dtype, processes
):
    N, dim = tf.reduce_prod(shape[:num_batches]), tf.reduce_prod(shape[num_batches:])
    tnorm = as_tnorm_tensor(
        'additive', method=tf.gather(tnorm_names, rng.uniform([N], 0, tf.size(tnorm_names, out_type=tf.int32), dtype='int32')), dtype=dtype,
        u=rng.uniform([N, 1, 1], tnorm_u[0], tnorm_u[1], dtype=dtype), 
        scale=tf.math.exp(-tf.math.abs(rng.normal([N, 1], dtype=dtype) * tnorm_scale)),
        processes=processes
    )
    X = tnorm.ginv(tf.where(
        tf.math.is_finite(tnorm.bound), 
        rng.uniform([N, dim], dtype=dtype) ** tf.math.reciprocal(scale),
        tf.math.abs(rng.normal([N, dim], dtype=dtype) * scale)
    ))
    shift_0, shift_1 = rng.uniform([N, 1], 0, max_shift[0], dtype=dtype), rng.uniform([N, 1], 0, max_shift[1], dtype=dtype)
    height = tf.math.exp(- tf.math.abs(rng.normal([N, 1], dtype=dtype) * height_scale))
    X = tf.clip_by_value(X * (1 + shift_0 + shift_1) - shift_0, 0., 1.) * height
    X = tf.reshape(X, shape)
    return FuzzyTensor(values=X)

def random_fuzzy_set(
    shape, *, num_batches=-1, scale=1., height_scale=1., max_shift=(0.1, 0.1), 
    tnorm_names=_tnorm_names, tnorm_u=(-3, 3), tnorm_scale=1., dtype='float32', processes=...
):
    (
        shape, num_batches, scale, height_scale, max_shift, 
        tnorm_names, tnorm_u, tnorm_scale, dtype, processes
    ) = _random_fuzzy_set_process_args(
        shape, num_batches, scale, height_scale, max_shift, 
        tnorm_names, tnorm_u, tnorm_scale, dtype, processes
    )
    return _random_fuzzy_set(
        current_rng(), shape, num_batches, scale, height_scale, max_shift, 
        tnorm_names, tnorm_u, tnorm_scale, dtype, processes
    )

def random_fuzzy_set_generator(
    shape, *, num_batches=-1, scale=1., height_scale=1., max_shift=(0.1, 0.1), 
    tnorm_names=_tnorm_names, tnorm_u=(-3, 3), tnorm_scale=1.,
    rng=None, seed=None, dtype='float32', processes=...
):
    if rng is None and seed is None:
        raise ValueError
    (
        shape, num_batches, scale, height_scale, max_shift, 
        tnorm_names, tnorm_u, tnorm_scale, dtype, processes
    ) = _random_fuzzy_set_process_args(
        shape, num_batches, scale, height_scale, max_shift, 
        tnorm_names, tnorm_u, tnorm_scale, dtype, processes
    )
    scope = LogicalScope(**(dict(rng=rng) if rng is not None else dict(seed=seed)))
    while True:
        yield _random_fuzzy_set(
        scope.rng, shape, num_batches, scale, height_scale, max_shift, 
        tnorm_names, tnorm_u, tnorm_scale, dtype, processes
    )

def _random_tnorm_process_args(shape, names, u, scale, dtype, processes):
    shape = tf.TensorShape(shape)
    names = tf.cast(names, tf.string)
    with tf.control_dependencies([tf.Assert((tf.rank(names) == 1) & (tf.size(names) > 0), ('',))]):
        u = tf.cast(u, dtype)
    with tf.control_dependencies([tf.Assert((tf.rank(u) == 1) & (tf.size(u) == 2), ('',))]):
        scale = tf.cast(scale, dtype)
    with tf.control_dependencies([tf.Assert(tf.rank(scale) == 0, ('',))]):
        processes=current_ncpu() if processes is ... else int(processes)
    return shape, names, u, scale, dtype, processes

@tf.function(reduce_retracing=True)
def _random_tnorm(rng, shape, names, u, scale, dtype, processes):
    return as_tnorm_tensor(
        'additive', method=tf.gather(names, rng.uniform(shape, 0, tf.size(names, out_type=tf.int32), dtype='int32')), dtype=dtype,
        u=rng.uniform(shape, u[0], u[1], dtype=dtype), scale=tf.math.exp(- tf.math.abs(rng.normal(shape, dtype=dtype) * scale)),
        processes=processes
    )

def random_tnorm(shape, *, names=_tnorm_names, u=(-3, 3), scale=1., dtype='float32', processes=...):
    shape, names, u, scale, dtype, processes = _random_tnorm_process_args(shape, names, u, scale, dtype, processes)
    return _random_tnorm(current_rng(), shape, names, u, scale, dtype, processes)

def random_tnorm_generator(shape, *, names=_tnorm_names, u=(-3, 3), scale=1., rng=None, seed=None, dtype='float32', processes=...):
    if rng is None and seed is None:
        raise ValueError
    shape, names, u, scale, dtype, processes = _random_tnorm(shape, names, u, scale, dtype, processes)
    scope = LogicalScope(**(dict(rng=rng) if rng is not None else dict(seed=seed)))
    while True:
        yield _random_tnorm(scope.rng, shape, names, u, scale, dtype, processes)

