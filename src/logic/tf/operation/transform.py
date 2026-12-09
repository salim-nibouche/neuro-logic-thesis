
import tensorflow as tf, numpy as np
from functools import partial
from .util import identity, _fetch_floating_dtype

from .globals import _fill_nan, _clip, _noise

def _process_clip_params(clip, fill, noise, dtype):
    fill = tf.cast(fill, dtype)
    tf.Assert(tf.rank(fill) == 0, ('',))
    noise = tf.cast(noise, dtype)
    tf.Assert(tf.rank(noise) == 0, ('',))
    clip = tf.cast(clip, dtype)
    clip_rank = tf.rank(clip)
    tf.Assert(clip_rank == 0, ('',))
    tf.Assert(clip > 0., ('',))
    clip = tf.stack([-clip, clip])
    return clip, fill, noise

def _fill_na_(grad, fill):
    nan = tf.math.is_nan(grad)
    return tf.cond(tf.reduce_any(nan), lambda: tf.where(nan, tf.random.uniform(tf.shape(grad), -fill, fill, dtype=grad.dtype), grad), lambda: grad)

@tf.function(reduce_retracing=True)
def _clip_gradient(grad, fill_nan=_fill_nan, clip=_clip, noise=_noise):
    grad = tf.cond(tf.math.is_nan(fill_nan), lambda: grad, lambda: _fill_na_(grad, fill_nan))
    grad = tf.cond((clip[0] == -float('inf')) & (clip[1] == float('inf')), lambda: grad, lambda: tf.clip_by_value(grad, clip[0], clip[1]))
    grad = tf.cond(noise == 0., lambda: grad, lambda: grad + tf.random.uniform(tf.shape(grad), -noise, noise, dtype=grad.dtype))
    return grad

@tf.function(reduce_retracing=True)
def clip_gradient(grad, fill_nan=_fill_nan, clip=_clip, noise=_noise):
    dtype = _fetch_floating_dtype(grad, 'float32')
    clip, fill_nan, noise = _process_clip_params(clip, fill_nan, noise, dtype)
    return tf.nest.map_structure(lambda g: _clip_gradient(g, fill_nan=fill_nan, clip=clip, noise=noise) if tf.is_tensor(g) and g.dtype.is_floating else g, grad)

def _process_transform(item):
    if callable(item):
        return partial(item)
    if item is None:
        return partial(identity)
    if isinstance(item, str):
        item = (item,)
    if isinstance(item, tuple):
        if not item:
            return partial(identity)
        if item[0] == 'clip':
            return partial(clip_gradient, *item[1:])
    raise NotImplementedError
