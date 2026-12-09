
import tensorflow as tf

def _is_possibly_non_null(val):
    return val is not None and (tf.is_tensor(val) or val > 0)

def _cond(cond, true, false):
    if tf.is_tensor(cond):
        return tf.cond(cond, true, false)
    else:
        return true() if cond else false()
