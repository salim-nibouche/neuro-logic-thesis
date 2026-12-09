
import numpy as np

def sci_round(x, ndigits=0):
    if np.isnan(x):
        return np.nan
    xlog = np.log10(abs(x))
    if np.isfinite(xlog):
        return round(x, -int(round(xlog))+ndigits)
    else:
        return x
def sci_ceil(x, ndigits=0):
    if np.isnan(x):
        return np.nan
    xlog = np.log10(abs(x))
    if np.isfinite(xlog):
        xlog_int = int(round(xlog))
        return round(np.ceil(x * 10.**(-xlog_int+ndigits))*10.**(xlog_int-ndigits), -xlog_int+ndigits)
    else:
        return x
def sci_floor(x, ndigits=0):
    if np.isnan(x):
        return np.nan
    xlog = np.log10(abs(x))
    if np.isfinite(xlog):
        xlog_int = int(round(xlog))
        return round(np.floor(x * 10.**(-xlog_int+ndigits))*10.**(xlog_int-ndigits), -xlog_int+ndigits)
    else:
        return x

def mod_floor(x, step, ndigits=10):
    x_ = x * 10**ndigits
    return np.round(x_ - x_%(step*10**ndigits)) / 10**ndigits

def mod_round(x, step, ndigits=10):
    return np.round(x / step)*step

def mod_ceil(x, step, ndigits=10):
    return -mod_floor(-x,step, ndigits)

def mod_hash(x, step, ndigits=10, lower_bound=None, upper_bound=None):
    step = round(step, ndigits)
    x_hash = np.array(x)
    x_is_num = len(x_hash.shape) == 0
    if x_is_num:
        x_hash = np.array([x_hash])
    x_is_finite = np.isfinite(x_hash)
    x_hash[x_is_finite] = mod_floor(x_hash[x_is_finite], step, ndigits)
    if lower_bound is not None and lower_bound != -np.infty:
        x_hash[x_hash < mod_floor(lower_bound, step, ndigits)] = -np.infty
    if upper_bound is not None and upper_bound != np.infty:
        x_hash[x_hash > mod_floor(upper_bound, step, ndigits)] = np.infty
    if x_is_num:
        x_hash = x_hash.dtype.type(x_hash)
    return x_hash

floor_hash = mod_hash

def round_hash(x, step, ndigits=10):
    step = round(step, ndigits)
    return np.round(np.round(x / step)*step, ndigits)

def base_representation(x, base, size=None):
    x = np.asarray(x)
    if size is None:
        xmax = np.max(x)
        if xmax <= 0:
            return np.zeros(x.shape+(1,), dtype=x.dtype)
        size = int(np.floor(np.log(xmax)/np.log(base)))+1
    arrays = []
    for _ in range(size):
        x, reminder = np.divmod(x, base)
        arrays.append(reminder)
    return np.stack(arrays, axis=-1)
