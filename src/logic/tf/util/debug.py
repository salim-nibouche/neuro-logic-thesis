
import tensorflow as tf, inspect
from functools import wraps

def _compact_repr(x):
    return tf.nest.map_structure(lambda _: '<%s, %s, %s>' % (_.__class__.__name__, tuple(_.shape), _.dtype.name) if hasattr(_, 'shape') else _, x)

def _print(*keys, **kwargs):
    if tf.executing_eagerly():
        frame = inspect.currentframe()
        try:
            dic = frame.f_back.f_locals
        finally:
            del frame
        process = (lambda _: _) if not kwargs.pop('_compact', False) else _compact_repr
        for key in keys:
            if key == '-':
                print('-' * 50)
            else:
                print(key, '=', process(dic[key]))
            print()
        for key, val in kwargs.items():
            print(key, '=', process(val))
            print()

def _print_wraps(*a, _if_fail=False, **kws):
    def decorator(fun):
        signature = inspect.signature(fun)
        @wraps(fun)
        def fun_(*args, **kwargs):
            if not tf.executing_eagerly():
                return fun(*args, **kwargs)
            bound = signature.bind(*args, **kwargs)
            args, kwargs = bound.args, bound.kwargs
            fail = False
            try:
                result = fun(*args, **kwargs)
            except Exception as e:
                result = type(e)
                fail = True
                raise
            finally:
                if not _if_fail or fail:
                    _print('-', **kws, _function=fun, **bound.arguments, _output=result)
            return result
        return fun_
    return decorator(*a) if a else decorator

def _tf_trace(**kws):
    process = (lambda _: _) if not kws.pop('_compact', False) else _compact_repr
    def decorator(fun):
        def fun_(*args, **kwargs):
            print('_function =', fun)
            for key, val in kws.items():
                print(key, '=', process(val))
                print()
            return fun(*args, **kwargs)
        return fun_
    return decorator

class tf_timeit:
    def __init__(self, f, *args, _n=None, _r=None, _t=10/3, **kwargs):
        import numpy as np
        from time import perf_counter
        n, r, t = _n, _r, _t
        if not(
            isinstance(n, (int, np.integer, type(None))) 
        and isinstance(r, (int, np.integer, type(None)))
        and isinstance(t, ((int, float, np.number)))
        and callable(f)
        ):
            raise TypeError
        if (
            (n is not None and n <= 0) 
        or  (r is not None and r <= 0)
        or  (t <= 0)
        ):
            raise ValueError
        f = tf.function(f)
        f(*args, **kwargs)
        times = []
        if n is None:
            start = perf_counter()
            f(*args, **kwargs)
            t0 = perf_counter() - start
            if r is None:
                r = 1 if t0 >= t / 7 else 7
            n = 10 ** round(max(np.log10(t / (r + 1) / t0), 0))
            if n == 1:
                times.append(t0)
        elif r is None:
            r = 7
        if n <= 3:
            def f_(*a, **k):
                for _ in range(n):
                    f(*a, **k)
        else:
            @tf.function
            def f_(*a, **k):
                z = f(*a, **k)
                for _ in tf.range(n - 1):
                    z = f(*a, **k)
                return z
            f_(*args, **kwargs)
        for _ in range(r - len(times)):
            start = perf_counter()
            f_(*args, **kwargs)
            times.append(perf_counter() - start)
        times = np.array(times) / n
        self.n, self.r, self.t = n, r, t
        self.values, self.mean, self.std = times, times.mean(), times.std()
    @staticmethod
    def format_time(t):
        if t >= 60:
            t = t // 60
            return '%.2f min' % t
        if t >= 1:
            return '%.2f s' % t
        if t >= 1e-3:
            t = t // 1e-3
            return '%.2f ms' % t
        if t >= 1e-6:
            t = t // 1e-6
            return '%.2f μs' % t
        t = t // 1e-9
        return '%.2f ns' % t
    def __repr__(self):
        cls = type(self)
        return 'tf_timeit(r=%d, n=%d, t=%s ± %s)' % (
            self.r, self.n, cls.format_time(self.mean), cls.format_time(self.std)
        )
    def __str__(self):
        cls = type(self)
        return '%s ± %s per loop (mean ± std. dev. of %d runs, %d loops each)' % (
            cls.format_time(self.mean), cls.format_time(self.std), self.r, self.n
        )
    def _repr_html_(self):
        return '<div> %s </div>' % str(self)


def generate_feature_sample(dim, shape, dtype='int32'):
    import numpy as np
    values = np.random.randint(dim, size=shape)
    dtype = tf.dtypes.as_dtype(dtype)
    if dtype.is_integer:
        return tf.constant(values, dtype=dtype)
    if dtype.is_floating:
        return tf.gather(tf.random.uniform([dim], dtype=dtype), tf.constant(values))
    if dtype == tf.string:
        return tf.constant(np.vectorize(lambda x: chr(x + ord('A')), otypes=[str])(values))
    if dtype == tf.bool:
        return tf.constant(values % 2 == 1)
