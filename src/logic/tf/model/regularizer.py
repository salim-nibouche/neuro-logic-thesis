
import tensorflow as tf, re
from tensorflow import keras
from typing import Union

from ..util import _as_decorator, partial, _numpy_repr
from ..operation import relu, clip
from ..abstract import LogicalTensor
from ..tnorm import as_tnorm_tensor, AdditiveTNormTensor

def _process_parameter(p, dtype=None):
    if isinstance(p, str):
        p = p.replace('_', '.')
    if not tf.is_tensor(p):
        p = tf.convert_to_tensor(p)
    if p.dtype == 'string':
        p = tf.strings.to_number(p)
    if dtype is not None:
        p = tf.cast(p, dtype)
    return p

class Regularizer(keras.regularizers.Regularizer, LogicalTensor):
    def __add__(self, other):
        if not all(obj is None or isinstance(obj, Regularizer) for obj in (self, other)):
            raise TypeError
        if self is None:
            return other
        if other is None:
            return self
        regularizers = []
        weight = []
        for obj in (self, other):
            if isinstance(obj, WeightedRegularizer):
                regularizers.extend(obj.regularizers)
                weight.append(obj.weight if obj.weight is not None else len(obj.regularizers))
            else:
                regularizers.append(obj)
                weight.append(1)
        weight = (
            None if all(isinstance(_, int) for _ in weight) 
            else tf.concat([tf.ones([_]) if isinstance(_, int) else tf.cast(_, 'float32') for _ in weight], 0)
        )
        return WeightedRegularizer(regularizers=regularizers, weight=weight)
    __radd__ = __add__
    def __mul__(self, other):
        if not isinstance(self, Regularizer):
            raise TypeError
        if not tf.is_tensor(other):
            other = tf.convert_to_tensor(other)
        if not other.dtype.is_floating:
            raise TypeError
        if isinstance(self, WeightedRegularizer):
            return WeightedRegularizer(
                regularizers=self.regularizers,
                weight=other if self.weight is None else self.weight * tf.cast(other, self.weight.dtype)
            )
        return WeightedRegularizer(regularizers=self, weight=other)
    __rmul__ = __mul__
    @classmethod
    def _as_logical_tensor(cls, obj):
        if obj is None:
            obj = 'zeros'
        return get_regularizer(obj)
    @classmethod
    def pattern(cls):
        return '(?P<class>%s)' % '|'.join(name for name, _ in _regualizer_register.items() if _ is cls)
    @classmethod
    def cast_kwargs(cls, /):
        return dict()
    @staticmethod
    def parse(string, /):
        cache = set()
        for cls in _regualizer_register.values():
            if cls in cache:
                continue
            cache.add(cls)
            match = re.match('^' + cls.pattern() + '$', string)
            if match:
                break
        else:
            raise ValueError
        match = {key: val for key, val in match.groupdict(default=...).items() if val is not ...}
        if cls is not _regualizer_register[match.pop('class')]:
            raise RuntimeError
        return cls(**cls.cast_kwargs(**match))
    def __getitem__(self, item):
        scalar = False
        if not isinstance(item, (tuple, list, set, frozenset)):
            item = item,
            scalar = True
        item = [_regualizer_register[_] if isinstance(_, str) else _ for _ in item]
        if not all(isinstance(_, type) and issubclass(_, Regularizer) for _ in item):
            raise TypeError
        item = frozenset(item)
        if any(isinstance(self, _) for _ in item):
            return self
        if isinstance(self, WeightedRegularizer):
            regularizers = [reg[item] for reg in self.regularizers]
            mask = [reg is not None for reg in regularizers]
            if not any(mask):
                return None
            regularizers = [reg for reg in regularizers if reg is not None]
            weight = None if self.weight is None else tf.boolean_mask(self.weight, mask)
            if len(regularizers) == 1 and scalar:
                return regularizers[0]
            return WeightedRegularizer(regularizers=regularizers, weight=weight)
        return None

class Zeros(Regularizer):
    def __call__(self, x, /):
        return tf.constant(0., dtype=x.dtype)
    def get_config(self):
        return {}

class L1(Regularizer):
    axis: Union[None, int] = None
    def __call__(self, x, /):
        return tf.reduce_mean(tf.abs(x), axis=self.axis)
    def get_config(self):
        return dict(axis=self.axis)
    @classmethod
    def pattern(cls):
        return super().pattern() + r'(?:_axis_(?P<axis>\d+))?'
    @classmethod
    def cast_kwargs(cls, /, *, axis=None):
        return dict(axis=int(axis) if axis is not None else None)

class L2(Regularizer):
    axis: Union[None, int] = None
    def __call__(self, x, /):
        return tf.reduce_mean(tf.square(x), axis=self.axis)
    def get_config(self):
        return dict(axis=self.axis)
    @classmethod
    def pattern(cls):
        return super().pattern() + r'(?:_axis_(?P<axis>\d+))?'
    @classmethod
    def cast_kwargs(cls, /, *, axis=None):
        return dict(axis=int(axis) if axis is not None else None)

class Linf(Regularizer):
    axis: Union[None, int] = None
    def __call__(self, x, /):
        return tf.reduce_max(tf.abs(x), axis=self.axis)
    def get_config(self):
        return dict(axis=self.axis)
    @classmethod
    def pattern(cls):
        return super().pattern() + r'(?:_axis_(?P<axis>\d+))?'
    @classmethod
    def cast_kwargs(cls, /, *, axis=None):
        return dict(axis=int(axis) if axis is not None else None)

class Lp(Regularizer):
    p: tf.Tensor
    axis: Union[None, int] = None
    @tf.function(reduce_retracing=True)
    def __call__(self, x, /):
        p = tf.cast(self.p, x.dtype)
        x = tf.abs(x)
        if p == float('inf'):
            return tf.reduce_max(x, axis=self.axis)
        else:
            return tf.reduce_mean(tf.math.pow(x, p), axis=self.axis)
    def get_config(self):
        return dict(p=self.p, axis=self.axis)
    @classmethod
    def pattern(cls):
        return r'(?P<class>[Ll])(?:_?|p_)(?P<p>\d+(?:_\d+)?|inf)(?:_axis_(?P<axis>\d+))?'
    @classmethod
    def cast_kwargs(cls, /, *, p, axis=None):
        return dict(p=_process_parameter(p, 'float32'), axis=int(axis) if axis is not None else None)

class Range(Regularizer):
    method: str = ''
    min: tf.Tensor = 0.
    max: tf.Tensor = 1.
    p: tf.Tensor = 1.
    axis: Union[None, int] = None
    tnorm: AdditiveTNormTensor = 'soft_product'
    @tf.function(reduce_retracing=True)
    def _norm(p, axis, x):
        x = tf.abs(x)
        if p == float('inf'):
            return tf.reduce_max(x, axis=axis)
        else:
            return tf.math.pow(tf.reduce_mean(tf.math.pow(x, p), axis=axis), tf.math.reciprocal(p))
    @tf.function(reduce_retracing=True)
    def __call__(self, x, /):
        min, max = (tf.cast(_, x.dtype) for _ in (self.min, self.max))
        p = tf.cast(self.p, x.dtype)
        norm = partial(type(self)._norm, p, self.axis)
        with tf.control_dependencies([tf.Assert(
            (min < max) & tf.math.is_finite(min) & tf.math.is_finite(max), 
        ('',))]):
            x = clip((x - min) / (max - min))
        if self.method == 'upper':
            return tf.reduce_mean(self.tnorm.g(norm(x)))
        if self.method == 'lower':
            return tf.reduce_mean(self.tnorm.g(norm(1. - x)))
        if self.method == '':
            if p == 1.:
                delta = tf.math.reduce_mean(tf.math.abs(x - 0.5), axis=self.axis)
            elif p == float('inf'):
                delta = tf.math.reduce_max(x, axis=self.axis) - tf.math.reduce_min(x, axis=self.axis)
            else:
                delta = norm(x) + norm(1. - x) - 1.
            delta = - delta if p < 1. else delta
            return self.tnorm.g(delta)
        raise ValueError
    def get_config(self):
        return dict(method=self.method, min=self.min, max=self.max, p=self.p, axis=self.axis, tnorm=self.tnorm)
    @classmethod
    def pattern(cls):
        return (
            super().pattern() 
        +   r'(?:_(?P<method>upper|lower))?'
            r'(?:_min_(?P<min>\d+(?:_\d+)?))?'
            r'(?:_max_(?P<max>\d+(?:_\d+)?))?'
            r'(?:_[lL]_?(?P<p>\d+(?:_\d+)?|inf))?'
            r'(?:_axis_(?P<axis>\d+))?'
            r'(?:_tnorm_(?P<tnorm>\w+?))?'
            r'(?:_[uU]_?(?P<u>\d+(?:_\d+)?))?'
            r'(?:_[sS]_?(?P<scale>\d+(?:_\d+)?))?'
        )
    @classmethod
    def cast_kwargs(cls, /, *, method='', min=0., max=1., p=1., axis=None, tnorm='soft_product', u=None, scale=None):
        if u is not None: u = _process_parameter(u, 'float32')
        if scale is not None: scale = _process_parameter(scale, 'float32')
        return dict(
            method=method,
            min=_process_parameter(min, 'float32'),
            max=_process_parameter(max, 'float32'),
            p=_process_parameter(p, 'float32'), axis=int(axis) if axis is not None else None, 
            tnorm=as_tnorm_tensor(tnorm, u=u, scale=scale)
        )

class Diversity(Regularizer):
    p: tf.Tensor = 1.
    @tf.function(reduce_retracing=True)
    def __call__(self, x, /):
        p = tf.cast(self.p, x.dtype)
        x = tf.math.abs(tf.linalg.matmul(x, x, transpose_a=True))
        shape = tf.shape(x)
        i, j = tf.meshgrid(tf.range(shape[0]), tf.range(shape[0]), indexing='ij')
        x = tf.where(i < j, x, tf.zeros_like(x))
        if p == float('inf'):
            return tf.reduce_max(x)
        else:
            x = tf.math.pow(x, p)
            return tf.reduce_sum(x) / tf.cast(shape[0] * (shape[0] + 1) / 2, x.dtype)
    def get_config(self):
        return dict(p=self.p)
    @classmethod
    def pattern(cls):
        return super().pattern() + r'_[lL]_?(?P<p>\d+(?:_\d+)?|inf)'
    @classmethod
    def cast_kwargs(cls, /, *, p=1.):
        return dict(p=_process_parameter(p, 'float32'))

class Entropy(Regularizer):
    p: tf.Tensor = 1.
    axis: int = 0
    probabilize: bool = True
    tnorm: AdditiveTNormTensor = 'soft_product'
    @tf.function(reduce_retracing=True)
    def __call__(self, x, /):
        p = tf.cast(self.p, x.dtype)
        prob = tf.math.xdivy(x, tf.reduce_sum(x, axis=0, keepdims=True)) if self.probabilize else x
        x = tf.reduce_sum(self.tnorm.g(prob) * x, axis=self.axis)
        if p == float('inf'):
            return tf.reduce_max(x)
        else:
            x = tf.math.pow(x, p)
            return tf.reduce_mean(x)
    def get_config(self):
        return dict(p=self.p, tnorm=self.tnorm, axis=self.axis, probabilize=self.probabilize)
    @classmethod
    def pattern(cls):
        return (
            super().pattern() 
        +   r'_[lL]_?(?P<p>\d+(?:_\d+)?|inf)'
            r'(?:_axis_(?P<axis>\d+))?'
            r'(?:_prob_(?P<probabilize>true|false|True|False))?'
            r'(?:_tnorm_(?P<tnorm>\w+?))?'
            r'(?:_[uU]_?(?P<u>\d+(?:_\d+)?))?'
            r'(?:_[sS]_?(?P<scale>\d+(?:_\d+)?))?'
        )
    @classmethod
    def cast_kwargs(cls, /, *, p=1., axis=0, probabilize=True, tnorm='soft_product', u=None, scale=None):
        if u is not None: u = _process_parameter(u, 'float32')
        if scale is not None: scale = _process_parameter(scale, 'float32')
        return dict(p=_process_parameter(p, 'float32'), axis=int(axis), tnorm=as_tnorm_tensor(tnorm, u=u, scale=scale))

class Crossentropy(Regularizer):
    p: tf.Tensor = 1.
    probabilize: bool = True
    tnorm: AdditiveTNormTensor = 'soft_product'
    @tf.function(reduce_retracing=True)
    def __call__(self, x, /):
        p = tf.cast(self.p, x.dtype)
        if self.probabilize:
            measure = tf.reduce_sum(x, axis=0, keepdims=True)
            x = tf.math.xdivy(x, measure)
        loss = self.tnorm.loss_negation(tf.linalg.matmul(x, self.tnorm.g(x), transpose_a=True))
        shape = tf.shape(loss)
        i, j = tf.meshgrid(tf.range(shape[0]), tf.range(shape[0]), indexing='ij')
        loss = tf.where(i != j, loss, tf.zeros_like(loss))
        if self.probabilize:
            loss = loss * tf.squeeze(measure)
        if p == float('inf'):
            return tf.reduce_max(loss)
        else:
            loss = tf.math.pow(loss, p)
            return tf.reduce_sum(loss) / tf.cast(shape[0] * (shape[0] - 1), loss.dtype)
    def get_config(self):
        return dict(p=self.p, tnorm=self.tnorm, probabilize=self.probabilize)
    @classmethod
    def pattern(cls):
        return (
            super().pattern() 
        +   r'_[lL]_?(?P<p>\d+(?:_\d+)?|inf)'
            r'(?:_prob_(?P<probabilize>true|false|True|False))?'
            r'(?:_tnorm_(?P<tnorm>\w+?))?'
            r'(?:_[uU]_?(?P<u>\d+(?:_\d+)?))?'
            r'(?:_[sS]_?(?P<scale>\d+(?:_\d+)?))?'
        )
    @classmethod
    def cast_kwargs(cls, /, *, p=1., probabilize=True, tnorm='soft_product', u=None, scale=None):
        if u is not None: u = _process_parameter(u, 'float32')
        if scale is not None: scale = _process_parameter(scale, 'float32')
        return dict(p=_process_parameter(p, 'float32'), tnorm=as_tnorm_tensor(tnorm, u=u, scale=scale))

class Divergence(Regularizer):
    p: tf.Tensor = 1.
    probabilize: bool = True
    tnorm: AdditiveTNormTensor = 'soft_product'
    @tf.function(reduce_retracing=True)
    def __call__(self, x, /):
        p = tf.cast(self.p, x.dtype)
        if self.probabilize:
            measure = tf.reduce_sum(x, axis=0, keepdims=True)
            x = tf.math.xdivy(x, measure)
        x, b = tf.expand_dims(x, 2), tf.expand_dims(x, 1)
        loss = self.tnorm.loss_negation(relu(tf.reduce_sum(tf.math.multiply_no_nan(self.tnorm.g(b) - self.tnorm.g(x), x), axis=0)))
        shape = tf.shape(loss)
        i, j = tf.meshgrid(tf.range(shape[0]), tf.range(shape[0]), indexing='ij')
        loss = tf.where(i != j, loss, tf.zeros_like(loss))
        if self.probabilize:
            loss = loss * tf.squeeze(measure)
        if p == float('inf'):
            return tf.reduce_max(loss)
        else:
            loss = tf.math.pow(loss, p)
            return tf.reduce_sum(loss) / tf.cast(shape[0] * (shape[0] - 1), loss.dtype)
    def get_config(self):
        return dict(p=self.p, tnorm=self.tnorm, probabilize=self.probabilize)
    @classmethod
    def pattern(cls):
        return (
            super().pattern() 
        +   r'_[lL]_?(?P<p>\d+(?:_\d+)?|inf)'
            r'(?:_prob_(?P<probabilize>true|false|True|False))?'
            r'(?:_tnorm_(?P<tnorm>\w+?))?'
            r'(?:_[uU]_?(?P<u>\d+(?:_\d+)?))?'
            r'(?:_[sS]_?(?P<scale>\d+(?:_\d+)?))?'
        )
    @classmethod
    def cast_kwargs(cls, /, *, p=1., probabilize=True, tnorm='soft_product', u=None, scale=None):
        if u is not None: u = _process_parameter(u, 'float32')
        if scale is not None: scale = _process_parameter(scale, 'float32')
        return dict(p=_process_parameter(p, 'float32'), tnorm=as_tnorm_tensor(tnorm, u=u, scale=scale))

class WeightedRegularizer(Regularizer):
    regularizers: tuple[Regularizer, ...]
    weight: Union[None, tf.Tensor]
    def __init__(self, /, regularizers, weight=None):
        regularizers = tuple(map(Regularizer._as_logical_tensor, regularizers))
        if weight is not None:
            if not tf.is_tensor(weight):
                weight = tf.convert_to_tensor(weight)
            if not weight.dtype.is_floating:
                raise TypeError
            with tf.control_dependencies([
                tf.Assert(tf.rank(weight) == 1, ('',)),
                tf.Assert(
                    (tf.size(weight) == len(regularizers)) 
                    & tf.reduce_all((weight >= 0.) & tf.math.is_finite(weight)), 
                ('',))
            ]):
                weight = tf.cast(weight, 'float32')
        perm = sorted(range(len(regularizers)), key=lambda i: type(regularizers[i]).__name__)
        self.regularizers, self.weight = tuple(regularizers[i] for i in perm), tf.gather(weight, perm)
    @tf.function(reduce_retracing=True)
    def __call__(self, x, /):
        if not self.regularizers:
            return tf.constant(0., dtype=x.dtype)
        regualization = tf.stack([r(x) for r in self.regularizers])
        if self.weight is not None:
            regualization *= tf.cast(self.weight, x.dtype)
        return tf.reduce_sum(regualization)

_regualizer_register = {
    'zeros': Zeros,
    'Zeros': Zeros,
    'l1': L1,
    'L1': L1,
    'l2': L2,
    'L2': L2,
    'linf': Linf,
    'Linf': Linf,
    'lp': Lp,
    'Lp': Lp,
    'l': Lp,
    'L': Lp,
    'range': Range,
    'Range': Range,
    'diversity': Diversity,
    'Diversity': Diversity,
    'entropy': Entropy,
    'Entropy': Entropy,
    'crossentropy': Crossentropy,
    'Crossentropy': Crossentropy,
    'divergence': Divergence,
    'Divergence': Divergence,
}

@_as_decorator((Regularizer, type(None)), input=(str, type(None), type))
def get_regularizer(name=None, *args, **kwargs):
    if name is None:
        if not (args or kwargs):
            return None
        if args:
            raise ValueError
        regularizers, weight = zip(*kwargs.items())
        regularizers = list(map(Regularizer.parse, regularizers))
        weight = tf.cast(tf.stack(weight), 'float32')
        return WeightedRegularizer(regularizers=regularizers, weight=weight)
    if isinstance(name, str):
        if not args and not kwargs:
            return Regularizer.parse(name)
        if name not in _regualizer_register:
            raise NotImplementedError
        name = _regualizer_register[name]
    if not isinstance(name, type):
        raise TypeError
    if not issubclass(name, Regularizer):
        raise ValueError
    return name(*args, **kwargs)


