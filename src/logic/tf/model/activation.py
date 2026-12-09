
import tensorflow as tf, typing, inspect
from tensorflow import keras

from ..util import _as_decorator, identity, partial, rpartial, compose
from ..operation import ops
from ..abstract import LogicalTensor
from ..tnorm import as_tnorm_tensor, AdditiveTNormTensor
from ..fuzzy import AbstractFuzzyTensor

from .nest import NestedType, Nested

def _tnorm_transform(method, tnorm, *, tnorm_alias=None, tf_alias=None, op_alias=None):
    if tnorm is None:
        try:
            return getattr(tf.math, method if tf_alias is None else tf_alias)
        except AttributeError:
            return getattr(ops, method if op_alias is None else op_alias)
    else:
        return getattr(as_tnorm_tensor(tnorm), method if tnorm_alias is None else tnorm_alias)

def _diff(x):
    x = tf.concat([tf.zeros(tf.concat([tf.shape(x)[:-1], [1]], 0), dtype=x.dtype), x], -1)
    return x[..., 1:] - x[..., :-1]

def _partition(x, tnorm):
    x = _tnorm_transform('softmax', tnorm)(x, axis=-1)
    x = tf.cumsum(x, axis=-1)
    return tf.concat([tf.zeros(tf.concat([tf.shape(x)[:-1], [1]], 0), dtype=x.dtype), x], -1)

def _partition_section(x, tnorm):
    x = x[..., 1:] - x[..., :-1]
    return _tnorm_transform('log', tnorm)(x)

_transform_register = {
    'identity': lambda: identity,
    'sigmoid': lambda tnorm=None: _tnorm_transform('sigmoid', tnorm),
    'sigmoid_inv': lambda tnorm=None: _tnorm_transform('sigmoid_inverse', tnorm, op_alias='sigmoid_inv'),
    'softmax': lambda tnorm=None: partial(_tnorm_transform('softmax', tnorm), axis=-1),
    'cumsum': lambda: partial(tf.math.cumsum, axis=-1),
    'diff': lambda: _diff,
    'partition': lambda tnorm=None: rpartial(_partition, tnorm),
    'logdiff': lambda tnorm=None: rpartial(_partition_section, tnorm),
    'exp': lambda tnorm=None: _tnorm_transform('exp', tnorm),
    'log': lambda tnorm=None: _tnorm_transform('log', tnorm),
    'expm1': lambda tnorm=None: _tnorm_transform('expm1', tnorm),
    'log1p': lambda tnorm=None: _tnorm_transform('log1p', tnorm),
    'expm': lambda tnorm=None: compose(_tnorm_transform('exp', tnorm), tf.math.negative),
    'mlog': lambda tnorm=None: compose(tf.math.negative, _tnorm_transform('log', tnorm)),
    'tanh': lambda tnorm=None: _tnorm_transform('tanh', tnorm),
    'abs': lambda: ops.abs,
    'clip': lambda min=0., max=1.: partial(ops.clip, min=min, max=max),
    'upper_clip': lambda max=1.: partial(ops.upper_clip, max=max),
    'lower_clip': lambda min=0.: partial(ops.lower_clip, min=min),
    'clip_gradient': lambda: ops.clip_gradient,
    'relu': lambda: ops.relu,
    'positive': lambda: ops.positive,
    'negative': lambda: ops.negative,
    'reciprocal': lambda: ops.safe_reciprocal,
    'dirac': lambda: ops.dirac,
    'add': lambda y: rpartial(tf.math.add, y),
    'subtract': lambda y: rpartial(ops.safe_subtract, y),
    'multiply': lambda y: rpartial(ops.safe_multiply, y),
    'divide': lambda y: rpartial(ops.safe_divide, y),
    'pow': lambda y: rpartial(tf.math.pow, y),
    'infimum': lambda y: rpartial(ops.infimum, y),
    'supremum': lambda y: rpartial(ops.supremum, y),
    'minimum': lambda y: rpartial(ops.minimum, y),
    'maximum': lambda y: rpartial(ops.maximum, y),
    'negation': lambda: partial(tf.math.subtract, 1.),
    'g': lambda tnorm: tnorm.g,
    'ginv': lambda tnorm: tnorm.ginv,
    'g_': lambda tnorm: tnorm.g_,
    'ginv_': lambda tnorm: tnorm.ginv_,
    'conjonction': lambda tnorm, y: rpartial(tnorm.conjonction, y),
    'dijunction': lambda tnorm, y: rpartial(tnorm.dijunction, y),
    'implication': lambda tnorm, y: rpartial(tnorm.implication, y),
    'difference': lambda tnorm, y: rpartial(tnorm.difference, y),
    'equivalence': lambda tnorm, y: rpartial(tnorm.equivalence, y),
    'coequivalence': lambda tnorm, y: rpartial(tnorm.coequivalence, y),
    'cosymmetric_difference': lambda tnorm, y: rpartial(tnorm.cosymmetric_difference, y),
    'symmetric_difference': lambda tnorm, y: rpartial(tnorm.symmetric_difference, y),
    'multiplication': lambda restriction, y: rpartial(restriction.multiply, y),
    'exponentiation': lambda restriction, y: rpartial(restriction.pow, y),
    'restriction': lambda restriction, y: rpartial(restriction.restrict, y),
    'corestriction': lambda restriction, y: rpartial(restriction.corestrict, y),
    'compose': lambda *args: compose(*map(_get_activation, args))
}

_inverse_register = {
    'identity': 'identity',
    'sigmoid': 'sigmoid_inv',
    'sigmoid_inv': 'sigmoid',
    'exp': 'log',
    'log': 'exp',
    'expm1': 'log1p',
    'log1p': 'expm1',
    'expm': 'mlog',
    'mlog': 'expm',
    'reciprocal': 'reciprocal',
    'add': 'subtract',
    'subtract': 'add',
    'multiply': 'divide',
    'divide': 'multiply',
    'negation': 'negation',
    'g': 'ginv',
    'ginv': 'g',
    'g_': 'ginv_',
    'ginv_': 'g_'
}
_section_register = _inverse_register | {
    'softmax': 'log',
    'cumsum': 'diff',
    'partition': 'logdiff',
    'clip': 'clip',
    'relu': 'relu',
    'abs': 'relu',
    'infimum': 'identity',
    'supremum': 'identity',
    'minimum': 'identity',
    'maximum': 'identity',
    'dirac': 'negation'
}

def _is_tnorm_transform(fun):
    parameters = inspect.signature(fun).parameters
    return len(parameters) == 1 and next(iter(parameters.values())).name == 'tnorm'

_tnorm_transforms = {
    name for name, fun in _transform_register.items()
    if _is_tnorm_transform(fun)
}

def _get_activation(config=None):
    if config is None:
        return identity
    if isinstance(config, str):
        config = (config,)
    assert isinstance(config, tuple) and len(config)
    return _transform_register[config[0]](*config[1:])

def _apply_activation(config, input):
    output = _get_activation(config)(input)
    if isinstance(output, AbstractFuzzyTensor):
        output = output.values
    return output

class ActivationBase:
    pass

class Activation(ActivationBase, LogicalTensor):
    method: str
    kwargs: typing.Mapping[str, typing.Union[tf.Tensor, tf.SparseTensor, LogicalTensor]] = {}
    args: typing.Tuple[typing.Union[tf.Tensor, tf.SparseTensor, LogicalTensor], ...] = ()
    @classmethod
    def _as_logical_tensor(cls, obj):
        if obj is None:
            obj = 'identity'
        return get_activation(obj)
    def __repr__(self):
        return '%s(%s)' % (type(self).__name__, ', '.join((
            repr(self.method),
            *map(repr, self.args),
            *map('%s=%r'.__mod__, self.kwargs.items())
        )))
    @tf.function(reduce_retracing=True)
    def __call__(self, /, input):
        output = _transform_register[self.method](*self.args, **self.kwargs)(input)
        if isinstance(output, AbstractFuzzyTensor):
            output = output.values
        return output
    @property
    def inverse(self):
        if self.method in _inverse_register:
            return type(self)(method=_inverse_register[self.method], args=self.args, kwargs=self.kwargs)
        else:
            raise AttributeError
    @property
    def section(self):
        if self.method in _section_register:
            return type(self)(method=_section_register[self.method], args=self.args, kwargs=self.kwargs)
        else:
            raise AttributeError

class TNormActivation(Activation):
    kwargs: typing.Mapping[str, AdditiveTNormTensor] = {}
    args: typing.Tuple[AdditiveTNormTensor, ...] = ()

class ActivationComposition(Activation):
    method: str = 'compose'
    kwargs: typing.Mapping[None, None] = {}
    args: typing.Tuple[Activation, ...] = ()
    def __call__(self, /, input):
        if self.kwargs:
            raise ValueError
        output = input
        for a in reversed(self.args):
            output = a(output)
        return output
    @property
    def inverse(self):
        return type(self)(method=self.method, args=tuple(_.inverse for _ in reversed(self.args)), kwargs=self.kwargs)
    @property
    def section(self):
        return type(self)(method=self.method, args=tuple(_.section for _ in reversed(self.args)), kwargs=self.kwargs)

_activation_register = {
    'activation': Activation,
    'tnorm_activation': TNormActivation,
    'composition': ActivationComposition
}

@_as_decorator((Activation, type(None)), input=(str, type(None), type))
def get_activation(method=None, *args, **kwargs):
    if method is None:
        if args or kwargs:
            raise ValueError
        return None
    if isinstance(method, str):
        if method not in _transform_register:
            raise NotImplementedError
        if method == 'compose':
            if kwargs:
                raise ValueError
            return ActivationComposition(args=args)
        if method in _tnorm_transforms:
            return TNormActivation(method=method, args=args, kwargs=kwargs)
        return Activation(method=method, args=args, kwargs=kwargs)
    if not isinstance(method, (Activation, type(None))) or args or kwargs:
        raise TypeError
    return method

