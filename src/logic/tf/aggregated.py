
import tensorflow as tf, numpy as np, inspect
import typing, types

from functools import wraps

from .util import _as_decorator, partial, rpartial, _print, _print_wraps, _tf_trace
from .abstract import LogicalTensor
from .fuzzy import AbstractFuzzyTensor, FuzzyTensor, SparseFuzzyTensor, convert_to_fuzzy
from .tnorm import TNormTensor, AdditiveTNormTensor
from .estimation import EstimationTensor, MeasureTensor
from .restriction import Restriction
from .normalization import Normalization
from .api import reduce_inf, reduce_sup, _fuzzy_unary
from .util import _numpy_repr
from .operation import clip, relu, ops

def _method_aggregate(tensors, attr, agg, args, kwargs):
    return agg([getattr(tensor, attr)(*args, **kwargs) for tensor in tensors])

def _aggregation(fun):
    def fun_(x, *args, **kwargs):
        if isinstance(x, (list, tuple)):
            if len(x) == 1:
                return x[0]
            x = tf.stack(x, axis=-1)
        fuzzy = False
        if isinstance(x, AbstractFuzzyTensor):
            fuzzy = True
            if isinstance(x, (FuzzyTensor, SparseFuzzyTensor)):
                x = x.values
            else:
                raise NotImplementedError
        result = fun(x, *args, **kwargs)
        if fuzzy:
            result = convert_to_fuzzy(result)
        elif isinstance(result, AbstractFuzzyTensor):
            if isinstance(result, (FuzzyTensor, SparseFuzzyTensor)):
                result = result.values
            else:
                raise NotImplementedError
        return result
    return fun_

@tf.function(reduce_retracing=True)
@_aggregation
def _weighted_sum(x, weight, **kwargs):
    if weight is None:
        return tf.reduce_mean(x, **kwargs)
    return tf.reduce_sum(x * weight, **kwargs)

@tf.function(reduce_retracing=True)
@_aggregation
def _weighted_inf(x, weight, **kwargs):
    if weight is None:
        return tf.reduce_min(x, **kwargs)
    return reduce_inf(x, weight, **kwargs)

@tf.function(reduce_retracing=True)
@_aggregation
def _weighted_sup(x, weight, **kwargs):
    if weight is None:
        return tf.reduce_max(x, **kwargs)
    return reduce_sup(x, weight, **kwargs)

@tf.function(reduce_retracing=True)
@_aggregation
def _min(x, **kwargs):
    return ops.reduce_min(x, **kwargs)

@tf.function(reduce_retracing=True)
@_aggregation
def _max(x, **kwargs):
    return ops.reduce_max(x, **kwargs)

@tf.function(reduce_retracing=True)
@_aggregation
def _all(x, **kwargs):
    return tf.reduce_all(x, **kwargs)

@tf.function(reduce_retracing=True)
@_aggregation
def _any(x, **kwargs):
    return tf.reduce_any(x, **kwargs)

_aggregator_register = {
    None: lambda self: (lambda tensors: None),
    'sum': lambda self: rpartial(_weighted_sum, getattr(self, '_weight_proba', None), axis=-1),
    'inf': lambda self: rpartial(_weighted_inf, getattr(self, '_weight_sugeno', None), axis=-1),
    'sup': lambda self: rpartial(_weighted_sup, getattr(self, '_weight_sugeno', None), axis=-1),
    'min': lambda self: partial(_min, axis=-1),
    'max': lambda self: partial(_max, axis=-1),
    'all': lambda self: partial(_all, axis=-1),
    'any': lambda self: partial(_any, axis=-1),
    'first': lambda self: (lambda tensors: tensors[0])
}

def _get_agg(self, agg):
    try:
        return _aggregator_register[agg](self)
    except KeyError:
        raise NotImplementedError

def _identity(x):
    return x

_clip_ = _fuzzy_unary(clip)
def _clip(x):
    if isinstance(x, AbstractFuzzyTensor):
        return _clip_(x)
    return clip(x)

_cast_register = {
    None: _identity,
    'clip': _clip,
    'relu': relu
}

def _get_cast(cast):
    try:
        return _cast_register[cast]
    except KeyError:
        raise NotImplementedError

class AggregatedLogicalTensor(LogicalTensor):
    pass

def __init__(self, /, tensors, weight=None, *, method=None, property=None, attribute=None, cast=None):
    cls = type(self)
    self._method = cls._method | (method or {})
    self._property = cls._property | (property or {})
    self._attribute = cls._attribute | (attribute or {})
    if set(self._method) != set(cls._method):
        raise KeyError
    if set(self._property) != set(cls._property):
        raise KeyError
    if set(self._attribute) != set(cls._attribute):
        raise KeyError
    self._cast = cls._cast | (cast or {})
    self._tensors = tuple(tensors)
    if not all(isinstance(tensor, cls.__bases__) for tensor in self._tensors):
        raise TypeError
    if weight is None:
        self._weight = self._weight_sugeno = self._weight_proba = None
    else:
        self._weight = weight
        self._weight_sugeno = (
            weight / tf.reduce_max(weight)
            if 'inf' in self._method.values() or 'sup' in self._method.values() 
            or 'inf' in self._property.values() or 'sup' in self._property.values()
            or 'inf' in self._attribute.values() or 'sup' in self._attribute.values()
            else None
        )
        self._weight_proba = (
            weight / tf.reduce_sum(weight)
            if 'sum' in self._method.values() or 'sum' in self._property.values() 
            or 'sum' in self._attribute.values()
            else None
        )
    for attr, agg in self._attribute.items():
        setattr(
            self, attr, _get_cast(self._cast.get(attr))(
                None if agg is None
                else getattr(cls, attr) if agg == 'default'
                else _get_agg(self, agg)([getattr(tensor, attr) for tensor in self._tensors]) 
        ))

def __repr__(self):
    b = len(self._tensors) > 1
    return "%s(\n    _tensors=[%s],\n    _weight=%s,\n    %s\n)" % (
        type(self).__name__, 
        ('\n' * b + (',\n').join(map(repr, self._tensors))).replace('\n', '\n        ') + '\n    ' * b, 
        _numpy_repr(self._weight).replace('\n', '\n    ') if self._weight is not None else 'None', 
        ', '.join(
            '%s=%s' % (attr, 
                repr(getattr(self, attr)).replace('\n', '\n    ') if not isinstance(getattr(self, attr), (tf.Tensor, tf.SparseTensor)) 
                else _numpy_repr(getattr(self, attr)).replace('\n', '\n    ')
            ) for attr in self._attribute
        )
    )

def _aggregated_method(cls, name):
    wrapped = next(filter(None.__ne__, (_.__dict__.get(name) for _ in cls.mro())), None)
    def method(self, *args, **kwargs):
        if self._method[name] is None:
            return None
        return _get_cast(self._cast.get(name))(
            _method_aggregate(self._tensors, name, _get_agg(self, self._method[name]), args, kwargs)
        )
    if wrapped is not None:
        method = wraps(wrapped)(method)
    else:
        method.__name__ = name
    return method

def _aggregated_property(cls, name):
    wrapped = next(filter(None.__ne__, (_.__dict__.get(name) for _ in cls.mro())), None)
    def method(self):
        if self._property[name] is None:
            return None
        return _get_cast(self._cast.get(name))(
            _get_agg(self, self._property[name])([getattr(tensor, name) for tensor in self._tensors])
        )
    if isinstance(wrapped, property):
        method = wraps(wrapped.fget)(method)
    else:
        method.__name__ = name
    return property(method)

class AggregatedLogicalType(type(LogicalTensor)):
    def __new__(meta, name, bases, attrs):
        if any(isinstance(base, meta) for base in bases):
            raise NotImplementedError
        attrs = dict(attrs)
        cls_tmp = type.__new__(type, name, bases, attrs)
        __annotations__ = dict(typing.get_type_hints(cls_tmp))
        _method = attrs.pop('_method', getattr(cls_tmp, '_method', {}))
        _property = attrs.pop('_property', getattr(cls_tmp, '_property', {}))
        _attribute = attrs.pop('_attribute', getattr(cls_tmp, '_attribute', {}))
        _cast = attrs.pop('_cast', getattr(cls_tmp, '_cast', {}))
        for a, t in list(__annotations__.items()):
            if a not in _attribute:
                __annotations__[a] = typing.Union[t, None]
                _attribute[a] = None
        if set(__annotations__) != set(_attribute):
            raise ValueError
        if set(_method) & set(_property):
            raise ValueError
        if not(set(_cast) <= set(_method) | set(_property) | set(_attribute)):
            raise ValueError
        __annotations__.update(attrs.pop('__annotations__', {}))
        __annotations__ = dict(
            _tensors=tuple[LogicalTensor, ...],
            _method=typing.Mapping[str, str],
            _property=typing.Mapping[str, str],
            _attribute=typing.Mapping[str, typing.Union[str, None]],
            _cast=typing.Mapping[str, str],
            _weight=typing.Union[tf.Tensor, None],
            _weight_sugeno=typing.Union[tf.Tensor, None],
            _weight_proba=typing.Union[tf.Tensor, None]
        ) | __annotations__
        attrs = {
            attr: _aggregated_method(cls_tmp, attr) for attr in _method
        } | {
            attr: _aggregated_property(cls_tmp, attr) for attr in _property
        } | attrs | {
            '__annotations__': __annotations__,
            '_method': _method,
            '_property': _property,
            '_attribute': _attribute,
            '_cast': _cast,
            '__init__': attrs.get('__init__', __init__), 
            '__repr__': __repr__
        }
        return super().__new__(meta, name, (*bases, AggregatedLogicalTensor), attrs)

class AggregatedTNorm(TNormTensor, metaclass=AggregatedLogicalType):
    _method  = [
        '__call__', 'coequivalence', 'conjonction', 'cosymmetric_difference',
        'difference', 'disjunction', 'equivalence', 'implication',
        'negation', 'operation', 'residuum', 'symmetric_difference'
    ]
    _method = {attr: 'sum' for attr in _method}
    _attribute = dict(_0='first', _1='first', dtype='first')
    _cast = {attr: 'clip' for attr in _method}
    __init__ = __init__

class AggregatedAdditiveTNorm(AdditiveTNormTensor, metaclass=AggregatedLogicalType):
    _attribute = dict(_0='first', _1='first', dtype='first')
    _method = dict(_g_='max', _ginv_='max')
    _cast = dict()
    def __init__(self, /, tensors, weight=None, *, method=None, property=None, attribute=None, cast=None):
        __init__(self, tensors, weight, method=method, property=property, attribute=attribute, cast=cast)
        if self._weight_sugeno is None and self._weight is not None:
            self._weight_sugeno = self._weight / tf.reduce_max(self._weight)
        if self._weight_sugeno is not None:
            weight = tf.unstack(self._weight_sugeno, num=len(self._tensors))
            self._tensors = tuple(
                tnorm.rescale(tf.math.multiply, w) 
                for tnorm, w in zip(self._tensors, weight, strict=True)
            )
        self._weight = self._weight_sugeno = self._weight_proba = None
    def rescale(self, /, operation, *args, **kwargs):
        return type(self)(
            tuple(tnorm.rescale(operation, *args, **kwargs) for tnorm in self._tensors), 
            method=dict(self._method), property=dict(self._property), 
            attribute=dict(self._attribute), cast=dict(self._cast)
        )

class AggregatedMeasure(MeasureTensor, metaclass=AggregatedLogicalType):
    _method  = dict(atom='sum', cumul='sum', __call__='sum')
    _attribute = dict(dtype='first', restriction='default', normalize='default')
    _cast  = dict(atom='clip', cumul='clip')
    restriction: Restriction = 'product'
    normalize: Normalization = None

class AggregatedEstimation(EstimationTensor, metaclass=AggregatedLogicalType):
    _method  = dict(__call__='sum')
    _attribute = dict(restriction='default', normalize='default')
    _property = dict(dtype='first')
    _cast  = dict(__call__='clip')
    restriction: Restriction = 'product'
    normalize: Normalization = None


_aggregated_meta_register = {
    'tnorm': TNormTensor,
    'additive_tnorm': AdditiveTNormTensor,
    'measure': MeasureTensor,
    'estimation': EstimationTensor
}

_aggregated_register = {
    TNormTensor: AggregatedTNorm,
    AdditiveTNormTensor: AggregatedAdditiveTNorm,
    MeasureTensor: AggregatedMeasure,
    EstimationTensor: AggregatedEstimation
}

@_as_decorator(AggregatedLogicalTensor, input=(list, tuple))
def as_aggregated_tensor(tensors, meta=None, **kwargs):
    if meta is not None:
        meta = _aggregated_meta_register.get(meta, meta)
        if any(not isinstance(_, meta) for _ in tensors):
            raise TypeError
    else:
        try:
            meta = next(
                m for m in _aggregated_meta_register.values()
                if all(isinstance(_, m) for _ in tensors)
            )
        except StopIteration:
            raise TypeError from None
    if not issubclass(meta, LogicalTensor):
        raise ValueError
    if meta not in _aggregated_register:
        raise NotImplementedError
    return _aggregated_register[meta](tensors, **kwargs)

