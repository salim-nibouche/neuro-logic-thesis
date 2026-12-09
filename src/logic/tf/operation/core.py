
import tensorflow as tf, numpy as np, inspect, types, re

from weakref import WeakKeyDictionary
from functools import wraps, update_wrapper, partial
from collections import defaultdict, OrderedDict

from .globals import CACHE, VOID, EMPTY, _epsilon, _fill_nan, _clip, _oriented_gradient
from .transform import clip_gradient, _process_transform
from .util import (
    _print, _print_wraps, _tf_trace, identity, class_wraps, _attr_wraps, _no_variables, _stop_gradient, 
    _wrap_operation, _empty_gradient, _fetch_floating_dtype, _spawn_dummy, _fill_none_gradient, 
    _gradient_from_derivative, _derivative_from_gradient, _derivative_from_operation, _gradient_from_operation, 
    _offset_values_multiply, _nest_broadcast, _get_method_index, _combine_signature, _derivative_signature, 
    _wrap_cache, _wrap_cached_operation, _key_cache, _derivable_cache, _process_subset, _process_cache
)

def __init__(self):
    raise NotImplementedError

class Path:
    def __init__(self, *args):
        if len(args) == 1:
            cls, = args
            self.module = cls.__module__
            self.name = cls.__qualname__
        else:
            self.module, self.name = args
    def __repr__(self):
        return self.name
    def __getitem__(self, item):
        if isinstance(item, str):
            item = (item,)
        return Path(self.module, '.'.join((self.name, *item)))

class SemanticOperation(type):
    _slots = ('signature',)
    _call_method = None
    _built = False
    @classmethod
    def _build(meta, **kwargs):
        raise NotImplementedError
    def build(cls):
        if not cls._built:
            slots = set(cls._slots)
            __dict__ = type(cls)._build(**{'_' + key: getattr(cls, '_' + key) for key in slots}, _path=cls._path)
            cls.__signature__ = cls.signature = __dict__.pop('signature')
            for key, val in __dict__.items():
                if key[:1] == '_':
                    continue
                if key in slots:
                    setattr(cls, key, _attr_wraps(cls, key)(val) if callable(val) else val)
                else:
                    setattr(cls, '_' + key, val)
            cls._built = True
    def __new__(meta, name, bases, attrs):
        if bases:
            raise ValueError(bases)
        for key, attr in list(attrs.items()):
            if callable(attr) and not isinstance(attr, (staticmethod, classmethod)):
                attrs[key] = staticmethod(attr)
        for attr in meta._slots:
            attrs['_' + attr] = attrs.pop(attr, None)
        _signature = attrs.get('_signature')
        if _signature is not None and callable(_signature):
            attrs['_signature'] = inspect.signature(_signature)
        path = attrs.pop('_path', None)
        if path is not None:
            assert isinstance(path, Path)
            path = path[name]
            attrs['__module__'] = path.module
            attrs['__qualname__'] = path.name
        attrs['__init__'] = __init__
        return super().__new__(meta, name, bases, attrs)
    @property
    def _path(cls):
        return Path(cls)
    def __call__(cls, *args, **kwargs):
        dtype = kwargs.pop('dtype', None)
        bound = cls.signature.bind(*args, **kwargs)
        bound.apply_defaults()
        args, kwargs = bound.args, bound.kwargs
        if any(x is None for x in tf.nest.flatten((args, kwargs))):
            raise ValueError
        kwargs = {key: val for key, val in kwargs.items() if val is not VOID}
        if any(val is CACHE for val in kwargs.values()):
            raise ValueError
        if dtype is None:
            dtype = {x.dtype for x in tf.nest.flatten(args) if tf.is_tensor(x)}
            if len(dtype) > 1:
                raise ValueError
            dtype = dtype.pop() if dtype else 'float32'
        args, kwargs = tf.nest.map_structure(lambda x: x if tf.is_tensor(x) else tf.convert_to_tensor(x), (args, kwargs))
        args, kwargs = tf.nest.map_structure(lambda x: tf.cast(x, dtype) if x.dtype.is_floating and x.dtype != dtype else x, (args, kwargs))
        if len(tf.nest.flatten(args)) > 1:
            args = _nest_broadcast(args)
        return getattr(cls, type(cls)._call_method)(*args, **kwargs)
    def __getattr__(cls, attr):
        if attr in cls._slots:
            cls.build()
            return getattr(cls, attr)
        raise AttributeError(attr)
    def copy(cls):
        return type(cls).__new__(type(cls), cls.__name__, (), cls.__dict__)
    def __repr__(cls):
        return re.sub(r'^\s*<\s*Signature\s*', '<%s %s' % (type(cls).__name__, cls.__qualname__), repr(cls.signature))

class Operation(SemanticOperation):
    _slots = ('operation', 'gradient', 'derivative', 'transform', 'signature')
    _call_method = 'operation'
    @classmethod
    def _build(meta, _operation=None, _gradient=None, _derivative=None, _signature=None, _transform=None, **kwargs):
        if _operation is None:
            raise ValueError
        signature = inspect.signature(_operation) if _signature is None else _signature if not callable(_signature) else inspect.signature(_signature)
        if any(p.default is None for p in signature.parameters.values()):
            raise ValueError(signature)
        transform = _process_transform(_transform)
        if isinstance(_operation, Operation):
            _operation = _operation._callable
        nograd_operation = _wrap_operation(_operation)
        if _derivative is not None and _gradient is not None:
            raise ValueError
        u_name, derivative_signature = _derivative_signature(signature)
        if _derivative is None and _gradient is None:
            derivative = _derivative_from_operation(
                Operation, _operation, transform=transform, 
                signature=derivative_signature, path=kwargs['_path']
            )
        elif _derivative is None:
            derivative = _derivative_from_gradient(
                Operation, _gradient, transform=transform, 
                signature=derivative_signature, path=kwargs['_path']
            )
        else:
            if isinstance(_derivative, Operation):
                _derivative = _derivative._callable
            class derivative(metaclass=Operation):
                _path = kwargs['_path']
                signature = derivative_signature
                @tf.function(reduce_retracing=True)
                def operation(u, /, *args, **kwargs):
                    return transform(_derivative(u, *args, **_stop_gradient(kwargs)))
        gradient = _gradient_from_derivative(derivative, signature)
        if _gradient is None and _derivative is None and _transform is None:
            operation = tf.function(_operation, reduce_retracing=True)
            operation_with_gradient = lambda kwargs, *args: operation(*args, **kwargs)
        else:
            @tf.function(reduce_retracing=True)
            @tf.custom_gradient
            def operation_with_gradient(kwargs, *args):
                @_no_variables
                def grad(*u):
                    u = tuple(tf.convert_to_tensor(_) if not isinstance(_, tf.Tensor) else _ for _ in u)
                    return (_empty_gradient(kwargs), *_fill_none_gradient(derivative.operation(u, *args, **kwargs), args, fill=None))
                return nograd_operation(*args, **kwargs), grad
            @wraps(_operation)
            def operation(*args, **kwargs):
                if any(_ is None for _ in tf.nest.flatten(args)):
                    dummy = _spawn_dummy(args)
                    args = tf.nest.map_structure(lambda _: _ if _ is not None else dummy, args)
                return operation_with_gradient(kwargs, *args)
        operation.__signature__ = signature
        return locals()
    @property
    def _callable(cls):
        @_attr_wraps(cls, 'operation')
        def operation(*args, **kwargs):
            return cls.operation(*args, **kwargs)
        if cls._built:
            operation.__signature__ = cls.signature
        elif cls._signature is not None:
            operation.__signature__ = cls._signature
        elif callable(cls._operation):
            operation.__signature__ = inspect.signature(cls._operation)
        return operation
    def _callable_method(cls, method, signature=None):
        @_attr_wraps(cls, method)
        def fun(*args, **kwargs):
            return getattr(cls, method).operation(*args, **kwargs)
        if signature is not None:
            fun.__signature__ = signature
        return fun
    @classmethod 
    def _from_callable(meta, fun, /, signature=None, path=None):
        if isinstance(fun, meta):
            fun_ = fun.copy()
            if signature is not None:
                fun_.__signature__ = signature
        else:
            sgn = signature
            @class_wraps(fun)
            class fun_(metaclass=meta):
                signature = sgn if sgn is not None else inspect.signature(fun)
                def operation(*args, **kwargs):
                    return fun(*args, **kwargs)
        if path is not None:
            fun_.__module__ = path.module
            fun_.__qualname__ = path.name
            fun_.__name__ = path.name.rsplit('.', 1)[1]
        return fun_
    @classmethod
    def from_callable(meta, /, callable=None, *, signature=None, path=None):
        return (
            meta._from_callable(callable, signature=signature, path=path) 
            if callable is not None else 
            partial(meta._from_callable, signature=signature, path=path)
        )
    @classmethod 
    def _gradient_from_callable(meta, fun, /, signature=None, path=None):
        gradient = _gradient_from_operation(meta, fun, signature=signature)
        if path is not None:
            gradient.__module__ = path.module
            gradient.__qualname__ = path.name
            gradient.__name__ = path.name.rsplit('.', 1)[1]
        return gradient
    @classmethod
    def gradient_from_callable(meta, /, callable=None, *, signature=None, path=None):
        return (
            meta._gradient_from_callable(callable, signature=signature, path=path) 
            if callable is not None else 
            partial(meta._gradient_from_callable, signature=signature, path=path)
        )
    @classmethod 
    def _derivative_from_callable(meta, fun, /, signature=None, path=None):
        derivative = _derivative_from_operation(meta, fun, signature=signature)
        if path is not None:
            derivative.__module__ = path.module
            derivative.__qualname__ = path.name
            derivative.__name__ = path.name.rsplit('.', 1)[1]
        return derivative
    @classmethod
    def derivative_from_callable(meta, /, callable=None, *, signature=None, path=None):
        return (
            meta._derivative_from_callable(callable, signature=signature, path=path) 
            if callable is not None else 
            partial(meta._derivative_from_callable, signature=signature, path=path)
        )

class Compose(Operation):
    _slots = ('rank', 'operation', 'gradient', 'derivative', 'transform', 'signature')
    _call_method = 'operation'
    class Item:
        def __init__(self, *args, **kwargs):
            self._args, self._kwargs = args, kwargs
        def __repr__(self):
            return '%s(%s)' % (type(self).__qualname__, ', '.join(
                ((', '.join(repr(arg) for arg in self._args),) if self._args else ())
            +   ((', '.join('%s=%r' % kv for kv in self._kwargs.items()),) if self._kwargs else ())
            ))
    def __new__(meta, name, bases, attrs):
        input_spec = tuple(attrs.get('operation' + s) is not None for s in ('', 's'))
        if input_spec[0] > 0 and input_spec[1] > 0:
            raise ValueError
        unstacked_spec = {name for name in attrs if _get_method_index('operation', name) != -1}
        if bool(unstacked_spec) == (input_spec != (0, 0)):
            raise ValueError((input_spec, unstacked_spec))
        if input_spec == (0, 0):
            try:
                rank = attrs['rank']
            except KeyError:
                attrs['rank'] = rank = len(unstacked_spec)
            if not isinstance(rank, int) or rank < 1:
                raise ValueError
            if unstacked_spec != {'operation_%d' % i for i in range(rank)}:
                raise ValueError(unstacked_spec)
            for i in range(rank):
                attrs['_%s_%d' % ('operation', i)] = attrs.pop('%s_%d' % ('operation', i), None)
            attrs['operation'] = tuple(attrs['_%s_%d' % ('operation', i)] for i in range(rank))
        elif input_spec[1] > 0:
            if not isinstance(attrs.get('operations'), tuple):
                raise ValueError
            if attrs.get('operations') is None:
                attrs['operations'] = (None,) * len(attrs['operations'])
            if not isinstance(attrs['operations'], tuple):
                raise ValueError
            try:
                rank = attrs['rank']
            except KeyError:
                attrs['rank'] = rank = len(attrs['operations'])
            if not isinstance(rank, int) or rank < 1:
                raise ValueError
            if len(attrs['operations']) != rank:
                raise ValueError
            for m in methods:
                attrs[m] = attrs.pop('operations')
                for i, val in enumerate(attrs['operation']):
                    attrs['_%s_%d' % ('operation', i)] = val
        elif input_spec[0] > 0:
            raise ValueError
        cls = super().__new__(meta, name, bases, attrs)
        cls._slots = (*meta._slots, *('%s_%d' % ('operation', i) for i in range(rank)))
        return cls
    @classmethod
    def _build(meta, _rank=None, _operation=None, _gradient=None, _derivative=None, _signature=None, **kwargs):
        if _rank is None or not isinstance(_rank, int) or _rank < 0:
            raise ValueError(_rank)
        rank = _rank
        if not isinstance(_operation, tuple) or any(o is None for o in _operation):
            raise ValueError
        if not all(map(callable, _operation)):
            raise TypeError
        if _signature is None:
            signature = inspect.signature(_operation[0])
        else:
            signature = _signature if not callable(_signature) else inspect.signature(_signature)
        if _derivative is not None or _gradient is not None:
            raise ValueError
        @tf.function(reduce_retracing=True)
        def composed_operation(*args, **kwargs):
            item = meta.Item(*args, **kwargs)
            for i, o in enumerate(_operation):
                item = o(*item._args, **item._kwargs)
                if i < len(_operation) - 1 and not isinstance(item, meta.Item):
                    item = meta.Item(item)
            assert not isinstance(item, meta.Item)
            return item
        __dict__ = locals() | super()._build(_operation=composed_operation, _signature=signature, **kwargs)
        return __dict__ | {'operation_%d' % i : o for i, o in enumerate(_operation)}

class Cache(Operation):
    @classmethod
    def _build(meta, _operation=None, _gradient=None, _derivative=None, _transform=None, _signature=None, **kwargs):
        if _operation is None:
            raise ValueError
        if _gradient is not None or _derivative is not None or _transform is not None:
            raise ValueError
        if isinstance(_operation, Operation):
            _operation = _operation._callable
        @Operation.from_callable(signature=_signature, path=kwargs['_path']['derivable_cache'])
        def derivable_cache(*args, **kwargs):
            der_cache, static_cache = _operation(*args, **kwargs)
            return der_cache
        derivative = derivable_cache.derivative
        gradient = derivable_cache.gradient
        signature = derivable_cache.signature
        @wraps(_operation)
        def operation(*args, **kwargs):
            return _operation(*args, **kwargs)
        operation.__signature__ = signature
        return locals()

class CachedOperation(Operation):
    _slots = ('rank', 'operation', 'gradient', 'derivative', 'cache', 'transform', 'signature')
    def __new__(meta, name, bases, attrs):
        methods = ('operation', 'derivative', 'gradient')
        input_spec = tuple(sum(attrs.get(m + s) is not None for m in methods) for s in ('', 's'))
        if input_spec[0] > 0 and input_spec[1] > 0:
            raise ValueError
        unstacked_spec = {m: {name for name in attrs if _get_method_index(m, name) != -1} for m in methods}
        if any(unstacked_spec.values()) == (input_spec != (0, 0)):
            raise ValueError((input_spec, unstacked_spec))
        if input_spec == (0, 0):
            try:
                rank = attrs['rank']
            except KeyError:
                attrs['rank'] = rank = max(map(len, unstacked_spec.values()))
            if not isinstance(rank, int) or rank < 1:
                raise ValueError
            if unstacked_spec['operation'] != {'operation_%d' % i for i in range(rank)}:
                raise ValueError(unstacked_spec)
            if not all(unstacked_spec[m] <= {'%s_%d' % (m, i) for i in range(rank)} for m in ('derivative', 'gradient')):
                raise ValueError(unstacked_spec)
            for m in methods:
                for i in range(rank):
                    attrs['_%s_%d' % (m, i)] = attrs.pop('%s_%d' % (m, i), None)
                attrs[m] = tuple(attrs['_%s_%d' % (m, i)] for i in range(rank))
        elif input_spec[1] > 0:
            if not isinstance(attrs.get('operations'), tuple):
                raise ValueError
            for m in methods:
                if attrs.get(m + 's') is None:
                    attrs[m + 's'] = (None,) * len(attrs['operations'])
            if any(not isinstance(attrs[m + 's'], tuple) for m in methods):
                raise ValueError
            try:
                rank = attrs['rank']
            except KeyError:
                attrs['rank'] = rank = len(attrs['operations'])
            if not isinstance(rank, int) or rank < 1:
                raise ValueError
            if not all(len(attrs[m + 's']) == rank for m in methods):
                raise ValueError
            for m in methods:
                attrs[m] = attrs.pop(m + 's')
                for i, val in enumerate(attrs[m]):
                    attrs['_%s_%d' % (m, i)] = val
        elif input_spec[0] > 0:
            if not callable(attrs.get('operation')):
                raise ValueError
            attrs['rank'] = rank = attrs.get('rank', 0)
            if rank != 0:
                raise ValueError
            for m in methods:
                attrs['_%s_0' % m] = v = attrs.get(m)
                attrs[m] = (v,)
        cls = super().__new__(meta, name, bases, attrs)
        cls._slots = (*meta._slots, *('%s_%d' % (m, i) for i in range(rank) for m in methods))
        return cls
    @classmethod
    def _build(meta, _rank=None, _operation=None, _gradient=None, _derivative=None, _cache=None, _transform=None, _signature=None, **kwargs):
        if _rank is None or not isinstance(_rank, int) or _rank < 0:
            raise ValueError(_rank)
        rank = _rank
        if not isinstance(_operation, tuple) or any(o is None for o in _operation):
            raise ValueError
        if not (isinstance(_gradient, tuple) and isinstance(_derivative, tuple) and len(_gradient) == len(_derivative) == max(rank, 1)):
            raise ValueError((_gradient, _derivative))
        transform = _process_transform(_transform)
        if _signature is None:
            if _cache is None or isinstance(_cache, (list, tuple)):
                uncached_signature = _combine_signature(*map(inspect.signature, _operation))
            else:
                uncached_signature = inspect.signature(_cache)
        else:
            uncached_signature = _signature if not callable(_signature) else inspect.signature(_signature)
        i, u_name = 1, 'u'
        while u_name in uncached_signature.parameters:
            i += 1
            u_name = 'u_%d' % i
        i, cache_name = 1, 'cache'
        while cache_name in uncached_signature.parameters:
            i += 1
            cache_name = 'cache_%d' % i
        del i
        signature = uncached_signature.replace(parameters=[
            p for p in uncached_signature.parameters.values() 
            if p.kind < p.KEYWORD_ONLY or (p.default is not CACHE and p.default is not EMPTY)
        ])
        semi_cached_signature = uncached_signature.replace(parameters=[
            inspect.Parameter(name=cache_name, kind=inspect.Parameter.POSITIONAL_ONLY),
            *(
                p for p in uncached_signature.parameters.values() 
                if p.kind < p.KEYWORD_ONLY or p.default is not CACHE
            )
        ])
        semi_cached_derivative_signature = uncached_signature.replace(parameters=[
            inspect.Parameter(name=u_name, kind=inspect.Parameter.POSITIONAL_ONLY), 
            inspect.Parameter(name=cache_name, kind=inspect.Parameter.POSITIONAL_ONLY),
            *(
                p for p in uncached_signature.parameters.values() 
                if p.kind < p.KEYWORD_ONLY or p.default is not CACHE
            )
        ])
        if _gradient is None:
            _gradient = (None,) * len(_operation)
        if _derivative is None:
            _derivative = (None,) * len(_operation)
        if not(len(_operation) == len(_gradient) == len(_derivative)):
            raise ValueError
        if _cache is None:
            _cache = ()
        cache_signature = signature
        class cache(metaclass=Cache):
            signature = cache_signature
            _path = kwargs['_path']
            operation = _cache
            if isinstance(_cache, (tuple, list, set, frozenset)):
                def operation(*args, **kwargs):
                    return {key: kwargs[key] for key in _cache}, {}
        del cache_signature
        operators = [
            _wrap_cached_operation(
                Operation, *item, cache, transform, 
                semi_cached_signature, semi_cached_derivative_signature, 
                kwargs['_path']['uncached_%d' % i]
            ) 
            for i, item in enumerate(zip(_operation, _gradient, _derivative))
        ]
        if rank > 0:
            def operation_call(i, cache, *args, **kwargs): # TODO replace with switch case operation
                return tf.switch_case(i, {j: partial(op._operation, cache, *args, **kwargs) for j, (op, _) in enumerate(operators)})
            def derivative_call(i, u, cache, *args, **kwargs):
                return tf.switch_case(i, {j: partial(d._operation, u, cache, *args, **kwargs) for j, (_, d) in enumerate(operators)})
        else:
            def operation_call(i, cache, *args, **kwargs):
                tf.Assert(i == 0, ('',))
                (o, _), = operators
                return o._operation(cache, *args, **kwargs)
            def derivative_call(i, u, cache, *args, **kwargs):
                tf.Assert(i == 0, ('',))
                (_, d), = operators
                return d._operation(u, cache, *args, **kwargs)
        @tf.function(reduce_retracing=True)
        @tf.custom_gradient
        def operation_with_gradient(subset, kwargs, *args):
            cache_, kwargs_ = _process_cache(cache.operation(*args, **kwargs), kwargs)
            cache_ = _nest_broadcast(cache_, shape=tf.shape(tf.nest.flatten(args)[0]))
            result = (
                tuple(operation_call(i, cache_, *args, **kwargs_) for i in subset) if isinstance(subset, list) 
                else operation_call(subset, cache_, *args, **kwargs_)
            )
            if isinstance(subset, list):
                @_no_variables
                def grad(*u):
                    u = tuple(tf.convert_to_tensor(_) if not isinstance(_, tf.Tensor) else _ for _ in u)
                    u_nested = tf.nest.pack_sequence_as(result, u)
                    u_block = tuple(tf.nest.flatten(n) for n in u_nested)
                    grads = [derivative_call(i, _u, cache_, *args, **kwargs_) for _u, i in zip(u_block, subset)]
                    grads = tuple(tf.nest.map_structure(lambda *row: tf.math.add_n(row), *grads))
                    return (_empty_gradient(subset), _empty_gradient(kwargs), *_fill_none_gradient(grads, args, fill=None))
            else:
                @_no_variables
                def grad(*u):
                    u = tuple(tf.convert_to_tensor(_) if not isinstance(_, tf.Tensor) else _ for _ in u)
                    grads = derivative_call(subset, u, cache_, *args, **kwargs_)
                    return (_empty_gradient(subset), _empty_gradient(kwargs), *_fill_none_gradient(grads, args, fill=None))
            return result, grad
        individual_signature = signature
        signature = signature.replace(parameters=[
            *(p for p in signature.parameters.values() if p.kind != p.VAR_KEYWORD), 
            inspect.Parameter(name='subset', kind=inspect.Parameter.KEYWORD_ONLY, default=tuple(range(rank)) if rank > 0 else 0),
            *(p for p in signature.parameters.values() if p.kind == p.VAR_KEYWORD)
        ])
        def operation(*args, **kwargs):
            subset = _process_subset(kwargs.pop('subset', tuple(range(rank)) if rank > 0 else 0), len(operators))
            return operation_with_gradient(subset, kwargs, *args)
        operation.__signature__ = signature
        derivative_signature = signature.replace(parameters=[
            inspect.Parameter(name=u_name, kind=inspect.Parameter.POSITIONAL_ONLY), 
            *signature.parameters.values()
        ])
        class derivative(metaclass=Operation):
            signature = derivative_signature
            def operation(u, /, *args, **kwargs):
                subset = _process_subset(kwargs.pop('subset', tuple(range(rank)) if rank > 0 else 0), len(operators))
                cache_, kwargs_ = _process_cache(cache.operation(*args, **kwargs), kwargs)
                cache_ = _nest_broadcast(cache_, shape=tf.shape(tf.nest.flatten(args)[0]))
                if isinstance(subset, list):
                    grads = [derivative_call(i, _u, cache_, *args, **kwargs_) for _u, i in zip(u, subset)]
                    return tuple(tf.nest.map_structure(lambda *row: tf.math.add_n(row), *grads))
                else:
                    return derivative_call(subset, u, cache_, *args, **kwargs_)
        gradient = _gradient_from_derivative(derivative, signature)
        __dict__ = locals()
        for i, (o, d) in enumerate(operators):
            __dict__['operation_%d' % i] = o
            __dict__['derivative_%d' % i] = d
            __dict__['gradient_%d' % i] = _gradient_from_derivative(d, semi_cached_signature)
        return __dict__ 
    @property
    def operations(cls):
        return [getattr(cls, 'operation_%d' % r) for r in range(cls.rank)]
    @property
    def derivatives(cls):
        return [getattr(cls, 'derivative_%d' % r) for r in range(cls.rank)]
    @property
    def gradients(cls):
        return [getattr(cls, 'gradient_%d' % r) for r in range(cls.rank)]
    @property
    def _operations(cls):
        return [getattr(cls, '_operation_%d' % r) for r in range(cls.rank)]
    @property
    def _derivatives(cls):
        return [getattr(cls, '_derivative_%d' % r) for r in range(cls.rank)]
    @property
    def _gradients(cls):
        return [getattr(cls, '_gradient_%d' % r) for r in range(cls.rank)]

class NoGradientWhere(Operation):
    _slots = ('condition', 'positive', 'negative', 'operation', 'signature')
    def __new__(meta, name, bases, attrs):
        if not({'condition', 'positive', 'negative'} <= set(attrs)):
            raise ValueError
        return super().__new__(meta, name, bases, attrs)
    @classmethod
    def _build(meta, _condition=None, _positive=None, _negative=None, _operation=None, _signature=None, **kwargs):
        if _operation is not None:
            raise ValueError
        if _signature is None:
            signature = _combine_signature(*(inspect.signature(_) for _ in (_condition, _positive, _negative) if _ is not None))
        else:
            signature = _signature if not callable(_signature) else inspect.signature(_signature)
        if isinstance(_condition, Operation):
            _condition = _condition._callable
        if isinstance(_positive, Operation):
            _positive = _positive._callable
        if isinstance(_negative, Operation):
            _negative = _negative._callable
        @wraps(_condition)
        def condition(*args, **kwargs):
            return _condition(*args, **kwargs)
        condition.__signature__ = signature
        @tf.function(reduce_retracing=True)
        @wraps(_positive)
        def positive(*args, **kwargs):
            return _positive(*args, **kwargs)
        positive.__signature__ = signature
        @tf.function(reduce_retracing=True)
        @wraps(_negative)
        def negative(*args, **kwargs):
            return _negative(*args, **kwargs)
        negative.__signature__ = signature
        @tf.function(reduce_retracing=True)
        def _operation(*args, **kwargs):
            cond = condition(*args, **kwargs)
            case1 = tf.reduce_all(cond)
            case2 = ~tf.reduce_any(cond)
            return tf.case(
                [
                    (case1, lambda: positive(*args, **kwargs)),
                    (case2, lambda: negative(*args, **kwargs))
                ], 
                default=lambda: tf.nest.map_structure(
                    lambda p, n: tf.where(cond, p, n), 
                    positive(*args, **kwargs), 
                    negative(*args, **kwargs)
                ),
                strict=True
            )
        def operation(*args, **kwargs):
            if any(_ is None for _ in tf.nest.flatten(args)):
                dummy = _spawn_dummy(args)
                args = tf.nest.map_structure(lambda _: _ if _ is not None else dummy, args)
            return _operation(*args, **kwargs)
        operation.__signature__ = signature
        return locals()

class StaticWhereOperation(Operation):
    _slots = ('condition', 'switch_case', 'positive', 'negative', 'operation', 'gradient', 'derivative', 'transform', 'signature')
    CONDITION = 'WHERE_OPERATION__CONDITION'
    CASE1 = 'WHERE_OPERATION__CASE1'
    CASE2 = 'WHERE_OPERATION__CASE2'
    def __new__(meta, name, bases, attrs):
        if not({'positive', 'negative'} <= set(attrs)):
            raise ValueError
        return super().__new__(meta, name, bases, attrs)
    @classmethod
    def _build(meta, _condition=None, _switch_case=None, _positive=None, _negative=None, _operation=None, _gradient=None, _derivative=None, _signature=None, _transform=None, **kwargs):
        if _operation is not None or _derivative is not None or _gradient is not None or _transform is not None:
            raise ValueError
        switch_case = bool(_switch_case)
        if _signature is None:
            signature = _combine_signature(*(inspect.signature(_) for _ in (_positive, _negative) if _ is not None))
        else:
            signature = _signature if not callable(_signature) else inspect.signature(_signature)
        if not switch_case:
            cached_signature = signature.replace(parameters=[
                *(p for p in signature.parameters.values() if p.kind != p.VAR_KEYWORD and p.name not in (meta.CONDITION, meta.CASE1, meta.CASE2)), 
                inspect.Parameter(name=meta.CONDITION, kind=inspect.Parameter.KEYWORD_ONLY, default=VOID),
                inspect.Parameter(name=meta.CASE1, kind=inspect.Parameter.KEYWORD_ONLY, default=VOID),
                inspect.Parameter(name=meta.CASE2, kind=inspect.Parameter.KEYWORD_ONLY, default=VOID),
                *(p for p in signature.parameters.values() if p.kind == p.VAR_KEYWORD)
            ])
        else:
            cached_signature = signature.replace(parameters=[
                *(p for p in signature.parameters.values() if p.kind != p.VAR_KEYWORD and p.name not in (meta.CONDITION, meta.CASE1, meta.CASE2)), 
                inspect.Parameter(name=meta.CONDITION, kind=inspect.Parameter.KEYWORD_ONLY, default=VOID),
                *(p for p in signature.parameters.values() if p.kind == p.VAR_KEYWORD)
            ])
        if _condition is None:
            signature = cached_signature
        u_name, derivative_signature = _derivative_signature(cached_signature)
        if isinstance(_positive, Operation):
            _positive = _positive._callable
        if isinstance(_negative, Operation):
            _negative = _negative._callable
        if _condition is not None and isinstance(_negative, Operation):
            _condition = _condition._callable
        condition = None
        if _condition is not None:
            condition = Operation.from_callable(_wrap_cache(Operation, tf.function(_condition, reduce_retracing=True)), signature=signature, path=kwargs['_path']['condition'])
        positive = Operation.from_callable(_wrap_cache(Operation, tf.function(_positive, reduce_retracing=True)), signature=signature, path=kwargs['_path']['positive'])
        negative = Operation.from_callable(_wrap_cache(Operation, tf.function(_negative, reduce_retracing=True)), signature=signature, path=kwargs['_path']['negative'])
        if not switch_case:
            @tf.function(reduce_retracing=True)
            @_wrap_operation
            def nograd_operation(*args, **kwargs):
                cond = kwargs[meta.CONDITION]
                case1 = kwargs[meta.CASE1] if meta.CASE1 in kwargs else tf.reduce_all(cond)
                case2 = kwargs[meta.CASE2] if meta.CASE2 in kwargs else ~tf.reduce_any(cond)
                return tf.case(
                    [
                        (case1, lambda: positive._operation(*args, **kwargs)),
                        (case2, lambda: negative._operation(*args, **kwargs))
                    ], 
                    default=lambda: tf.nest.map_structure(
                        lambda p, n: tf.where(cond, p, n), 
                        positive._operation(*args, **kwargs), 
                        negative._operation(*args, **kwargs)
                    ),
                    strict=True
                )
        else:
            @tf.function(reduce_retracing=True)
            @_wrap_operation
            def nograd_operation(*args, **kwargs):
                return tf.cond(
                    kwargs[meta.CONDITION], 
                    lambda: positive._operation(*args, **kwargs), 
                    lambda: negative._operation(*args, **kwargs)
                )
        class derivative(metaclass=StaticWhereOperation):
            _path = kwargs['_path']
            signature = derivative_signature
            def condition(*args, **kwargs):
                args = args[1:]
                cache = dict()
                if meta.CONDITION in kwargs:
                    cache[meta.CONDITION] = kwargs[meta.CONDITION]
                    if not switch_case:
                        cache[meta.CASE1] = kwargs[meta.CASE1]
                        cache[meta.CASE2] = kwargs[meta.CASE2]
                else:
                    if condition is None:
                        raise ValueError
                    cond = condition._operation(*args, **kwargs)
                    if not switch_case:
                        if meta.CASE1 in kwargs or meta.CASE2 in kwargs:
                            raise ValueError
                        cache[meta.CASE1] = tf.reduce_all(cond)
                        cache[meta.CASE2] = ~tf.reduce_any(cond)
                    else:
                        with tf.control_dependencies([tf.Assert(tf.rank(cond) == 0, ('',))]):
                            cond = tf.identity(cond)
                    cache[meta.CONDITION] = cond
                return cache
            locals()['switch_case'] = switch_case
            locals()['positive'] = lambda *args, **kwargs: positive.derivative._operation(*args, **kwargs)
            locals()['negative'] = lambda *args, **kwargs: negative.derivative._operation(*args, **kwargs)
        gradient = _gradient_from_derivative(derivative, signature, meta=Operation)
        transform = _process_transform(None)
        @tf.function(reduce_retracing=True)
        @tf.custom_gradient
        def operation_with_gradient(kwargs, *args):
            if condition is not None:
                cond = condition._operation(*args, **kwargs)
                if isinstance(cond, dict):
                    if set(cond) != ({meta.CONDITION} if switch_case else {meta.CONDITION, meta.CASE1, meta.CASE2}):
                        raise ValueError
                    kwargs.update(cond)
                else:
                    if not switch_case:
                        kwargs[meta.CASE1] = tf.reduce_all(cond)
                        kwargs[meta.CASE2] = ~tf.reduce_any(cond)
                    else:
                        with tf.control_dependencies([tf.Assert(tf.rank(cond) == 0, ('',))]):
                            cond = tf.identity(cond)
                    kwargs[meta.CONDITION] = cond
            elif not (({meta.CONDITION} if switch_case else {meta.CONDITION, meta.CASE1, meta.CASE2}) <= set(kwargs)):
                raise ValueError
            @_no_variables
            def grad(*u):
                u = tuple(tf.convert_to_tensor(_) if not isinstance(_, tf.Tensor) else _ for _ in u)
                return (_empty_gradient(kwargs), *_fill_none_gradient(derivative.operation(u, *args, **kwargs), args, fill=None))
            return nograd_operation(*args, **kwargs), grad
        def operation(*args, **kwargs):
            if any(_ is None for _ in tf.nest.flatten(args)):
                dummy = _spawn_dummy(args)
                args = tf.nest.map_structure(lambda _: _ if _ is not None else dummy, args)
            return operation_with_gradient(kwargs, *args)
        operation.__signature__ = signature
        return locals()

class WhereOperation(CachedOperation):
    _slots = ('condition', 'positive', 'negative', 'operation', 'gradient', 'derivative', 'cache', 'transform', 'signature')
    CONDITION = 'WHERE_OPERATION__CONDITION'
    CASE1 = 'WHERE_OPERATION__CASE1'
    CASE2 = 'WHERE_OPERATION__CASE2'
    def __new__(meta, name, bases, attrs):
        if 'rank' in attrs:
            raise ValueError
        attrs['rank'] = 2
        if not({'positive', 'negative'} <= set(attrs)):
            raise ValueError
        attrs['operations'] = (attrs['positive'], attrs['negative'])
        attrs['derivatives'] = (attrs.get('positive_derivative'), attrs.get('negative_derivative'))
        attrs['gradients'] = (attrs.get('positive_gradient'), attrs.get('negative_gradient'))
        return super().__new__(meta, name, bases, attrs)
    @classmethod
    def _build(meta, _condition=None, _positive=None, _negative=None, _operation=None, _signature=None, **kwargs):
        _cache_ = kwargs.pop('_cache', None)
        if _positive is None or _negative is None:
            raise ValueError
        if _condition is None and _cache_ is None:
            raise ValueError
        assert isinstance(_operation, tuple) and len(_operation) == 2 and _operation[0] is _positive and _operation[1] is _negative
        if _signature is None:
            if _cache_ is None or isinstance(_cache_, (list, tuple)):
                uncached_signature = _combine_signature(*(inspect.signature(_) for _ in (_condition, _positive, _negative) if _ is not None))
            else:
                uncached_signature = inspect.signature(_cache_)
        else:
            uncached_signature = _signature if not callable(_signature) else inspect.signature(_signature)
        if any(
            p.name in (meta.CONDITION, meta.CASE1, meta.CASE2) and (p.kind != p.KEYWORD_ONLY or p.default is not EMPTY) 
            for p in uncached_signature.parameters.values()
        ):
            raise ValueError
        uncached_signature = uncached_signature.replace(parameters=[
            *(p for p in uncached_signature.parameters.values() if p.kind != p.VAR_KEYWORD and p.name not in (meta.CONDITION, meta.CASE1, meta.CASE2)), 
            inspect.Parameter(name=meta.CONDITION, kind=inspect.Parameter.KEYWORD_ONLY, default=EMPTY),
            inspect.Parameter(name=meta.CASE1, kind=inspect.Parameter.KEYWORD_ONLY, default=EMPTY),
            inspect.Parameter(name=meta.CASE2, kind=inspect.Parameter.KEYWORD_ONLY, default=EMPTY),
            *(p for p in uncached_signature.parameters.values() if p.kind == p.VAR_KEYWORD)
        ])
        _cache_ = _wrap_cache(Operation, _cache_)
        _condition = _wrap_cache(Operation, _condition)
        def _cache(*args, **kwargs):
            c, kwds = _process_cache(_cache_(*args, **kwargs) if _cache_ is not None else {}, {})
            for key in (meta.CONDITION, meta.CASE1, meta.CASE2):
                if key in c:
                    kwds[key] = c.pop(key)
            if _condition is not None:
                kwargs = {key: val for key, val in kwargs.items() if key not in c} | kwds
                kwds[meta.CONDITION] = cond = _condition(*args, **c, **kwargs)
                kwds[meta.CASE1] = tf.reduce_all(cond)
                kwds[meta.CASE2] = ~tf.reduce_any(cond)
            assert meta.CONDITION in kwds and meta.CASE1 in kwds and meta.CASE2 in kwds
            assert meta.CONDITION not in c and meta.CASE1 not in c and meta.CASE2 not in c
            return c, kwds
        __dict__ = super()._build(_rank=2, _operation=_operation, _cache=_cache, _signature=uncached_signature, **(kwargs | dict(_path=kwargs['_path']['cached'])))
        (
            cached_positive, cached_negative, 
            cached_positive_derivative, cached_negative_derivative, cache
        ) = (
            __dict__[attr] for attr in (
                'operation_0', 'operation_1', 'derivative_0', 'derivative_1', 'cache'
            )
        )
        signature = __dict__['individual_signature']
        @_wrap_operation
        def cached_where_operation(cache, *args, **kwargs):
            cond, case1, case2 = kwargs[meta.CONDITION], kwargs[meta.CASE1], kwargs[meta.CASE2]
            return tf.case(
                [
                    (case1, lambda: cached_positive.operation(cache, *args, **kwargs)),
                    (case2, lambda: cached_negative.operation(cache, *args, **kwargs))
                ], 
                default=lambda: tf.nest.map_structure(
                    lambda p, n: tf.where(cond, p, n), 
                    cached_positive.operation(cache, *args, **kwargs), 
                    cached_negative.operation(cache, *args, **kwargs)
                ),
                strict=True
            )
        cached_where_operation.__signature__ = __dict__['semi_cached_signature']
        class cached_where_derivative(metaclass=StaticWhereOperation):
            _path = kwargs['_path']
            signature =  __dict__['semi_cached_derivative_signature']
            positive = cached_positive_derivative
            negative = cached_negative_derivative
        @tf.function(reduce_retracing=True)
        @tf.custom_gradient
        def operation_with_gradient(kwargs, *args):
            c, kws = _process_cache(cache.operation(*args, **kwargs), kwargs)
            c = _nest_broadcast(c, shape=tf.shape(tf.nest.flatten(args)[0]))
            @_no_variables
            def grad(*u):
                grads = cached_where_derivative.operation(u, c, *args, **kws)
                return (_empty_gradient(kwargs), *_fill_none_gradient(grads, args, fill=None))
            return cached_where_operation(c, *args, **kws), grad
        @Operation.from_callable(signature=signature, path=kwargs['_path']['where_operation'])
        def where(*args, **kwargs):
            return operation_with_gradient(kwargs, *args)
        operation, derivative, gradient = (getattr(where, attr) for attr in ('operation', 'derivative', 'gradient'))
        del where
        @Operation.from_callable(signature=signature, path=kwargs['_path']['condition'])
        def condition(*args, **kwargs):
            c, kws = cache(*args, **kwargs)
            return kws[meta.CONDITION]
        positive = Operation.from_callable(partial(__dict__['operation'], subset=tf.constant(0)), signature=signature, path=kwargs['_path']['positive'])
        negative = Operation.from_callable(partial(__dict__['operation'], subset=tf.constant(1)), signature=signature, path=kwargs['_path']['negative'])
        transform = __dict__['transform']
        return {key: val for key, val in locals().items() if key != '__dict__'}

class OrientedOperation(CachedOperation):
    _slots = (
        'operation', 'gradient', 'increasing_gradient', 'decreasing_gradient', 
        'derivative', #'oriented_derivative', 'non_oriented_derivative', 
        'cache', 'transform', 'signature'
    )
    ORIENTATION = 'ORIENTED_OPERATION__ORIENTATION'
    def __new__(meta, name, bases, attrs):
        return Operation.__new__(meta, name, bases, attrs)
    @classmethod
    def _build(meta, _operation=None, _gradient=None, _increasing_gradient=None, _decreasing_gradient=None, _derivative=None, **kwargs):
        if _derivative is not None:
            raise ValueError
        if _operation is None:
            raise ValueError
        if _increasing_gradient is None and _decreasing_gradient is None:
            raise ValueError
        cachable_operations = OrderedDict(zip(
            ('operation', 'gradient', 'increasing_gradient', 'decreasing_gradient'),
            (_operation, _gradient, _increasing_gradient, _decreasing_gradient)
        ))
        cachable_operations = OrderedDict((key, val) for key, val in cachable_operations.items() if val is not None)
        __dict__ = super()._build(
            _rank=len(cachable_operations),
            _operation=tuple(cachable_operations.values()), 
            _gradient=(None,) * len(cachable_operations), 
            _derivative=(None,) * len(cachable_operations), 
            **(kwargs | dict(_path=kwargs['_path']['cached']))
        )
        (
            cache, transform, signature, semi_cached_signature, semi_cached_derivative_signature
        ) = (
            __dict__[attr] for attr in (
                'cache', 'transform', 'individual_signature', 'semi_cached_signature', 'semi_cached_derivative_signature'
            )
        )
        cached_operations = {key: __dict__['operation_%d' % i] for i, key in enumerate(cachable_operations)}
        assert 'operation' in cached_operations and cached_operations['operation'] is __dict__['operation_0']
        uncached_operation = __dict__['operation_0']
        uncached_default_derivative = __dict__['derivative_0']
        uncached_default_increasing_gradient = _gradient_from_derivative(uncached_default_derivative, semi_cached_signature, dual=False)
        uncached_default_decreasing_gradient = _gradient_from_derivative(uncached_default_derivative, semi_cached_signature, dual=True)
        uncached_gradient = cached_operations.get('gradient', uncached_default_increasing_gradient)
        uncached_increasing_gradient = cached_operations.get('increasing_gradient', uncached_default_increasing_gradient)
        uncached_decreasing_gradient = cached_operations.get('decreasing_gradient', uncached_default_decreasing_gradient)
        uncached_non_oriented_derivative = _derivative_from_gradient(
            Operation, uncached_gradient._operation, transform=transform, is_cached=True,
            signature=semi_cached_derivative_signature, path=kwargs['_path']['uncached_non_oriented']
        ) if 'gradient' in cached_operations else uncached_default_derivative
        uncached_increasing_derivative = _derivative_from_gradient(
            Operation, uncached_increasing_gradient._operation, transform=transform, is_cached=True, 
            signature=semi_cached_derivative_signature, path=kwargs['_path']['uncached_increasing']
        )
        uncached_decreasing_derivative = _derivative_from_gradient(
            Operation, uncached_decreasing_gradient._operation, transform=transform, is_cached=True, 
            signature=semi_cached_derivative_signature, path=kwargs['_path']['uncached_decreasing']
        )
        class uncached_oriented_derivative(metaclass=StaticWhereOperation):
            signature = semi_cached_derivative_signature
            _path = kwargs['_path']
            def condition(u, /, cache, *args, **kwargs):
                u = tuple(tf.convert_to_tensor(_) if not isinstance(_, tf.Tensor) else _ for _ in u)
                assert isinstance(u, tuple) and len(u) == 1
                return u[0] > 0.
            positive = uncached_increasing_derivative._operation
            negative = uncached_decreasing_derivative._operation
        class uncached_derivative(metaclass=StaticWhereOperation):
            _path = kwargs['_path']
            signature = semi_cached_derivative_signature.replace(parameters=[
                *(p for p in semi_cached_derivative_signature.parameters.values() if p.kind != p.VAR_KEYWORD and p.name != meta.ORIENTATION), 
                inspect.Parameter(name=meta.ORIENTATION, kind=inspect.Parameter.KEYWORD_ONLY, default=_oriented_gradient),
                *(p for p in semi_cached_derivative_signature.parameters.values() if p.kind == p.VAR_KEYWORD)
            ])
            switch_case = True
            def condition(u, /, cache, *args, **kwargs):
                return kwargs.get(meta.ORIENTATION, _oriented_gradient)
            positive = uncached_oriented_derivative
            negative = uncached_non_oriented_derivative._operation
        @tf.function(reduce_retracing=True)
        @tf.custom_gradient
        def operation_with_gradient(kwargs, *args):
            orientation = kwargs.pop(meta.ORIENTATION, _oriented_gradient)
            c, kws = _process_cache(cache.operation(*args, **kwargs), kwargs)
            c = _nest_broadcast(c, shape=tf.shape(tf.nest.flatten(args)[0]))
            @_no_variables
            def grad(*u):
                u = tuple(tf.convert_to_tensor(_) if not isinstance(_, tf.Tensor) else _ for _ in u)
                grads = uncached_derivative.operation(u, c, *args, **kws, **{meta.ORIENTATION: orientation})
                return (_empty_gradient(kwargs), *_fill_none_gradient(grads, args, fill=None))
            return _stop_gradient(uncached_operation._operation(c, *args, **kws)), grad
        signature = signature.replace(parameters=[
            *(p for p in signature.parameters.values() if p.kind != p.VAR_KEYWORD and p.name != meta.ORIENTATION),  
            inspect.Parameter(name=meta.ORIENTATION, kind=inspect.Parameter.KEYWORD_ONLY, default=_oriented_gradient),
            *(p for p in signature.parameters.values() if p.kind == p.VAR_KEYWORD)
        ])
        def operation(*args, **kwargs):
            if any(_ is None for _ in tf.nest.flatten(args)):
                dummy = _spawn_dummy(args)
                args = tf.nest.map_structure(lambda _: _ if _ is not None else dummy, args)
            return operation_with_gradient(kwargs, *args)
        operation.__signature__ = signature
        derivative_signature = signature.replace(parameters=[
            inspect.Parameter(name=__dict__['u_name'], kind=inspect.Parameter.POSITIONAL_ONLY), 
            *signature.parameters.values()
        ])
        @Operation.from_callable(signature=derivative_signature, path=kwargs['_path']['derivative'])
        def derivative(u, /, *args, **kwargs):
            orientation = kwargs.pop(meta.ORIENTATION, _oriented_gradient)
            c, kws = _process_cache(cache.operation(*args, **kwargs), kwargs)
            c = _nest_broadcast(c, shape=tf.shape(tf.nest.flatten(args)[0]))
            return uncached_derivative.operation(u, c, *args, **kws, **{meta.ORIENTATION: orientation})
        gradient = _gradient_from_derivative(derivative, signature, dual=False, **{meta.ORIENTATION: False})
        increasing_gradient = _gradient_from_derivative(derivative, signature, dual=False, **{meta.ORIENTATION: True})
        decreasing_gradient = _gradient_from_derivative(derivative, signature, dual=True, **{meta.ORIENTATION: True})
        return {key: val for key, val in locals().items() if key != '__dict__'}

