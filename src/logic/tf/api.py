
import tensorflow as tf, numpy as np, typing, inspect

from functools import wraps

from .util import (
    partial, rpartial,
    _ones_like, _zeros_like, _process_estimation_args, _process_dot_args, _process_dot_op,
    _indicator, _coindicator, _sparse_broadcast_, _sparse_broadcast, _ragged_to_sparse_2d, 
    _sparse_to_ragged_2d, _sparse_gather_2d, sparse_gather, sparse_stack, _sparse_stack_repeat, 
    _sparse_broadcast_to, sparse_broadcast_to, sparse_restrict_to, sparse_broadcast, _matmul_expand, 
    _standard_sparse, _py_standard_sparse, _sparse_estimate, _convert_to_tensor, _process_axis
)
from .config import ncpu

from .abstract import LogicalTensor, LogicalScope, NoDeclaredScope, _api_transform, current_scope, current_domain, current_logic, current_ncpu
from .fuzzy import AbstractFuzzyTensor, FuzzyTensor, SparseFuzzyTensor, convert_to_fuzzy
from .collections.typing import TypedFuzzyTensor, TypedTensor, ContextName
from .collections.domain import StructuredDomain, LOSS
from .operation import infimum as _infimum, supremum as _supremum, compare as _compare, clip as _clip

#
# Here we patch `_convert_composite_tensor` from `tensorflow.python.framework.extension_type_field`
# in order to allow the automatic conversion into `LogicalTensor`.
#
import tensorflow.python.framework.extension_type_field as extension_type_field
_convert_composite_tensor_ = extension_type_field._convert_composite_tensor
_issubclass = extension_type_field._issubclass
_ConversionContext = extension_type_field._ConversionContext
def _convert_composite_tensor(value, expected_type, path, context):
    if context == _ConversionContext.SPEC:
        if not (isinstance(value, extension_type_field.type_spec.TypeSpec) and _issubclass(value.value_type, expected_type)):
            raise TypeError(value)
        return value
    if isinstance(value, expected_type):
        return value
    if not issubclass(expected_type, LogicalTensor):
        raise TypeError(f'{"".join(path)}: expected {expected_type.__name__!r}, got {type(value).__name__!r}')
    return expected_type._as_logical_tensor(value)
extension_type_field._convert_composite_tensor = _convert_composite_tensor

def _fuzzy_unary(*arg, method=False, compile=..., cast_kwargs=None):
    def decorator(fun):
        if method:
            def _fun(*args, arg__self=None, **kwargs):
                return fun(arg__self, *args, **kwargs)
        else:
            _fun = fun
        def fun_(x, *args, **kwargs):
            if isinstance(x, TypedFuzzyTensor):
                return x.apply(values=fun_(x.values), validate=False)
            if isinstance(x, FuzzyTensor):
                return type(x)(values=_fun(x.values, *args, **kwargs))
            if isinstance(x, SparseFuzzyTensor):
                return type(x)(
                    values=tf.sparse.map_values(rpartial(_fun, *args, **kwargs), x.values), 
                    default_value=_fun(x.default_value, *args, **kwargs)
                )
            raise NotImplementedError
        if compile:
            fun_ = tf.function(reduce_retracing=compile is ...)(fun_)
        if method:
            @wraps(fun)
            def fun__(self, *args, **kwargs):
                bound = inspect.signature(fun).bind(self, *args, **kwargs)
                # bound.apply_defaults()
                (self, x, *args), kwargs = bound.args, bound.kwargs
                x = convert_to_fuzzy(x)
                if cast_kwargs is not None:
                    for key, val in cast_kwargs.items():
                        if key in kwargs:
                            kwargs[key] = (
                                _convert_to_tensor(kwargs[key]) 
                                if val is ... else tf.cast(kwargs[key], val)
                            )
                return fun_(x, *args, **kwargs, arg__self=self)
        else:
            @wraps(fun)
            def fun__(*args, **kwargs):
                bound = inspect.signature(fun).bind(*args, **kwargs)
                # bound.apply_defaults()
                (x, *args), kwargs = bound.args, bound.kwargs
                x = convert_to_fuzzy(x)
                if cast_kwargs is not None:
                    for key, val in cast_kwargs.items():
                        if key in kwargs:
                            kwargs[key] = (
                                _convert_to_tensor(kwargs[key]) 
                                if val is ... else tf.cast(kwargs[key], val)
                            )
                return fun_(x, *args, **kwargs)
        return fun__
    return decorator(*arg) if arg else decorator

def _fuzzy_transform(*arg, sparse=None, sparse_assert=None, method=False, compile=..., cast_kwargs=None):
    def decorator(fun):
        if method:
            def _fun(*args, arg__self=None, **kwargs):
                return fun(arg__self, *args, **kwargs)
        else:
            _fun = fun
        def fun_(x, *args, **kwargs):
            if x is None:
                return _fun(x, *args, **kwargs)
            if isinstance(x, TypedFuzzyTensor):
                raise NotImplementedError
            if isinstance(x, FuzzyTensor):
                return FuzzyTensor(values=_fun(x.values, *args, **kwargs))
            if isinstance(x, SparseFuzzyTensor):
                if sparse is None:
                    raise NotImplementedError
                with tf.control_dependencies(
                    [] if sparse_assert is None else [tf.Assert(sparse_assert(x), ('',))]
                ):
                    return SparseFuzzyTensor(
                        values=(_fun if sparse is ... else sparse)(x.values, *args, **kwargs),
                        default_value=x.default_value
                    )
            raise NotImplementedError
        if compile:
            fun_ = tf.function(reduce_retracing=compile is ...)(fun_)
        if method:
            @wraps(fun)
            def fun__(self, *args, **kwargs):
                bound = inspect.signature(fun).bind(self, *args, **kwargs)
                # bound.apply_defaults()
                (self, x, *args), kwargs = bound.args, bound.kwargs
                if x is not None:
                    x = convert_to_fuzzy(x)
                if cast_kwargs is not None:
                    for key, val in cast_kwargs.items():
                        if key in kwargs:
                            kwargs[key] = (
                                _convert_to_tensor(kwargs[key]) 
                                if val is ... else tf.cast(kwargs[key], val)
                            )
                return fun_(x, *args, **kwargs, arg__self=self)
        else:
            @wraps(fun)
            def fun__(*args, **kwargs):
                bound = inspect.signature(fun).bind(*args, **kwargs)
                # bound.apply_defaults()
                (x, *args), kwargs = bound.args, bound.kwargs
                if x is not None:
                    x = convert_to_fuzzy(x)
                if cast_kwargs is not None:
                    for key, val in cast_kwargs.items():
                        if key in kwargs:
                            kwargs[key] = (
                                _convert_to_tensor(kwargs[key]) 
                                if val is ... else tf.cast(kwargs[key], val)
                            )
                return fun_(x, *args, **kwargs)
        return fun__
    return decorator(*arg) if arg else decorator

def _fuzzy_binary(*arg, sparse=None, sparse_py_cond=None, sparse_cond=None, method=False, compile=..., cast_kwargs=None):
    def decorator(fun):
        if method:
            def _fun(*args, arg__self=None, **kwargs):
                return fun(arg__self, *args, **kwargs)
        else:
            _fun = fun
        def fun_(x, y, *args, **kwargs):
            if isinstance(x, TypedFuzzyTensor) and isinstance(y, FuzzyTensor):
                y = x.apply(values=tf.broadcast_to(y, x._shape))
            elif isinstance(y, TypedFuzzyTensor) and isinstance(x, FuzzyTensor):
                x = y.apply(values=tf.broadcast_to(x, y._shape))
            if (
                (isinstance(x, TypedFuzzyTensor) and not isinstance(y, TypedFuzzyTensor))
            or  (not isinstance(x, TypedFuzzyTensor) and isinstance(y, TypedFuzzyTensor))
            ):
                raise TypeError
            if isinstance(x, TypedFuzzyTensor) and isinstance(y, TypedFuzzyTensor):
                x, y = TypedFuzzyTensor.broadcast(x, y)
                values = fun_(x.values, y.values, *args, **kwargs)
                return x.apply(values=values, validate=False)
            if (
                (isinstance(x, SparseFuzzyTensor) and isinstance(y, FuzzyTensor)) 
            or  (isinstance(y, SparseFuzzyTensor) and isinstance(x, FuzzyTensor))
            ):
                _fun_ = _fun
                if isinstance(y, SparseFuzzyTensor):
                    x, y, _fun_ = y, x, lambda a, b, *A, **K: _fun(b, a, *A, **K)
                xvalues, yvalues = x.values, y.values
                xrank, yrank = tf.rank(xvalues), tf.rank(yvalues)
                xshape, yshape = tf.shape(xvalues), tf.shape(yvalues)
                if xrank < yrank:
                    xvalues = tf.sparse.reshape(
                        xvalues, 
                        tf.concat([[1] * (yrank - xrank), xshape], 0)
                    )
                    yvalues = yvalues
                elif xrank > yrank:
                    xvalues = xvalues
                    yvalues = tf.reshape(
                        yvalues, 
                        tf.concat([[1] * (xrank - yrank), yshape], 0)
                    )
                else:
                    xvalues, yvalues = xvalues, yvalues
                default = _fun_(x.default_value, yvalues, *args, **kwargs)
                default_0, default_1 = tf.reduce_all(default == 0.), tf.reduce_all(default == 1.)
                with tf.control_dependencies([tf.Assert(
                    (xrank == yrank)
                &   tf.reduce_all(
                        (xshape[:yrank] == yshape[:xrank]) 
                    |   (yshape[:xrank] == 1) | (xshape[:yrank] == 1)
                    )
                &   (default_0 | default_1), 
                    ('',)
                )]):
                    xvalues = sparse_broadcast_to(xvalues, tf.maximum(xshape, yshape))
                    xshape = tf.shape(xvalues)
                    return SparseFuzzyTensor(
                        values=tf.SparseTensor(
                            values=_fun_(
                                xvalues.values,
                                tf.gather_nd(
                                    yvalues, 
                                    tf.where(tf.expand_dims(yshape > 1, 0), xvalues.indices, 0)
                                ),
                                *args, **kwargs
                            ),
                            indices=xvalues.indices,
                            dense_shape=tf.cast(xshape, 'int64')
                        ),
                        default_value=tf.cast(default_1, xvalues.dtype)
                    )
            if isinstance(x, FuzzyTensor) and isinstance(y, FuzzyTensor):
                return FuzzyTensor(values=_fun(x.values, y.values, *args, **kwargs))
            if isinstance(x, SparseFuzzyTensor) and isinstance(y, SparseFuzzyTensor):
                default_case = lambda: SparseFuzzyTensor(
                    values=sparse(x.values, y.values, *args, **kwargs),
                    default_value=_fun(x.default_value, y.default_value, *args, **kwargs)
                )
                special_case = lambda: SparseFuzzyTensor(
                    values=tf.sparse.map_values(
                        rpartial(_fun, *args, **kwargs), 
                        *sparse_broadcast(x.values, y.values, x.default_value, y.default_value)
                    ),
                    default_value=_fun(x.default_value, y.default_value, *args, **kwargs)
                )
                if sparse is None:
                    return special_case()
                if sparse_cond is None:
                    return default_case()
                if sparse_py_cond is not None and not sparse_py_cond(x, y):
                    return special_case()
                return tf.cond(sparse_cond(x, y), default_case, special_case)
            raise NotImplementedError
        if compile:
            fun_ = tf.function(reduce_retracing=compile is ...)(fun_)
        if method:
            @wraps(fun)
            def fun__(self, *args, **kwargs):
                bound = inspect.signature(fun).bind(self, *args, **kwargs)
                # bound.apply_defaults()
                (self, x, y, *args), kwargs = bound.args, bound.kwargs
                x = convert_to_fuzzy(x)
                y = convert_to_fuzzy(y)
                if cast_kwargs is not None:
                    for key, val in cast_kwargs.items():
                        if key in kwargs:
                            kwargs[key] = (
                                _convert_to_tensor(kwargs[key]) 
                                if val is ... else tf.cast(kwargs[key], val)
                            )
                return fun_(x, y, *args, **kwargs, arg__self=self)
        else:
            @wraps(fun)
            def fun__(*args, **kwargs):
                bound = inspect.signature(fun).bind(*args, **kwargs)
                # bound.apply_defaults()
                (x, y, *args), kwargs = bound.args, bound.kwargs
                x = convert_to_fuzzy(x)
                y = convert_to_fuzzy(y)
                if cast_kwargs is not None:
                    for key, val in cast_kwargs.items():
                        if key in kwargs:
                            kwargs[key] = (
                                _convert_to_tensor(kwargs[key]) 
                                if val is ... else tf.cast(kwargs[key], val)
                            )
                return fun_(x, y, *args, **kwargs)
        return fun__
    return decorator(*arg) if arg else decorator

def _fuzzy_combine(*arg, sparse=None, method=False, compile=..., cast_kwargs=None):
    def decorator(fun):
        if method:
            def _fun(*args, arg__self=None, **kwargs):
                return fun(arg__self, *args, **kwargs)
        else:
            _fun = fun
        def fun_(vals, *args, **kwargs):
            if any(isinstance(x, TypedFuzzyTensor) for x in vals):
                raise NotImplementedError
            if all(isinstance(x, SparseFuzzyTensor) or isinstance(x, FuzzyTensor) for x in vals):
                if all(isinstance(x, SparseFuzzyTensor) for x in vals) and sparse is not None:
                    default_value = vals[0].default_value
                    with tf.control_dependencies([
                        tf.Assert(tf.reduce_all([x.default_value == default_value for x in vals]), ('',))
                    ]):
                        return SparseFuzzyTensor(
                            values=sparse([x.values for x in vals], *args, **kwargs), 
                            default_value=default_value
                        )
                vals = [x if isinstance(x, FuzzyTensor) else FuzzyTensor(values=x.values) for x in vals]
                return FuzzyTensor(values=_fun([x.values for x in vals], *args, **kwargs))
            raise NotImplementedError
        if compile:
            fun_ = tf.function(reduce_retracing=compile is ...)(fun_)
        if method:
            @wraps(fun)
            def fun__(self, *args, **kwargs):
                bound = inspect.signature(fun).bind(self, *args, **kwargs)
                # bound.apply_defaults()
                (self, vals, *args), kwargs = bound.args, bound.kwargs
                vals = [convert_to_fuzzy(x) for x in vals]
                if cast_kwargs is not None:
                    for key, val in cast_kwargs.items():
                        if key in kwargs:
                            kwargs[key] = (
                                _convert_to_tensor(kwargs[key]) 
                                if val is ... else tf.cast(kwargs[key], val)
                            )
                return fun_(vals, *args, **kwargs, arg__self=self)
        else:
            @wraps(fun)
            def fun__(*args, **kwargs):
                bound = inspect.signature(fun).bind(*args, **kwargs)
                # bound.apply_defaults()
                (vals, *args), kwargs = bound.args, bound.kwargs
                vals = [convert_to_fuzzy(x) for x in vals]
                if cast_kwargs is not None:
                    for key, val in cast_kwargs.items():
                        if key in kwargs:
                            kwargs[key] = (
                                _convert_to_tensor(kwargs[key]) 
                                if val is ... else tf.cast(kwargs[key], val)
                            )
                return fun_(vals, *args, **kwargs)
        return fun__
    return decorator(*arg) if arg else decorator

def _fuzzy_estimation(*arg, domain='where', accept_none=False, method=False, compile=..., cast_kwargs=None, output_type='fuzzy'):
    def decorator(fun):
        if method:
            def _fun(*args, arg__self=None, **kwargs):
                return fun(arg__self, *args, **kwargs)
        else:
            _fun = fun
        def fun_(f, g, axis, /, **kwargs):
            if (
                (isinstance(f, TypedFuzzyTensor) and not isinstance(g, (TypedFuzzyTensor, type(None))))
            or  (not isinstance(f, TypedFuzzyTensor) and isinstance(g, TypedFuzzyTensor))
            ):
                raise TypeError
            if isinstance(f, TypedFuzzyTensor):
                if g is not None:
                    g = g.broadcast_to(f.context)
                if isinstance(axis, int):
                    values = fun_(f.values, g.values, axis, **kwargs)
                    size = tf.shape(f.context.keys)[0]
                    context = f.context.filter(tf.range(size) != axis % size)
                else:
                    return TypedFuzzyTensor(values=values, context=f.context.filter(tf.range(size) != axis % size), validate=False)
                    if not isinstance(axis, ContextName):
                        axis = ContextName.from_py(axis)
                    iaxis = f.context._index_of(axis.id)
                    with tf.control_dependencies([tf.Assert(iaxis >= 0, ('',))]):
                        values = fun_(f.values, g.values, iaxis, **kwargs)
                        context=f.context.remove([axis])
                if output_type == 'fuzzy':
                    return TypedFuzzyTensor(values=values, context=context, validate=False)
                if output_type == 'loss':
                    return TypedTensor(values=values, context=context, domain=LOSS, validate=False)
                if output_type is None:
                    return TypedTensor(values=values, context=context, validate=False)
                raise NotImplementedError
            else:
                axis = int(axis)
            if g is None:
                if not accept_none:
                    if isinstance(f, (FuzzyTensor, SparseFuzzyTensor)):
                        g = FuzzyTensor(values=tf.ones(tf.shape(f.values), dtype=f.values.dtype))
                    else:
                        raise TypeError
            with tf.control_dependencies(
                [tf.Assert(g.default_value == 0., ('',))] 
                if isinstance(g, SparseFuzzyTensor) else []
            ):
                if isinstance(g, SparseFuzzyTensor) and isinstance(f, (SparseFuzzyTensor, FuzzyTensor)):
                    values=_sparse_estimate(_fun, (), f.values, g.values, f.default_value, axis, **kwargs)
                else:
                    if isinstance(f, SparseFuzzyTensor):
                        f = f.dense
                    if isinstance(f, FuzzyTensor) and isinstance(g, FuzzyTensor):
                        values=_fun(f.values, g.values, axis=axis, **kwargs)
                    elif isinstance(f, FuzzyTensor) and (g is None or tf.is_tensor(g)):
                        values=_fun(f.values, g, axis=axis, **kwargs)
                    else:
                        raise NotImplementedError
                return FuzzyTensor(values=values) if output_type == 'fuzzy' else values
        if compile:
            fun_ = tf.function(reduce_retracing=compile is ...)(fun_)
        if method:
            @wraps(fun)
            def fun__(self, *args, **kwargs):
                bound = inspect.signature(fun).bind(self, *args, **kwargs)
                bound.apply_defaults()
                (self, *args), kwargs = bound.args, bound.kwargs
                if not (0 < len(args) <= 2):
                    raise ValueError
                if len(args) == 2:
                    f, g = args
                else:
                    (f,), g = args, kwargs.pop(domain)
                axis = kwargs.pop('axis')
                f = convert_to_fuzzy(f)
                if g is not None:
                    g = convert_to_fuzzy(g) if domain == 'where' else _convert_to_tensor(g)
                if cast_kwargs is not None:
                    for key, val in cast_kwargs.items():
                        if key in kwargs:
                            kwargs[key] = (
                                _convert_to_tensor(kwargs[key]) 
                                if val is ... else tf.cast(kwargs[key], val)
                            )
                return fun_(f, g, axis, **kwargs, arg__self=self)
        else:
            @wraps(fun)
            def fun__(*args, **kwargs):
                bound = inspect.signature(fun).bind(*args, **kwargs)
                bound.apply_defaults()
                args, kwargs = bound.args, bound.kwargs
                if not (0 < len(args) <= 2):
                    raise ValueError
                if len(args) == 2:
                    f, g = args
                else:
                    (f,), g = args, kwargs.pop(domain)
                axis = kwargs.pop('axis')
                f = convert_to_fuzzy(f)
                if g is not None:
                    g = convert_to_fuzzy(g) if domain == 'where' else _convert_to_tensor(g)
                if cast_kwargs is not None:
                    for key, val in cast_kwargs.items():
                        if key in kwargs:
                            kwargs[key] = (
                                _convert_to_tensor(kwargs[key]) 
                                if val is ... else tf.cast(kwargs[key], val)
                            )
                return fun_(f, g, axis, **kwargs)
        return fun__
    return decorator(*arg) if arg else decorator

def _convert_to_tf(_):
    return (
        _ if tf.is_tensor(_) or _ is None or isinstance(_, tf.experimental.ExtensionType) 
        else tf.convert_to_tensor(_)
    )

def _data_slice(i, batch_size, data):
    return data[i: i + batch_size] if isinstance(data, (tf.Tensor, tf.RaggedTensor, tf.experimental.BatchableExtensionType)) else data

def _predict_worker(fun, args, bkwargs, batch_size, scope, kwargs, i):
    with scope():
        args = tf.nest.map_structure(partial(_data_slice, i, batch_size), args)
        bkwargs = tf.nest.map_structure(partial(_data_slice, i, batch_size), bkwargs)
        return fun(*args, **bkwargs, **kwargs)

def _concat_remaining(result, remaining):
    return (
        tf.sparse.concat(0, [result, remaining]) if isinstance(result, tf.SparseTensor) 
        else tf.concat([result, remaining], 0)
    )

def _merge_batches(batches):
    if isinstance(batches, SparseFuzzyTensor):
        batches = type(batches)(values=batches.values, default_value=batches.default_value)
    if isinstance(batches, tf.SparseTensor):
        return tf.sparse.reshape(batches, tf.concat([[-1], tf.shape(batches)[2:]], 0))
    if isinstance(batches, tf.RaggedTensor):
        return batches.values
    return tf.reshape(batches, tf.concat([[-1], tf.shape(batches)[2:]], 0))

def _process_output_type(output_type):
    output_type_kwargs = dict()
    if isinstance(output_type, dict):
        output_type = dict(output_type)
        output_type, output_type_kwargs = output_type.pop('type', 'tensor'), output_type
    elif isinstance(output_type, tuple):
        output_type, output_type_kwargs = output_type
    if isinstance(output_type, str):
        if output_type == 'fuzzy_tensor':
            output_type = FuzzyTensor.Spec
            output_type_kwargs.setdefault('dtype', ...)
            output_type_kwargs.setdefault('shape', None)
        elif output_type == 'sparse_fuzzy_tensor':
            output_type = SparseFuzzyTensor.Spec
            output_type_kwargs.setdefault('dtype', ...)
            output_type_kwargs.setdefault('shape', None)
        elif output_type == 'tensor':
            output_type = tf.TensorSpec
            output_type_kwargs.setdefault('dtype', ...)
            output_type_kwargs.setdefault('shape', None)
        elif output_type == 'sparse_tensor':
            output_type = tf.SparseTensorSpec
            output_type_kwargs.setdefault('dtype', ...)
            output_type_kwargs.setdefault('shape', None)
        elif output_type == 'ragged_tensor':
            output_type = tf.RaggedTensorSpec
            output_type_kwargs.setdefault('dtype', ...)
            output_type_kwargs.setdefault('shape', None)
            output_type_kwargs.setdefault('ragged_rank', 0)
        else:
            raise NotImplementedError
    return output_type, output_type_kwargs

@tf.function(reduce_retracing=True)
def batch_predict(fun, *args, bkwargs=None, kwargs=None, batch_size=None, scope=None, processes=1, output_type='fuzzy_tensor'):
    scope = LogicalScope.spawn_from_nest(scope) if scope is not None else LogicalScope()
    if batch_size is None:
        with scope:
            return fun(*args, **kwargs)
    output_type, output_type_kwargs = _process_output_type(output_type)
    activation = None
    if issubclass(output_type, FuzzyTensor.Spec):
        output_type = tf.TensorSpec
        activation = FuzzyTensor
        _fuzzy_fun = fun
        def fun(*args_, **kwargs_):
            result = _fuzzy_fun(*args_, **kwargs_)
            if not isinstance(result, FuzzyTensor):
                raise RuntimeError
            return result.values
    if issubclass(output_type, tf.TensorSpec):
        output_type = tf.RaggedTensorSpec
        output_type_kwargs.setdefault('ragged_rank', 0)
    kwargs = {} if kwargs is None else dict(kwargs)
    bkwargs = (
        {} if bkwargs is None 
        else {_: kwargs.pop(_) for _ in bkwargs} if isinstance(bkwargs, (tuple, list)) and all(isinstance(_, str) for _ in bkwargs) 
        else dict(bkwargs)
    )
    flat_data = [_ for _ in tf.nest.flatten((args, bkwargs)) if isinstance(_, (tf.Tensor, tf.RaggedTensor, tf.experimental.BatchableExtensionType))]
    if not flat_data:
        raise TypeError
    size = tf.shape(flat_data[0])[0]
    if 'dtype' in output_type_kwargs and (output_type_kwargs['dtype'] is ... or output_type_kwargs['dtype'] is None):
        output_type_kwargs['dtype'] = flat_data[0].dtype
    with tf.control_dependencies([tf.Assert(tf.reduce_all([
        tf.shape(_)[0] == size for _ in flat_data[1:]
    ]), ('',))]):
        worker = partial(_predict_worker, fun, args, bkwargs, batch_size, scope, kwargs)
        result = tf.map_fn(
            fn=worker, elems=tf.range(0, size, batch_size),
            fn_output_signature=output_type(**output_type_kwargs),
            parallel_iterations=processes, 
        )
        result = tf.nest.map_structure(_merge_batches, result)
        if activation is not None:
            result = activation(result)
        return result

def _batchable(
    *arg, scope=..., method=False, cast_kwargs=None, bkwargs=None,
    output_type=lambda *args, **kwargs: 'fuzzy_tensor', 
    output_context=lambda *args, **kwargs: None
):
    def decorator(fun):
        signature = inspect.signature(fun)
        signature = signature.replace(parameters=[
            p for p in signature.parameters.values() if p.kind < p.VAR_KEYWORD
        ] + [
            inspect.Parameter(name='batch_size', default=None, kind=inspect.Parameter.KEYWORD_ONLY),
            inspect.Parameter(name='batch_processes', default=1, kind=inspect.Parameter.KEYWORD_ONLY),
            inspect.Parameter(name='cross', default=None, kind=inspect.Parameter.KEYWORD_ONLY)
        ] + [
            p for p in signature.parameters.values() if p.kind == p.VAR_KEYWORD
        ])
        if method:
            def _fun(*args, arg__self=None, **kwargs):
                return fun(arg__self, *args, **kwargs)
        else:
            _fun = fun
        def _fun_cross(I, arg__args=(), **kwargs):
            I = tf.unstack(I, num=len(arg__args), axis=1)
            args = (
                x[i] if isinstance(x, (FuzzyTensor, SparseFuzzyTensor))
                else tf.gather(x, i)
                for i, x in zip(I, arg__args)
            )
            return _fun(*args, **kwargs)
        def fun_(*args, **kwargs):
            batch_size = kwargs.pop('batch_size', None)
            cross = kwargs.pop('cross', None)
            processes = kwargs.pop('batch_processes', 1)
            if batch_size is None:
                return _fun(*args, **kwargs)
            _scope = None
            if scope is not None:
                try:
                    _scope = current_scope().nest
                except NoDeclaredScope:
                    _scope = LogicalScope().nest
                if scope is not ...:
                    _scope = {key: _scope[key] for key in ('meta', *scope)}
            if cast_kwargs is not None:
                for key, val in cast_kwargs.items():
                    if key in kwargs:
                        kwargs[key] = (
                            _convert_to_tensor(kwargs[key]) 
                            if val is ... else tf.cast(kwargs[key], val)
                            if not callable(val) else val(*args, **kwargs)
                        )
            if cross is None or cross is False:
                return batch_predict(
                    _fun, *args, kwargs=kwargs, batch_size=batch_size, scope=_scope, bkwargs=bkwargs,
                    processes=processes, output_type=output_type(*args, **kwargs)
                )
            sparse = cross is not True
            if cross is True:
                cross_shape = tf.stack([tf.shape(_, out_type='int64')[0] for _ in arg])
                cross = tf.transpose(tf.unravel_index(tf.range(tf.reduce_prod(cross_shape)), cross_shape))
            if not isinstance(cross, tf.Tensor) or not cross.dtype.is_integer:
                raise TypeError
            if 'arg__args' in kwargs:
                raise KeyError
            kwargs['arg__args'] = args
            shape = tf.stack([tf.shape(_, out_type='int64')[0] for _ in args])
            values = batch_predict(
                _fun_cross, cross, kwargs=kwargs, batch_size=batch_size, scope=_scope, bkwargs=bkwargs,
                processes=processes, output_type=output_type(*args, **kwargs)
            )
            values_shape = tf.concat([shape, tf.shape(values, out_type='int64')[1:]], 0)
            if sparse:
                fuzzy = False
                if isinstance(values, (FuzzyTensor, SparseFuzzyTensor)):
                    fuzzy = True
                    default_value = (
                        values.default_value if isinstance(values, SparseFuzzyTensor) 
                        else tf.constant(0, dtype=values.dtype)
                    )
                    values = values.values
                if isinstance(values, tf.Tensor):
                    values = tf.sparse.reorder(tf.SparseTensor(
                        values=values, indices=tf.cast(cross, 'int64'), dense_shape=values_shape
                    ))
                elif isinstance(values, tf.SparseTensor):
                    indices = tf.concat([tf.gather(tf.cast(cross, 'int64'), values.indices[:, :1]), values.indices[:, 1:]], 1)
                    values = tf.sparse.reorder(tf.SparseTensor(
                        values=values, indices=indices, dense_shape=values_shape
                    ))
                else:
                    raise RuntimeError
                if fuzzy:
                    values = (
                        SparseFuzzyTensor(values, default_value=default_value) 
                        if isinstance(values, tf.SparseTensor) 
                        else FuzzyTensor(values)
                    )
            else:
                values = (tf.sparse if isinstance(values, tf.SparseTensor) else tf).reshape(values, values_shape)
            return values
        if method:
            @wraps(fun)
            def fun__(self, *args, **kwargs):
                bound = signature.bind(self, *args, **kwargs)
                bound.apply_defaults()
                (self, *args), kwargs = bound.args, bound.kwargs
                args = tf.nest.map_structure(_convert_to_tf, args)
                if any(isinstance(_, TypedFuzzyTensor) for _ in args):
                    if not all(isinstance(_, TypedFuzzyTensor) or _ is None for _ in args):
                        raise TypeError
                    n_args = min((i for i, _ in enumerate(args) if _ is None), default=len(args))
                    if not all(args[i] is None for i in range(n_args, len(args))):
                        raise ValueError
                    args = TypedFuzzyTensor.broadcast(*args[:n_args])
                    context = output_context(*args, **kwargs, arg__self=self)
                    if not isinstance(kwargs.get('axis'), int):
                        axis = kwargs.pop('axis')
                        if not isinstance(axis, ContextName):
                            axis = ContextName.from_py(axis)
                        iaxis = args[0].context._index_of(axis.id)
                        with tf.control_dependencies([tf.Assert(iaxis >= 0, ('',))]):
                            kwargs['axis'] = tf.cast(iaxis, 'int32')
                    args = [_.values for _ in args]
                else:
                    context = output_context(*args, **kwargs, arg__self=self)
                result = fun_(*args, **kwargs, arg__self=self)
                if context is not None:
                    cross = kwargs.get('cross')
                    if cross is not None and cross is not False:
                        context_0 = type(context)(context.keys[:1], context.values[:1])
                        context_1 = type(context)(context.keys[1:], context.values[1:])
                        context = type(context)(
                            tf.concat([-tf.range(len(args), dtype=context.keys.dtype) - 2, context.keys[1:]], 0),
                            tf.concat([*(context.values[:1] for _ in args), context.values[1:]], 0),
                        )
                    result = TypedFuzzyTensor(result, context=context, validate=False)
                return result
        else:
            @wraps(fun)
            def fun__(*args, **kwargs):
                bound = signature.bind(*args, **kwargs)
                bound.apply_defaults()
                args, kwargs = bound.args, bound.kwargs
                args = tf.nest.map_structure(_convert_to_tf, args)
                if any(isinstance(_, TypedFuzzyTensor) for _ in args):
                    if not all(isinstance(_, TypedFuzzyTensor) or _ is None for _ in args):
                        raise TypeError
                    n_args = min((i for i, _ in enumerate(args) if _ is None), default=len(args))
                    if not all(args[i] is None for i in range(n_args, len(args))):
                        raise ValueError
                    args = TypedFuzzyTensor.broadcast(*args[:n_args])
                    context = output_context(*args, **kwargs)
                    if not isinstance(kwargs.get('axis'), int):
                        axis = kwargs.pop('axis')
                        if not isinstance(axis, ContextName):
                            axis = ContextName.from_py(axis)
                        iaxis = args[0].context._index_of(axis.id)
                        with tf.control_dependencies([tf.Assert(iaxis >= 0, ('',))]):
                            kwargs['axis'] = tf.cast(iaxis, 'int32')
                    args = [_.values for _ in args]
                else:
                    context = output_context(*args, **kwargs)
                result = fun_(*args, **kwargs)
                if context is not None:
                    cross = kwargs.get('cross')
                    if cross is not None and cross is not False:
                        context_0 = type(context)(context.keys[:1], context.values[:1])
                        context_1 = type(context)(context.keys[1:], context.values[1:])
                        context = type(context)(
                            tf.concat([-tf.range(len(args), dtype=context.keys.dtype) - 2, context.keys[1:]], 0),
                            tf.concat([*(context.values[:1] for _ in args), context.values[1:]], 0),
                        )
                    result = TypedFuzzyTensor(result, context=context, validate=False)
                return result
        fun__.__signature__ = signature
        return fun__
    return decorator(*arg) if arg else decorator

def _estimation_output_context(*args, axis=None, **kwargs):
    if not any(isinstance(_, TypedFuzzyTensor) for _ in args):
        return None
    context = args[0].context
    if isinstance(axis, int):
        size = tf.shape(context.keys)[0]
        return context.filter(tf.range(size) != axis % size)
    if not isinstance(axis, ContextName):
        axis = ContextName.from_py(axis)
    return context.remove([axis])

def _default_output_context(*args, **kwargs):
    if not any(isinstance(_, TypedFuzzyTensor) for _ in args):
        return None
    return args[0].context

@_fuzzy_binary
def infimum(x, y, /):
    return _infimum(x, y)

@_fuzzy_binary
def supremum(x, y, /):
    return _supremum(x, y)

@_fuzzy_unary
def additive_negation(x):
    return 1. - x

@_fuzzy_estimation(accept_none=True)
def reduce_inf(f, /, where=None, *, axis=-1, keepdims=False, normalize=..., processes=ncpu):
    if where is None:
        return tf.reduce_min(f, axis=axis, keepdims=keepdims)
    return 1. - reduce_sup(1. - f, where=where, axis=axis, keepdims=keepdims, normalize=normalize, processes=processes).values

@_fuzzy_estimation(accept_none=True)
@tf.function(reduce_retracing=True)
def reduce_sup(f, /, where=None, *, axis=-1, keepdims=False, normalize=..., processes=ncpu):
    if where is None:
        return tf.reduce_max(f, axis=axis, keepdims=keepdims)
    f, where, _ = _process_estimation_args(f, where, axis)
    if normalize is not ... and normalize is not None:
        from .normalization import as_normalization_tensor
        where = as_normalization_tensor(normalize)(where).values
    where = tf.math.divide_no_nan(where, tf.reduce_max(where, axis=axis, keepdims=True))
    return tf.reduce_max(_infimum(f, where), axis=axis, keepdims=keepdims)

@_batchable(scope=('logic', 'ncpu'), bkwargs=('normalize',), output_context=_estimation_output_context)
def fuzzy_inf(f, /, where=None, *, axis=-1, keepdims=False, normalize=..., processes=...):
    if processes is ...:
        processes = current_ncpu()
    return reduce_inf(f, where=where, axis=axis, keepdims=keepdims, normalize=normalize, processes=processes)

@_batchable(scope=('logic', 'ncpu'), bkwargs=('normalize',), output_context=_estimation_output_context)
def fuzzy_sup(f, /, where=None, *, axis=-1, keepdims=False, normalize=..., processes=...):
    if processes is ...:
        processes = current_ncpu()
    return reduce_sup(f, where=where, axis=axis, keepdims=keepdims, normalize=normalize, processes=processes)

@_batchable(scope=('logic', 'ncpu'), bkwargs=('normalize',), output_context=_estimation_output_context)
def fuzzy_all(f, /, where=None, *, axis=-1, keepdims=False, normalize=..., processes=...):
    if processes is ...:
        processes = current_ncpu()
    return current_logic().all(f, where=where, axis=axis, keepdims=keepdims, normalize=normalize, processes=processes)

@_batchable(scope=('logic', 'ncpu'), bkwargs=('normalize',), output_context=_estimation_output_context)
def fuzzy_any(f, /, where=None, *, axis=-1, keepdims=False, normalize=..., processes=...):
    if processes is ...:
        processes = current_ncpu()
    return current_logic().any(f, where=where, axis=axis, keepdims=keepdims, normalize=normalize, processes=processes)

@_batchable(scope=('logic', 'ncpu'), bkwargs=('normalize',), output_context=_default_output_context)
def fuzzy_conj(f, /, weight=None, *, axis=-1, probabilize=False, keepdims=False):
    return current_logic().conj(f, weight=weight, axis=axis, probabilize=probabilize, keepdims=keepdims)

@_batchable(scope=('logic', 'ncpu'), bkwargs=('normalize',), output_context=_default_output_context)
def fuzzy_disj(f, /, weight=None, *, axis=-1, probabilize=False, keepdims=False):
    return current_logic().disj(f, weight=weight, axis=axis, probabilize=probabilize, keepdims=keepdims)

@_batchable(scope=('logic', 'ncpu'), bkwargs=('normalize',), output_context=_estimation_output_context)
def fuzzy_aggregate(f, /, weight=None, *, axis=-1, alpha=0., beta=0., keepdims=False):
    return current_logic().aggregate(f, weight=weight, axis=axis, alpha=alpha, beta=beta, keepdims=keepdims)

@_batchable(scope=('logic', 'ncpu'), bkwargs=('normalize',), output_context=_estimation_output_context)
def fuzzy_coaggregate(f, /, weight=None, *, axis=-1, alpha=0., beta=0., keepdims=False):
    return current_logic().coaggregate(f, weight=weight, axis=axis, alpha=alpha, beta=beta, keepdims=keepdims)

@_batchable(scope=('logic', 'ncpu'), bkwargs=('normalize',), output_context=_estimation_output_context)
def fuzzy_dot(source, target, /, where=None, *, axis=-1, operation='*', estimation='sup', normalize=..., keepdims=False, processes=...):
    if processes is ...:
        processes = current_ncpu()
    return current_logic().dot(
        source, target, where=where, axis=axis, operation=operation, 
        estimation=estimation, normalize=normalize, keepdims=keepdims, processes=processes
    )

@_batchable(scope=('logic', 'ncpu'), bkwargs=('normalize',), output_context=_estimation_output_context)
def fuzzy_inclusion(source, target, /, *, axis=-1, normalize=..., keepdims=False, processes=...):
    if processes is ...:
        processes = current_ncpu()
    return current_logic().inclusion(source, target, axis=axis, normalize=normalize, keepdims=keepdims, processes=processes)

@_batchable(scope=('logic', 'ncpu'), bkwargs=('normalize',), output_context=_estimation_output_context)
def fuzzy_double_inclusion(source, target, /, *, axis=-1, normalize=..., alpha=0., beta=0., keepdims=False, processes=...):
    if processes is ...:
        processes = current_ncpu()
    return current_logic().double_inclusion(
        source, target, axis=axis, normalize=normalize, 
        alpha=alpha, beta=beta, keepdims=keepdims, processes=processes
    )

@_batchable(scope=('logic', 'ncpu'), bkwargs=('normalize',), output_context=_estimation_output_context)
def fuzzy_symmetric_inclusion(source, target, /, *, axis=-1, normalize=..., alpha=0., beta=0., keepdims=False, processes=...):
    if processes is ...:
        processes = current_ncpu()
    return current_logic().symmetric_inclusion(
        source, target, axis=axis, normalize=normalize, 
        alpha=alpha, beta=beta, keepdims=keepdims, processes=processes
    )

@_batchable(scope=('logic', 'ncpu'), bkwargs=('normalize',), output_context=_estimation_output_context)
def fuzzy_intersection(f, g, /, where=None, *, axis=-1, normalize=..., keepdims=False, processes=...):
    if processes is ...:
        processes = current_ncpu()
    return current_logic().intersection(f, g, where=where, axis=axis, normalize=normalize, keepdims=keepdims, processes=processes)

@_batchable(scope=('logic', 'ncpu'), bkwargs=('normalize',), output_context=_estimation_output_context)
def fuzzy_union(f, g, /, where=None, *, axis=-1, normalize=..., keepdims=False, processes=...):
    if processes is ...:
        processes = current_ncpu()
    return current_logic().union(f, g, where=where, axis=axis, normalize=normalize, keepdims=keepdims, processes=processes)

@_batchable(scope=('logic', 'ncpu'), bkwargs=('normalize',), output_context=_estimation_output_context)
def fuzzy_link(f, g, /, where=None, *, axis=-1, normalize=..., keepdims=False, processes=...):
    if processes is ...:
        processes = current_ncpu()
    return current_logic().link(f, g, where=where, axis=axis, normalize=normalize, keepdims=keepdims, processes=processes)

@_batchable(scope=('logic', 'ncpu'), bkwargs=('normalize',), output_context=_estimation_output_context)
def fuzzy_cover(f, g, /, where=None, *, axis=-1, normalize=..., keepdims=False, processes=...):
    if processes is ...:
        processes = current_ncpu()
    return current_logic().cover(f, g, where=where, axis=axis, normalize=normalize, keepdims=keepdims, processes=processes)

@_batchable(scope=('logic', 'ncpu'), bkwargs=('normalize',), output_context=_estimation_output_context)
def fuzzy_jaccard(f, g, /, where=None, *, axis=-1, normalize=..., keepdims=False, processes=...):
    if processes is ...:
        processes = current_ncpu()
    return current_logic().jaccard(f, g, where=where, axis=axis, normalize=normalize, keepdims=keepdims, processes=processes)

@_batchable(scope=('logic', 'ncpu'), bkwargs=('normalize',), output_context=_estimation_output_context)
def fuzzy_jaccard_inclusion(f, g, /, where=None, *, axis=-1, normalize=..., keepdims=False, processes=...):
    if processes is ...:
        processes = current_ncpu()
    return current_logic().jaccard_inclusion(f, g, where=where, axis=axis, normalize=normalize, keepdims=keepdims, processes=processes)

@_batchable(scope=('logic', 'ncpu'), bkwargs=('normalize',), output_context=_estimation_output_context)
def fuzzy_overlap(f, g, /, where=None, *, method='max', axis=-1, normalize=..., keepdims=False, processes=...):
    if processes is ...:
        processes = current_ncpu()
    return current_logic().overlap(f, g, where=where, method=method, axis=axis, normalize=normalize, keepdims=keepdims, processes=processes)

@_batchable(scope=('logic', 'ncpu'), bkwargs=('normalize',), output_context=_estimation_output_context)
def fuzzy_dice(f, g, /, where=None, *, axis=-1, normalize=..., keepdims=False, alpha=0., beta=0., processes=...):
    if processes is ...:
        processes = current_ncpu()
    return current_logic().dice(f, g, where=where, axis=axis, normalize=normalize, alpha=alpha, beta=beta, keepdims=keepdims, processes=processes)


_api_transform.update({
    'logical_not': (_ := lambda x: current_logic().negation(x)),
    'invert': _,
    'abs': (_ := tf.function(_fuzzy_unary(_clip))),
    'floor': (_ := tf.function(_fuzzy_unary(rpartial(_compare, 0., epsilon=0.)))),
    'negative': _,
    'ceil': (_ := tf.function(_fuzzy_unary(partial(_compare, 0., epsilon=0.)))),
    'positive': _,
    'round': tf.function(_fuzzy_unary(partial(_compare, 0.5, epsilon=0.))),
    'sqrt': lambda x: current_logic().exponentiation(x, 0.5),
    'square': lambda x: current_logic().exponentiation(x, 2.),
    'logical_and': (_ := infimum),
    'bitwise_and': _,
    'minimum': _,
    'logical_or': (_ := supremum),
    'bitwise_or': _,
    'maximum': _,
    'multiply': lambda x, y: current_logic().conjonction(x, y),
    'add': lambda x, y: current_logic().disjunction(x, y),
    'divide': (_ := lambda x, y: current_logic().implication(y, x)),
    'truediv': _,
    'subtract': lambda x, y: current_logic().difference(x, y),
    'logical_xor': (_ := lambda x, y: current_logic().multiply(x, y)),
    'bitwise_xor': _,
    'pow': lambda x, y: current_logic().pow(x, y),
    'reduce_min': lambda x, axis=-1, keepdims=False: reduce_inf(
        x, where=current_domain(), axis=axis, keepdims=keepdims, processes=current_ncpu()
    ),
    'reduce_max': lambda x, axis=-1, keepdims=False: reduce_sup(
        x, where=current_domain(), axis=axis, keepdims=keepdims, processes=current_ncpu()
    ),
    'reduce_all': lambda x, axis=-1, keepdims=False: current_logic().all(
        x, where=current_domain(), axis=axis, keepdims=keepdims, processes=current_ncpu()
    ),
    'reduce_any': lambda x, axis=-1, keepdims=False: current_logic().any(
        x, where=current_domain(), axis=axis, keepdims=keepdims, processes=current_ncpu()
    ),
    'reduce_prod': lambda x, axis=-1, keepdims=False: current_logic().conj(
        x, weight=None, axis=axis, keepdims=keepdims
    ),
    'reduce_sum': lambda x, axis=-1, keepdims=False: current_logic().disj(
        x, weight=None, axis=axis, keepdims=keepdims
    ),
    'reduce_mean': lambda x, axis=-1, keepdims=False: current_logic().disj(
        x, weight=None, probabilize=True, axis=axis, keepdims=keepdims
    ),
    'matmul': lambda x, y: current_logic().implication(
        current_logic().any(y, where=y, axis=-1, processes=current_ncpu()),
        current_logic().dot(
            tf.reshape(x, tf.concat([xshape := tf.shape(x), tf.ones_like((yshape := tf.shape(y))[1:])], 0)), 
            where := tf.reshape(y, tf.concat([tf.ones_like(xshape[:-1]), yshape], 0)),
            where=where, axis=len(x.shape) - 1, operation='*', estimation='any', processes=current_ncpu()
        )
    ),
    'floordiv': lambda x, y: current_logic().dot(
        tf.reshape(x, tf.concat([xshape := tf.shape(x), tf.ones_like((yshape := tf.shape(y))[1:])], 0)), 
        where := tf.reshape(y, tf.concat([tf.ones_like(xshape[:-1]), yshape], 0)),
        where=where, axis=len(x.shape) - 1, operation='/', estimation='all', processes=current_ncpu()
    ),
    'left_shift': lambda x, y: current_logic().corestrict(x, y),
    'right_shift': lambda x, y: current_logic().restrict(x, y),
    'concat': (_fuzzy_combine(tf.concat, sparse=lambda vals, axis, *args, **kwargs: tf.sparse.concat(axis, vals, *args, **kwargs))),
    'stack': (_fuzzy_combine(tf.stack, sparse=sparse_stack)),
    'tile': (_fuzzy_transform(tf.tile, sparse=None)),
    'repeat': (_fuzzy_transform(tf.repeat, sparse=None)),
    'expand_dims': (_fuzzy_transform(tf.expand_dims, sparse=tf.sparse.expand_dims)),
    'reshape': (_fuzzy_transform(tf.reshape, sparse=tf.sparse.reshape)),
    'transpose': (_fuzzy_transform(tf.transpose, sparse=lambda a, perm=None, *args, **kwargs: tf.sparse.transpose(a, perm=perm))),
    'broadcast_to': (_fuzzy_transform(tf.broadcast_to, sparse=sparse_broadcast_to)),
    'ones_like': (_fuzzy_transform(tf.ones_like, sparse=lambda input, dtype=None, **kwargs: tf.sparse.map_values(tf.ones_like, input))),
    'zeros_like': (_fuzzy_transform(tf.zeros_like, sparse=lambda input, dtype=None, **kwargs: tf.sparse.map_values(tf.zeros_like, input))),
    'cast': (_fuzzy_unary(tf.cast))
})
del _

_api_transform_ = {}
for name, fun in _api_transform.items():
    for mod in (tf, tf.math, tf.linalg, tf.bitwise, tf.experimental.numpy):
        if hasattr(mod, name):
            _api_transform_[getattr(mod, name).__module__, getattr(mod, name).__name__] = fun
del name, fun, mod

@tf.experimental.dispatch_for_unary_elementwise_apis(AbstractFuzzyTensor)
def _fuzzy_tensor_unary_elementwise_api_handler(api_func, x):
    try:
        api_func = _api_transform_[api_func.__module__, api_func.__name__]
    except KeyError:
        if isinstance(x, FuzzyTensor):
            return type(x)(values=api_func(x.values))
        if isinstance(x, SparseFuzzyTensor):
            return type(x)(
                values=tf.sparse.map_values(api_func, x.values), 
                default_value=api_func(x.default_value)
            )
        raise NotImplementedError
    else:
        return api_func(x)

@tf.experimental.dispatch_for_binary_elementwise_apis(AbstractFuzzyTensor, typing.Union[AbstractFuzzyTensor, tf.Tensor, tf.SparseTensor])
def _fuzzy_tensor_binary_elementwise_api_handler_fuzzy_tensor(api_func, x, y):
    try:
        api_func = _api_transform_[api_func.__module__, api_func.__name__]
    except KeyError:
        raise NotImplementedError(repr(api_func) + ': ' + api_func.__module__ + ': ' + api_func.__qualname__) from None
    return api_func(x, y)

@tf.experimental.dispatch_for_binary_elementwise_apis(typing.Union[tf.Tensor, tf.SparseTensor], AbstractFuzzyTensor)
def _fuzzy_tensor_binary_elementwise_api_handler_tensor_fuzzy(api_func, x, y):
    try:
        api_func = _api_transform_[api_func.__module__, api_func.__name__]
    except KeyError:
        raise NotImplementedError(repr(api_func) + ': ' + api_func.__module__ + ': ' + api_func.__qualname__) from None
    return api_func(x, y)

@tf.experimental.dispatch_for_binary_elementwise_apis(AbstractFuzzyTensor, typing.Union[np.ndarray, np.generic, float, int, bool, list, tuple])
def _fuzzy_tensor_binary_elementwise_api_handler_fuzzy_python(api_func, x, y):
    try:
        api_func = _api_transform_[api_func.__module__, api_func.__name__]
    except KeyError:
        raise NotImplementedError(repr(api_func) + ': ' + api_func.__module__ + ': ' + api_func.__qualname__) from None
    return api_func(x, tf.convert_to_tensor(y))

@tf.experimental.dispatch_for_binary_elementwise_apis(typing.Union[np.ndarray, np.generic, float, int, bool, list, tuple], AbstractFuzzyTensor)
def _fuzzy_tensor_binary_elementwise_api_handler_python_fuzzy(api_func, x, y):
    try:
        api_func = _api_transform_[api_func.__module__, api_func.__name__]
    except KeyError:
        raise NotImplementedError(repr(api_func) + ': ' + api_func.__module__ + ': ' + api_func.__qualname__) from None
    return api_func(tf.convert_to_tensor(x), y)

@tf.experimental.dispatch_for_api(tf.reduce_min)
def _fuzzy_tensor_reduce_min_api_handler(input_tensor: AbstractFuzzyTensor, axis=-1, keepdims=False):
    return _api_transform['reduce_min'](input_tensor, axis=axis, keepdims=keepdims)

@tf.experimental.dispatch_for_api(tf.reduce_max)
def _fuzzy_tensor_reduce_max_api_handler(input_tensor: AbstractFuzzyTensor, axis=-1, keepdims=False):
    return _api_transform['reduce_max'](input_tensor, axis=axis, keepdims=keepdims)

@tf.experimental.dispatch_for_api(tf.reduce_all)
def _fuzzy_tensor_reduce_all_api_handler(input_tensor: AbstractFuzzyTensor, axis=-1, keepdims=False):
    return _api_transform['reduce_all'](input_tensor, axis=axis, keepdims=keepdims)

@tf.experimental.dispatch_for_api(tf.reduce_any)
def _fuzzy_tensor_reduce_any_api_handler(input_tensor: AbstractFuzzyTensor, axis=-1, keepdims=False):
    return _api_transform['reduce_any'](input_tensor, axis=axis, keepdims=keepdims)

@tf.experimental.dispatch_for_api(tf.reduce_sum)
def _fuzzy_tensor_reduce_sum_api_handler(input_tensor: AbstractFuzzyTensor, axis=-1, keepdims=False):
    return _api_transform['reduce_sum'](input_tensor, axis=axis, keepdims=keepdims)

@tf.experimental.dispatch_for_api(tf.reduce_prod)
def _fuzzy_tensor_reduce_prod_api_handler(input_tensor: AbstractFuzzyTensor, axis=-1, keepdims=False):
    return _api_transform['reduce_prod'](input_tensor, axis=axis, keepdims=keepdims)

@tf.experimental.dispatch_for_api(tf.reduce_mean)
def _fuzzy_tensor_reduce_mean_api_handler(input_tensor: AbstractFuzzyTensor, axis=-1, keepdims=False):
    return _api_transform['reduce_mean'](input_tensor, axis=axis, keepdims=keepdims)

@tf.experimental.dispatch_for_api(tf.linalg.matmul)
def _fuzzy_tensor_matmul_api_handler(
    a: AbstractFuzzyTensor, b: typing.Union[AbstractFuzzyTensor, tf.Tensor, tf.SparseTensor, np.ndarray, list, tuple], 
    transpose_a=False, transpose_b=False, adjoint_a=False, adjoint_b=False, 
    a_is_sparse=False, b_is_sparse=False, output_type=None, grad_a=False, grad_b=False, name=None
):
    b = convert_to_fuzzy(b)
    if transpose_a:
        a = tf.transpose(a)
    if transpose_b:
        b = tf.transpose(b)
    return _api_transform['matmul'](a, b)

@tf.experimental.dispatch_for_api(tf.linalg.matmul)
def _fuzzy_tensor_matmul_api_handler_fuzzy_right(
    a: typing.Union[tf.Tensor, tf.SparseTensor, np.ndarray, list, tuple], b: AbstractFuzzyTensor, 
    transpose_a=False, transpose_b=False, adjoint_a=False, adjoint_b=False, 
    a_is_sparse=False, b_is_sparse=False, output_type=None, grad_a=False, grad_b=False, name=None
):
    a = convert_to_fuzzy(a)
    if transpose_a:
        a = tf.transpose(a)
    if transpose_b:
        b = tf.transpose(b)
    return _api_transform['matmul'](a, b)

@tf.experimental.dispatch_for_api(tf.concat)
def _fuzzy_tensor_concat_api_handler(values: typing.List[typing.Union[AbstractFuzzyTensor, tf.Tensor, tf.SparseTensor]], axis):
    return _api_transform['concat'](values, axis)

_stack = tf.stack
@tf.experimental.dispatch_for_api(tf.stack)
def _fuzzy_tensor_stack_api_handler(values: typing.List[typing.Union[AbstractFuzzyTensor, tf.Tensor, tf.SparseTensor]], axis=0):
    if all(isinstance(_, (tf.Tensor, tf.SparseTensor)) for _ in values):
        return _stack(values, axis)
    return _api_transform['stack'](values, axis)

@tf.experimental.dispatch_for_api(tf.unstack)
def _fuzzy_tensor_stack_api_handler(value: AbstractFuzzyTensor, num=None, axis=0):
    if isinstance(value, FuzzyTensor):
        cls = type(value)
        return [cls(_) for _ in tf.unstack(value.values, num=num, axis=axis)]
    raise NotImplementedError

@tf.experimental.dispatch_for_api(tf.tile)
def _fuzzy_tensor_reshape_api_handler(input: AbstractFuzzyTensor, multiples):
    return _api_transform['tile'](input, multiples)

@tf.experimental.dispatch_for_api(tf.repeat)
def _fuzzy_tensor_reshape_api_handler(input: AbstractFuzzyTensor, repeats, axis=None):
    return _api_transform['repeat'](input, repeats, axis=axis)

@tf.experimental.dispatch_for_api(tf.expand_dims)
def _fuzzy_tensor_expand_dims_api_handler(input: AbstractFuzzyTensor, axis):
    return _api_transform['expand_dims'](input, axis)

@tf.experimental.dispatch_for_api(tf.reshape)
def _fuzzy_tensor_reshape_api_handler(tensor: AbstractFuzzyTensor, shape):
    if isinstance(tensor, TypedFuzzyTensor):
        return tensor.reshape(shape)
    return _api_transform['reshape'](tensor, shape)

@tf.experimental.dispatch_for_api(tf.shape)
def _fuzzy_tensor_shape_api_handler(input: AbstractFuzzyTensor, out_type=None):
    if isinstance(input, TypedFuzzyTensor):
        return input.context
    if isinstance(input, (FuzzyTensor, SparseFuzzyTensor)):
        return tf.shape(input.values, out_type=out_type)
    if isinstance(input, Normalization.Item):
        return tf.cast(input.shape, out_type)
    raise NotImplementedError

@tf.experimental.dispatch_for_api(tf.size)
def _fuzzy_tensor_size_api_handler(input: AbstractFuzzyTensor, out_type=None):
    if isinstance(input, TypedFuzzyTensor):
        return input.context.size
    if isinstance(input, (FuzzyTensor, SparseFuzzyTensor)):
        return tf.size(input.values, out_type=out_type)
    if isinstance(input, Normalization.Item):
        return tf.reduce_prod(tf.cast(input.shape, out_type))
    raise NotImplementedError

@tf.experimental.dispatch_for_api(tf.rank)
def _fuzzy_tensor_rank_api_handler(input: AbstractFuzzyTensor):
    if isinstance(input, TypedFuzzyTensor):
        return input.context.rank
    if isinstance(input, (FuzzyTensor, SparseFuzzyTensor)):
        return tf.rank(input.values)
    if isinstance(input, Normalization.Item):
        return tf.size(input.shape)
    raise NotImplementedError

@tf.function(reduce_retracing=True)
def _compiled_where(condition, x, y):
    if x is None and y is None:
        if isinstance(condition, (FuzzyTensor, SparseFuzzyTensor)):
            if condition.values.dtype.name != 'bool':
                raise ValueError
            if isinstance(condition, SparseFuzzyTensor):
                if condition.default_value.dtype.name != 'bool':
                    raise ValueError
                with tf.control_dependencies([tf.Assert(~condition.default_value, ('',))]):
                    return tf.gather(condition.values.indices, tf.where(condition.values.values)[:, 0])
            return tf.where(condition.values)
        raise NotImplementedError
    if all(isinstance(arg, (FuzzyTensor, SparseFuzzyTensor)) for arg in (condition, x, y)):
        if condition.values.dtype.name != 'bool':
            raise ValueError
        if sum(isinstance(arg, SparseFuzzyTensor) for arg in (condition, x, y)) not in (0, 3):
            raise ValueError
        if isinstance(condition, SparseFuzzyTensor):
            if condition.default_value.dtype.name != 'bool':
                raise ValueError
            values = tf.sparse.map_values(tf.where, condition.values, x.values, y.values)
            default_value = tf.cond(condition.default_value, lambda: x.default_value, lambda: y.default_value)
            return SparseFuzzyTensor(values=values, default_value=default_value)
        return FuzzyTensor(values=tf.where(condition.values, x.values, y.values))
    raise NotImplementedError

def _where(condition, x, y):
    condition = convert_to_fuzzy(condition)
    x = convert_to_fuzzy(x) if x is not None else x
    y = convert_to_fuzzy(y) if y is not None else y
    return _compiled_where(condition, x, y)

@tf.experimental.dispatch_for_api(tf.where)
def _fuzzy_tensor_where_api_handler(
    condition: AbstractFuzzyTensor, 
    x: typing.Union[AbstractFuzzyTensor, tf.Tensor, tf.SparseTensor, np.ndarray, np.generic, float, int, bool, list, tuple, type(None)] = None, 
    y: typing.Union[AbstractFuzzyTensor, tf.Tensor, tf.SparseTensor, np.ndarray, np.generic, float, int, bool, list, tuple, type(None)] = None, 
):
    return _where(condition, x, y)

@tf.experimental.dispatch_for_api(tf.where)
def _fuzzy_tensor_where_api_handler_x(
    condition: typing.Union[tf.Tensor, tf.SparseTensor, np.ndarray, np.generic, float, int, bool, list, tuple], 
    x: AbstractFuzzyTensor = None, 
    y: typing.Union[AbstractFuzzyTensor, tf.Tensor, tf.SparseTensor, np.ndarray, np.generic, float, int, bool, list, tuple] = None, 
):
    return _where(condition, x, y)

@tf.experimental.dispatch_for_api(tf.where)
def _fuzzy_tensor_where_api_handler_y(
    condition: typing.Union[tf.Tensor, tf.SparseTensor, np.ndarray, np.generic, float, int, bool, list, tuple], 
    x: typing.Union[tf.Tensor, tf.SparseTensor, np.ndarray, np.generic, float, int, bool, list, tuple] = None, 
    y: AbstractFuzzyTensor = None, 
):
    return _where(condition, x, y)

@tf.experimental.dispatch_for_api(tf.transpose)
def _fuzzy_tensor_transpose_api_handler(a: AbstractFuzzyTensor, perm=None, conjugate=False):
    if isinstance(a, TypedFuzzyTensor):
        return a.transpose(perm)
    return _api_transform['transpose'](a, perm=perm)

@tf.experimental.dispatch_for_api(tf.broadcast_to)
def _fuzzy_tensor_broadcast_to_api_handler(input: AbstractFuzzyTensor, shape):
    if isinstance(input, TypedFuzzyTensor):
        return input.broadcast_to(shape)
    return _api_transform['broadcast_to'](input, shape)

