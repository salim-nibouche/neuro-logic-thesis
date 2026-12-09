
import tensorflow as tf, numpy as np, inspect, types
from tensorflow import keras

from typing import Union, TypeVar
from types import MappingProxyType
from functools import _c3_merge, wraps
from contextlib import contextmanager

from ..util import VariableNamespace
from ..operation import config
from ..negator import AdditiveNegator

from .typing import Identifier, Sequence, Mapping, NestedNode, DTYPE, FLOATING, TENSOR, SCALAR, SEQUENCE, _typing
from .nest import NestedType, Nested, TensorModule, _tls, _register_nest_alias, Nest, STATE, NESTED, TENSOR_MODULE
from .activation import _get_activation, Activation, ActivationBase
from .layer import Layer, Weight, LAYER, WEIGHT
from .model import Model, MODEL

_type = type

def _sorted(args):
    return sorted(args, key=lambda t: (type(t).__qualname__, (t.__qualname__ if isinstance(t, type) else str(t))))

def _filter_register(register, type):
    return {key: cls for key, cls in register.items() if issubclass(cls, type)}

class LogicLayer(Layer, TensorModule):
    nest_signature = Layer.nest_signature | {STATE: {
        '_type': TypeVar('type', bound='self.type'),
        '_args': tuple[_typing.NestNode, ...],
        '_kwargs': dict[Identifier, _typing.NestNode],
        **{key: val for key, val in Layer.nest_signature[STATE].items() if key != '**'}
    }}
    _attributes = ('_type', '_args', '_kwargs', *filter(....__ne__, Layer._attributes))
    _nest_methods = Layer._nest_methods | dict(call=dict(compile=False, scope='tensor_scope'))
    from ..abstract import LogicalTensor as type
    register = {}
    alias = {}
    static_build = True
    def __init__(
        self, 
        /, 
        type: Union[None, str, TypeVar('type', bound='self.type')] = None, 
        *args: tuple[NestedNode, ...],
        dtype: DTYPE|FLOATING = None,
        **kwargs: dict[Identifier, NestedNode]
    ):
        meta = _type(self)
        cls = (
            meta.register[type] if isinstance(type, str) 
            else type if type is not None 
            else meta.type
        )
        if not issubclass(cls, meta.type):
            raise ValueError
        signature = inspect.signature(cls)
        kwargs = {key: val for key, val in kwargs.items() if val is not inspect._void}
        super_kwargs = {'activity_regularizer', 'regularizer', 'trainable', 'dtype', 'autocast', 'name'} & set(kwargs)
        super_kwargs = {key: kwargs.pop(key) for key in super_kwargs}
        for alias, key in _type(self).alias.items():
            if alias in kwargs:
                kwargs[key] = kwargs.pop(alias)
        super().__init__(dtype=dtype, **super_kwargs)
        if any(p.name == 'dtype' for p in signature.parameters.values()):
            kwargs['dtype'] = dtype
        bound = signature.bind(*args, **kwargs)
        for attr in ('args', 'kwargs', 'arguments', 'signature'):
            setattr(self, '_' + attr, getattr(bound, attr))
        self._type = cls
        for attr, w in self._arguments.items():
            if (isinstance(w, Weight) 
            and isinstance(w.initializer, str) 
            and w.initializer == 'default'
            ):
                w.initializer = tf.cast(getattr(cls, attr), dtype)
    def _set_state(self, state):
        super()._set_state(state)
        self._signature = signature = inspect.signature(state['_type'])
        bound = signature.bind(*state['_args'], **state['_kwargs'])
        self._arguments = bound.arguments
    @classmethod
    def _tensor_from_state(cls, state, cache):
        return state['_type'](*state['_args'], **state['_kwargs'])
    def __getattr__(self, attr):
        try:
            return object.__getattribute__(self, '_arguments')[attr]
        except KeyError:
            return object.__getattribute__(self, attr)
    class Proxy(Layer.Proxy, TensorModule.Proxy):
        def __init__(self, cls, struct, nest=None):
            struct = struct.copy()
            struct[STATE] = state = struct[STATE].copy()
            _args, _kwargs, _type = (state[_] for _ in ('_args', '_kwargs', '_type'))
            signature = inspect.signature(_type)
            bound = signature.bind(*_args, **_kwargs)
            state.update(bound.arguments)
            super().__init__(cls, struct, nest)

_register_nest_alias(
    logic_layer=LogicLayer
)

class LOGIC_LAYER(LAYER, TENSOR_MODULE):
    __slots__ = ('__tensor_init__',)
    __meta_kwargs__ = dict(autoinit='__auto_init__', tensorinit='__tensor_init__')
    __meta_base__ = LogicLayer
    def __init__(self, *args, meta=None, tensorinit=..., **kwargs):
        if meta == 'tensor':
            if tensorinit is not ...:
                raise ValueError
            self.__init__(*args, tensorinit=True, **kwargs)
            return
        if tensorinit is not ... and tensorinit is not False and tensorinit is not True:
            raise TypeError
        super().__init__(*args, meta=meta, **kwargs)
        object.__setattr__(self, '__tensor_init__', tensorinit)
    class _dynamic_method_type(type):
        class Base:
            def class_call(attr, cls, obj):
                raise NotImplementedError
            def instance_call(attr, self, obj):
                raise NotImplementedError
            def __get__(self, obj, cls=None):
                return (
                    types.MethodType(self.class_call, cls) if obj is None 
                    else types.MethodType(self.instance_call, obj)
                )
        def __new__(meta, name, bases, attrs):
            if not any(issubclass(_, meta.Base) for _ in bases):
                bases = (*bases, meta.Base)
            return super().__new__(meta, name, bases, attrs)
    class _is_instance_type(metaclass=_dynamic_method_type):
        def class_call(attr, cls, obj):
            return isinstance(obj, (cls.__meta_base__, cls.__meta_base__.type))
        def instance_call(attr, self, obj):
            meta = self.__meta__
            return isinstance(obj, (
                (meta, meta.type) if self.__tensor_init__ is ...
                else meta.type if self.__tensor_init__
                else meta
            ))
    is_instance = _is_instance_type()
    class _cast_type(metaclass=_dynamic_method_type):
        def class_call(attr, cls, obj):
            if cls.is_instance(obj):
                return obj
            raise TypeError
        def instance_call(attr, self, obj):
            if self.is_instance(obj):
                return obj
            raise TypeError
    cast = _cast_type()
    def instanciate(self):
        cls = self.__meta__
        args, kwargs = self.__args__, self.__kwargs__
        if self.__tensor_init__ is True:
            if issubclass(cls, MixedLogicLayer):
                raise TypeError
            if 'type' in kwargs:
                kwargs = dict(kwargs)
                type = kwargs.pop('type')
            elif args:
                type, *args = args
            else:
                type = None
            cls = (
                cls.register[type] if isinstance(type, str) 
                else cls.type if type is None 
                else cls
            )
            if not(isinstance(cls, _type) and issubclass(cls, self.__meta__.type)):
                raise TypeError
        return cls(*args, **kwargs)

class MixedLogicLayer(LogicLayer):
    from ..aggregated import (
        AggregatedLogicalTensor as type, 
        _aggregator_register as aggregator_register,
        _cast_register as cast_register
    )
    register = {}
    aggregator_register = frozenset(aggregator_register)
    cast_register = frozenset(cast_register)
    def __init__(
        self, 
        /, 
        layers: tuple[LogicLayer, ...], 
        *, 
        method: Union[None, dict[Identifier, aggregator_register]] = None, 
        property: Union[None, dict[Identifier, aggregator_register]] = None, 
        attribute: Union[None, dict[Identifier, aggregator_register]] = None, 
        cast: Union[None, dict[Identifier, cast_register]] = None, 
        **kwargs
    ):
        super().__init__(
            type=None,
            tensors=layers,
            weight=WEIGHT(
                shape=len(layers),
                activation='expm', 
                initializer='zeros', 
                constraint='non_neg'
            ),
            method=method, 
            property=property, 
            attribute=attribute, 
            cast=cast,
            **kwargs
        )

_register_nest_alias(
    mixed_logic_layer=MixedLogicLayer
)

_tnorm_names = {
    'aczel-alsina', 'dombi', 'frank',
    'godel', 'hamacher', 'linear', 'lukasiewicz',
    'minimum', 'product', 'schweizer-sklar', 'sigmoid',
    'soft_product', 'sugeno-weber', 'yager'
}
_additive_tnorm_names = {
    'aczel-alsina', 'dombi', 'frank',
    'hamacher', 'linear', 'lukasiewicz',
    'product', 'schweizer-sklar', 'sigmoid',
    'soft_product', 'sugeno-weber', 'yager'
}
_0d_tnorm_names = {
    'godel', 'linear', 'lukasiewicz',
    'minimum', 'product', 'sigmoid', 'soft_product'
}
_nilpotent_tnorm_names = {
    'linear', 'lukasiewicz', 'yager', 'sugeno-weber'
}

def _is_additive(t):
    if isinstance(t, TNORM):
        if issubclass(t.__meta__, AdditiveTNormModel):
            return True
        t = t.type
        return t is not None and _is_additive(t)
    if isinstance(t, TNormModel):
        if isinstance(t, MixedTNormModel):
            return isinstance(t, MixedAdditiveTNormModel)
        return _is_additive(t.type)
    if isinstance(t, TNormModel.type):
        return isinstance(t, AdditiveTNormModel.type)
    if isinstance(t, (tuple, list)):
        return all(map(_is_additive, t))
    if t in ('additive', 'nilpotent', 'piecewise', 'pseudo'):
        return True
    if isinstance(t, type):
        return issubclass(t, AdditiveTNormModel.type)
    if isinstance(t, str):
        return t in _additive_tnorm_names
    raise TypeError(t)

def _is_nilpotent(t):
    if isinstance(t, TNORM):
        arguments = t.__arguments__
        t = arguments['type']
        if t is None:
            return False
        if _is_nilpotent(t):
            return True
        if t == 'pseudo' or (isinstance(t, _type) and issubclass(t, PseudoAdditiveModel.type)):
            alpha, beta = (arguments[_] for _ in ('alpha', 'beta'))
            if not isinstance(alpha, (TNormModel, TNORM)):
                alpha = TNORM(**alpha) if isinstance(alpha, dict) else TNORM(*alpha)
            if not isinstance(beta, (TNormModel, TNORM)):
                beta = TNORM(**beta) if isinstance(beta, dict) else TNORM(*beta)
            return _is_nilpotent(alpha) and _is_nilpotent(beta)
        return False
    if isinstance(t, TNormModel):
        if isinstance(t, MixedTNormModel):
            return isinstance(t, MixedAdditiveTNormModel) and all(map(_is_nilpotent, t.tensors))
        if _is_nilpotent(t.type):
            return True
        if t.type == 'pseudo' or (isinstance(t.type, _type) and issubclass(t.type, PseudoAdditiveModel.type)):
            return _is_nilpotent(t.alpha) and _is_nilpotent(t.beta)
        return False
    if isinstance(t, TNormModel.type):
        if isinstance(t, MixedTNormModel.type):
            return isinstance(t, MixedAdditiveTNormModel.type) and all(map(_is_nilpotent, t.tensors))
        if _is_nilpotent(_type(t)):
            return True
        if isinstance(t, PseudoAdditiveModel.type):
            return _is_nilpotent(t.alpha) and _is_nilpotent(t.beta)
        return False
    if isinstance(t, (tuple, list)):
        return all(map(_is_nilpotent, t))
    if t in ('additive', 'nilpotent', 'piecewise'):
        return True
    if isinstance(t, type):
        return issubclass(t, (PiecewiseAdditiveModel.type, *(
            TNormModel.register[_] for _ in _nilpotent_tnorm_names
        )))
    if isinstance(t, str):
        return t in _nilpotent_tnorm_names
    raise TypeError

class TNormModel(LogicLayer):
    from ..tnorm import TNormTensor as type, _tnorm_register as register
    register = {
        key: cls for key, cls in register.items() 
        if key in _tnorm_names
    }
    _nest_methods = LogicLayer._nest_methods | {
        _: dict(compile=False, tensor_method=True, scope='tensor_scope') for _ in (
            'operation', 'residuum', 'infimum', 'supremum', 'conjonction', 'disjunction', 
            'implication', 'difference', 'equivalence', 'coequivalence', 'cosymmetric_difference', 'symmetric_difference'
        )
    }
    _u_default = dict(
        constraint=('min_max', 10.),
        initializer='default', default_clip=(-1., 1.), default_noise=...,
        autoinit=True
    )
    _scale_default = dict(
        shape=(), initializer='zeros', activation='exp', 
        constraint=('min_max', 5.), trainable=False,
        autoinit=True
    )
    def __init__(
        self, 
        /, 
        type: Union[None, str, TypeVar('type', bound='self.type')] = None, 
        *,
        u: Union[None, TENSOR|FLOATING, WEIGHT(**_u_default)] = ...,
        scale: Union[None, TENSOR|FLOATING, WEIGHT(**_scale_default)] = None,
        **kwargs
    ):
        if isinstance(u, Weight) and not u.shape:
            register = _type(self).register
            _0d = type in _0d_tnorm_names or (isinstance(type, _type) and issubclass(type, tuple(
                register[_] for _ in _0d_tnorm_names
            )))
            u.shape = (int(not _0d),)
        super().__init__(type=type, u=u, scale=scale, **kwargs)
    @property
    def is_additive(self):
        return _is_additive(self)
    @property
    def is_nilpotent(self):
        return _is_nilpotent(self)
    def call(self, /, input, *, training=False):
        if not isinstance(input, (tuple, list)):
            input = tf.unstack(input, axis=-1, num=2)
        if len(input) != 2:
            raise ValueError
        return self.tensor(*input)

class AdditiveTNormModel(TNormModel):
    from ..tnorm import AdditiveTNormTensor as type, _tnorm_register as register
    register = {
        key: cls for key, cls in register.items() 
        if key in _additive_tnorm_names
    }
    _nest_methods = TNormModel._nest_methods | {
        _: dict(tensor_method=True, compile=False, scope='tensor_scope') for _ in (
            'g', 'ginv', 'g_', 'ginv_', 'bound', 'is_bounded',
            'crossentropy', 'conj', 'disj', 'sparse_conj', 'sparse_disj', 
            'aggregate', 'coaggregate',  'loss_negation', 'loss_disjunction', 
            'exp', 'log', 'expm1', 'log1p', 'tanh', 
            'sigmoid', 'sigmoid_inverse', 'softmax'
        )
    }
    def compute_layer_regularization(self, /, *, universality=None, regularity=None, convexity=None): #TODO: make more general and avaiable for subsumption 
        loss = []
        if universality is not None:
            num = 30
            tnorm = as_tnorm_tensor('product', dtype='float32')
            a = tf.range(num, dtype='float32') / float(num)
            a, b = tf.expand_dims(a, 0), tf.expand_dims(a, 1)
            u = 1. - tf.reduce_min(tnorm.residuum(tf.minimum(a, b), self.tensor.bbot(a, b)).values)
            loss.append(u * universality)
        if regularity is not None:
            loss.append(self.tensor.regularity_regularization() * regularity)
        if convexity is not None:
            loss.append(self.tensor.convexity_regularization() * convexity)
        if not loss:
            return
        if len(loss) == 1:
            return loss[0]
        return loss

class TNORM(LOGIC_LAYER):
    __meta_base__ = TNormModel
    def __init__(self, *args, meta=None, **kwargs):
        if meta == 'mixed':
            meta = (
                'mixed_additive_tnorm' 
                if issubclass(_type(self).__meta_base__, AdditiveTNormModel) 
                else 'mixed_tnorm'
            )
        elif meta == 'piecewise':
            meta = 'piecewise_additive_tnorm'
        elif meta == 'pseudo':
            meta = 'pseudo_additive'
        if meta is None:
            type = kwargs.get('type', args[0] if args else None)
            if isinstance(type, (list, tuple)) or type in ('additive', 'nilpotent'):
                meta = MixedAdditiveTNormModel if _is_additive(type) else MixedTNormModel
            else:
                meta = (
                    _type(self).__meta_base__
                        if type is None
                    else PiecewiseAdditiveModel 
                        if type == 'piecewise' 
                        or (isinstance(type, _type) and issubclass(type, PiecewiseAdditiveModel.type))
                    else PseudoAdditiveModel 
                        if type == 'pseudo' 
                        or (isinstance(type, _type) and issubclass(type, PseudoAdditiveModel.type))
                    else AdditiveTNormModel 
                        if _is_additive(type)
                    else TNormModel
                )
        super().__init__(*args, meta=meta, **kwargs)
    @property
    def is_additive(self):
        return _is_additive(self)
    @property
    def is_nilpotent(self):
        return _is_nilpotent(self)

class ADDITIVE_TNORM(TNORM):
    __meta_base__ = AdditiveTNormModel

class NILPOTENT_TNORM(ADDITIVE_TNORM):
    __standard__ = False
    def __init__(self, *args, meta=None, autoinit=..., tensorinit=..., **kwargs):
        validate = args or kwargs or meta is not None
        if meta in ('mixed', 'mixed_additive', 'mixed_additive_tnorm', MixedAdditiveTNormModel):
            type = kwargs.get('type', args[0] if args else None)
            if type is None:
                if 'type' in kwargs or not args:
                    kwargs['type'] = 'nilpotent'
                else:
                    args[0] = 'nilpotent'
        super().__init__(*args, meta=meta, autoinit=autoinit, tensorinit=tensorinit, **kwargs)
        if validate and not self.is_nilpotent:
            raise ValueError
    class _is_instance_type(ADDITIVE_TNORM._is_instance_type):
        def class_call(attr, cls, obj):
            return super().class_call(cls, obj) and _is_nilpotent(obj)
        def instance_call(attr, self, obj):
            return super().instance_call(self, obj) and _is_nilpotent(obj)
    is_instance = _is_instance_type()

class MixedTNormModel(TNormModel, MixedLogicLayer):
    from ..aggregated import AggregatedTNorm as type
    _sub_model_type = TNormModel
    register = None
    _default_type = tuple(_tnorm_names - {'linear', 'minimum'})
    _u_default = dict(
        shape=(1,), constraint=('min_max', 10.),
        initializer='default', default_clip=(-1., 1.), default_noise=...,
        autoinit=False
    )
    _scale_default = dict(
        shape=(), initializer='zeros', activation='exp', 
        constraint=('min_max', 5.), trainable=False,
        autoinit=False
    )
    def __init__(
        self, 
        /, 
        type: Union[
            None, str, TypeVar('type', bound='self.type'), 
            tuple[Union[str, TypeVar('type', bound='self.type')], ...]
        ] = None, 
        *,
        u: Union[None, TENSOR|FLOATING, WEIGHT(**_u_default)] = ...,
        scale: Union[None, TENSOR|FLOATING, WEIGHT(**_scale_default)] = None,
        dtype: DTYPE|FLOATING = None,
        trainable: bool = True,
        **kwargs
    ):
        if type is None:
            type = _type(self)._default_type
        if isinstance(type, (str, _type)):
            if type == 'additive':
                type =  list(_additive_tnorm_names - {'linear'})
            elif type == 'nilpotent':
                type = list(_nilpotent_tnorm_names - {'linear'})
            else:
                type = [type]
        if isinstance(u, WEIGHT):
            u.__auto_init__ = True
        if isinstance(scale, WEIGHT):
            scale.__auto_init__ = True
        register = TNormModel.register
        sub_model_type = _type(self)._sub_model_type
        def is_0d(_):
            return _ in _0d_tnorm_names or (isinstance(_, _type) and issubclass(_, tuple(
                register[_] for _ in _0d_tnorm_names
            )))
        layers = [
            sub_model_type(
                type=t, **(dict(u=u) if not is_0d(t) else dict(u=None)), 
                scale=scale, dtype=dtype, trainable=trainable
            )
            for t in _sorted(type)
        ]
        super(TNormModel, self).__init__(
            layers, dtype=dtype, trainable=trainable, **kwargs
        )

class MixedAdditiveTNormModel(MixedTNormModel, AdditiveTNormModel):
    from ..aggregated import AggregatedAdditiveTNorm as type
    register = None
    _sub_model_type = AdditiveTNormModel
    _default_type = 'additive'

class PiecewiseAdditiveModel(AdditiveTNormModel):
    from ..tnorm import PiecewiseAdditiveTNormTensor as type, _tnorm_register as register
    register = _filter_register(register, type)
    _length_default = dict(
        activation='exp', initializer='default', 
        constraint=('min_max', 5.), autoinit=True
    )
    _split_default = dict(
        activation='partition', initializer='zeros', 
        constraint=('min_max', 5.), autoinit=True
    )
    _bound_default = dict(
        shape=(), activation='exp', initializer='zeros', 
        constraint=('min_max', 5.), autoinit=True
    )
    def __init__(
        self, 
        /, 
        num: int, 
        *,
        length: WEIGHT(**_length_default) = ..., 
        split: Union[None, TENSOR|SEQUENCE|FLOATING, WEIGHT(**_split_default)] = None,
        initializer: Union[None, ADDITIVE_TNORM(autoinit=True)] = None, 
        bound: Union[None, TENSOR|SCALAR|FLOATING, WEIGHT(**_bound_default)] = None, 
        scale: Union[None, TENSOR|SCALAR|FLOATING, WEIGHT(**_bound_default)] = None,
        type: Union[
            None, str, TypeVar('type', bound='self.type'), 
            tuple[Union[str, TypeVar('type', bound='self.type')], ...]
        ] = None, 
        dtype: DTYPE|FLOATING = None,
        **kwargs
    ):
        length.shape = (num,)
        if isinstance(split, Weight):
            split.shape = (num,)
            if split.activation is None or split.activation.method != 'partition':
                raise TypeError
            split.build()
        elif tf.is_tensor(split):
            with tf.control_dependencies([
                tf.Assert(tf.size(split) == num + 1, ('',))
            ]):
                split = tf.cast(split, dtype)
        length_section = (
            (lambda _: _) if length.activation is None
            else length.activation.section
        )
        if initializer is None and split is None:
            length.initializer = length_section(1. / num)
        else:
            initial_split = (
                tf.range(1., num + 1., dtype=dtype) / float(num) if split is None
                else split[1:] if tf.is_tensor(split)
                else split.tensor[1:]
            )
            if initializer is None:
                initializer = TNORM(type='linear', tensorinit=True).instanciate()
            if isinstance(initializer, AdditiveTNormModel):
                if not initializer._built:
                    initializer.build()
                initializer = initializer.tensor
            values = initializer.g(initial_split)[::-1]
            _bound = initializer.bound
            _bound = tf.cond(
                tf.math.is_finite(_bound), lambda: _bound,
                lambda: 2. * values[-1] - values[-2]
            )
            values = tf.concat([values, [_bound]], 0)
            length.initializer = length_section(values[1:] - values[:-1])
        if bound is not None and scale is not None:
            raise ValueError
        if isinstance(bound, Weight) and bound.shape != ():
            raise ValueError
        if tf.is_tensor(bound):
            with tf.control_dependencies([
                tf.Assert((bound > 0.) & tf.math.is_finite(bound), ('',))
            ]):
                bound = tf.cast(bound, dtype)
        if isinstance(scale, Weight) and scale.shape != ():
            raise ValueError
        if tf.is_tensor(scale):
            with tf.control_dependencies([
                tf.Assert((scale > 0.) & tf.math.is_finite(scale), ('',))
            ]):
                scale = tf.cast(scale, dtype)
        super(TNormModel, self).__init__(
            type=type, length=length, split=split, bound=bound, scale=scale,
            dtype=dtype, **kwargs
        )

class PseudoAdditiveModel(AdditiveTNormModel):
    from ..tnorm import PseudoAdditiveTNormTensor as type, _tnorm_register as register
    register = _filter_register(register, type)
    def __init__(
        self, 
        /, 
        alpha: ADDITIVE_TNORM(autoinit=False) = inspect._empty, 
        beta: ADDITIVE_TNORM(autoinit=False) = inspect._void, 
        *,
        type: Union[
            None, str, TypeVar('type', bound='self.type'), 
            tuple[Union[str, TypeVar('type', bound='self.type')], ...]
        ] = None, 
        **kwargs
    ):
        if beta is inspect._void:
            if not isinstance(alpha, ADDITIVE_TNORM):
                raise TypeError
            beta = alpha.copy()
        if isinstance(alpha, ADDITIVE_TNORM):
            alpha = alpha.instanciate()
        if isinstance(beta, ADDITIVE_TNORM):
            beta = beta.instanciate()
        super(TNormModel, self).__init__(type=type, alpha=alpha, beta=beta, **kwargs)

_register_nest_alias(
    tnorm=TNormModel, mixed_tnorm=MixedTNormModel,
    additive_tnorm=AdditiveTNormModel, additive=AdditiveTNormModel, 
    mixed_additive_tnorm=MixedAdditiveTNormModel, mixed_additive=MixedAdditiveTNormModel,
    piecewise_additive_tnorm=PiecewiseAdditiveModel, piecewise_additive=PiecewiseAdditiveModel,
    pseudo_additive=PseudoAdditiveModel, pseudo_additive_tnorm=PseudoAdditiveModel
)

class ReciprocalModel(LogicLayer):
    from ..restriction import Reciprocal as type, _reciprocal_register as register
    _nest_methods = LogicLayer._nest_methods | {
        _: dict(tensor_method=True, compile=False, scope='tensor_scope') for _ in ('upper', 'lower')
    }
    def call(self, /, input, *, training=False):
        return self.tensor(input)

class RECIPROCAL(LOGIC_LAYER):
    __meta_base__ = ReciprocalModel

class RestrictionModel(LogicLayer):
    from ..restriction import Restriction as type, _restriction_register as register
    _nest_methods = LogicLayer._nest_methods | {
        _: dict(tensor_method=True, compile=False, scope='tensor_scope') for _ in (
            'restrict', 'corestrict', 'multiply', 'pow', 'transform'
        )
    }
    def __init__(
        self, 
        /,
        type: Union[None, str, TypeVar('type', bound='self.type')] = None,
        *,
        delta: ADDITIVE_TNORM = inspect._void, 
        bot: ADDITIVE_TNORM = inspect._void, 
        bbot: Union[None, ADDITIVE_TNORM] = inspect._void,
        tnorm: TNORM = inspect._void, 
        reciprocal: RECIPROCAL = inspect._void, 
        **kwargs
    ):
        super().__init__(
            type=type, 
            delta=delta, bot=bot, bbot=bbot,
            tnorm=tnorm, reciprocal=reciprocal,
            **kwargs
        )
    def call(self, /, input, *, training=False):
        if not isinstance(input, (tuple, list)):
            input = tf.unstack(input, axis=-1, num=2)
        if len(input) != 2:
            raise ValueError
        return self.tensor(*input)

class MultiplicationRestrictionModel(RestrictionModel):
    from ..restriction import MultiplicationRestriction as type, _restriction_register as register
    register = _filter_register(register, type)

def _convert_to_restriction(item):
    if item is inspect._void or isinstance(item, (RestrictionModel, RestrictionModel.type, RESTRICTION)):
        return item
    if isinstance(item, AdditiveTNormModel.type):
        return MultiplicationRestrictionModel.type(delta=item)
    if isinstance(item, AdditiveTNormModel):
        return MultiplicationRestrictionModel(delta=item)
    if isinstance(item, ADDITIVE_TNORM):
        return RESTRICTION(
            delta=item, meta='multiplication', 
            autoinit=item.__auto_init__,
            tensorinit=item.__tensor_init__
        )
    raise TypeError(item)

_register_nest_alias(
    restriction=RestrictionModel, multiplication=MultiplicationRestrictionModel,
    reciprocal=ReciprocalModel
)

class RESTRICTION(LOGIC_LAYER):
    __meta_base__ = RestrictionModel
    def instanciate(self):
        cls = self.__meta__
        args, kwargs = tf.nest.map_structure(
            lambda _: _.instanciate() if isinstance(_, LOGIC_LAYER) else _, 
            (self.__args__, self.__kwargs__)
        )
        return cls(*args, **kwargs)

class NormalizationModel(LogicLayer):
    from ..normalization import Normalization as type, _normalization_register as register
    _nest_methods = LogicLayer._nest_methods | {
        _: dict(tensor_method=True, compile=False, scope='tensor_scope') for _ in ('compute',)
    }
    def call(self, /, input, *, training=False):
        return self.tensor(input, restriction='product')

class DensityNormalizationModel(NormalizationModel):
    from ..normalization import DensityNormalization as type, _normalization_register as register
    register = _filter_register(register, type)
    _fuzzy_weight_default = dict(
        shape=(), activation='sigmoid',
        initializer='zeros', autoinit=True
    )
    def __init__(
        self, 
        /, 
        type: Union[
            None, str, TypeVar('type', bound='self.type'), 
            tuple[Union[str, TypeVar('type', bound='self.type')], ...]
        ] = None, 
        *, 
        kernel: str = 'gaussian', 
        bandwidth: Union[
            TENSOR|SCALAR|FLOATING, 
            WEIGHT(
                shape=(), activation='exp', initializer='zeros', 
                constraint=('min_max', 5.), autoinit=True
            )
        ] = 1., 
        discretize: Union[None, TENSOR|SCALAR|FLOATING] = None, 
        discretize_ratio: Union[None, TENSOR|SCALAR|FLOATING] = None, 
        transform: ADDITIVE_TNORM(autoinit=True) = dict(type='soft_product', tensorinit=True), 
        groupby: Union[TENSOR, None] = None, 
        groupweight: Union[
            None,
            TENSOR|FLOATING, 
            WEIGHT(activation='softmax', initializer='zeros', autoinit=True)
        ] = None, 
        groupnormalize: Union[None, TENSOR|SCALAR|FLOATING, WEIGHT(**_fuzzy_weight_default)] = None, 
        adapt: Union[
            None, 
            TENSOR|SCALAR|FLOATING, 
            tuple[str, TENSOR|SCALAR|FLOATING, WEIGHT(**_fuzzy_weight_default)], 
            tuple[str, str, TENSOR|SCALAR|FLOATING, WEIGHT(**_fuzzy_weight_default)],
            WEIGHT(**_fuzzy_weight_default)
        ] = None, 
        adaptscale: Union[
            None, str, TENSOR|SCALAR|FLOATING, 
            tuple[str, TENSOR|SCALAR|FLOATING, WEIGHT(**_fuzzy_weight_default)],
            WEIGHT(**_fuzzy_weight_default)
        ] = None, 
        pow: Union[
            None, 
            TENSOR|SCALAR|FLOATING, 
            WEIGHT(
                shape=(), activation='exp', initializer='zeros', 
                constraint=('min_max', 5.), autoinit=True
            )
        ] = None, 
        processes: Union[None, int] = None,
        **kwargs
    ):
        _kwargs = locals()
        _kwargs = {_: _kwargs[_] for _ in (
            'kernel', 'bandwidth', 'discretize', 'discretize_ratio', 'transform', 
            'groupby', 'groupweight', 'groupnormalize', 
            'adapt', 'adaptscale', 'pow', 'processes'
        )}
        super().__init__(type=type, **_kwargs, **kwargs)

_register_nest_alias(
    normalization=NormalizationModel, 
    density_normalization=DensityNormalizationModel
)

class NORMALIZATION(LOGIC_LAYER):
    __meta_base__ = NormalizationModel
    def __init__(self, *args, meta=None, **kwargs):
        if meta is None:
            type = kwargs.get('type', args[0] if args else None)
            if type == 'density' or (isinstance(type, _type) and issubclass(type, DensityNormalization)):
                meta = DensityNormalizationModel
        super().__init__(*args, meta=meta, **kwargs)

class MeasureModel(LogicLayer):
    from ..estimation import MeasureTensor as type, _measure_register as register
    _nest_methods = LogicLayer._nest_methods | {
        _: dict(compile=False, scope='tensor_scope') for _ in ('atom', 'cumul')
    }
    _atom_default = _total_default = dict(
        initializer='zeros', activation='exp', autoinit=True
    )
    _total_default = _total_default | dict(shape=(), constraint=('min_max', 5.))
    def __init__(
        self, 
        /, 
        type: Union[None, str, TypeVar('type', bound='self.type')] = None,
        atom: Union[None, TENSOR|FLOATING, WEIGHT(**_atom_default)] = None, 
        *,
        normalize: Union[None, NORMALIZATION(autoinit=True)] = None,
        total: Union[TENSOR|FLOATING, WEIGHT(**_total_default)] = inspect._void,
        tnorm: NILPOTENT_TNORM(autoinit=True) = inspect._void,
        epsilon: Union[None, TENSOR|SCALAR|FLOATING] = inspect._void,
        **kwargs
    ):
        super().__init__(
            type=type, atom=atom, normalize=normalize, 
            total=total, tnorm=tnorm, epsilon=epsilon, **kwargs
        )
    def call(self, /, input, *, training=False):
        indices, where = input if isinstance(input, (tuple, int)) else input, None
        return self.tensor(indices=indices, where=where)

class MEASURE(LOGIC_LAYER):
    __meta_base__ = MeasureModel
    def __init__(self, *args, meta=None, **kwargs):
        if meta == 'mixed':
            meta = 'mixed_measure'
        if meta is None:
            type = kwargs.get('type', args[0] if args else None)
            if isinstance(type, (list, tuple)):
                meta = MixedMeasureModel
        super().__init__(*args, meta=meta, **kwargs)

class EstimationModel(LogicLayer):
    from ..estimation import EstimationTensor as type, _estimation_register as register
    def __init__(
        self, 
        /, 
        type: Union[None, str, TypeVar('type', bound='self.type')] = None,
        measure: MEASURE(autoinit=True) = inspect._void,
        delta: ADDITIVE_TNORM(autoinit=True) = inspect._void, 
        bot: ADDITIVE_TNORM(autoinit=True) = inspect._void, 
        bbot: ADDITIVE_TNORM(autoinit=True) = inspect._void,
        *,
        diamond: Union[ADDITIVE_TNORM(autoinit=True), RESTRICTION(autoinit=True)] = inspect._void, 
        epsilon: Union[None, TENSOR|SCALAR|FLOATING] = inspect._void,
        **kwargs
    ):
        if measure is inspect._void:
            raise ValueError
        diamond = _convert_to_restriction(diamond)
        super().__init__(
            type=type, measure=measure, delta=delta, bot=bot, bbot=bbot, 
            diamond=diamond, epsilon=epsilon, **kwargs
        )
    def call(self, /, input, *, training=False):
        f, where = input if isinstance(input, (tuple, int)) else input, None
        return self.tensor(f, where)

class ESTIMATION(LOGIC_LAYER):
    __meta_base__ = EstimationModel
    def __init__(self, *args, meta=None, **kwargs):
        if meta == 'mixed':
            meta = 'mixed_estimation'
        if meta is None:
            type = kwargs.get('type', args[0] if args else None)
            if isinstance(type, (list, tuple)):
                meta = MixedEstimationModel
        super().__init__(*args, meta=meta, **kwargs)

class MixedMeasureModel(MeasureModel, MixedLogicLayer):
    from ..aggregated import AggregatedMeasure as type
    register = None
    _atom_default = _total_default = dict(
        initializer='zeros', activation='exp', trainable=False
    )
    def __init__(
        self, 
        /, 
        type: Union[
            None, str, TypeVar('type', bound='self.type'), 
            tuple[Union[str, TypeVar('type', bound='self.type')], ...]
        ] = None, 
        atom: Union[None, TENSOR|FLOATING, WEIGHT(**_atom_default, autoinit=False)] = None, 
        *,
        total: Union[TENSOR|FLOATING, WEIGHT(shape=(), **_total_default, autoinit=False)] = inspect._void,
        tnorm: NILPOTENT_TNORM(autoinit=False) = inspect._void,
        epsilon: Union[None, TENSOR|SCALAR|FLOATING] = inspect._void,
        dtype: DTYPE|FLOATING = None,
        trainable: bool = True,
        **kwargs
    ):
        if isinstance(type, (str, _type)):
            type = [type]
        if type is None:
            type = ['probability', 'possibility', 'decomposable']
        if tnorm is not inspect._void and not _is_nilpotent(tnorm):
            raise TypeError
        register = MeasureModel.register
        decomposable = dict(total=total, tnorm=tnorm, epsilon=epsilon)
        def is_decomposable(_):
            return _ == 'decomposable' or (isinstance(_, _type) and issubclass(_, register['decomposable']))
        layers = [
            MeasureModel(
                type=t, atom=atom,
                **(decomposable if is_decomposable(t) else {}), 
                dtype=dtype, trainable=trainable
            )
            for t in _sorted(type)
        ]
        super(MeasureModel, self).__init__(layers, dtype=dtype, trainable=trainable, **kwargs)

class MixedEstimationModel(EstimationModel, MixedLogicLayer):
    from ..aggregated import AggregatedEstimation as type
    def __init__(
        self, 
        /, 
        type: Union[
            None, str, TypeVar('type', bound='self.type'), 
            tuple[Union[str, TypeVar('type', bound='self.type')], ...]
        ] = None, 
        measure: MEASURE(autoinit=False) = inspect._empty,
        *,
        delta: ADDITIVE_TNORM(autoinit=False) = inspect._void, 
        bot: ADDITIVE_TNORM(autoinit=False) = inspect._void, 
        bbot: ADDITIVE_TNORM(autoinit=False) = inspect._void,
        diamond: Union[ADDITIVE_TNORM(autoinit=False), RESTRICTION(autoinit=False)] = inspect._void, 
        epsilon: Union[None, TENSOR|SCALAR|FLOATING] = inspect._void,
        dtype: DTYPE|FLOATING = None,
        trainable: bool = True,
        **kwargs
    ):
        if isinstance(type, (str, _type)):
            type = [type]
        if type is None:
            type = ['choquet', 'sugeno', 'weber']
        diamond = _convert_to_restriction(diamond)
        register = EstimationModel.register
        def is_(_, name):
            return _ == name or (isinstance(_, _type) and issubclass(_, register[name]))
        layers = [
            EstimationModel(
                t, measure, delta=delta, epsilon=epsilon,
                dtype=dtype, trainable=trainable
            )
            if is_(t, 'choquet') else
            EstimationModel(
                t, measure, diamond=diamond, epsilon=epsilon,
                dtype=dtype, trainable=trainable
            )
            if is_(t, 'sugeno') else
            EstimationModel(
                t, measure, delta=delta, bot=bot, epsilon=epsilon,
                dtype=dtype, trainable=trainable
            )
            if is_(t, 'weber') else
            EstimationModel(
                t, measure, delta=delta, bot=bot, bbot=bbot, epsilon=epsilon,
                dtype=dtype, trainable=trainable
            )
            for t in _sorted(type)
        ]
        super(EstimationModel, self).__init__(layers, dtype=dtype, trainable=trainable, **kwargs)

_register_nest_alias(
    measure=MeasureModel, mixed_measure=MixedMeasureModel,
    estimation=EstimationModel, mixed_estimation=MixedEstimationModel
)

class ActivationLayer(ActivationBase, LogicLayer):
    from .activation import (
    Activation as type, 
    _activation_register as register, 
    _tnorm_transforms as _tnorm_register
    )
    def __init__(
        self, 
        /, 
        method: Union[None, str] = None,
        args: Union[None, tuple[NestedNode, ...]] = None, 
        kwargs: Union[None, dict[Identifier, NestedNode]] = None, 
        **_kwargs
    ):
        if method is None:
            method = 'identity'
        if args is None:
            args = ()
        if kwargs is None:
            kwargs = {}
        if method == 'compose':
            type = 'composition'
        elif method in _type(self)._tnorm_register:
            type = 'tnorm_activation'
        else:
            type = None
        super().__init__(type=type, method=method, args=args, kwargs=kwargs, **_kwargs)
        self.name += '_%s' % method
    def call(self, /, input, *, training=False):
        return self.tensor(input)
 
_register_nest_alias(activation=ActivationLayer)

class ACTIVATION(LOGIC_LAYER):
    __meta_base__ = ActivationLayer

class LogicModel(Model, LogicLayer):
    nest_signature = Model.nest_signature | {STATE: Model.nest_signature[STATE] | {
        '_type': TypeVar('type', bound='self.type'),
        '_args': tuple[_typing.NestNode, ...],
        '_kwargs': dict[Identifier, _typing.NestNode]
    }}
    _attributes = Model._attributes + ('_type', '_args', '_kwargs')
    _ignore_attributes = Model._ignore_attributes | frozenset((
        '_operation_config', '_arguments', '_signature'
    ))
    _nest_methods = Model._nest_methods | dict(
        call=Model._nest_methods['call'] | dict(fuzzy_input=True, scope=('tensor_scope', 'logic_scope')),
        objective=Model._nest_methods['objective'] | dict(fuzzy_input=True, scope=('tensor_scope', 'logic_scope')),
        operation_config=dict(compile=False),
        logic_scope=dict(compile=False),
        operation_scope=dict(compile=False),
        gradient_step=dict(compile=False, scope=('operation_scope',)),
        **{_: dict(compile=False) for _ in (
            'negator', 'tnorm', 'tconorm', 'aggregation', 
            'restriction', 'corestriction', 'multiplication', 'exponentiation', 
            'estimation', 'universal_estimation', 'existential_estimation',
            'aggregate', 'all', 'any', 'clip', 'coaggregate', 'coequivalence', 
            'conj', 'conjonction', 'corestrict', 'cosymmetric_difference', 'crossentropy',
            'difference', 'disj', 'disjunction', 'equivalence', 'implication', 
            'inf', 'infimum', 'multiply', 'negation', 'pow', 'relu', 'restrict', 
            'sup', 'supremum', 'symmetric_difference'
        )},
        **{_: dict(tensor_method=True, compile=False, scope='tensor_scope') for _ in (
            'dot', 'inclusion', 'double_inclusion', 'symmetric_inclusion', 
            'intersection', 'union', 'cover', 'link', 
            'jaccard', 'jaccard_inclusion', 'dice', 'overlap'
        )}
    )
    from ..logic import LogicTensor as type
    static_build = False
    _operation_config_keys = tuple(set(config.__dict__) - {'default', '_constant'})
    def __init__(
        self, 
        /, 
        *,
        tnorm: TNORM(autoinit=True) = inspect._void,
        tconorm: TNORM(autoinit=True) = inspect._void,
        aggregation: ADDITIVE_TNORM(autoinit=True) = inspect._void,
        restriction: Union[ADDITIVE_TNORM(autoinit=True), RESTRICTION(autoinit=True)] = inspect._void,
        corestriction: Union[ADDITIVE_TNORM(autoinit=True), RESTRICTION(autoinit=True)] = inspect._void,
        multiplication: Union[ADDITIVE_TNORM(autoinit=True), RESTRICTION(autoinit=True)] = inspect._void,
        exponentiation: Union[ADDITIVE_TNORM(autoinit=True), RESTRICTION(autoinit=True)] = inspect._void,
        estimation: ESTIMATION(autoinit=True) = inspect._void,
        universal_estimation: ESTIMATION(autoinit=True) = inspect._void,
        existential_estimation : ESTIMATION(autoinit=True) = inspect._void,
        dtype: DTYPE|FLOATING = None,
        operation_config: dict[Identifier, TENSOR | SCALAR] = dict(),
        **kwargs: dict[Identifier, NestedNode]
    ):
        restriction = _convert_to_restriction(restriction)
        corestriction = _convert_to_restriction(corestriction)
        multiplication = _convert_to_restriction(multiplication)
        exponentiation = _convert_to_restriction(exponentiation)
        if estimation is not inspect._void and (
            universal_estimation is not inspect._void or existential_estimation is not inspect._void
        ):
            raise ValueError
        super().__init__(
            tnorm=tnorm, tconorm=tconorm, aggregation=aggregation, 
            restriction=restriction, corestriction=corestriction, 
            multiplication=multiplication, exponentiation=exponentiation, 
            estimation=estimation, universal_estimation=universal_estimation, 
            existential_estimation=existential_estimation, 
            dtype=dtype, **kwargs
        )
        operation_config = {
            key: getattr(config.default, key) 
            for key in type(self)._operation_config_keys
        } | operation_config
        self._operation_config = VariableNamespace(**{
            key: tf.Variable(val, trainable=False) 
            for key, val in operation_config.items()
        })
    @property
    def _state(self):
        state = super()._state
        assert '_operation_config' not in state
        state['_operation_config'] = dict(self._operation_config.variables)
        return state
    def _set_state(self, state):
        state = dict(state)
        state['_operation_config'] = VariableNamespace(**{key: val.value for key, val in state['_operation_config'].items()})
        super()._set_state(state)
    @property
    def operation_config(self):
        return (
            self._operation_config if isinstance(self, Nested) 
            else types.SimpleNamespace(**self._operation_config)
        )
    @property
    def logic_scope(self):
        if isinstance(self, Nested):
            self = self.spawn
        if not isinstance(self, LogicModel.Proxy):
            raise TypeError
        return self.tensor.scope
    @property
    @contextmanager
    def operation_scope(self):
        if isinstance(self, Nested):
            self = self.spawn
        if not isinstance(self, LogicModel.Proxy):
            raise TypeError
        operation_config = self.operation_config
        with tf.control_dependencies([
            getattr(config, key).assign(getattr(operation_config, key)) 
            for key in self.META._operation_config_keys
        ]):
            yield operation_config
    @wraps(Model.gradient_step)
    def gradient_step(self, *args, **kwargs):
        return Nest.super(LogicModel, self).gradient_step(*args, **kwargs)
    def _logic_method(type, name):
        method = getattr(type, name)
        @wraps(method)
        def fun(self, *args, **kwargs):
            return method(self.spawn, *args, **kwargs)
        return fun
    for _logic_method_name in (
        'aggregate', 'all', 'any', 'clip', 'coaggregate', 'coequivalence', 
        'conj', 'conjonction', 'corestrict', 'cosymmetric_difference', 'crossentropy',
        'difference', 'disj', 'disjunction', 'equivalence', 'implication', 
        'inf', 'infimum', 'multiply', 'negation', 'pow', 'relu', 'restrict', 
        'sup', 'supremum', 'symmetric_difference'
    ):
        locals()[_logic_method_name] = _logic_method(type, _logic_method_name)
    del _logic_method, _logic_method_name
    @property
    def negator(self):
        return AdditiveNegator()
    @property
    def tnorm(self):
        try:
            return self.spawn.STATE['tnorm']
        except KeyError:
            return AdditiveTNormModel.register['product'](dtype=self.variable_dtype)
    @property
    def tconorm(self):
        try:
            return self.spawn.STATE['tconorm']
        except KeyError:
            return self.tnorm
    @property
    def aggregation(self):
        try:
            return self.spawn.STATE['aggregation']
        except KeyError:
            return self.tnorm
    @property
    def restriction(self):
        try:
            return self.spawn.STATE['restriction']
        except KeyError:
            return self.existential_estimation.restriction
    @property
    def corestriction(self):
        try:
            return self.spawn.STATE['corestriction']
        except KeyError:
            return self.universal_estimation.restriction
    @property
    def multiplication(self):
        try:
            return self.spawn.STATE['multiplication']
        except KeyError:
            return _convert_to_restriction(self.tconorm)
    @property
    def exponentiation(self):
        try:
            return self.spawn.STATE['exponentiation']
        except KeyError:
            return _convert_to_restriction(self.tnorm)
    @property
    def estimation(self):
        kwargs = self.spawn.STATE
        try:
            return kwargs['estimation']
        except KeyError:
            if 'universal_estimation' in kwargs or 'existential_estimation' in kwargs:
                raise AttributeError
            return EstimationModel.register['choquet'](measure='probability')
    @property
    def universal_estimation(self):
        try:
            return self.spawn.STATE['universal_estimation']
        except KeyError:
            return self.estimation
    @property
    def existential_estimation(self):
        try:
            return self.spawn.STATE['existential_estimation']
        except KeyError:
            return self.estimation

_register_nest_alias(
    logic_model=LogicModel, logic=LogicModel
)

class LOGIC(MODEL, LOGIC_LAYER):
    __meta_base__ = LogicModel

