
import types, inspect
from typing import Union
from .nest import Nested, NESTED, TensorModule, TENSOR_MODULE, STATE, _register_nest_alias
from .typing import _typing, Nest, _cast_argument
from .layer import Layer, LAYER

class Namespace(Nested, types.SimpleNamespace):
    static_build = True
    __init__ = types.SimpleNamespace.__init__
    def _finalize_init(self):
        cls = type(self)
        signature = cls._state_annotations
        self.__dict__.update(
            (attr, _cast_argument(cls, value, signature[attr]))
            for attr, value in self.__dict__.items() if attr in signature
        )
        super()._finalize_init()

_register_nest_alias(
    namespace=Namespace
)

class NAMESPACE(NESTED):
    __meta_base__ = Namespace

class TensorNamespace(TensorModule, Namespace):
    @classmethod
    def _tensor_from_state(cls, state, cache):
        state = dict(state)
        try:
            constructor = state.pop('constructor')
        except KeyError:
            try:
                constructor = cls.constructor
            except AttributeError:
                raise NotImplementedError
        return constructor(types.SimpleNamespace(**state))

_register_nest_alias(
    tensor_namespace=TensorNamespace
)

class TENSOR_NAMESPACE(TENSOR_MODULE, NAMESPACE):
    __meta_base__ = TensorNamespace

class LayerNamespace(TensorModule, Layer):
    _attributes = ('_dict', '_constructor', *filter(....__ne__, Layer._attributes))
    _ignore_attributes = Layer._ignore_attributes | frozenset(('_initialized',))
    nest_signature = Layer.nest_signature | {STATE: {
        '_dict': dict[_typing.Identifier, _typing.NestNode],
        '_constructor': Union[None, callable],
        **{key: val for key, val in Layer.nest_signature[STATE].items() if key != '**'}
    }}
    static_build = True
    def __init__(self, /, *args, constructor: Union[None, callable] = None, **kwargs):
        super_kwargs = {'activity_regularizer', 'trainable', 'dtype', 'autocast', 'name'} & set(kwargs)
        super_kwargs = {key: kwargs.pop(key) for key in super_kwargs}
        super().__init__(**super_kwargs)
        self._dict = dict(*args, **kwargs)
        self._constructor = constructor
        cls = type(self)
        signature = cls._state_annotations
        self._dict.update({
            attr: _cast_argument(cls, value, signature[attr])
            for attr, value in self._dict.items() if attr in signature
        })
        self._initialized = True
        if set(self._dict) & set(self.__dict__):
            raise ValueError(set(self._dict) & set(self.__dict__))
    def _set_state(self, state):
        super()._set_state(state)
        self._initialized = True
    def _set_default_attr(self, attr, value):
        if attr not in self._dict and value is not inspect._void:
            cls = type(self)
            if value is not inspect._empty and attr in cls._state_annotations:
                value = _cast_argument(cls, value, cls._state_annotations[attr])
            self._dict[attr] = value
    def _cast_var_state(self):
        _dict = self._dict
        annotations = dict(type(self)._state_annotations)
        __ = annotations.pop('__', ...)
        for attr in annotations:
            if _dict.get(attr) is inspect._empty:
                raise AttributeError(attr)
        if __ is not ...:
            state = dict(_dict)
            for attr in annotations:
                state.pop(attr, None)
            _dict.update(_cast_argument(type(self), state, __))
    @classmethod
    def _tensor_from_state(cls, state, cache):
        constructor, __dict__ = (state[_] for _ in ('_constructor', '_dict'))
        if constructor is None:
            try:
                constructor = cls.constructor
            except AttributeError:
                raise NotImplementedError
        tensor = constructor(types.SimpleNamespace(**__dict__))
        if state['activity_regularizer'] is not None and 'tensor' in state['activity_regularizer']:
            if 'activity_regularization' not in cache:
                cache['activity_regularization'] = {}
            cache['activity_regularization']['tensor'] = state['activity_regularizer']['tensor'](tensor)
        return tensor
    def __getattr__(self, attr):
        try:
            return object.__getattribute__(self, '_dict')[attr]
        except KeyError:
            return object.__getattribute__(self, attr)
    def __setattr__(self, attr, value):
        try:
            initialized = object.__getattribute__(self, '_initialized')
        except AttributeError:
            initialized = False
        if initialized and attr not in type(self)._ignore_attributes and type(self)._is_state_key(attr):
            if attr in self.__dict__ or getattr(self, '_built', False):
                raise AttributeError
            cls = type(self)
            try:
                signature = cls._state_annotations[attr]
            except KeyError:
                pass
            else:
                value = _cast_argument(cls, value, signature)
            self._dict[attr] = value
        else:
            super().__setattr__(attr, value)
    class Proxy(TensorModule.Proxy, Layer.Proxy):
        def __init__(self, cls, struct, nest=None):
            struct = struct.copy()
            struct[STATE] = state = struct[STATE].copy()
            assert not(set(state) & set(state['_dict']))
            state.update(state['_dict'])
            super().__init__(cls, struct, nest)

_register_nest_alias(
    layer_namespace=LayerNamespace
)

class LAYER_NAMESPACE(TENSOR_MODULE, LAYER):
    __meta_base__ = LayerNamespace



