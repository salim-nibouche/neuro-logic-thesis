
import tensorflow as tf, typing, random, inspect
from tensorflow import keras
from weakref import ref
from typing import Union
from functools import wraps

from ..util import _field_repr, keras_backend
from ..fuzzy import FuzzyTensor, SparseFuzzyTensor

from .nest import Nested, TensorModule, Nest, STATE, TENSOR_MODULE, _register_nest_alias
from .typing import TENSOR, FLOATING, INTEGER, INT64, SCALAR, SEQUENCE, MATRIX
from .constraint import get_constraint, Constraint
from .activation import get_activation, ActivationBase, Activation
from .regularizer import get_regularizer, Regularizer

def _get_dtype(kwargs):
    dtype = kwargs.get('dtype')
    if dtype is None:
        dtype = keras.config.dtype_policy().name
    return dtype

class BroadcastInitializer(keras.Initializer):
    def __init__(self, value, noise=None, seed=None):
        self.value = value
        self.noise = noise
        if seed is None and noise is not None:
            seed = random.randint(1, int(1e9))
        self.seed = seed
    def __call__(self, shape, dtype=None, **kwargs):
        result = tf.broadcast_to(self.value if dtype is None else tf.cast(self.value, dtype), shape)
        if self.noise is not None:
            result = result + tf.random.uniform(shape, minval=-self.noise, maxval=self.noise, dtype=dtype, seed=self.seed)
        return result

class Weight(TensorModule, keras.layers.Layer):
    type = tf.Tensor
    nest_signature = TensorModule.nest_signature | {STATE: dict(
        variable=tf.Variable, 
        activity_regularizer=Union[None, Regularizer],
        regularizer=Union[None, Regularizer],
        activation=Union[ActivationBase, None]
    )}
    _attributes = ('variable', 'activity_regularizer', 'regularizer', 'activation')
    _nest_methods = TensorModule._nest_methods | dict(
        activity_regularization=dict(compile=False), 
        regularization=dict(compile=False)
    )
    _default_attributes = {
        attr: None for attr in (
            'default_clip', 'default_noise',
            'activation', 'constraint', 
            'regularizer', 'activity_regularizer'
        )
    }
    def __init__(
        self, 
        /, 
        shape: tf.TensorShape = None, 
        *, 
        dtype: Union[None, tf.DType] = None, 
        trainable: bool = True,
        initializer: Union[None, callable, str, TENSOR] = None, 
        default_clip: Union[None, tuple[TENSOR, TENSOR]] = inspect._void, 
        default_noise: Union[None, ..., TENSOR] = inspect._void,
        activation: Union[None, ActivationBase, Activation] = inspect._void, 
        constraint: Union[None, Constraint] = inspect._void, 
        regularizer : Union[None, Regularizer] = inspect._void, 
        activity_regularizer : Union[None, Regularizer] = inspect._void,
        autocast: bool = False, 
        aggregation: frozenset(('mean', 'sum', 'only_first_replica')) = 'mean', 
        name: Union[None, str] = None
    ):
        self._built = False
        super().__init__(
            trainable=trainable, activity_regularizer=None, 
            dtype=dtype, autocast=autocast, name=name
        )
        self._activity_regularizer = inspect._void
        cache = locals()
        for attr in (
            'shape', 'dtype', 'default_clip', 'default_noise', 'initializer',
            'activation', 'regularizer', 'activity_regularizer', 'constraint', 'aggregation'
        ):
            setattr(self, attr, cache[attr])
    def set_state(self, state):
        state = dict(state)
        self._built = False
        keras.Layer.__init__(
            self,
            dtype=state['variable'].dtype, 
            trainable=state['variable'].trainable
        )
        super().set_state(state)
        self.built = True
        self._post_build()
        self._lock_state()
    def __repr__(self):
        cache = {
            attr: getattr(self, attr, None)
            for attr in ('shape', 'dtype', 'trainable', 'constraint', *type(self)._attributes)
        }
        variable = cache.pop('variable', None)
        if variable is not None:
            cache['value'] = variable.value.value()
            del cache['shape']
        return '%s(%s)' % (type(self).__name__, ', '.join(
            '%s=%s' % (attr, _field_repr(cache[attr]))
            for attr in ('value', 'shape', 'dtype', 'trainable', 'constraint', *type(self)._attributes)
            if attr in cache
        ))
    @property
    def shape(self):
        return self._shape
    @shape.setter
    def shape(self, value: tf.TensorShape):
        if self._built or (hasattr(self, '_shape') and (self._shape or not value)):
            raise AttributeError
        self._shape = value
    @property
    def dtype(self) -> tf.DType:
        return self._build_dtype
    @dtype.setter
    def dtype(self, value: Union[None, tf.DType]):
        if self._built or (hasattr(self, '_build_dtype') and (self._build_dtype is not None or value is None)):
            raise AttributeError
        self._build_dtype = value
        if value is not None:
            self.dtype_policy = value
    @property
    def trainable(self):
        return self._trainable
    @trainable.setter
    def trainable(self, value: bool):
        if self._built or (hasattr(self, '_trainable') and not self._trainable and value):
            raise AttributeError
        self._trainable = value
    def _build_property(name, annotation):
        @property
        def method(self):
            if getattr(self, '_' + name) is inspect._void:
                raise AttributeError
            return getattr(self, '_' + name)
        method.fget.__name__ = name
        method.fget.__qualname__ = '.'.join([*method.fget.__qualname__.rsplit('.', 1)[:-1], name])
        @method.setter
        def method(self, value: annotation):
            if self._built or getattr(self, '_' + name, inspect._void) is not inspect._void:
                raise AttributeError
            setattr(self, '_' + name, value)
        method.fset.__name__ = name
        method.fset.__qualname__ = '.'.join([*method.fset.__qualname__.rsplit('.', 1)[:-1], name])
        return method
    locals()['activation'] = _build_property('activation', Union[None, ActivationBase, Activation])
    locals()['constraint'] = _build_property('constraint', Union[None, Constraint])
    locals()['regularizer'] = _build_property('regularizer', Union[None, Regularizer])
    locals()['activity_regularizer'] = _build_property('activity_regularizer', Union[None, Regularizer])
    locals()['default_clip'] = _build_property('default_clip', Union[None, tuple[TENSOR, TENSOR]])
    locals()['default_noise'] = _build_property('default_noise', Union[None, ..., TENSOR])
    _build_property = staticmethod(_build_property)
    @property
    def initializer(self):
        return self._initializer
    @initializer.setter
    def initializer(self, value: Union[None, callable, str, TENSOR]):
        if self._built or (hasattr(self, '_initializer') and (
            not(
                self._initializer is None
            or (
                isinstance(self._initializer, str) 
            and self._initializer == 'default'
            ))
        or  value is None
        )):
            raise AttributeError
        if (
            not tf.is_tensor(value) and hasattr(self, '_initializer') 
            and isinstance(self._initializer, str) and self._initializer == 'default'
        ):
            raise ValueError
        self._initializer = value
    @classmethod
    def _process_initializer(cls, initializer, default_clip, default_noise, dtype, trainable):
        if initializer is None:
            return 'glorot_uniform' if dtype.is_floating else 'zeros'
        if not tf.is_tensor(initializer):
            return initializer
        if initializer.dtype == 'string':
            raise TypeError
        intitalizer = tf.cast(initializer, dtype)
        if default_clip is not None:
            initializer = tf.clip_by_value(intitalizer, *(tf.cast(_, dtype) for _ in default_clip))
        if default_noise is ...:
            default_noise = 1e-1 if trainable else None
        return BroadcastInitializer(initializer, noise=default_noise)
    def build(self, /, shape: tf.TensorShape = None):
        if bool(shape) == bool(self.shape):
            raise ValueError
        if not self._built:
            cls = type(self)
            for attr, default in cls._default_attributes.items():
                if getattr(self, '_' + attr) is inspect._void:
                    setattr(self, '_' + attr, default)
            if not self.shape:
                self.shape = shape
            self._initializer = cls._process_initializer(
                self.initializer, self.default_clip, self.default_noise, self.dtype, self.trainable
            )
            self.variable = self.add_weight(
                shape=self.shape, initializer=self.initializer, dtype=self.dtype, trainable=self.trainable, autocast=self.autocast, 
                regularizer=self.regularizer, constraint=self.constraint, aggregation=self.aggregation, name='variable'
            )
            self._built = True
    @classmethod
    def _tensor_from_state(cls, state, cache):
        activation = state['activation']
        variable = state['variable']
        tensor = (
            activation(variable) if activation is not None 
            else variable
        )
        if state['activity_regularizer'] is not None:
            cache['activity_regularization'] = state['activity_regularizer'](tensor)
        return tensor
    @property
    def activity_regularization(self):
        if self.activity_regularizer is None:
            return None
        cache = Nest.cache(self)
        try:
            return cache['activity_regularization']
        except KeyError:
            raise AttributeError
    @property
    def regularization(self):
        if self.regularizer is None:
            return None
        return self.regularizer(self.variable.value.value())
    def to_tensor(self, dtype=None, name=None, as_ref=False):
        if as_ref and (dtype is not None or name is not None):
            return NotImplemented
        if as_ref:
            return NotImplemented
        value = self.tensor
        if dtype is not None and value.dtype != dtype:
            value = tf.cast(value, dtype)
        return tf.identity(value, name=name)
    def assign(self, value):
        if self.activation is not None:
            raise ValueError
        self.variable.assign(value)
    class Proxy(TensorModule.Proxy):
        @property
        def shape(self):
            return self.variable.shape
        @property
        def trainable(self):
            return self.variable.trainable
        @property
        def constraint(self):
            return self.variable.constraint
        @property
        def dtype(self):
            return self.variable.dtype
        def to_tensor(self, dtype=None, name=None, as_ref=False):
            if as_ref and (dtype is not None or name is not None):
                return NotImplemented
            if as_ref:
                return NotImplemented
            value = self.tensor
            if dtype is not None and value.dtype != dtype:
                value = tf.cast(value, dtype)
            return tf.identity(value, name=name)
        def assign(self, value):
            if self.activation is not None:
                raise ValueError
            self.variable.assign(value)
            if isinstance(self.variable, Nest.StatelessVariable):
                Nest.cache(self)['assign'] = value


tf.register_tensor_conversion_function(Weight, Weight.to_tensor)
tf.register_tensor_conversion_function(Weight.Proxy, Weight.Proxy.to_tensor)

_register_nest_alias(
    weight=Weight, 
    Variable=Weight, 
    variable=Weight
)

class WEIGHT(TENSOR_MODULE):
    __meta_base__ = Weight

class SparseWeight(Weight):
    type = tf.SparseTensor
    nest_signature = TensorModule.nest_signature | {STATE: dict(
        variable=tf.Variable, 
        activation=Union[ActivationBase, None],
        activity_regularizer=Union[None, Regularizer],
        regularizer=Union[None, Regularizer],
        indices=tf.Tensor,
        dense_shape=tf.Tensor
    )}
    _attributes = ('variable', 'activity_regularizer', 'regularizer', 'activation', 'indices', 'dense_shape')
    _nest_methods = TensorModule._nest_methods | dict(
        values=dict(compile=False)
    )
    def __init__(
        self, 
        /, 
        indices: TENSOR | INT64 | MATRIX, 
        dense_shape: TENSOR | INT64 | SEQUENCE, 
        *,
        dtype: tf.DType = None, 
        trainable: bool = True,
        initializer: Union[None, callable, str, TENSOR] = inspect._void, 
        default_clip: Union[None, tuple[TENSOR, TENSOR]] = inspect._void, 
        default_noise: Union[None, ..., TENSOR] = inspect._void,
        activation: Union[None, ActivationBase, Activation] = inspect._void, 
        constraint: Union[None, Constraint] = inspect._void, 
        regularizer : Union[None, Regularizer] = inspect._void, 
        activity_regularizer : Union[None, Regularizer] = inspect._void,
        autocast: bool = False, 
        aggregation: frozenset(('mean', 'sum', 'only_first_replica')) = 'mean', 
        name: Union[None, str] = None
    ):
        if indices.shape == None or indices.shape[0] == None:
            raise ValueError
        super().__init__(
            shape=indices.shape[:1], dtype=dtype, trainable=trainable, 
            initializer=initializer, default_clip=default_clip, default_noise=default_noise,
            activation=activation, regularizer=regularizer, activity_regularizer=activity_regularizer, constraint=constraint, 
            autocast=autocast, aggregation=aggregation, name=name
        )
        self.indices = indices
        self.dense_shape = dense_shape
    @property
    def values(self):
        return self.variable
    @classmethod
    def _tensor_from_state(cls, state, cache):
        return tf.sparse.reorder(tf.SparseTensor(
            values=super()._tensor_from_state(state, cache),
            indices=state['indices'],
            dense_shape=state['dense_shape']
        ))

_register_nest_alias(
    sparse_weight=SparseWeight, 
    SparseVariable=SparseWeight, 
    sparse_variable=SparseWeight
)

class SPARSE_WEIGHT(WEIGHT):
    __meta_base__ = SparseWeight

class FuzzyWeight(Weight):
    type = FuzzyTensor
    def __init__(
        self, 
        /, 
        shape: tf.TensorShape = None, 
        *, 
        dtype: tf.DType = None, 
        trainable: bool = True,
        initializer: Union[None, callable, str, TENSOR] = inspect._void, 
        default_clip: Union[None, tuple[TENSOR, TENSOR]] = inspect._void, 
        default_noise: Union[None, ..., TENSOR] = inspect._void,
        activation: Union[None, ActivationBase, Activation] = 'sigmoid', 
        constraint: Union[None, Constraint] = inspect._void, 
        regularizer : Union[None, Regularizer] = inspect._void, 
        activity_regularizer : Union[None, Regularizer] = inspect._void,
        autocast: bool = False, 
        aggregation: frozenset(('mean', 'sum', 'only_first_replica')) = 'mean', 
        name: Union[None, str] = None
    ):
        if not dtype.is_floating:
            raise ValueError
        super().__init__(
            shape=shape, dtype=dtype, trainable=trainable, 
            initializer=initializer, default_clip=default_clip, default_noise=default_noise,
            activation=activation, regularizer=regularizer, activity_regularizer=activity_regularizer, constraint=constraint, 
            autocast=autocast, aggregation=aggregation, name=name
        )
    @classmethod
    def _tensor_from_state(cls, state, cache):
        return FuzzyTensor(super()._tensor_from_state(state, cache))

_register_nest_alias(
    fuzzy_weight=FuzzyWeight, 
    FuzzyVariable=FuzzyWeight, 
    fuzzy_variable=FuzzyWeight
)

class FUZZY_WEIGHT(WEIGHT):
    __meta_base__ = FuzzyWeight

class SparseFuzzyWeight(SparseWeight):
    type = SparseFuzzyTensor
    nest_signature = TensorModule.nest_signature | {STATE: dict(
        variable=tf.Variable, 
        activation=Union[ActivationBase, None],
        activity_regularizer=Union[None, Regularizer],
        regularizer=Union[None, Regularizer],
        indices=tf.Tensor,
        dense_shape=tf.Tensor,
        default_value=tf.Tensor
    )}
    _attributes = ('variable', 'activity_regularizer', 'regularizer', 'activation', 'indices', 'dense_shape', 'default_value')
    def __init__(
        self,
        /, 
        indices: TENSOR | INT64 | MATRIX, 
        dense_shape: TENSOR | INT64 | SEQUENCE, 
        default_value: TENSOR | FLOATING | SCALAR = 0.,
        *,
        dtype: tf.DType = None, 
        trainable: bool = True,
        initializer: Union[None, callable, str, TENSOR] = inspect._void, 
        default_clip: Union[None, tuple[TENSOR, TENSOR]] = inspect._void, 
        default_noise: Union[None, ..., TENSOR] = inspect._void,
        activation: Union[None, ActivationBase, Activation] = 'sigmoid', 
        constraint: Union[None, Constraint] = inspect._void, 
        regularizer : Union[None, Regularizer] = inspect._void, 
        activity_regularizer : Union[None, Regularizer] = inspect._void,
        autocast: bool = False, 
        aggregation: frozenset(('mean', 'sum', 'only_first_replica')) = 'mean', 
        name: Union[None, str] = None
    ):
        if not dtype.is_floating:
            raise ValueError
        super().__init__(
            indices, dense_shape, dtype=dtype, trainable=trainable, 
            initializer=initializer, default_clip=default_clip, default_noise=default_noise,
            activation=activation, regularizer=regularizer, activity_regularizer=activity_regularizer, constraint=constraint, 
            autocast=autocast, aggregation=aggregation, name=name
        )
        with tf.control_dependencies([tf.Assert((default_value == 0.) | (default_value == 1.), ('',))]):
            self.default_value = tf.cast(default_value, dtype)
    @classmethod
    def _tensor_from_state(cls, state, cache):
        return SparseFuzzyTensor(
            super()._tensor_from_state(state, cache),
            default_value=state['default_value']
        )

_register_nest_alias(
    sparse_fuzzy_weight=SparseFuzzyWeight, 
    SparseFuzzyVariable=SparseFuzzyWeight, 
    sparse_fuzzy_variable=SparseFuzzyWeight
)

class SPARSE_FUZZY_WEIGHT(WEIGHT):
    __meta_base__ = SparseFuzzyWeight

from . import nest_process as _temp_nest_process
for _ in ('Weight',):
    setattr(_temp_nest_process, _, globals()[_])
del _temp_nest_process, _

