
import tensorflow as tf, types
from tensorflow import keras

from typing import Union
from collections.abc import Sequence
from functools import wraps
from contextlib import contextmanager

from .activation import ActivationBase, Activation
from .regularizer import Regularizer
from .constraint import Constraint
from .typing import Identifier, TENSOR, SCALAR
from .nest import Nested, Nest
from .layer import Layer, LAYER
from .model import Model, MODEL
from .weight import Weight, WEIGHT
from .logic import TNORM, ADDITIVE_TNORM, MEASURE, ESTIMATION, NORMALIZATION
from .nest_process import _mask_weight_regularizer

from ..util import keras_models, VariableNamespace
from ..operation import config, relu
from ..fuzzy import AbstractFuzzyTensor
from ..tnorm import TNormTensor, AdditiveTNormTensor
from ..estimation import EstimationTensor
from ..logic import LogicTensor

def _build_weight_property(name):
    @property
    def method(self):
        return getattr(self, '_' + name).variable
    method.fget.__name__ = name
    method.fget.__qualname__ = '.'.join([*method.fget.__qualname__.rsplit('.', 1)[:-1], name])
    @method.setter
    def method(self, value: Weight):
        if self._built or getattr(self, '_' + name, None) is not None:
            raise AttributeError
        setattr(self, '_' + name, value)
    method.fset.__name__ = name
    method.fset.__qualname__ = '.'.join([*method.fset.__qualname__.rsplit('.', 1)[:-1], name])
    return method

class Concatenate(keras.layers.Concatenate, Layer):
    _attributes = ('axis', '_reshape_required', *filter(....__ne__, Layer._attributes))
    _nest_methods = Layer._nest_methods | dict(call=dict(compile=False), _merge_function=dict(compile=False))
    def build(self, input_shape):
        keras.layers.Concatenate.build(self, input_shape)
        super(keras.layers.Concatenate, self).build(input_shape)

class ConcatenateLayers(Layer):
    _attributes = ('_layers', '_concatenate', *filter(....__ne__, Layer._attributes))
    _nest_methods = Layer._nest_methods | dict(call=dict(compile=False), layers=dict(compile=False))
    def __init__(self, /, layers : list[LAYER, ...] = None, *, trainable : bool = True, name : Union[None, str] = None):
        super().__init__(trainable=trainable, name=name)
        self._layers = list(layers)
        self._concatenate = keras.layers.Concatenate(axis=-1)
    def build(self, input_shape=None):
        if not isinstance(input_shape, (tuple, list)):
            return
        if input_shape and not (
            isinstance(input_shape[0], int) or input_shape[0] is None
        ):
            return
        if not self._layers:
            raise ValueError
        inputs = keras.layers.InputLayer(batch_shape=input_shape, dtype=self.layers[0].compute_dtype).output
        outputs = self._concatenate([layer(inputs) for layer in self._layers])
        self._functional = keras_models.Functional(inputs=inputs, outputs=outputs)
        self.built = True
        super().build(input_shape)
    def call(self, inputs, training=None, mask=None):
        if self._functional:
            return self._functional.call(inputs, training=training, mask=mask)
        outputs = []
        for layer in self.layers:
            kwargs = {}
            if layer._call_has_mask_arg:
                kwargs["mask"] = mask
            if layer._call_has_training_arg and training is not None:
                kwargs["training"] = training
            outputs.append(layer(inputs, **kwargs))
        return self._concatenate(outputs)
    def compute_output_spec(self, inputs, training=None, mask=None):
        if self._functional:
            return self._functional.compute_output_spec(inputs, training=training, mask=mask)
        return self._concatenate.compute_output_spec([layer.compute_output_spec(inputs, training=training) for layer in self.layers])
    @property
    def layers(self):
        return list(self._layers)
    class Proxy(Layer.Proxy):
        @property
        def _functional(self):
            return None

class StackLayers(Layer):
    _attributes = ('_layers', *filter(....__ne__, Layer._attributes))
    _nest_methods = Layer._nest_methods | dict(call=dict(compile=False), layers=dict(compile=False))
    def __init__(self, /, layers : list[LAYER, ...] = None, *, trainable : bool = True, name : Union[None, str] = None):
        super().__init__(trainable=trainable, name=name)
        self._layers = list(layers)
    def build(self, input_shape=None):
        if not isinstance(input_shape, (tuple, list)):
            return
        if input_shape and not (
            isinstance(input_shape[0], int) or input_shape[0] is None
        ):
            return
        if not self._layers:
            raise ValueError
        inputs = keras.layers.InputLayer(batch_shape=input_shape, dtype=self.layers[0].compute_dtype).output
        outputs = tuple(layer(inputs) for layer in self._layers)
        self._functional = keras_models.Functional(inputs=inputs, outputs=outputs)
        self.built = True
        super().build(input_shape)
    def call(self, inputs, training=None, mask=None):
        if self._functional:
            return self._functional.call(inputs, training=training, mask=mask)
        outputs = []
        for layer in self.layers:
            kwargs = {}
            if layer._call_has_mask_arg:
                kwargs["mask"] = mask
            if layer._call_has_training_arg and training is not None:
                kwargs["training"] = training
            outputs.append(layer(inputs, **kwargs))
        return tuple(outputs)
    def compute_output_spec(self, inputs, training=None, mask=None):
        if self._functional:
            return self._functional.compute_output_spec(inputs, training=training, mask=mask)
        return tuple(layer.compute_output_spec(inputs, training=training) for layer in self.layers)
    @property
    def layers(self):
        return list(self._layers)
    class Proxy(Layer.Proxy):
        @property
        def _functional(self):
            return None

class InputLayer(keras.layers.InputLayer, Layer):
    _attributes = ('batch_shape', '_dtype', 'sparse', *filter(....__ne__, Layer._attributes))
    _ignore_attributes = Layer._ignore_attributes | frozenset({'_input_tensor'})
    @wraps(keras.layers.InputLayer.__init__)
    def __init__(
        self, **kwargs,
    ):
        super().__init__(**kwargs)
        Layer.build(self)
    class Proxy(Layer.Proxy):
        def _reconstruct(self, cache=None):
            return InputLayer(**{key: getattr(self, key) for key in (
                'batch_shape', 'dtype', 'sparse'
            )})

class Sequential(keras.Sequential, Model):
    _attributes = ('_layers', *filter(....__ne__, Model._attributes))
    _ignore_attributes = Model._ignore_attributes | frozenset(('_operation_config',))
    _nest_methods = Model._nest_methods | dict(
        call=dict(compile=False),
        operation_config=dict(compile=False),
        operation_scope=dict(compile=False),
        gradient_step=dict(compile=False, scope=('operation_scope',)),
    )
    _operation_config_keys = tuple(set(config.__dict__) - {'default', '_constant'})
    def __init__(
        self, 
        /, 
        layers : list[Union[Sequence[LAYER], LAYER], ...] = None, 
        *, 
        operation_config: dict[Identifier, TENSOR | SCALAR] = dict(),
        trainable : bool = True, 
        name : Union[None, str] = None
    ):
        layers = [
            StackLayers(layer) if isinstance(layer, tuple)
            else ConcatenateLayers(layer) if isinstance(layer, list)
            else layer for layer in layers
        ]
        super().__init__(layers, trainable=trainable, name=name)
        operation_config = {
            key: getattr(config.default, key) 
            for key in type(self)._operation_config_keys
        } | operation_config
        self._operation_config = VariableNamespace(**{
            key: tf.Variable(val, trainable=False) 
            for key, val in operation_config.items()
        })
    def _maybe_rebuild(self):
        self.reset_nest()
        super()._maybe_rebuild()
    def build(self, input_shape):
        if not isinstance(self._layers[0], InputLayer):
            dtype = self._layers[0].compute_dtype
            self._layers = [
                InputLayer(batch_shape=input_shape, dtype=dtype)
            ] + self._layers
        keras.Sequential.build(self, input_shape)
        super(keras.Sequential, self).build(input_shape)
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
    @contextmanager
    def operation_scope(self):
        if isinstance(self, Nested):
            self = self.spawn
        if not isinstance(self, Sequential.Proxy):
            raise TypeError
        operation_config = self.operation_config
        with tf.control_dependencies([
            getattr(config, key).assign(getattr(operation_config, key)) 
            for key in self.META._operation_config_keys
        ]):
            yield operation_config
    @wraps(Model.gradient_step)
    def gradient_step(self, *args, **kwargs):
        return Nest.super(Sequential, self).gradient_step(*args, **kwargs)
    class Proxy(Model.Proxy):
        @property
        def _functional(self):
            return None
        @property
        def layers(self):
            layers = self._layers
            if layers and isinstance(layers[0], InputLayer.Proxy):
                return layers[1:]
            return layers[:]

class OneHot(Layer):
    _attributes = ('dim', 'axis', *filter(....__ne__, Layer._attributes))
    _nest_methods = Layer._nest_methods | dict(call=dict(compile=False))
    def __init__(self, /, dim : int, *, axis : int = -1):
        super().__init__(dtype='int32')
        self.dim = dim
        self.axis = axis
    def call(self, inputs, training=False):
        return tf.one_hot(inputs, self.dim, axis=self.axis)

class Dense(keras.layers.Dense, Layer):
    _layer_attributes = (
        '_kernel', 'lora_kernel_a', 'lora_kernel_b', 
        'bias', 'activation', 'lora_enabled'
    )
    _attributes = (*_layer_attributes, *filter(....__ne__, Layer._attributes))
    _nest_methods = Layer._nest_methods | dict(
        call=Layer._nest_methods['call'] | dict(state=_layer_attributes),
        kernel=dict(compile=False)
    )
    del _layer_attributes
    def __init__(
        self,
        /,
        units: int,
        *,
        activation: Union[None, ActivationBase, Activation] = None,
        use_bias: bool = True,
        kernel_initializer: Union[callable, str, TENSOR] = "glorot_uniform",
        bias_initializer: Union[callable, str, TENSOR] = "zeros",
        kernel_regularizer: Union[None, Regularizer] = None,
        bias_regularizer: Union[None, Regularizer] = None,
        activity_regularizer: Union[None, Regularizer] = None,
        kernel_constraint: Union[None, Constraint] = None,
        bias_constraint: Union[None, Constraint] = None,
        lora_rank: Union[None, int] = None,
        **kwargs,
    ):
        super(keras.layers.Dense, self).__init__(activity_regularizer=activity_regularizer, **kwargs)
        for attr in (
            'units', 'activation', 'use_bias', 'kernel_initializer', 'bias_initializer',
            'kernel_regularizer', 'bias_regularizer', 'kernel_constraint', 'bias_constraint', 'lora_rank'
        ):
            setattr(self, attr, locals()[attr])
        self.lora_enabled = False
        self.lora_kernel_a = self.lora_kernel_b = None
        self.input_spec = keras.InputSpec(min_ndim=2)
        self.supports_masking = True
    def build(self, input_shape):
        keras.layers.Dense.build(self, input_shape)
        super(keras.layers.Dense, self).build(input_shape)

class BatchNormalization(keras.layers.BatchNormalization, Layer):
    _layer_attributes = (
        'gamma', 'beta', 'moving_mean', 'moving_variance',
        '_reduction_axes', 'synchronized', 'axis', 'momentum', 'epsilon', 'center', 'scale'
    )
    _attributes = (*_layer_attributes, *filter(....__ne__, Layer._attributes))
    _nest_methods = Layer._nest_methods | dict(
        call=Layer._nest_methods['call'] | dict(
            compile=False,
            state=(*_layer_attributes, '_trainable'), 
            exclude_state=tuple(set(Layer._nest_methods['call']['exclude_state'])-{'_trainable'}), 
            scope=None
        ),
        _moments=dict(compile=True, state=('_reduction_axes', 'synchronized')),
        **{attr: dict(compile=False) for attr in ('gamma', 'beta', 'moving_mean', 'moving_variance')}
    )
    del _layer_attributes
    def __init__(
        self,
        /,
        *,
        axis: int = -1,
        momentum: float = 0.99,
        epsilon: float = 1e-3,
        center: bool = True,
        scale: bool = True,
        beta_initializer: Union[callable, str, TENSOR] = "zeros",
        gamma_initializer: Union[callable, str, TENSOR] = "ones",
        moving_mean_initializer: Union[callable, str, TENSOR] = "zeros",
        moving_variance_initializer: Union[callable, str, TENSOR] = "ones",
        beta_regularizer: Union[None, Regularizer] = None,
        gamma_regularizer: Union[None, Regularizer] = None,
        beta_constraint: Union[None, Constraint] = None,
        gamma_constraint: Union[None, Constraint] = None,
        synchronized: bool = False,
        **kwargs
    ):
        super(keras.layers.BatchNormalization, self).__init__(**kwargs)
        for attr in (
            'axis', 'momentum', 'epsilon', 'center', 'scale', 
            'beta_initializer', 'gamma_initializer', 'moving_mean_initializer', 'moving_variance_initializer', 
            'beta_regularizer', 'gamma_regularizer', 'beta_constraint', 'gamma_constraint', 'synchronized'
        ):
            setattr(self, attr, locals()[attr])
        self.supports_masking = True
    def build(self, input_shape):
        self.beta = self.gamma = self.moving_mean = self.moving_variance = None
        keras.layers.BatchNormalization.build(self, input_shape)
        super(keras.layers.BatchNormalization, self).build(input_shape)
    def compute_layer_regularization(self, /, *, l1=None, l2=None, identity_1=None, identity_2=None):
        loss = []
        gamma, beta = self.gamma.tensor, self.beta.tensor
        if l2 is not None:
            gamma_l2 = tf.reduce_mean(tf.square(gamma - 1.), axis=None)
            beta_l2 = tf.reduce_mean(tf.square(beta), axis=None)
            loss.append((gamma_l2 + beta_l2) * l2)
        if l1 is not None:
            gamma_l1 = tf.reduce_mean(tf.abs(gamma - 1.), axis=None)
            beta_l1 = tf.reduce_mean(tf.abs(beta), axis=None)
            loss.append((gamma_l1 + beta_l1) * l1)
        if identity_1 is not None:
            gamma_loss = tf.reduce_mean(tf.abs(gamma / tf.sqrt(self.moving_variance.tensor + 1e-3) - 1), axis=None)
            beta_loss = tf.reduce_mean(tf.abs(beta - self.moving_mean.tensor), axis=None)
            loss.append((gamma_loss + beta_loss) * identity_1)
        if identity_2 is not None:
            gamma_loss = tf.reduce_mean(tf.square(gamma / tf.sqrt(tf.stop_gradient(self.moving_variance.tensor) + 1e-3) - 1), axis=None)
            beta_loss = tf.reduce_mean(tf.square(beta - tf.stop_gradient(self.moving_mean.tensor)), axis=None)
            loss.append((gamma_loss + beta_loss) * identity_2)
        if not loss:
            return
        if len(loss) == 1:
            return loss[0]
        return loss

class PropositionalDense(Layer):
    _layer_attributes = (
        'kernel_', 'bias', 'negation_kernel', 'tnorm', 'signed', 'probabilize'
    )
    _attributes = (*_layer_attributes, *filter(....__ne__, Layer._attributes))
    _nest_methods = Layer._nest_methods | dict(
        call=Layer._nest_methods['call'] | dict(state=_layer_attributes),
        kernel=dict(compile=False),
        expanded_kernel=dict(compile=False)
    )
    del _layer_attributes
    _tnorm_default = ADDITIVE_TNORM(30, length=WEIGHT(activation=dict(method='softmax', tnorm='linear')), initializer='linear', type='piecewise')    
    def __init__(
        self, 
        /,
        units: int,
        *,
        tnorm : Union[_tnorm_default, ADDITIVE_TNORM] = ADDITIVE_TNORM('soft_product', tensorinit=True), 
        use_bias: bool = True,
        use_negation: bool = False, 
        signed: bool = False, 
        probabilize: bool = True, 
        kernel_initializer: Union[callable, str, TENSOR] = "glorot_uniform",
        bias_initializer: Union[callable, str, TENSOR] = "zeros",
        negation_initializer: Union[callable, str, TENSOR] = "glorot_uniform",
        kernel_regularizer: Union[None, Regularizer] = None,
        bias_regularizer: Union[None, Regularizer] = None,
        negation_regularizer: Union[None, Regularizer] = None,
        kernel_constraint: Union[None, Constraint] = None,
        bias_constraint: Union[None, Constraint] = None,
        negation_constraint: Union[None, Constraint] = None,
        **kwargs
    ):
        super().__init__(**kwargs)
        for attr in (
            'units', 'tnorm', 'use_bias', 'use_negation', 'signed', 'probabilize',
            'kernel_initializer', 'bias_initializer',  'negation_initializer',
            'kernel_regularizer', 'bias_regularizer', 'negation_regularizer', 
            'kernel_constraint', 'bias_constraint', 'negation_constraint'
        ):
            setattr(self, attr, locals()[attr])
    def build(self, input_shape):
        input_dim = input_shape[-1]
        self.kernel_ = self.add_weight(
            name="kernel_", 
            shape=(input_dim, self.units), 
            initializer=self.kernel_initializer,
            regularizer=self.kernel_regularizer,
            constraint=self.kernel_constraint
        )
        self.negation_kernel = (
            self.add_weight(
                name="negation_kernel", 
                shape=(input_dim, self.units), 
                initializer=self.negation_initializer,
                regularizer=self.negation_regularizer,
                constraint=self.negation_constraint
            )
            if self.use_negation else None
        )
        self.bias = (
            self.add_weight(
                name="bias", 
                shape=(self.units,), 
                initializer=self.bias_initializer,
                regularizer=self.bias_regularizer,
                constraint=self.bias_constraint
            ) 
            if self.use_bias else None
        )
        self.input_spec = keras.InputSpec(min_ndim=2, axes={-1: input_dim})
        super().build(input_shape)
    @property
    def kernel(self):
        if not self.signed:
            kernel = tf.math.exp(self.kernel_)
            if self.probabilize:
                kernel = kernel / tf.reduce_sum(kernel, axis=0, keepdims=True)
            return kernel
        else:
            kernel = self.kernel_
            if self.probabilize:
                kernel = tf.math.divide_no_nan(kernel, tf.reduce_sum(tf.math.abs(kernel), axis=0, keepdims=True))
            return kernel
    @property
    def expanded_kernel(self):
        if self.negation_kernel is None:
            return self.kernel
        kernel = self.kernel
        negation_kernel = tf.math.sigmoid(self.negation_kernel)
        return tf.concat([negation_kernel * kernel, (1 - negation_kernel) * kernel], axis=0)
    def call(self, inputs, training=False):
        x = inputs
        if self.negation_kernel is not None:
            negation_kernel = tf.math.sigmoid(self.negation_kernel)
            x = tf.expand_dims(x, axis=-1)
            x = negation_kernel * x + (1 - negation_kernel) * tf.ensure_shape(self.tnorm.loss_negation(x), x.shape)
            x = tf.reduce_sum(x * self.kernel, axis=-2)
        else:
            x = tf.linalg.matmul(x, self.kernel)
        if self.bias is not None:
            x = tf.add(x, self.bias)
        if self.signed or self.bias is not None:
            x = relu(x)
        return x

class LossNegationUnit(Layer):
    _layer_attributes = ('kernel', 'expand', 'tnorm')
    _attributes = (*_layer_attributes, *filter(....__ne__, Layer._attributes))
    _nest_methods = Layer._nest_methods | dict(call=Layer._nest_methods['call'] | dict(state=_layer_attributes))
    del _layer_attributes
    _tnorm_default = ADDITIVE_TNORM(30, length=WEIGHT(activation=dict(method='softmax', tnorm='linear')), initializer='linear', type='piecewise')
    def __init__(
        self, 
        /,
        tnorm : Union[_tnorm_default, ADDITIVE_TNORM] = ADDITIVE_TNORM('soft_product', tensorinit=True),
        *,
        expand: bool = False,
        kernel_initializer: Union[callable, str, TENSOR] = "glorot_uniform",
        kernel_regularizer: Union[None, Regularizer] = None,
        kernel_constraint: Union[None, Constraint] = None,
        **kwargs
    ):
        super().__init__(**kwargs)
        for attr in ('tnorm', 'expand', 'kernel_initializer', 'kernel_regularizer', 'kernel_constraint'):
            setattr(self, attr, locals()[attr])
    def build(self, input_shape):
        input_dim = input_shape[-1]
        self.kernel = self.add_weight(
            name="kernel",
            shape=(input_dim,), 
            initializer=self.kernel_initializer,
            regularizer=self.kernel_regularizer,
            constraint=self.kernel_constraint,
            activation="sigmoid"
        )
        self.input_spec = keras.InputSpec(min_ndim=2, axes={-1: input_dim})
        super().build(input_shape)
    def call(self, inputs, training=False):
        outputs = [self.kernel * inputs, (1. - self.kernel) * tf.ensure_shape(self.tnorm.loss_negation(inputs), inputs.shape)]
        return tf.concat(outputs, axis=-1) if self.expand else tf.math.add(*outputs)

class NegationUnit(Layer):
    _layer_attributes = ('kernel', 'expand')
    _attributes = (*_layer_attributes, *filter(....__ne__, Layer._attributes))
    _nest_methods = Layer._nest_methods | dict(call=Layer._nest_methods['call'] | dict(state=_layer_attributes))
    del _layer_attributes
    def __init__(
        self, 
        /,
        *,
        expand: bool = False,
        kernel_initializer: Union[callable, str, TENSOR] = "glorot_uniform",
        kernel_regularizer: Union[None, Regularizer] = None,
        kernel_constraint: Union[None, Constraint] = None,
        **kwargs
    ):
        super().__init__(**kwargs)
        for attr in ('expand', 'kernel_initializer', 'kernel_regularizer', 'kernel_constraint'):
            setattr(self, attr, locals()[attr])
    def build(self, input_shape):
        input_dim = input_shape[-1]
        self.kernel = self.add_weight(
            name="kernel",
            shape=(input_dim,), 
            initializer=self.kernel_initializer,
            regularizer=self.kernel_regularizer,
            constraint=self.kernel_constraint,
            activation="sigmoid"
        )
        self.input_spec = keras.InputSpec(min_ndim=2, axes={-1: input_dim})
        super().build(input_shape)
    def call(self, inputs, training=False):
        outputs = [self.kernel * inputs, (1. - self.kernel) * (1. - inputs)]
        return tf.concat(outputs, axis=-1) if self.expand else tf.math.add(*outputs)

class LossNegationLayer(Layer):
    static_build = True
    _attributes = ('tnorm', *filter(....__ne__, Layer._attributes))
    _nest_methods = Layer._nest_methods | dict(call=dict(compile=False))
    _tnorm_default = ADDITIVE_TNORM(30, length=WEIGHT(activation=dict(method='softmax', tnorm='linear')), initializer='linear', type='piecewise')
    def __init__(
        self, 
        /,
        tnorm : Union[_tnorm_default, ADDITIVE_TNORM] = ADDITIVE_TNORM('soft_product', tensorinit=True),
        **kwargs
    ):
        super().__init__(**kwargs)
        self.tnorm = tnorm
    def call(self, inputs, training=False):
        return tf.ensure_shape(self.tnorm.loss_negation(inputs), inputs.shape)

class NegationLayer(Layer):
    static_build = True
    _attributes = tuple(filter(....__ne__, Layer._attributes))
    _nest_methods = Layer._nest_methods | dict(call=dict(compile=False))
    def call(self, inputs, training=False):
        return 1. - inputs

class LossNegationExpand(Layer):
    static_build = True
    _attributes = ('tnorm', 'axis', *filter(....__ne__, Layer._attributes))
    _nest_methods = Layer._nest_methods | dict(call=dict(compile=False))
    _tnorm_default = ADDITIVE_TNORM(30, length=WEIGHT(activation=dict(method='softmax', tnorm='linear')), initializer='linear', type='piecewise')
    def __init__(
        self, 
        /,
        tnorm: Union[_tnorm_default, ADDITIVE_TNORM] = ADDITIVE_TNORM('soft_product', tensorinit=True),
        *,
        axis: int = -1,
        **kwargs
    ):
        super().__init__(**kwargs)
        self.tnorm = tnorm
        self.axis = axis
    def call(self, inputs, training=False):
        return tf.concat([inputs, tf.ensure_shape(self.tnorm.loss_negation(inputs), inputs.shape)], axis=self.axis)

class NegationExpand(Layer):
    static_build = True
    _attributes = ('axis', *filter(....__ne__, Layer._attributes))
    _nest_methods = Layer._nest_methods | dict(call=dict(compile=False))
    def __init__(
        self, 
        /,
        *,
        axis: int = -1,
        **kwargs
    ):
        super().__init__(**kwargs)
        self.axis = axis
    def call(self, inputs, training=False):
        return tf.concat([inputs, 1. - inputs], axis=self.axis)

class LogisticLayer(Layer):
    static_build = True
    _attributes = ('tnorm', *filter(....__ne__, Layer._attributes))
    _nest_methods = Layer._nest_methods | dict(call=dict(compile=False))
    _tnorm_default = ADDITIVE_TNORM(30, length=WEIGHT(activation=dict(method='softmax', tnorm='linear')), initializer='linear', type='piecewise')
    def __init__(
        self, 
        /,
        tnorm : Union[_tnorm_default, ADDITIVE_TNORM] = ADDITIVE_TNORM('soft_product', tensorinit=True),
        **kwargs
    ):
        super().__init__(**kwargs)
        self.tnorm = tnorm
    def call(self, inputs, training=False):
        return tf.ensure_shape(self.tnorm.ginv(inputs), inputs.shape)

class LossLayer(Layer):
    static_build = True
    _attributes = ('tnorm', *filter(....__ne__, Layer._attributes))
    _nest_methods = Layer._nest_methods | dict(call=dict(compile=False))
    _tnorm_default = ADDITIVE_TNORM(30, length=WEIGHT(activation=dict(method='softmax', tnorm='linear')), initializer='linear', type='piecewise')
    def __init__(
        self, 
        /,
        tnorm : Union[_tnorm_default, ADDITIVE_TNORM] = ADDITIVE_TNORM('soft_product', tensorinit=True),
        **kwargs
    ):
        super().__init__(**kwargs)
        self.tnorm = tnorm
    def call(self, inputs, training=False):
        return tf.ensure_shape(self.tnorm.g(inputs), inputs.shape)

class ScalingLayer(Layer):
    static_build = True
    _attributes = ('tnorm', *filter(....__ne__, Layer._attributes))
    _nest_methods = Layer._nest_methods | dict(call=dict(compile=False))
    _tnorm_default = ADDITIVE_TNORM(30, length=WEIGHT(activation=dict(method='softmax', tnorm='linear')), initializer='linear', type='piecewise')
    def __init__(
        self, 
        /,
        tnorm : Union[_tnorm_default, ADDITIVE_TNORM] = ADDITIVE_TNORM('soft_product', tensorinit=True),
        **kwargs
    ):
        super().__init__(**kwargs)
        self.tnorm = tnorm
    def call(self, inputs, training=False):
        return tf.ensure_shape(self.tnorm.g_(inputs), inputs.shape)

class NormalizingLayer(Layer):
    static_build = True
    _attributes = ('tnorm', *filter(....__ne__, Layer._attributes))
    _nest_methods = Layer._nest_methods | dict(call=dict(compile=False))
    _tnorm_default = ADDITIVE_TNORM(30, length=WEIGHT(activation=dict(method='softmax', tnorm='linear')), initializer='linear', type='piecewise')
    def __init__(
        self, 
        /,
        tnorm : Union[_tnorm_default, ADDITIVE_TNORM] = ADDITIVE_TNORM('soft_product', tensorinit=True),
        **kwargs
    ):
        super().__init__(**kwargs)
        self.tnorm = tnorm
    def call(self, inputs, training=False):
        return tf.ensure_shape(self.tnorm.ginv_(inputs), inputs.shape)

class ProbabilizeLayer(Layer):
    static_build = True
    _attributes = ('tnorm', 'axis', *filter(....__ne__, Layer._attributes))
    _nest_methods = Layer._nest_methods | dict(call=dict(compile=False))
    _tnorm_default = ADDITIVE_TNORM(num=30, length=WEIGHT(activation=dict(method='softmax', tnorm='linear')), initializer='linear', type='piecewise')
    def __init__(
        self, 
        /,
        tnorm : Union[None, _tnorm_default, ADDITIVE_TNORM] = None,
        axis: int = -1,
        **kwargs
    ):
        super().__init__(**kwargs)
        self.tnorm = tnorm
        self.axis = axis
    def call(self, inputs, training=False):
        atom = tf.ensure_shape(self.tnorm.g_(inputs) if self.tnorm is not None else relu(inputs), inputs.shape)
        return tf.math.divide_no_nan(atom, tf.reduce_sum(atom, axis=self.axis, keepdims=True))

class TNormLayer(Layer):
    static_build = True
    _attributes = ('tnorm', 'method', *filter(....__ne__, Layer._attributes))
    _nest_methods = Layer._nest_methods | dict(call=dict(compile=False))
    _tnorm_default = ADDITIVE_TNORM(30, length=WEIGHT(activation=dict(method='softmax', tnorm='linear')), initializer='linear', type='piecewise')
    _binary_methods = {
        'operation', 'residuum', 'infimum', 'supremum', 'conjonction', 'disjunction', 'loss_disjunction', 
        'implication', 'difference', 'equivalence', 'coequivalence', 'cosymmetric_difference', 'symmetric_difference',
        'crossentropy', 'conj', 'disj', 'sparse_conj', 'sparse_disj', 'aggregate', 'coaggregate',
    }
    _unary_methods = {
        'g', 'ginv', 'g_', 'ginv_', 'loss_negation', 'exp', 'log', 'expm1', 'log1p', 'tanh', 
        'sigmoid', 'sigmoid_inverse', 'softmax'
    }
    def __init__(
        self, 
        /,
        method: str = 'operation',
        tnorm : Union[_tnorm_default, ADDITIVE_TNORM] = ADDITIVE_TNORM('soft_product', tensorinit=True),
        **kwargs
    ):
        super().__init__(**kwargs)
        self.name += '_%s' % method
        self.method = method
        self.tnorm = tnorm
    def call(self, inputs, training=False):
        if self.method in TNormLayer._binary_methods:
            if not isinstance(inputs, (tuple, list)) or len(inputs) != 2:
                raise ValueError
            output = getattr(self.tnorm, self.method)(*inputs)
            if isinstance(output, AbstractFuzzyTensor):
                output = output.values
            return tf.ensure_shape(output, tf.broadcast_static_shape(*(_.shape for _ in inputs)))
        if self.method in TNormLayer._unary_methods:
            return tf.ensure_shape(getattr(self.tnorm, self.method)(inputs), inputs.shape)
        raise NotImplementedError

class EstimationLayer(Layer):
    _attributes = ('kernel', 'estimation', 'axis', 'dual', *filter(....__ne__, Layer._attributes))
    _nest_methods = Layer._nest_methods | dict(call=dict(compile=False))
    _tnorm_default = TNORM(30, length=WEIGHT(activation=dict(method='softmax', tnorm='linear')), initializer='linear', type='piecewise')
    _measure_default = MEASURE(type='decomposable', tnorm=_tnorm_default, autoinit=True)
    _estimation_default = ESTIMATION(type='choquet', delta=_tnorm_default, measure=_measure_default, autoinit=True)
    def __init__(
        self, 
        /,
        units: int,
        estimation: Union[_estimation_default, ESTIMATION] = ...,
        *,
        axis: int = -1,
        dual: bool = False,
        kernel_initializer: Union[callable, str, TENSOR] = "glorot_uniform",
        kernel_regularizer: Union[None, Regularizer] = None,
        kernel_constraint: Union[None, Constraint] = None,
        **kwargs
    ):
        super().__init__(**kwargs)
        for attr in (
            'units', 'estimation', 'axis', 'dual', 
            'kernel_initializer', 'kernel_regularizer', 'kernel_constraint'
        ):
            setattr(self, attr, locals()[attr])
    def build(self, input_shape):
        input_dim = input_shape[-1]
        self.kernel = self.add_weight(
            name="kernel",
            shape=(input_dim, self.units), 
            initializer=self.kernel_initializer,
            regularizer=self.kernel_regularizer,
            constraint=self.kernel_constraint,
            activation="sigmoid"
        )
        self.input_spec = keras.InputSpec(min_ndim=2, axes={-1: input_dim})
        super().build(input_shape)
    def call(self, inputs, training=False):
        if self.axis != -1:
            raise NotImplementedError
        estimation = self.estimation
        if not isinstance(estimation, EstimationTensor):
            estimation = estimation.tensor
        kernel = self.kernel.tensor
        broadcast_shape = tf.concat([tf.shape(inputs)[:-1], tf.shape(kernel)], 0)
        output_shape = inputs.shape[:-1].concatenate(kernel.shape[-1:])
        if self.dual:
            inputs = 1. - inputs
        inputs = tf.broadcast_to(tf.expand_dims(inputs, -1), broadcast_shape)
        kernel = tf.broadcast_to(kernel, broadcast_shape)
        result = estimation(inputs, kernel, axis=-2).values
        if self.dual:
            result = 1. - result
        return tf.ensure_shape(result, output_shape)

class SemanticLayer(Layer):
    _attributes = ('kernel', 'method', 'estimation', 'tnorm', 'normalize', 'axis', *filter(....__ne__, Layer._attributes))
    _nest_methods = Layer._nest_methods | dict(call=dict(compile=False))
    _tnorm_default = TNORM(30, length=WEIGHT(activation=dict(method='softmax', tnorm='linear')), initializer='linear', type='piecewise', autoinit=True)
    _measure_default = MEASURE(type='decomposable', tnorm=_tnorm_default, autoinit=True)
    _estimation_default = ESTIMATION(type='choquet', delta=_tnorm_default, measure=_measure_default, autoinit=True)
    _normalize_default = NORMALIZATION(type='scaling', tnorm=_tnorm_default)
    _method_register = {
        'crossentropy', 
        'aggregate',
        'coaggregate',
        'conj',
        'disj',
        'all',
        'any',
        'inf',
        'sup',
        'inclusion',
        'double_inclusion',
        'symmetric_inclusion',
        'intersection',
        'union',
        'link',
        'cover',
        'jaccard',
        'jaccard_inclusion',
        'overlap',
        'dice',
        'all*',
        'any*',
        'inf*',
        'sup*',
        'inclusion*',
        'jaccard_inclusion*',
        'inner_product'
    }
    def __init__(
        self, 
        /,
        units: int,
        method: str = 'inclusion',
        estimation: Union[_estimation_default, ESTIMATION] = ...,
        tnorm: Union[_tnorm_default, TNORM] = ...,
        normalize: Union[None, _normalize_default, NORMALIZATION] = ...,
        *,
        axis: int = -1,
        kernel_initializer: Union[callable, str, TENSOR] = "glorot_uniform",
        kernel_regularizer: Union[None, Regularizer] = None,
        kernel_constraint: Union[None, Constraint] = None,
        **kwargs
    ):
        if method not in type(self)._method_register:
            raise ValueError
        super().__init__(**kwargs)
        self.name += '_%s' % method
        for attr in ('units', 'method', 'axis', 'kernel_initializer', 'kernel_regularizer', 'kernel_constraint'):
            setattr(self, attr, locals()[attr])
        self.estimation = (
            estimation if method not in (
                'crossentropy', 'conj', 'disj', 'aggregate', 'coaggregate', 
                'inf', 'sup', 'inf*', 'sup*'
            )
            else None
        )
        self.tnorm = (
            tnorm if method not in (
                'inf', 'sup', 'all', 'any', 
                'inf*', 'sup*', 'all*', 'any*',
                'intersection', 'union', 'link', 'cover'
            )
            else None
        )
        self.normalize = (
            normalize if method in (
                'inclusion', 'inclusion*', 'double_inclusion', 'symmetric_inclusion'
            )
            else None
        )
    def build(self, input_shape):
        input_dim = input_shape[-1]
        activation = (
            'exp' 
            # 'abs'
            if self.method in (
                'crossentropy', 'aggregate', 'coaggregate', 
                'conj', 'disj'#, 'all', 'any', 'inf', 'sup'
            )
            # else ('compose', ('divide', float(input_dim)), 'exp') if self.method in ('conj', 'disj')
            # else 'abs' if self.method in ('conj', 'disj')
            else 'sigmoid'
            # else ('ginv', 'linear')
            # else 'clip'
        )
        self.kernel = self.add_weight(
            name="kernel",
            shape=(input_dim, self.units), 
            initializer=self.kernel_initializer,
            regularizer=self.kernel_regularizer,
            constraint=self.kernel_constraint,
            activation=activation
        )
        self.input_spec = keras.InputSpec(min_ndim=2, axes={-1: input_dim})
        super().build(input_shape)
        if self.method in ('conj', 'disj', 'crossentropy'):
            self.kernel.variable.assign(self.kernel.variable - tf.math.log(float(input_dim) * 2))
    def call(self, inputs, training=False):
        if self.axis != -1:
            raise NotImplementedError
        estimation = self.estimation
        if not isinstance(estimation, (EstimationTensor, type(None))):
            estimation = estimation.tensor
        tnorm = self.tnorm
        if not isinstance(tnorm, (TNormTensor, type(None))):
            tnorm = tnorm.tensor
        if tnorm is None:
            tnorm = 'linear'
        logic = LogicTensor(estimation=estimation, tnorm=tnorm)
        kernel = self.kernel.tensor
        broadcast_shape = tf.concat([tf.shape(inputs)[:-1], tf.shape(kernel)], 0)
        output_shape = inputs.shape[:-1].concatenate(kernel.shape[-1:])
        inputs = tf.broadcast_to(tf.expand_dims(inputs, -1), broadcast_shape)
        kernel = tf.broadcast_to(kernel, broadcast_shape)
        args = (
            (inputs, kernel) if self.method in (
                'crossentropy', 'aggregate', 'coaggregate', 'conj', 'disj',
                'all', 'any', 'inf', 'sup', 'inclusion*', 'jaccard_inclusion*'
            ) else (kernel, inputs)
        )
        kwargs = dict()
        if self.method in ('inclusion', 'inclusion*', 'double_inclusion', 'symmetric_inclusion'):
            kwargs['normalize'] = self.normalize.tensor
        method = self.method
        if method[-1:] == '*':
            method = method[:-1]
        result = (
            getattr(logic, method)(*args, **kwargs, axis=-2) if method != 'inner_product'
            else logic.dot(*args, operation='*', estimation='any', axis=-2)
        )
        if isinstance(result, AbstractFuzzyTensor):
            result = result.values
        return tf.ensure_shape(result, output_shape)

#
# The following are subclasses of some layers implemented in
# Keras v3.5.0 (https://github.com/keras-team/keras/tree/v3.5.0/keras/src/layers)
# with an added inheritence and compatibility with the nested implementation `Layer`.
# - `v3.5.0/keras/src/layers/convolutional`:
#   - `BaseConv`
#   - `Conv1D`
#   - `Conv2D`
#   - `Conv3D`
# - `v3.5.0/keras/src/layers/pooling`:
#   - `BasePooling`
#   - `AveragePooling2D`
#   - `AveragePooling3D`
#   - `MaxPooling2D`
#   - `MaxPooling3D`
#   - `BaseGlobalPooling`
#   - `GlobalAveragePooling2D`
#   - `GlobalAveragePooling3D`
#   - `GlobalMaxPooling2D`
#   - `GlobalMaxPooling3D`
# - `v3.5.0/keras/src/layers/reshaping`:
#   - `Reshape`
#   - `Flatten`
#   - `ZeroPadding2D`
#   - `ZeroPadding3D`
#   - `Cropping2D`
#   - `Cropping3D`
#

keras_BaseConv = keras.layers.Conv2D.mro()[1]
assert keras_BaseConv.__name__ == 'BaseConv'

class BaseConv(keras_BaseConv, Layer):
    _layer_attributes = (
        'rank', 'filters', 'strides', 'padding', 'dilation_rate', 'data_format',
        '_kernel', 'lora_kernel_a', 'lora_kernel_b', 
        'use_bias', 'bias', 'activation', 'lora_enabled'
    )
    _attributes = (*_layer_attributes, *filter(....__ne__, Layer._attributes))
    _nest_methods = Layer._nest_methods | dict(
        call=Layer._nest_methods['call'] | dict(state=_layer_attributes),
        kernel=dict(compile=False),
        convolution_op=dict(compile=False)
    )
    del _layer_attributes
    def __init__(
        self,
        /,
        rank: int,
        filters: int,
        kernel_size: Union[int, tuple[int, ...]],
        strides: Union[int, tuple[int, ...]] = 1,
        padding: frozenset({'valid', 'same'}) = "valid",
        data_format: frozenset({None, 'channels_last', 'channels_first'}) = None,
        dilation_rate: Union[int, tuple[int, ...]] = 1,
        groups: int = 1,
        activation: Union[None, ActivationBase, Activation] = None,
        use_bias: bool = True,
        kernel_initializer: Union[callable, str, TENSOR] = "glorot_uniform",
        bias_initializer: Union[callable, str, TENSOR] = "zeros",
        kernel_regularizer: Union[None, Regularizer] = None,
        bias_regularizer: Union[None, Regularizer] = None,
        activity_regularizer: Union[None, Regularizer] = None,
        kernel_constraint: Union[None, Constraint] = None,
        bias_constraint: Union[None, Constraint] = None,
        lora_rank: Union[None, int] = None,
        **kwargs,
    ):
        kwargs = kwargs | {attr: locals()[attr] for attr in (
            'rank', 'filters', 'kernel_size', 'strides', 'padding', 
            'data_format', 'dilation_rate', 'groups', 'use_bias', 'lora_rank'
        )}
        super().__init__(activity_regularizer=activity_regularizer, **kwargs)
        for attr in (
            'activation', 'kernel_initializer', 'bias_initializer',
            'kernel_regularizer', 'bias_regularizer', 'kernel_constraint', 'bias_constraint'
        ):
            setattr(self, attr, locals()[attr])
        self.lora_enabled = False
        self.lora_kernel_a = self.lora_kernel_b = None
    def build(self, input_shape):
        keras_BaseConv.build(self, input_shape)
        super(keras_BaseConv, self).build(input_shape)

class Conv1D(keras.layers.Conv1D, BaseConv):
    _layer_attributes = (
        'rank', 'filters', 'kernel_size', 'strides', 'padding', 'dilation_rate', 'data_format',
        '_kernel', 'lora_kernel_a', 'lora_kernel_b', 
        'use_bias', 'bias', 'activation', 'lora_enabled'
    )
    _attributes = (*_layer_attributes, *filter(....__ne__, Layer._attributes))
    _nest_methods = BaseConv._nest_methods | dict(
        call=BaseConv._nest_methods['call'] | dict(state=_layer_attributes),
        _compute_causal_padding=dict(compile=False)
    )
    del _layer_attributes
    def __init__(
        self,
        /,
        filters: int,
        kernel_size: Union[int, tuple[int, ...]],
        strides: Union[int, tuple[int, ...]] = 1,
        padding: frozenset({'valid', 'same', 'causal'}) = "valid",
        data_format: frozenset({None, 'channels_last', 'channels_first'}) = None,
        dilation_rate: Union[int, tuple[int, ...]] = 1,
        groups: int = 1,
        activation: Union[None, ActivationBase, Activation] = None,
        use_bias: bool = True,
        kernel_initializer: Union[callable, str, TENSOR] = "glorot_uniform",
        bias_initializer: Union[callable, str, TENSOR] = "zeros",
        kernel_regularizer: Union[None, Regularizer] = None,
        bias_regularizer: Union[None, Regularizer] = None,
        activity_regularizer: Union[None, Regularizer] = None,
        kernel_constraint: Union[None, Constraint] = None,
        bias_constraint: Union[None, Constraint] = None,
        **kwargs,
    ):
        kwargs = kwargs | {attr: locals()[attr] for attr in (
            'filters', 'kernel_size', 'strides', 'padding', 
            'data_format', 'dilation_rate', 'groups', 'use_bias', 
            'activation', 'activation', 'kernel_initializer', 'bias_initializer',
            'kernel_regularizer', 'bias_regularizer', 'kernel_constraint', 'bias_constraint'
        )}
        super().__init__(**kwargs)

class Conv2D(keras.layers.Conv2D, BaseConv):
    pass

class Conv3D(keras.layers.Conv3D, BaseConv):
    pass

keras_BasePooling = keras.layers.AveragePooling2D.mro()[1]
assert keras_BasePooling.__name__ == 'BasePooling'

class BasePooling(keras_BasePooling, Layer):
    static_build = True
    _layer_attributes = ('pool_mode', 'pool_size', 'strides', 'padding', 'data_format')
    _attributes = (*_layer_attributes, *filter(....__ne__, Layer._attributes))
    _nest_methods = Layer._nest_methods | dict(call=Layer._nest_methods['call'] | dict(state=_layer_attributes))
    del _layer_attributes
    def __init__(
        self,
        /,
        pool_size: Union[int, tuple[int,...]],
        strides: Union[int, tuple[int, ...], None],
        pool_dimensions: int,
        pool_mode: frozenset({'max', 'average'}) = "max",
        *,
        padding: frozenset({'valid', 'same', 'causal'}) = "valid",
        data_format: frozenset({None, 'channels_last', 'channels_first'}) = None,
        **kwargs,
    ):
        kwargs = kwargs | {attr: locals()[attr] for attr in (
            'pool_size', 'pool_dimensions', 'pool_mode', 'strides', 'padding', 'data_format'
        )}
        super().__init__(**kwargs)

class AveragePooling2D(keras.layers.AveragePooling2D, BasePooling):
    pass

class AveragePooling3D(keras.layers.AveragePooling3D, BasePooling):
    pass

class MaxPooling2D(keras.layers.MaxPooling2D, BasePooling):
    pass

class MaxPooling3D(keras.layers.MaxPooling3D, BasePooling):
    pass

keras_BaseGlobalPooling = keras.layers.GlobalAveragePooling2D.mro()[1]
assert keras_BaseGlobalPooling.__name__ == 'BaseGlobalPooling'

class BaseGlobalPooling(keras_BaseGlobalPooling, Layer):
    static_build = True
    _layer_attributes = ('data_format', 'keepdims')
    _attributes = (*_layer_attributes, *filter(....__ne__, Layer._attributes))
    _nest_methods = Layer._nest_methods | dict(call=Layer._nest_methods['call'] | dict(state=_layer_attributes))
    del _layer_attributes
    def __init__(
        self,
        /,
        pool_dimensions: int,
        *,
        data_format: frozenset({None, 'channels_last', 'channels_first'}) = None,
        keepdims: bool = False,
        **kwargs,
    ):
        kwargs = kwargs | {attr: locals()[attr] for attr in (
            'pool_dimensions', 'data_format', 'keepdims'
        )}
        super().__init__(**kwargs)

class GlobalAveragePooling2D(keras.layers.GlobalAveragePooling2D, BaseGlobalPooling):
    pass

class GlobalAveragePooling3D(keras.layers.GlobalAveragePooling3D, BaseGlobalPooling):
    pass

class GlobalMaxPooling2D(keras.layers.GlobalMaxPooling2D, BaseGlobalPooling):
    pass

class GlobalMaxPooling3D(keras.layers.GlobalMaxPooling3D, BaseGlobalPooling):
    pass

class Reshape(keras.layers.Reshape, Layer):
    _layer_attributes = ('_resolved_target_shape',)
    _attributes = (*_layer_attributes, *filter(....__ne__, Layer._attributes))
    _nest_methods = Layer._nest_methods | dict(call=Layer._nest_methods['call'] | dict(state=_layer_attributes))
    del _layer_attributes
    def __init__(
            self,
            /,
            target_shape: tuple[int, ...],
            **kwargs
        ):
        super().__init__(target_shape, **kwargs)
    def build(self, input_shape):
        keras.layers.Reshape.build(self, input_shape)
        super(keras.layers.Reshape, self).build(input_shape)

class Flatten(keras.layers.Flatten, Layer):
    static_build = True
    _layer_attributes = ('_channels_first',)
    _attributes = (*_layer_attributes, *filter(....__ne__, Layer._attributes))
    _nest_methods = Layer._nest_methods | dict(
        call=Layer._nest_methods['call'] | dict(state=_layer_attributes),
        compute_output_shape=dict(compile=False)
    )
    del _layer_attributes
    def __init__(
            self,
            /,
            *,
            data_format: frozenset({None, 'channels_last', 'channels_first'}) = None,
            **kwargs
        ):
        super().__init__(data_format=data_format, **kwargs)
    def call(self, inputs):
        return tf.reshape(inputs, [tf.shape(inputs)[0], -1])

class ZeroPadding2D(keras.layers.ZeroPadding2D, Layer):
    static_build = True
    _layer_attributes = ('padding', 'data_format')
    _attributes = (*_layer_attributes, *filter(....__ne__, Layer._attributes))
    _nest_methods = Layer._nest_methods | dict(call=Layer._nest_methods['call'] | dict(state=_layer_attributes))
    del _layer_attributes
    def __init__(
            self,
            /,
            padding: Union[int, tuple[int, int], tuple[(tuple[int,int],)*2]] = (1, 1),
            *,
            data_format: frozenset({None, 'channels_last', 'channels_first'}) = None,
            **kwargs
        ):
        super().__init__(padding, data_format=data_format, **kwargs)
    
class ZeroPadding3D(keras.layers.ZeroPadding3D, Layer):
    static_build = True
    _layer_attributes = ('padding', 'data_format')
    _attributes = (*_layer_attributes, *filter(....__ne__, Layer._attributes))
    _nest_methods = Layer._nest_methods | dict(call=Layer._nest_methods['call'] | dict(state=_layer_attributes))
    del _layer_attributes
    def __init__(self,
            /,
            padding: Union[int, tuple[int, int, int], tuple[(tuple[int,int],)*3]] = (1, 1, 1),
            *,
            data_format: frozenset({None, 'channels_last', 'channels_first'}) = None,
            **kwargs
        ):
        super().__init__(padding, data_format=data_format, **kwargs)

class Cropping2D(keras.layers.Cropping2D, Layer):
    static_build = True
    _layer_attributes = ('cropping', 'data_format')
    _attributes = (*_layer_attributes, *filter(....__ne__, Layer._attributes))
    _nest_methods = Layer._nest_methods | dict(call=Layer._nest_methods['call'] | dict(state=_layer_attributes))
    del _layer_attributes
    def __init__(
            self,
            /,
            cropping: Union[int, tuple[int, int], tuple[(tuple[int,int],)*2]] = ((1, 1), (1, 1)),
            *,
            data_format: frozenset({None, 'channels_last', 'channels_first'}) = None,
            **kwargs
        ):
        super().__init__(cropping, data_format=data_format, **kwargs)

class Cropping3D(keras.layers.Cropping3D, Layer):
    static_build = True
    _layer_attributes = ('cropping', 'data_format')
    _attributes = (*_layer_attributes, *filter(....__ne__, Layer._attributes))
    _nest_methods = Layer._nest_methods | dict(call=Layer._nest_methods['call'] | dict(state=_layer_attributes))
    del _layer_attributes
    def __init__(self,
            /,
            cropping: Union[int, tuple[int, int, int], tuple[(tuple[int,int],)*3]] = ((1, 1), (1, 1), (1, 1)),
            *,
            data_format: frozenset({None, 'channels_last', 'channels_first'}) = None,
            **kwargs
        ):
        super().__init__(cropping, data_format=data_format, **kwargs)











