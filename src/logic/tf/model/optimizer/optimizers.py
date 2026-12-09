#
# Adapted from Keras v3.5.0 (https://github.com/keras-team/keras/tree/v3.5.0/keras/src/optimizers/)
# Copyright (c) The Keras Authors
# Licensed under the Apache License, Version 2.0;
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# 
#        http://www.apache.org/licenses/LICENSE-2.0
# 
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS,
#    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#    See the License for the specific language governing permissions and
#    limitations under the License.
# ==============================================================================
# 
# Modifications Copyright (c) 2026 Salim Nibouche
# Licensed under the MIT License
#
# The following optimizer classes from `v3.5.0/keras/src/optimizers/` 
# are subclassed with some methods reimplemented with a readapted modified code:
# - `RMSprop` from `v3.5.0/keras/src/optimizers/rmsprop.py`
# - `Adam` from `v3.5.0/keras/src/optimizers/adam.py`
# - `SGD` from `v3.5.0/keras/src/optimizers/sgd.py`
# - `LossScaleOptimizer` from `v3.5.0/keras/src/optimizers/loss_scale_optimizer.py`
# - `RMSprop` from `v3.5.0/keras/src/optimizers/rmsprop.py`
# 
# The operations, variables, conditions, etc were reimplemented using tensorflow operations, and tensor inputs,
# in a way compatible with `tf.function` graphs, with `reduce_retracing=True`.
#

import tensorflow as tf, numpy as np
from tensorflow import keras

from ...util import keras_ops as ops

from ..nest import Nested, Nest

from .util import _is_possibly_non_null, _cond
from .optimizer_base import Optimizer, _register_optimizer

class RMSprop(keras.optimizers.RMSprop, Optimizer):
    def build(self, var_list):
        if self.built:
            return
        dtype = var_list[0].dtype
        for attr in ('rho', 'epsilon'):
            val = getattr(self, attr)
            if val is not None and (not tf.is_tensor(val) or val.dtype != dtype):
                setattr(self, attr, tf.cast(val, dtype=dtype))
        super(keras.optimizers.RMSprop, self).build(var_list)
        self._velocities = []
        for var in var_list:
            self._velocities.append(
                self.add_variable_from_reference(var, "velocity")
            )
        self._momentums = []
        if tf.is_tensor(self.momentum) or self.momentum > 0.:
            for var in var_list:
                self._momentums.append(
                    self.add_variable_from_reference(var, "momentum")
                )
        self._average_gradients = []
        if tf.is_tensor(self.centered) or self.centered:
            for var in var_list:
                self._average_gradients.append(
                    self.add_variable_from_reference(var, "average_gradient")
                )
    def update_step(self, gradient, variable, learning_rate):
        lr = ops.cast(learning_rate, variable.dtype)
        gradient = ops.cast(gradient, variable.dtype)
        velocity = self._velocities[self._get_variable_index(variable)]
        rho = self.rho
        self.assign(
            velocity,
            ops.add(
                ops.multiply(rho, velocity),
                ops.multiply(1 - rho, ops.square(gradient)),
            ),
        )
        def _centered_step():
            average_grad = self._average_gradients[self._get_variable_index(variable)]
            self.assign(
                average_grad,
                ops.add(
                    ops.multiply(rho, average_grad),
                    ops.multiply(1 - rho, gradient)
                ),
            )
            return velocity - ops.square(average_grad) + self.epsilon
        denominator = _cond(self.centered, _centered_step, lambda: ops.add(velocity, self.epsilon))
        increment = ops.divide(ops.multiply(lr, gradient), ops.sqrt(denominator))
        def _momentum_step():
            momentum = self._momentums[self._get_variable_index(variable)]
            self.assign(
                momentum,
                ops.add(ops.multiply(self.momentum, momentum), increment),
            )
            self.assign_sub(variable, momentum)
        _cond(self.momentum > 0., _momentum_step, lambda: self.assign_sub(variable, increment))

class Adam(keras.optimizers.Adam, Optimizer):
    def build(self, var_list):
        if self.built:
            return
        dtype = var_list[0].dtype
        for attr in ('beta_1', 'beta_2', 'epsilon'):
            val = getattr(self, attr)
            if val is not None and (not tf.is_tensor(val) or val.dtype != dtype):
                setattr(self, attr, tf.cast(val, dtype=dtype))
        super(keras.optimizers.Adam, self).build(var_list)
        self._momentums = []
        self._velocities = []
        for var in var_list:
            self._momentums.append(
                self.add_variable_from_reference(
                    reference_variable=var, name="momentum"
                )
            )
            self._velocities.append(
                self.add_variable_from_reference(
                    reference_variable=var, name="velocity"
                )
            )
        if _is_possibly_non_null(self.amsgrad):
            self._velocity_hats = []
            for var in var_list:
                self._velocity_hats.append(
                    self.add_variable_from_reference(
                        reference_variable=var, name="velocity_hat"
                    )
                )
    def update_step(self, gradient, variable, learning_rate):
        lr = ops.cast(learning_rate, variable.dtype)
        gradient = ops.cast(gradient, variable.dtype)
        local_step = ops.cast(self.iterations + 1, variable.dtype)
        beta_1_power = ops.power(
            ops.cast(self.beta_1, variable.dtype), local_step
        )
        beta_2_power = ops.power(
            ops.cast(self.beta_2, variable.dtype), local_step
        )
        m = self._momentums[self._get_variable_index(variable)]
        v = self._velocities[self._get_variable_index(variable)]
        alpha = lr * ops.sqrt(1 - beta_2_power) / (1 - beta_1_power)
        self.assign_add(
            m, ops.multiply(ops.subtract(gradient, m), 1 - self.beta_1)
        )
        self.assign_add(
            v,
            ops.multiply(
                ops.subtract(ops.square(gradient), v), 1 - self.beta_2
            ),
        )
        def _ams_step():
            v_hat = self._velocity_hats[self._get_variable_index(variable)]
            _v = ops.maximum(v_hat, v)
            self.assign(v_hat, _v)
            return _v
        v = _cond(self.amsgrad, _ams_step, lambda: v)
        self.assign_sub(
            variable,
            ops.divide(
                ops.multiply(m, alpha), ops.add(ops.sqrt(v), self.epsilon)
            ),
        )

class SGD(keras.optimizers.SGD, Optimizer):
    def __init__(
        self,
        learning_rate=0.01,
        momentum=0.0,
        nesterov=False,
        weight_decay=None,
        clipnorm=None,
        clipvalue=None,
        global_clipnorm=None,
        use_ema=False,
        ema_momentum=0.99,
        ema_overwrite_frequency=None,
        loss_scale_factor=None,
        gradient_accumulation_steps=None,
        name="SGD",
        **kwargs,
    ):
        super(keras.optimizers.SGD, self).__init__(
            learning_rate=learning_rate,
            name=name,
            weight_decay=weight_decay,
            clipnorm=clipnorm,
            clipvalue=clipvalue,
            global_clipnorm=global_clipnorm,
            use_ema=use_ema,
            ema_momentum=ema_momentum,
            ema_overwrite_frequency=ema_overwrite_frequency,
            loss_scale_factor=loss_scale_factor,
            gradient_accumulation_steps=gradient_accumulation_steps,
            **kwargs,
        )
        if isinstance(momentum, (float, int, np.number)) and momentum == 0:
            self.momentum = None
        else:
            if not tf.is_tensor(momentum):
                momentum = tf.convert_to_tensor(momentum)
            if not momentum.dtype.is_floating:
                raise TypeError
            with tf.control_dependencies([
                tf.Assert(tf.rank(momentum) == 0, ('',)), 
                tf.Assert((momentum >= 0.) & (momentum <= 1.), ('',))
            ]):
                self.momentum = tf.identity(momentum)
        if not tf.is_tensor(nesterov):
            nesterov = tf.convert_to_tensor(nesterov)
        if nesterov.dtype != 'bool':
            raise TypeError
        self.nesterov = nesterov
    def build(self, variables):
        if self.built:
            return
        dtype = variables[0].dtype
        for attr in ('momentum',):
            val = getattr(self, attr)
            if val is not None and val.dtype != dtype:
                setattr(self, attr, tf.cast(val, dtype=dtype))
        super(keras.optimizers.SGD, self).build(variables)
        self.momentums = []
        if self.momentum is not None:
            for variable in variables:
                self.momentums.append(
                    self.add_variable_from_reference(
                        reference_variable=variable, name="momentum"
                    )
                )
    def update_step(self, gradient, variable, learning_rate):
        learning_rate = tf.cast(learning_rate, variable.dtype)
        gradient = tf.cast(gradient, variable.dtype)
        m = None
        if self.momentum is not None:
            m = self.momentums[self._get_variable_index(variable)]
        if m is not None:
            momentum = tf.cast(self.momentum, variable.dtype)
            self.assign(
                m,
                tf.math.subtract(
                    tf.math.multiply(m, momentum),
                    tf.math.multiply(gradient, learning_rate),
                ),
            )
            if self.nesterov:
                self.assign_add(
                    variable,
                    tf.math.subtract(
                        tf.math.multiply(m, momentum),
                        tf.math.multiply(gradient, learning_rate),
                    ),
                )
            else:
                self.assign_add(variable, m)
        else:
            self.assign_sub(variable, tf.math.multiply(gradient, learning_rate))

class LossScaleOptimizer(keras.optimizers.LossScaleOptimizer, Optimizer):
    _nest_methods = Optimizer._nest_methods | dict(
        variables=dict(compile=False),
        apply=dict(compile=False),
        _nested_apply=dict(compile=True, state=(
            'step_counter', 'dynamic_scale', 'dynamic_growth_steps', 
            'inner_optimizer', '_trainable_variables'
        )),
        _common_apply=dict(compile=False),
        _stateful_handle_finite_grads=dict(compile=False),
        _stateful_handle_non_finite_grads=dict(compile=False),
        check_finite=dict(compile=False),
        learning_rate=dict(compile=False),
        scale_loss=dict(compile=False),
        finalize_variable_values=dict(compile=False)
    )
    def build(self, var_list):
        if self.built:
            return
        if not isinstance(self.inner_optimizer, Optimizer):
            raise TypeError
        keras.optimizers.LossScaleOptimizer.build(self, var_list)
        self.dynamic_growth_steps = tf.cast(self.dynamic_growth_steps, self.step_counter.dtype)
        self._built = True
    def _nested_apply(self, grads, trainable_variables=None):
        if trainable_variables is not None:
            ids = {_.id for _ in self._trainable_variables}
            if not all(isinstance(_, Nest.Variable) and _.id in ids for _ in trainable_variables):
                raise ValueError
        return self._common_apply(grads, trainable_variables)
    def apply(self, grads, trainable_variables=None):
        if not self.built:
            self.build(trainable_variables)
        if trainable_variables is not None:
            perm = sorted(range(len(trainable_variables)), key=lambda i: self._var_key(trainable_variables[i]))
            grads, trainable_variables = ([_[i] for i in perm] for _ in (grads, trainable_variables))
        return self._nested_apply(grads, trainable_variables=trainable_variables)

_register_optimizer(**{
    'SGD': SGD,
    'sgd': SGD,
    'rmsprop': RMSprop,
    'RMSprop': RMSprop,
    'adam': Adam,
    'Adam': Adam,
    'LossScale': LossScaleOptimizer,
    'loss_scale': LossScaleOptimizer
})
