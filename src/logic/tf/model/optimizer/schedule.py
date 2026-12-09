#
# Adapted from Keras v3.5.0 (https://github.com/keras-team/keras/blob/v3.5.0/keras/src/optimizers/schedules/learning_rate_schedule.py)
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
# The following optimizer classes from `v3.5.0/keras/src/optimizers/schedules/learning_rate_schedule.py` 
# are subclassed with some methods reimplemented with a readapted modified code:
# - `LearningRateSchedule`
# - `ExponentialDecay`
# - `PiecewiseConstantDecay`
# - `PolynomialDecay`
# - `InverseTimeDecay`
# - `CosineDecay`
# - `CosineDecayRestarts`
# 
# The operations, variables, conditions, etc were reimplemented using tensorflow operations, and tensor inputs,
# in a way compatible with `tf.function` graphs, with `reduce_retracing=True`.
#

import tensorflow as tf, numpy as np
from tensorflow import keras
from typing import Union

from ...util import _as_decorator, keras_ops as ops
from ...abstract import LogicalTensor

class LearningRateSchedule(keras.optimizers.schedules.LearningRateSchedule, LogicalTensor):
    @classmethod
    def _as_logical_tensor(cls, obj):
        return get_schedule(obj)

def _as_tensor(_, dtype=None):
    if not tf.is_tensor(_):
        _ = tf.convert_to_tensor(_)
    if dtype is not None:
        if dtype == 'floating':
            if not _.dtype.is_floating:
                raise TypeError
        elif dtype == 'integer':
            if not _.dtype.is_integer:
                raise TypeError
        else:
            if _.dtype != dtype:
                raise TypeError
    return _

def _call_decorator(method):
    @tf.function(reduce_retracing=True)
    def _method_(self, /, step):
        with tf.control_dependencies([
            tf.Assert(tf.rank(step) == 0, ('',)), 
            tf.Assert(step >= 0, ('',))
        ]):
            return method(self, step)
    def method_(self, /, step):
        step = _as_tensor(step, 'integer')
        return _method_(self, step)
    return method_

class ExponentialDecay(keras.optimizers.schedules.ExponentialDecay, LearningRateSchedule):
    initial_learning_rate: tf.Tensor
    decay_steps: tf.Tensor
    decay_rate: tf.Tensor
    staircase: tf.Tensor
    name: str
    def __init__(
        self, /, initial_learning_rate, decay_steps, decay_rate, *, 
        staircase=False, name="ExponentialDecay"
    ):
        initial_learning_rate = _as_tensor(initial_learning_rate, 'floating')
        decay_steps = _as_tensor(decay_steps, 'integer')
        decay_rate = _as_tensor(decay_rate, 'floating')
        staircase = _as_tensor(staircase, 'bool')
        with tf.control_dependencies([
            tf.Assert(tf.reduce_all([
                tf.rank(_) == 0 for _ in (
                    initial_learning_rate, decay_steps, decay_rate, staircase
                )]), ('',)),
            tf.Assert((decay_steps > 0) & (initial_learning_rate >= 0.) & (decay_rate >= 0.), ('',))
        ]):
            decay_steps = tf.cast(decay_steps, 'int32')
            decay_rate = tf.cast(decay_rate, initial_learning_rate.dtype)
        self.initial_learning_rate = initial_learning_rate
        self.decay_steps = decay_steps
        self.decay_rate = decay_rate
        self.staircase = staircase
        self.name = name
    @_call_decorator
    def __call__(self, step):
        with ops.name_scope(self.name):
            dtype = self.initial_learning_rate.dtype
            p = tf.cast(step, dtype) / tf.cast(self.decay_steps, dtype)
            return self.initial_learning_rate * (self.decay_rate ** (tf.math.floor(p) if self.staircase else p))

class PiecewiseConstantDecay(keras.optimizers.schedules.PiecewiseConstantDecay, LearningRateSchedule):
    boundaries: tf.Tensor
    values: tf.Tensor
    name: str
    def __init__(self, /, boundaries, values, *, name="PiecewiseConstant"):
        boundaries = _as_tensor(boundaries, 'integer')
        values = _as_tensor(values, 'floating')
        with tf.control_dependencies([
            tf.Assert(
                (tf.rank(boundaries) == 1) 
            &   (tf.rank(values) == 1) 
            &   (tf.size(boundaries) == tf.size(values) - 1)
            , ('',)),
            tf.Assert(
                tf.math.is_strictly_increasing(boundaries)
            &   tf.reduce_all(boundaries >= 0) 
            &   tf.reduce_all(values >= 0.) 
            , ('',))
        ]):
            self.boundaries, self.values = map(tf.identity, (boundaries, values))
        self.name = name
    @_call_decorator
    def __call__(self, step):
        with ops.name_scope(self.name):
            boundaries = tf.cast(self.boundaries, step.dtype)
            values = self.values
            result_dtype = values.dtype
            result_value = tf.constant(0., dtype=result_dtype)
            step_less_than_first_boundary = tf.cast(
                step <= boundaries[0], result_dtype
            )
            result_value += step_less_than_first_boundary * values[0]
            step_greater_than_last_boundary = tf.cast(
                step > boundaries[-1], result_dtype
            )
            result_value += step_greater_than_last_boundary * values[-1]
            for i in tf.range(tf.size(boundaries) - 1):
                low = boundaries[i]
                high = boundaries[i + 1]
                value = values[i + 1]
                step_in_range = tf.cast(
                    (step > low) & (step <= high), result_dtype
                )
                result_value += step_in_range * value
            return result_value

class PolynomialDecay(keras.optimizers.schedules.PolynomialDecay, LearningRateSchedule):
    initial_learning_rate: tf.Tensor
    decay_steps: tf.Tensor
    end_learning_rate: tf.Tensor
    power: tf.Tensor
    cycle: tf.Tensor
    name: str
    def __init__(
        self, /, initial_learning_rate, decay_steps, *, 
        end_learning_rate=0.0001, power=1.0, cycle=False, name="PolynomialDecay",
    ):
        initial_learning_rate = _as_tensor(initial_learning_rate, 'floating')
        decay_steps = _as_tensor(decay_steps, 'integer')
        end_learning_rate = _as_tensor(end_learning_rate, 'floating')
        power = _as_tensor(power, 'floating')
        cycle = _as_tensor(cycle, 'bool')
        with tf.control_dependencies([
            tf.Assert(tf.reduce_all([
                tf.rank(_) == 0 for _ in (
                    initial_learning_rate, decay_steps, end_learning_rate, power, cycle
                )]), ('',)),
            tf.Assert(
                (decay_steps > 0) 
            &   (initial_learning_rate >= 0.)
            &   (end_learning_rate >= 0.)
            &   (power >= 0.)
            , ('',))
        ]):
            decay_steps = tf.cast(decay_steps, 'int32')
            end_learning_rate = tf.cast(end_learning_rate, initial_learning_rate.dtype)
            power = tf.cast(power, initial_learning_rate.dtype)
        self.initial_learning_rate = initial_learning_rate
        self.decay_steps = decay_steps
        self.end_learning_rate = end_learning_rate
        self.power = power
        self.cycle = cycle
        self.name = name
    @_call_decorator
    def __call__(self, step):
        with ops.name_scope(self.name):
            dtype = self.initial_learning_rate.dtype
            global_step_recomp = tf.cast(step, dtype)
            decay_steps_recomp = tf.cast(self.decay_steps, dtype)
            if self.cycle:
                decay_steps_recomp = decay_steps_recomp * tf.where(
                    global_step_recomp == 0.,
                    1.0,
                    tf.math.ceil(global_step_recomp / decay_steps_recomp),
                )
            else:
                global_step_recomp = tf.minimum(
                    global_step_recomp, decay_steps_recomp
                )
            p = global_step_recomp / decay_steps_recomp
            return tf.math.add(
                tf.math.multiply(
                    self.initial_learning_rate - self.end_learning_rate,
                    ops.power(1. - p, self.power),
                ),
                self.end_learning_rate,
            )

class InverseTimeDecay(keras.optimizers.schedules.InverseTimeDecay, LearningRateSchedule):
    initial_learning_rate: tf.Tensor
    decay_steps: tf.Tensor
    decay_rate: tf.Tensor
    staircase: tf.Tensor
    name: str
    def __init__(
        self, /, initial_learning_rate, decay_steps, decay_rate, *, 
        staircase=False, name="InverseTimeDecay",
    ):
        initial_learning_rate = _as_tensor(initial_learning_rate, 'floating')
        decay_steps = _as_tensor(decay_steps, 'integer')
        decay_rate = _as_tensor(decay_rate, 'floating')
        staircase = _as_tensor(staircase, 'bool')
        with tf.control_dependencies([
            tf.Assert(tf.reduce_all([
                tf.rank(_) == 0 for _ in (
                    initial_learning_rate, decay_steps, decay_rate, staircase
                )]), ('',)),
            tf.Assert(
                (decay_steps > 0) 
            &   (initial_learning_rate >= 0.)
            &   (decay_rate >= 0.)
            , ('',))
        ]):
            decay_steps = tf.cast(decay_steps, 'int32')
            decay_rate = tf.cast(decay_rate, initial_learning_rate.dtype)
        self.initial_learning_rate = initial_learning_rate
        self.decay_steps = decay_steps
        self.decay_rate = decay_rate
        self.staircase = staircase
        self.name = name
    @_call_decorator
    def __call__(self, step):
        with ops.name_scope(self.name):
            dtype = self.initial_learning_rate.dtype
            decay_steps = ops.cast(self.decay_steps, dtype)
            global_step_recomp = ops.cast(step, dtype)
            p = global_step_recomp / decay_steps
            return (
                self.initial_learning_rate 
            /   (self.decay_rate * (tf.math.floor(p) if self.staircase else p) + 1.)
            )

class CosineDecay(keras.optimizers.schedules.CosineDecay, LearningRateSchedule):
    initial_learning_rate: tf.Tensor
    decay_steps: tf.Tensor
    alpha: tf.Tensor
    warmup_target: Union[None, tf.Tensor]
    warmup_steps: tf.Tensor
    name: str
    def __init__(
        self, /, initial_learning_rate, decay_steps, alpha=0.0, *, 
        name="CosineDecay", warmup_target=None, warmup_steps=0,
    ):
        initial_learning_rate = _as_tensor(initial_learning_rate, 'floating')
        decay_steps = _as_tensor(decay_steps, 'integer')
        alpha = _as_tensor(alpha, 'floating')
        if warmup_target is not None:
            warmup_target = _as_tensor(warmup_target, 'floating')
        warmup_steps = _as_tensor(warmup_steps, 'integer')
        with tf.control_dependencies([
            tf.Assert(tf.reduce_all([
                tf.rank(_) == 0 for _ in (
                    initial_learning_rate, decay_steps, alpha, warmup_target, warmup_steps
                ) if _ is not None]), ('',)),
            tf.Assert(
                (decay_steps > 0) 
            &   (warmup_steps >= 0) 
            &   (initial_learning_rate >= 0.)
            &   (alpha >= 0.)
            &   (warmup_target >= 0. if warmup_target is not None else True)
            , ('',))
        ]):
            decay_steps = tf.cast(decay_steps, 'int32')
            warmup_steps = tf.cast(warmup_steps, 'int32')
            alpha = tf.cast(alpha, initial_learning_rate.dtype)
            if warmup_target is not None:
                warmup_target = tf.cast(warmup_target, initial_learning_rate.dtype)
        self.initial_learning_rate = initial_learning_rate
        self.decay_steps = decay_steps
        self.alpha = alpha
        self.name = name
        self.warmup_steps = warmup_steps
        self.warmup_target = warmup_target
    def _decay_function(self, step, decay_steps, decay_from_lr, dtype):
        with ops.name_scope(self.name):
            completed_fraction = step / decay_steps
            pi = tf.constant(np.pi, dtype=dtype)
            cosine_decayed = 0.5 * (1.0 + tf.math.cos(pi * completed_fraction))
            decayed = (1 - self.alpha) * cosine_decayed + self.alpha
            return tf.math.multiply(decay_from_lr, decayed)
    def _warmup_function(
        self, step, warmup_steps, warmup_target, initial_learning_rate
    ):
        with ops.name_scope(self.name):
            completed_fraction = step / warmup_steps
            total_step_delta = warmup_target - initial_learning_rate
            return total_step_delta * completed_fraction + initial_learning_rate
    @_call_decorator
    def __call__(self, step):
        with ops.name_scope(self.name):
            initial_learning_rate = self.initial_learning_rate
            dtype = initial_learning_rate.dtype
            decay_steps = tf.cast(self.decay_steps, dtype)
            global_step_recomp = tf.cast(step, dtype)
            if self.warmup_target is None:
                global_step_recomp = tf.minimum(
                    global_step_recomp, decay_steps
                )
                return self._decay_function(
                    global_step_recomp,
                    decay_steps,
                    initial_learning_rate,
                    dtype,
                )
            warmup_target = self.warmup_target
            warmup_steps = tf.cast(self.warmup_steps, dtype)
            global_step_recomp = tf.minimum(
                global_step_recomp, decay_steps + warmup_steps
            )
            return tf.cond(
                global_step_recomp < warmup_steps,
                lambda: self._warmup_function(
                    global_step_recomp,
                    warmup_steps,
                    warmup_target,
                    initial_learning_rate,
                ),
                lambda: self._decay_function(
                    global_step_recomp - warmup_steps,
                    decay_steps,
                    warmup_target,
                    dtype,
                ),
            )

class CosineDecayRestarts(keras.optimizers.schedules.CosineDecayRestarts, LearningRateSchedule):
    initial_learning_rate: tf.Tensor
    first_decay_steps: tf.Tensor
    _t_mul: tf.Tensor
    _m_mul: tf.Tensor
    alpha: tf.Tensor
    name: str
    def __init__(
        self, /, initial_learning_rate, first_decay_steps, *, 
        t_mul=2.0, m_mul=1.0, alpha=0.0, name="SGDRDecay",
    ):
        initial_learning_rate = _as_tensor(initial_learning_rate, 'floating')
        first_decay_steps = _as_tensor(first_decay_steps, 'integer')
        t_mul = _as_tensor(t_mul, 'floating')
        m_mul = _as_tensor(m_mul, 'floating')
        alpha = _as_tensor(alpha, 'floating')
        with tf.control_dependencies([
            tf.Assert(tf.reduce_all([
                tf.rank(_) == 0 for _ in (
                    initial_learning_rate, first_decay_steps, alpha, t_mul, m_mul
                ) if _ is not None]), ('',)),
            tf.Assert(
                (first_decay_steps > 0) 
            &   (initial_learning_rate >= 0.)
            &   (alpha >= 0.)
            , ('',))
        ]):
            first_decay_steps = tf.cast(first_decay_steps, 'int32')
            t_mul = tf.cast(t_mul, initial_learning_rate.dtype)
            m_mul = tf.cast(m_mul, initial_learning_rate.dtype)
            alpha = tf.cast(alpha, initial_learning_rate.dtype)
        self.initial_learning_rate = initial_learning_rate
        self.first_decay_steps = first_decay_steps
        self._t_mul = t_mul
        self._m_mul = m_mul
        self.alpha = alpha
        self.name = name
    @_call_decorator
    def __call__(self, step):
        with ops.name_scope(self.name):
            initial_learning_rate = self.initial_learning_rate
            dtype = initial_learning_rate.dtype
            alpha = self.alpha
            t_mul = self._t_mul
            m_mul = self._m_mul
            first_decay_steps = tf.cast(self.first_decay_steps, dtype)
            global_step_recomp = tf.cast(step, dtype)
            completed_fraction = global_step_recomp / first_decay_steps
            def compute_step(completed_fraction, geometric=False):
                if geometric:
                    i_restart = tf.math.floor(
                        tf.math.log(1.0 - completed_fraction * (1.0 - t_mul))
                        / tf.math.log(t_mul)
                    )
                    sum_r = (1.0 - t_mul ** i_restart) / (1.0 - t_mul)
                    completed_fraction = (
                        completed_fraction - sum_r
                    ) / t_mul ** i_restart
                else:
                    i_restart = tf.math.floor(completed_fraction)
                    completed_fraction -= i_restart
                return i_restart, completed_fraction
            i_restart, completed_fraction = tf.cond(
                t_mul == 1.0,
                lambda: compute_step(completed_fraction, geometric=False),
                lambda: compute_step(completed_fraction, geometric=True),
            )
            m_fac = m_mul ** i_restart
            cosine_decayed = (
                0.5
                * m_fac
                * (
                    1.0
                    + tf.math.cos(
                        tf.constant(np.pi, dtype=dtype) * completed_fraction
                    )
                )
            )
            decayed = (1. - alpha) * cosine_decayed + alpha
            return initial_learning_rate * decayed

_schedule_register = {
    'CosineDecay': CosineDecay, 
    'cosine_decay': CosineDecay,
    'Cosine': CosineDecay, 
    'cosine': CosineDecay,
    'CosineDecayRestarts': CosineDecayRestarts, 
    'CosineRestarts': CosineDecayRestarts, 
    'cosine_decay_restarts': CosineDecayRestarts,
    'cosine_restarts': CosineDecayRestarts,
    'SGDRDecay': CosineDecayRestarts,
    'SGDR': CosineDecayRestarts,
    'sgdr_decay': CosineDecayRestarts,
    'sgdr': CosineDecayRestarts,
    'ExponentialDecay': ExponentialDecay, 
    'Exponential': ExponentialDecay, 
    'exponential_decay': ExponentialDecay,
    'exponential': ExponentialDecay,
    'InverseTimeDecay': InverseTimeDecay, 
    'InverseTime': InverseTimeDecay, 
    'inverse_time_decay': InverseTimeDecay,
    'inverse_time': InverseTimeDecay,
    'PiecewiseConstantDecay': PiecewiseConstantDecay, 
    'PiecewiseConstant': PiecewiseConstantDecay, 
    'piecewise_constant_decay': PiecewiseConstantDecay,
    'piecewise_constant': PiecewiseConstantDecay,
    'PolynomialDecay': PolynomialDecay, 
    'Polynomial': PolynomialDecay, 
    'polynomial_decay': PolynomialDecay,
    'polynomial': PolynomialDecay,
}

@_as_decorator(LearningRateSchedule, input=(str, type))
def get_schedule(name, *args, **kwargs):
    if isinstance(name, keras.optimizers.schedules.LearningRateSchedule):
        if args or kwargs:
            raise TypeError
        kwargs = name.__dict__
        name = type(name).__name__
    if isinstance(name, str):
        if name not in _schedule_register:
            raise NotImplementedError
        name = _schedule_register[name]
    if not isinstance(name, type):
        raise TypeError
    if not issubclass(name, LearningRateSchedule):
        raise ValueError
    return name(*args, **kwargs)

__all__ = [
    '_schedule_register', 'get_schedule', 'LearningRateSchedule', 
    'CosineDecay', 'CosineDecayRestarts', 'ExponentialDecay', 
    'InverseTimeDecay', 'PiecewiseConstantDecay', 'PolynomialDecay'
]
