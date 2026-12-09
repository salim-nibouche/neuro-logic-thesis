#
# Adapted from Keras v3.5.0 (https://github.com/keras-team/keras/blob/v3.5.0/keras/src)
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
# The class `_Optimizer` provides an adapted reimplementation of the code found in:
# - `v3.5.0/keras/src/optimizers/base_optimizer.py`
# - `v3.5.0/keras/src/backend/tensorflow/optimizer.py`
#
# The operations, variables, conditions, etc were reimplemented using tensorflow operations, and tensor inputs,
# in a way compatible with `tf.function` graphs, with `reduce_retracing=True`.
#
# ==============================================================================
# 
# Copyright (c) 2026 Salim Nibouche
# Licensed under the MIT License
#
# The class `Optimizer` subclasses and encapsulates `_Optimizer` in order to inherit from `Nested`.
#

import tensorflow as tf, warnings
from tensorflow import keras

from ...util import keras_backend, keras_ops as ops

from ..nest import NestedType, Nested, Nest, STATE, NESTED, _register_nest_alias, _variable_id

from .util import _is_possibly_non_null, _cond

class _Optimizer(keras_backend.optimizer.TFOptimizer):
    def __init__(
        self, learning_rate, weight_decay=None,
        clipnorm=None, clipvalue=None, global_clipnorm=None, 
        use_ema=False, ema_momentum=0.99, ema_overwrite_frequency=None, 
        loss_scale_factor=None, gradient_accumulation_steps=None, 
        name=None, **kwargs,
    ):
        if not tf.executing_eagerly():
            raise RuntimeError
        self._lock = False
        if kwargs.pop("decay", None) is not None:
            warnings.warn("Argument `decay` is no longer supported and will be ignored.")
        if kwargs:
            raise ValueError
        if name is None:
            name = keras_backend.optimizer.base_optimizer.auto_name(self.__class__.__name__)
        self.name = name
        self.weight_decay = weight_decay
        self.clipnorm = clipnorm
        self.global_clipnorm = global_clipnorm
        self.clipvalue = clipvalue
        self.use_ema = use_ema
        self.loss_scale_factor = loss_scale_factor
        self.gradient_accumulation_steps = gradient_accumulation_steps
        if gradient_accumulation_steps:
            if not (gradient_accumulation_steps >= 2):
                raise ValueError
        if use_ema:
            if ema_momentum > 1 or ema_momentum < 0:
                raise ValueError
            if ema_overwrite_frequency and (
                not (isinstance(ema_overwrite_frequency, int) or (
                    tf.is_tensor(ema_overwrite_frequency) and ema_overwrite_frequency.dtype.is_integer
                    and tf.rank(ema_overwrite_frequency) == 0
                ))
                or ema_overwrite_frequency < 1
            ):
                raise ValueError
        self.ema_momentum = ema_momentum
        self.ema_overwrite_frequency = ema_overwrite_frequency
        clip_args_sum = sum(a is not None for a in [clipnorm, clipvalue, global_clipnorm])
        if clip_args_sum > 1:
            raise ValueError
        self.built = False
        self._variables = []
        self._trainable_variables = []
        self._tracker = keras_backend.trackable.tracking.Tracker({"variables": (lambda x: isinstance(x, keras_backend.Variable), self._variables)})
        self._trainable_variables_indices = {}
        with keras_backend.name_scope(self.name, caller=self):
            iterations = keras_backend.Variable(
                0,
                name="iteration",
                dtype="int",
                trainable=False,
                aggregation="only_first_replica",
            )
        self._track_variable(iterations)
        self._iterations = iterations
        if isinstance(learning_rate, keras_backend.optimizer.base_optimizer.learning_rate_schedule.LearningRateSchedule):
            self._learning_rate = learning_rate
        elif callable(learning_rate):
            self._learning_rate = learning_rate
        else:
            if not tf.is_tensor(learning_rate):
                learning_rate = tf.convert_to_tensor(learning_rate)
            if not learning_rate.dtype.is_floating:
                raise TypeError
            with tf.control_dependencies([tf.Assert(tf.rank(learning_rate) == 0, ('',))]):
                learning_rate = tf.cast(learning_rate, keras_backend.floatx())
            with keras_backend.name_scope(self.name, caller=self):
                learning_rate = keras_backend.Variable(
                    learning_rate,
                    name="learning_rate",
                    dtype=keras_backend.floatx(),
                    trainable=False,
                    aggregation="only_first_replica",
                )
            self._track_variable(learning_rate)
            self._learning_rate = learning_rate
        self._distribution_strategy = tf.distribute.get_strategy()
    def _var_key(self, variable):
        return self._varid_to_varkey[_variable_id(variable)]
        # if isinstance(variable, Nest.Variable)
        #     return variable.id
        # _id = _variable_id(variable)
        # return next(i for i, v in enumerate(self._trainable_variables) if _variable_id(v.value) == _id)
    def add_variable_from_reference(self, reference_variable, name=None, initializer="zeros"):
        name = name or "var"
        with self._distribution_strategy.extended.colocate_vars_with(reference_variable.value):
            return self.add_variable(
                shape=reference_variable.shape,
                initializer=initializer,
                dtype=reference_variable.dtype,
                name=name + '_%d' % self._var_key(reference_variable),
            )
    @keras_backend.trackable.tracking.no_automatic_dependency_tracking
    def build(self, variables):
        dtype = self.iterations.dtype
        for attr in ('gradient_accumulation_steps', 'ema_overwrite_frequency'):
            val = getattr(self, attr)
            if not((tf.is_tensor(val) and val.dtype == dtype) or (not tf.is_tensor(val) and not val)):
                setattr(self, attr, tf.cast(val, dtype=dtype))
        dtype = variables[0].dtype
        for attr in ('clipnorm', 'clipvalue', 'global_clipnorm'):
            val = getattr(self, attr)
            if not((tf.is_tensor(val) and val.dtype == dtype) or (not tf.is_tensor(val) and not val)):
                setattr(self, attr, tf.cast(val, dtype=dtype))
        for attr in ('weight_decay', 'ema_momentum', 'loss_scale_factor'):
            val = getattr(self, attr)
            if val is not None and (not tf.is_tensor(val) or val.dtype != dtype):
                setattr(self, attr, tf.cast(val, dtype=dtype))
        self._trainable_variables = variables[:]
        self._varid_to_varkey = {_variable_id(_): i for i, _ in enumerate(self._trainable_variables)}
        if _is_possibly_non_null(self.use_ema):
            self._model_variables_moving_average = []
        if _is_possibly_non_null(self.gradient_accumulation_steps):
            self._accumulated_gradients = []
        for i, variable in enumerate(variables):
            self._trainable_variables_indices[self._var_key(variable)] = i
            if _is_possibly_non_null(self.use_ema):
                self._model_variables_moving_average.append(
                    self.add_variable_from_reference(
                        variable,
                        name="average",
                    )
                )
            if _is_possibly_non_null(self.gradient_accumulation_steps):
                self._accumulated_gradients.append(
                    self.add_variable_from_reference(
                        variable,
                        name="gradient_accumulator",
                    )
                )
        self.built = True
    def _clip_gradients(self, grads):
        if _is_possibly_non_null(self.clipnorm):
            return [self._clip_by_norm(g) if g is not None else g for g in grads]
        elif _is_possibly_non_null(self.global_clipnorm):
            return keras_backend.optimizer.base_optimizer.clip_by_global_norm(grads, self.global_clipnorm)
        elif _is_possibly_non_null(self.clipvalue):
            v = self.clipvalue
            return [ops.clip(g, -v, v) if g is not None else g for g in grads]
        else:
            return grads
    def _backend_reset_gradient_accumulators(self):
        for g_acc in self._accumulated_gradients:
            g_acc.assign(tf.where(True, 0., g_acc))
    def _backend_apply_gradients(self, grads, trainable_variables):
        if _is_possibly_non_null(self.gradient_accumulation_steps):
            is_update_step = (
                tf.math.add(self._iterations, 1)
            ) % self.gradient_accumulation_steps == 0
            acc_grads = [
                self._accumulated_gradients[self._get_variable_index(v)]
                for v in trainable_variables
            ]
            def _update_step_fn(grads, trainable_variables):
                steps = tf.cast(self.gradient_accumulation_steps, trainable_variables[0].dtype)
                grads = [
                    (g + acc_g) / steps for g, acc_g in zip(grads, acc_grads)
                ]
                grads = self._clip_gradients(grads)
                self._apply_weight_decay(trainable_variables)
                self._backend_update_step(grads, trainable_variables, self.learning_rate)
                self._backend_reset_gradient_accumulators()
            ops.cond(
                is_update_step,
                lambda: _update_step_fn(grads, trainable_variables),
                lambda: self._backend_increment_gradient_accumulators(grads, acc_grads),
            )
        else:
            grads = self._clip_gradients(grads)
            self._apply_weight_decay(trainable_variables)
            self._backend_update_step(grads, trainable_variables, self.learning_rate)
        if _is_possibly_non_null(self.use_ema):
            def _ema_step():
                self._update_model_variables_moving_average(
                    self._trainable_variables
                )
                if _is_possibly_non_null(self.ema_overwrite_frequency):
                    should_overwrite_model_vars = (
                        tf.math.add(self.iterations, 1)
                    ) % self.ema_overwrite_frequency == 0
                    ops.cond(
                        should_overwrite_model_vars,
                        lambda: self._overwrite_model_variables_with_average_value(
                            self._trainable_variables
                        ),
                        lambda: None,
                    )
            _cond(self.use_ema, _ema_step, lambda: None)
        self._iterations.assign_add(1)
    def _update_model_variables_moving_average(self, trainable_variables):
        if _is_possibly_non_null(self.use_ema):
            def _ema_step():
                for var, average in zip(
                    trainable_variables, self._model_variables_moving_average
                ):
                    not_first_step = ops.not_equal(self.iterations, 0)
                    momentum = (
                        ops.cast(not_first_step, var.dtype) * self.ema_momentum
                    )
                    average.assign(momentum * average + (1 - momentum) * var)
            _cond(self.use_ema, _ema_step, lambda: None)
    def finalize_variable_values(self, var_list):
        if _is_possibly_non_null(self.use_ema):
            _cond(
                self.use_ema, 
                lambda: self._overwrite_model_variables_with_average_value(var_list), 
                lambda: None
            )
    def _apply_weight_decay(self, variables):
        if self.weight_decay is None:
            return
        def distributed_apply_weight_decay(distribution, variables, **kwargs):
            def weight_decay_fn(variable, *args):
                variable = Nest.Variable.deserialize((variable, *args))
                if self._use_weight_decay(variable):
                    lr = tf.cast(self.learning_rate, variable.dtype)
                    wd = tf.cast(self.weight_decay, variable.dtype)
                    variable.assign_sub(variable.value * wd * lr)
            for variable in variables:
                distribution.extended.update(
                    variable[0], weight_decay_fn, args=variable[1:], group=False
                )
        tf.__internal__.distribute.interim.maybe_merge_call(
            distributed_apply_weight_decay,
            self._distribution_strategy,
            list(map(Nest.Variable.serialize, variables)),
        )
    def _backend_update_step(self, grads, trainable_variables, learning_rate):
        # trainable_variables = [v.value for v in trainable_variables]
        grads_and_vars = list(zip(grads, trainable_variables))
        grads_and_vars = self._all_reduce_sum_gradients(grads_and_vars)
        grads_and_vars = [(g, *Nest.Variable.serialize(v)) for g, v in grads_and_vars]
        tf.__internal__.distribute.interim.maybe_merge_call(
            self._distributed_tf_update_step,
            self._distribution_strategy,
            grads_and_vars,
            learning_rate,
        )
    def _distributed_tf_update_step(
        self, distribution, grads_and_vars, learning_rate
    ):
        def apply_grad_to_update_var(var, grad, learning_rate, *args):
            return self.update_step(grad, Nest.Variable.deserialize((var, *args)), learning_rate)
        for grad, *var in grads_and_vars:
            distribution.extended.update(
                var[0],
                apply_grad_to_update_var,
                args=(grad, learning_rate, *var[1:]),
                group=False,
            )
    def _overwrite_model_variables_with_average_value(
        self, trainable_variables
    ):
        trainable_variables = [v.value for v in trainable_variables]
        for var, average_var in zip(
            trainable_variables, self._model_variables_moving_average
        ):
            self._distribution_strategy.extended.update(
                var, lambda a, b: a.assign(b), args=(average_var,)
            )
    def _backend_increment_gradient_accumulators(self, grads, acc_grads):
        def update_accumulator(var, grad):
            var.assign(var + grad)
        accumulators = list(acc_grads)
        def _distributed_tf_increment_grad_acc(
            distribution, grads, accumulators
        ):
            for grad, var in zip(grads, accumulators):
                distribution.extended.update(
                    var, update_accumulator, args=(grad,), group=False
                )
        tf.__internal__.distribute.interim.maybe_merge_call(
            _distributed_tf_increment_grad_acc,
            self._distribution_strategy,
            grads,
            accumulators,
        )
    @property
    def iterations(self):
        if _is_possibly_non_null(self.gradient_accumulation_steps):
            return ops.floor_divide(self._iterations, self.gradient_accumulation_steps)
        return self._iterations

class Optimizer(Nested, _Optimizer):
    update_step = None
    def build(self, variables):
        if not self.built:
            if not tf.executing_eagerly():
                raise RuntimeError
            super().build(variables)
            self._built = self.built = True
            for v in variables:
                self._use_weight_decay(v)
        else:
            warnings.warn('Optimizer %r already built.' % self)
    @classmethod
    def _is_state_key(self, attr):
        return attr[:6] != '_self_' and super()._is_state_key(attr)
    @property
    def _state(self):
        state = super()._state
        assert '_trainable_variables' not in state
        state['_trainable_variables'] = list(self._trainable_variables)
        return state
    def set_state(self, state):
        state = dict(state)
        self.__init__()
        self._trainable_variables = variables = list(state.pop('_trainable_variables'))
        self._varid_to_varkey = {_variable_id(_): i for i, _ in enumerate(self._trainable_variables)}
        super().set_state(state)
        for v in variables:
            self._use_weight_decay(v)
        self.built = self._built = True
    def _nested_apply(self, grads, trainable_variables=None):
        if trainable_variables is not None:
            ids = {_.id for _ in self._trainable_variables}
            if not all(isinstance(_, Nest.Variable) and _.id in ids for _ in trainable_variables):
                raise ValueError
        return Nest.super(Nested, self, as_type=True).apply(self, grads, trainable_variables=trainable_variables)
    def apply(self, grads, trainable_variables=None):
        if not self.built:
            self.build(trainable_variables)
        if trainable_variables is not None:
            perm = sorted(range(len(trainable_variables)), key=lambda i: self._var_key(trainable_variables[i]))
            grads, trainable_variables = ([_[i] for i in perm] for _ in (grads, trainable_variables))
        return self._nested_apply(grads, trainable_variables=trainable_variables)
    class Proxy(Nested.Proxy):
        __slots__ = Nested.Proxy.__slots__ + ('_trainable_variables', '_varid_to_varkey')
        def __init__(self, cls, struct, nest=None):
            try:
                object.__setattr__(self, '_trainable_variables', struct[STATE]['_trainable_variables'])
            except KeyError:
                pass
            else:
                object.__setattr__(self, '_varid_to_varkey', {_variable_id(_): i for i, _ in enumerate(self._trainable_variables)})
            process_variable = lambda _: _.value if isinstance(_, Nest.Variable) else _
            struct = dict(struct)
            struct[STATE] = tf.nest.map_structure(process_variable, struct[STATE])
            super().__init__(cls, struct, nest)
        @property
        def trainable_variables(self):
            raise AttributeError
        @property
        def variables(self):
            return list(self._variables)
        @property
        def non_trainable_variables(self):
            raise AttributeError
        def build(self, variables):
            if not self.built:
                raise ValueError
        def set_weights(self, weights):
            if not self.built:
                raise ValueError
            for variable, weight in zip(self._variables, weights):
                with tf.control_dependencies([
                    tf.Assert(tf.rank(variable) == tf.rank(weight), ('',)),
                    tf.Assert(tf.reduce_all(tf.shape(variable) == tf.shape(weight)), ('',))
                ]):
                    variable.assign(weight)
        def save_own_variables(self, store):
            for i, variable in enumerate(self.variables):
                store[str(i)] = tf.identity(variable)
        def load_own_variables(self, store):
            if len(store.keys()) != len(self.variables):
                raise ValueError
            for i, variable in enumerate(self.variables):
                variable.assign(store[str(i)])
    _nest_methods=dict(
        _var_key=dict(compile=False),
        _get_variable_index=dict(compile=False),
        _check_variables_are_known=dict(compile=False),
        assign=dict(compile=False),
        assign_add=dict(compile=False),
        assign_sub=dict(compile=False),
        iterations=dict(compile=False),
        learning_rate=dict(compile=False),
        _get_current_learning_rate=dict(compile=False),
        apply_gradients=dict(compile=False),
        apply=dict(compile=False),
        _nested_apply=dict(compile=True),
        _backend_apply_gradients=dict(compile=False),
        _distributed_tf_update_step=dict(compile=False, serialize_variables=False),
        _backend_update_step=dict(compile=False),
        update_step=dict(compile=False),
        _use_weight_decay=dict(compile=False),
        _apply_weight_decay=dict(compile=False, state=(
            'weight_decay', '_learning_rate', '_iterations', '_distribution_strategy',
            '_exclude_from_weight_decay_cache', '_trainable_variables'
        )),
        _backend_reset_gradient_accumulators=dict(compile=False, state=('_accumulated_gradients',)),
        _backend_increment_gradient_accumulators=dict(compile=False, state=('_distribution_strategy',)),
        scale_loss=dict(compile=False),
        _overwrite_variables_directly_with_gradients=dict(compile=False),
        _filter_empty_gradients=dict(compile=False),
        _overwrite_model_variables_with_average_value=dict(compile=False),
        finalize_variable_values=dict(compile=False, state=(
            '_model_variables_moving_average', '_trainable_variables', 'use_ema'
        )),
        _all_reduce_sum_gradients=dict(compile=False),
        _clip_gradients=dict(compile=False, state=('clipnorm', 'global_clipnorm', 'clipvalue')),
        _clip_by_norm=dict(compile=False),
        _update_model_variables_moving_average=dict(compile=False, state=(
            '_model_variables_moving_average', '_trainable_variables', '_iterations', 'use_ema', 'ema_momentum'
        ))
    )
    _ignore_attributes = frozenset((
        '_built', '_nest', '_child', '_state',  'build', 'child', 'nest', 'spawn', 
        '_varid_to_varkey', '_trainable_variables',
        '_checkpoint_dependencies', '_deferred_dependencies', '_lock', '_name_based_restores', '_update_uid',
        '_object_identifier', '_self_setattr_tracking', '_setattr_tracking', '_tracker',
        '_unconditional_checkpoint_dependencies', '_unconditional_dependency_names'
    ))

_optimizer_register = {}

def _register_optimizer(**kwargs):
    if set(kwargs) & set(_optimizer_register):
        warnings.warn('override optimizer register : %r' % (set(kwargs) & set(_optimizer_register)))
    _optimizer_register.update(kwargs)
    _register_nest_alias(**{key: val for key, val in kwargs.items() if key != val.__name__})

class OPTIMIZER(NESTED):
    __meta_base__ = Optimizer
    def instanciate(self):
        if self.__meta__ is Optimizer:
            return get_optimizer(*self.__args__, **self.__kwargs__)
        return self.__meta__(*self.__args__, **self.__kwargs__)

def get_optimizer(name, *args, **kwargs):
    if isinstance(name, dict):
        if args or kwargs or 'name' not in name:
            raise ValueError
        name = dict(name)
        name, kwargs = name.pop('name'), name
    if isinstance(name, tuple):
        if args or kwargs or not name:
            raise ValueError
        name, *args = name
    if not isinstance(name, str):
        raise TypeError
    if name not in _optimizer_register:
        raise ValueError
    return _optimizer_register[name](*args, **kwargs)

