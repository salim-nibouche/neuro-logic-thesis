
import tensorflow as tf, typing, inspect, warnings
from tensorflow import keras
from typing import Union
from functools import wraps
from weakref import ref

from ..util import partial, tqdm, keras_backend
from ..fuzzy import FuzzyTensor, SparseFuzzyTensor
from ..tnorm import as_tnorm_tensor, AdditiveTNormTensor

from .nest import NestedType, Nested, Nest, _typing, STATE, NESTED, INSTANCE
from .nest_process import _mask_variable_constraint, _mask_variable_trainable, _mask_weight_regularizer, _stateless_nest
from .weight import Weight, WEIGHT
from .layer import Layer, LAYER, REG_PATH
from .optimizer import get_optimizer, Optimizer, LossScaleOptimizer, OPTIMIZER
from .loss import _loss_register, get_loss, get_metric, compile_utils, Metric, METRIC, Mean, Loss, TrainableLoss, RankLoss, ClassificationLoss

class RegularizationMetric(Mean):
    _attributes = Mean._attributes + ('path',)
    def __init__(self, path, dtype=None):
        if path is None:
            raise ValueError
        super().__init__(name=path, dtype=dtype)
        self.path = path

class TqdmCallback(keras.callbacks.Callback):
    def __init__(self, tqdm):
        self._tqdm = tqdm
    def on_epoch_end(self, epoch, logs=None):
        if self._tqdm is not None:
            self._tqdm.update()

class ValidationEvaluate(keras.callbacks.Callback):
    def __init__(self, dataset, batch_size, freq):
        self._dataset = dataset
        self._freq = freq
        self._i = 0
        self._batch_size = batch_size
        self._args = (
            dataset if isinstance(dataset, tuple) and len(dataset) == 2 
            else (dataset,)
        )
        self._kwargs = dict(
            batch_size=self._batch_size,
            return_dict=True,
            verbose=0
        )
    def on_epoch_end(self, epoch, logs=None):
        if self._i % self._freq == 0:
            history = getattr(self.model, 'history', None)
            try:
                val_logs = self.model.evaluate(*self._args, **self._kwargs)
            finally:
                self.model.history = history
            logs.update({
                "val_" + name: val for name, val in val_logs.items()
            })
        self._i += 1

#
# Adapted from TensorFlow 2.17.0 (https://github.com/tensorflow/tensorflow/blob/v2.17.0/tensorflow/python/keras/callbacks.py)
# Copyright 2015 The TensorFlow Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0;
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
# 
# Modifications Copyright (c) 2026 Salim Nibouche
# Licensed under the MIT License
#
# Subclassed `ProgbarLogger` by modifying the copied code of some methods.
#
class ProgbarLogger(keras.callbacks.ProgbarLogger):
    def __init__(self, verbose):
        super().__init__()
        if verbose == 'auto':
            verbose = 1
        self.verbose = verbose
    def on_epoch_begin(self, epoch, logs=None):
        if self.verbose and self.epochs > 1:
            print(f"Epoch {epoch + 1}/{self.epochs}")
        self._reset_progbar()
        self._maybe_init_progbar()
    def _reset_progbar(self):
        self.seen = 0
        self.progbar = None
    def _maybe_init_progbar(self):
        if self.progbar is None:
            total = self.target if self.target is not None else -1
            self.progbar = tqdm(
                total=self.target, verbose=bool(self.verbose), unit='step', print_step=1, mininterval=0.05, 
                bar_format='{n_fmt}/{total_fmt} {bar:20} [{elapsed}<{remaining}, {rate_inv_fmt}]{postfix}', 
                notebook=False, ncols=None, colour='green', ascii=' ━'
            )
    @classmethod
    def _format_log(cls, val):
        val = float(val)
        return f"{val:.4f}" if abs(val) > 1e-3 else f"{val:.4e}"
    def _update_progbar(self, batch, logs=None):
        logs = logs or {}
        self._maybe_init_progbar()
        self.seen = batch + 1
        if self.verbose == 1:
            logs = {key: self._format_log(val) for key, val in logs.items()}
            self.progbar.set_postfix(logs, refresh=False)
            self.progbar.set(self.seen)
    def _finalize_progbar(self, logs):
        logs = logs or {}
        logs = {key: self._format_log(val) for key, val in logs.items()}
        if self.target is None:
            self.target = self.progbar.total = self.seen
        self.progbar.set_postfix(logs, refresh=False)
        self.progbar.close()
    def close(self):
        if self.progbar is not None:
            self.progbar.close()

def _process_optimizer(optimizer):
    try:
        return get_optimizer(optimizer)
    except (TypeError, ValueError):
        return keras.optimizers.get(optimizer)

def _process_loss(loss):
    try:
        return get_loss(loss)
    except (TypeError, ValueError):
        return keras.losses.get(loss)

def _process_metric(metric):
    try:
        return get_metric(metric)
    except (TypeError, ValueError):
        return keras.metrics.get(metric)

def _merge_gradients(*gradients):
    result = []
    for grads in zip(*gradients, strict=True):
        grads = tuple(_ for _ in grads if _ is not None)
        result.append(
            tf.math.add_n(grads) if len(grads) > 2 
            else grads[0] + grads[1] if len(grads) == 2 
            else grads[0] if len(grads) == 1 
            else None
        )
    return result

class TrackScope:
    def __enter__(self):
        keras_backend.trainer.base_trainer.tracking.set_global_attribute("tracking_on", True)
    def __exit__(self, *args, **kwargs):
        keras_backend.trainer.base_trainer.tracking.set_global_attribute("tracking_on", False)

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
# Modifications and Additions Copyright (c) 2026 Salim Nibouche
# Licensed under MIT License
#
# - Adaptation from `v3.5.0/keras/src/trainers/trainer.py`:
#   Modified and readapted the functions:
#   - `metrics`,
#   - `compile`.
#
# - Adaptation from `v3.5.0/keras/src/backend/tensorflow/trainer.py`:
#   Modified and readapted the functions:
#   - `make_train_function`,
#   - `make_test_function`,
#   - `make_predict_function`.
#   
#   The code of `v3.5.0/keras/src/backend/tensorflow/trainer.py` was taken as an inspiring basis
#   for the training framework.
#
# ==============================================================================
# 
# Copyright (c) 2026 Salim Nibouche
# Licensed under MIT License
#
# Overall, `Model` was subclassed in order to inherit from `Nested`, and allow new functionalities,
# such as meta-compilation of training, a new system of losses and metrics,
# and to incorporate regularization metrics.
#
class Model(Layer, keras.Model):
    optimizer: Union[None, Optimizer] = None
    loss: Union[None, Loss] = None
    _compile_loss_tnorm: Union[None, AdditiveTNormTensor] = None
    _data_type: Union[None, str] = None
    _loss_tracker: Union[None, Mean] = None
    _compile_metrics: Union[None, compile_utils.MetricsList] = None
    _compile_regularization_metrics: Union[None, tuple[RegularizationMetric, ...]] = None
    nest_signature = Layer.nest_signature | {STATE: Layer.nest_signature[STATE] | {
        'compiled': bool,
        'steps_per_execution': int,
        'optimizer': Union[None, Optimizer],
        'loss': Union[None, Loss],
        '_compile_loss_tnorm': Union[None, AdditiveTNormTensor],
        '_loss_tracker': Union[None, Mean],
        '_compile_metrics': Union[None, compile_utils.MetricsList],
        # '_compile_loss': Union[None, compile_utils.CompileLoss],
        '_compile_regularization_metrics': Union[None, tuple[RegularizationMetric, ...]],
        '_data_type': Union[None, str],
    }}
    _nest_methods = Layer._nest_methods | dict(
        call=dict(
            compile=True, cache=True, scope='tensor_scope',
            exclude_state=(
                'variables', 'weights', 'metrics', '_trainable', '_data_type', 'compiled', 'steps_per_execution',
                'layer_weights', 'activity_regularizer', 'regularizer', 'regularization_reduction',
                'optimizer', '_compile_loss_tnorm', 'loss', '_compile_loss',
                '_compile_metrics', '_compile_regularization_metrics', '_loss_tracker'
            ),
            process_nest=(_stateless_nest, _mask_weight_regularizer)
        ),
        objective=dict(
            compile=True, cache=True, scope='tensor_scope',
            exclude_state=(
                'variables', 'weights', 'metrics', '_trainable', '_data_type', 'compiled', 'steps_per_execution',
                'layer_weights', 'activity_regularizer', 'regularizer', 'regularization_reduction',
                'optimizer', '_compile_loss_tnorm', 'loss', '_compile_loss',
                '_compile_metrics', '_compile_regularization_metrics', '_loss_tracker'
            ),
            process_nest=(_stateless_nest, _mask_weight_regularizer)
        ),
        _compiled_compute_loss=dict(compile=False),
        _objective_gradient=dict(
            compile=True, cache=True, exclude_state=(
                'variables', 'weights', 'metrics', '_trainable', '_data_type', 
                'compiled', 'steps_per_execution', 'optimizer', 
                'layer_weights', 'regularizer', 'regularization_reduction',
                '_compile_metrics', '_compile_regularization_metrics', '_loss_tracker'
            ),
            process_nest=(_stateless_nest, _mask_weight_regularizer)
        ),
        _regularization_gradient=dict(
            compile=True, cache=True, exclude_state=(
                'variables', 'weights', 'metrics', '_trainable', '_data_type',  
                'compiled', 'steps_per_execution','optimizer', 
                '_compile_metrics', '_compile_regularization_metrics', '_loss_tracker'
            ),
            process_nest=_stateless_nest
        ),
        gradient_step=dict(compile=False),
        _train_step_optimize=dict(compile=True, exclude_state=(
            '_data_type', 'compiled', 'steps_per_execution', 'metrics', '_compile_metrics', 
            '_compile_regularization_metrics', '_loss_tracker'
        )),
        # _test_step_metrics=dict(
        #     compile=True, state=('metrics', '_compile_metrics'),
        #     exclude_state=(
        #         'variables', 'weights', '_trainable',
        #         'layer_weights', 'activity_regularizer', 'regularizer', 'regularization_reduction',
        #         'optimizer', '_compile_loss_tnorm', 'loss', '_compile_loss',
        #         '_data_type', '_compile_regularization_metrics'
        #     ),
        #     process_nest=(_mask_variable_constraint, _mask_weight_regularizer)
        # ),
        # _test_step_regularizations=dict(
        #     compile=True, exclude_state=(
        #         'variables', 'weights', 'metrics', '_trainable',
        #         'optimizer', '_compile_metrics', 'activity_regularizer',
        #         '_data_type'
        #     ),
        #     process_nest=_mask_variable_constraint
        # ),
        _test_step_logs=dict(
            compile=True, exclude_state=(
                'variables', 'weights', '_trainable', '_data_type', 'compiled', 'steps_per_execution',
                'optimizer', 'activity_regularizer'
            ),
            process_nest=_mask_variable_constraint
        ),
        _test_step_loss=dict(
            compile=True, exclude_state=(
                'variables', 'weights', 'metrics', '_trainable', '_data_type',
                'compiled', 'steps_per_execution', 'optimizer', '_compile_metrics', 
                '_compile_regularization_metrics', '_loss_tracker'
            ),
            process_nest=_stateless_nest
        ),
        train_step=dict(compile=False),
        test_step=dict(compile=False),
        # test_step=dict(compile=False),
        # compute_metrics=dict(compile=False),
    )
    _attributes = Layer._attributes + (
        'compiled', 'steps_per_execution', 'optimizer', '_compile_loss_tnorm', 
        '_loss_tracker', '_compile_metrics', '_compile_regularization_metrics',
        'loss', '_data_type'
    )
    _ignore_attributes = Layer._ignore_attributes | frozenset((
        '_compile_config', '_distribute_strategy', 'train_function', 'test_function', 'predict_function',
        '_compile_loss', #'_compile_metrics', '_compile_regularization_metrics', 
        'output_names', '_run_eagerly', '_jit_compile', '_nested_weights', 'history', 
        '_compute_loss_has_training_arg', '_initial_epoch', 'stop_training',
        '_eval_epoch_iterator'
    )) 
    @property
    def _state(self):
        state = super()._state
        assert {
            'compiled', 'steps_per_execution', 'optimizer', 
            '_loss_tracker', '_compile_metrics', '_compile_regularization_metrics',
            '_compile_loss_tnorm', 'loss', '_data_type'
        } <= set(state)
        return state
    def _set_state_cache(self, state):
        for attr in ('variables', 'weights'):
            setattr(self, '_%s_cache' % attr, state.pop(attr))
        self._metrics_cache = [
            _ for _ in state.pop('metrics')
        if  _ is not state.get('_loss_tracker')
        and _ is not state.get('_compile_metrics')
        and not any(_ is m for m in (state.get('_compile_regularization_metrics') or ()))
        ]
    def _set_state(self, state):
        self._lock = False
        self._run_eagerly = False
        self._jit_compile = None
        self.compiled = False
        self.loss = None
        self.steps_per_execution = 1
        self._initial_epoch = None
        self.train_function = None
        self.test_function = None
        self.predict_function = None
        self._distribute_strategy = (
            tf.distribute.get_strategy() if tf.distribute.has_strategy() 
            else None
        )
        super()._set_state(state)
    def _set_state_exclude(self):
        return {
            '_loss_tracker', 'optimizer', 
            '_compile_metrics', '_compile_regularization_metrics'
        }
    @keras_backend.trainer.base_trainer.tracking.no_automatic_dependency_tracking
    def _set_state_compile(self, state):
        for attr in self._set_state_exclude():
            setattr(self, attr, state[attr])
        if self.compiled:
            self.compile()
    def set_state(self, state):
        super().set_state(state)
        self._set_state_compile(state)
    @property
    def metrics(self):
        metrics = [self._loss_tracker] if self.compiled else []
        if self.compiled and self._compile_metrics is not None:
            metrics.append(self._compile_metrics)
        if self.compiled and self._compile_regularization_metrics is not None:
            metrics.extend(self._compile_regularization_metrics)
        metrics.extend(self._metrics)
        for layer in self._layers:
            metrics.extend(layer.metrics)
        ids = set()
        metrics_ = []
        for m in metrics:
            if id(m) not in ids:
                metrics_.append(m)
                ids.add(id(m))
        return metrics_
    @keras_backend.trainer.base_trainer.traceback_utils.filter_traceback
    @keras_backend.trainer.base_trainer.tracking.no_automatic_dependency_tracking
    def compile(
        self, 
        /, 
        optimizer: Union[None, OPTIMIZER(autoinit=True)] = inspect._void, 
        *, 
        input_shape = None,
        data_type: frozenset({'labeled', 'raw', None}) = None, 
        steps_per_execution: int = 1, 
        loss: Union[None, TrainableLoss] = inspect._void, 
        loss_tnorm: Union[None, AdditiveTNormTensor] = inspect._void, 
        metrics: Union[None, list[METRIC(autoinit=True), ...]] = inspect._void, 
        weighted_metrics: Union[None, list[METRIC(autoinit=True), ...]] = inspect._void, 
        regularizations: Union[None, tuple[REG_PATH, ...]] = inspect._void,
        run_eagerly: bool = True, 
        jit_compile: Union[bool, frozenset({'auto'})] = 'auto', 
        auto_scale_loss: bool = True,
    ):
        if not run_eagerly:
            warnings.warn(
                '`run_eagerly` option is ignored for %r ; '
                'use tf.config.run_functions_eagerly from tensorflow instead'
            %   type(self)
            )
        if jit_compile and jit_compile != 'auto':
            warnings.warn('`jit_compile` option is ignored for %r' % type(self))
        del run_eagerly, jit_compile
        if input_shape is not None and self._built:
            raise ValueError
        if not self._built:
            with TrackScope():
                self.build(input_shape)
        if loss is inspect._void:
            loss = getattr(self, 'loss', None)
        if loss_tnorm is inspect._void:
            loss_tnorm = getattr(self, '_compile_loss_tnorm', None)
        if hasattr(type(self), 'objective'):
            if loss is not None:
                raise ValueError
            if loss_tnorm is None:
                loss_tnorm = as_tnorm_tensor('linear')
        else:
            if loss_tnorm is not None:
                raise ValueError
        if data_type is None:
            data_type = getattr(self, '_data_type', None)
            if data_type is None:
                data_type = 'labeled'
        self.reset_nest()
        self._data_type = data_type
        self.steps_per_execution = steps_per_execution
        self.loss = loss
        self._compile_loss_tnorm = loss_tnorm
        self._compile_loss = None
        if self._loss_tracker is None:
            self._loss_tracker = Mean(name="loss")
        if metrics is not inspect._void or weighted_metrics is not inspect._void:
            self._compile_metrics = None
            if metrics is inspect._void:
                metrics = None
            if weighted_metrics is inspect._void:
                weighted_metrics = None
            if metrics is not None or weighted_metrics is not None:
                if weighted_metrics is not None:
                    raise NotImplementedError
                self._compile_metrics = compile_utils.MetricsList(metrics)
        elif not hasattr(self, '_compile_metrics'):
            self._compile_metrics = None
        if regularizations is not inspect._void:
            self._compile_regularization_metrics = (
                tuple(map(RegularizationMetric, regularizations))
                if regularizations is not None else None
            )
        elif not hasattr(self, '_compile_regularization_metrics'):
            self._compile_regularization_metrics = None
        if optimizer is not inspect._void:
            if self.trainable_weights:
                if optimizer is None:
                    optimizer = get_optimizer('rmsprop')
                if (auto_scale_loss
                    and self.dtype_policy.name == "mixed_float16"
                    and not isinstance(optimizer, LossScaleOptimizer)
                ):
                    optimizer = LossScaleOptimizer(
                        optimizer, name="loss_scale_optimizer"
                    )
                optimizer.build(self.trainable_weights)
            else:
                if optimizer is not None:
                    raise ValueError
                warnings.warn("The model does not have any trainable weights.")
            self.optimizer = optimizer
        elif not hasattr(self, 'optimizer'):
            self.optimizer = None
        self.jit_compile = False
        self.run_eagerly = True
        self.stop_training = False
        self.compiled = True
        self.train_function = None
        self.test_function = None
        self.predict_function = None
        self._compile_config = None
    @wraps(keras.Model.fit)
    def fit(self, *args, **kwargs):
        if args and isinstance(args[0], tf.data.Dataset) and hasattr(args[0], 'steps_per_epoch'):
            kwargs.setdefault('steps_per_epoch', args[0].steps_per_epoch)
        tqdm = kwargs.pop('tqdm', None)
        callbacks = []
        if tqdm is not None:
            callbacks.append(TqdmCallback(tqdm))
        if kwargs.get('validation_data') is not None:
            callbacks.append(ValidationEvaluate(
                kwargs.pop('validation_data'), 
                kwargs.pop('validation_batch_size', None) or kwargs.get('batch_size'), 
                kwargs.pop('validation_freq', 1)
            ))
        if kwargs.get('callbacks') is not None:
            callbacks.extend(kwargs.pop('callbacks'))
        progbar = ProgbarLogger(kwargs.get('verbose', 'auto'))
        callbacks.append(progbar)
        if callbacks:
            kwargs['callbacks'] = callbacks
        try:
            return super().fit(*args, **kwargs)
        finally:
            progbar.close()
    @wraps(keras.Model.evaluate)
    def evaluate(self, *args, **kwargs):
        if args and isinstance(args[0], tf.data.Dataset) and hasattr(args[0], 'steps_per_epoch'):
            kwargs.setdefault('steps', args[0].steps_per_epoch)
        progbar = ProgbarLogger(kwargs.get('verbose', 'auto'))
        kwargs.setdefault('callbacks', []).append(progbar)
        try:
            return super().evaluate(*args, **kwargs)
        finally:
            progbar.close()
    @wraps(keras.Model.predict)
    def predict(self, *args, **kwargs):
        if args and isinstance(args[0], tf.data.Dataset) and hasattr(args[0], 'steps_per_epoch'):
            kwargs.setdefault('steps', args[0].steps_per_epoch)
        progbar = ProgbarLogger(kwargs.get('verbose', 'auto'))
        kwargs.setdefault('callbacks', []).append(progbar)
        try:
            return super().predict(*args, **kwargs)
        finally:
            progbar.close()
    def _compiled_compute_loss(self, x, y_true):
        if hasattr(type(self), 'objective'):
            y_pred = self.objective(x, y_true, training=True)
            if isinstance(y_pred, (FuzzyTensor, SparseFuzzyTensor)):
                y_pred = y_pred.values
            return y_pred, self._compile_loss_tnorm.g(y_pred)
        else:
            y_pred = self(x, training=True)
            if isinstance(y_pred, (FuzzyTensor, SparseFuzzyTensor)):
                y_pred = y_pred.values
            if isinstance(y_true, (FuzzyTensor, SparseFuzzyTensor)):
                y_true = y_true.values
            return y_pred, (
                tf.constant(0., dtype=self.compute_dtype) if self.loss is None
                else self.loss(y_pred=y_pred, y_true=y_true, x=x) if isinstance(self.loss, Loss) 
                else self.loss(y_pred=y_pred, y_true=y_true)
            )
    def _objective_gradient(self, trainable_vars, x, y_true=None):
        with self.gradient_tape(persistent=False, watch_accessed_variables=False) as tape:
            tape.watch(trainable_vars)
            y_pred, loss = self._compiled_compute_loss(x, y_true)
            additive_objective = - loss
        gradients = tape.gradient(additive_objective, trainable_vars)
        with tf.control_dependencies([
            tf.Assert(tf.reduce_all([
                tf.math.reduce_all(tf.math.is_finite(_)) 
                for _ in tf.nest.flatten(gradients) if tf.is_tensor(_)
            ]), ('',))
        ]):
            gradients = tf.nest.map_structure(
                lambda _: tf.math.negative(_) if tf.is_tensor(_) else _, 
                gradients
            )
        return y_pred, loss, gradients
    def _regularization_gradient(self, trainable_vars):
        with self.gradient_tape(persistent=False, watch_accessed_variables=False) as tape:
            tape.watch(trainable_vars)
            loss = self.regularization
            additive_objective = - loss
        gradients = tape.gradient(additive_objective, trainable_vars)
        with tf.control_dependencies([
            tf.Assert(tf.reduce_all([
                tf.math.reduce_all(tf.math.is_finite(_)) 
                for _ in tf.nest.flatten(gradients) if tf.is_tensor(_)
            ]), ('',))
        ]):
            gradients = tf.nest.map_structure(
                lambda _: tf.math.negative(_) if tf.is_tensor(_) else _, 
                gradients
            )
        return loss, gradients
    def gradient_step(self, trainable_vars, x, y_true=None):
        self._assert_reseted_activity_regularization()
        y_pred, loss, gradients = self._objective_gradient(trainable_vars, x, y_true)
        with tf.control_dependencies([y_pred]):
            self._assert_populated_activity_regularization()
            regularization_loss, regularization_gradients = self._regularization_gradient(trainable_vars)
        return y_pred, loss + regularization_loss, _merge_gradients(gradients, regularization_gradients)
    def _train_step_optimize(self, x, y_true):
        trainable_vars = self.trainable_weights
        y_pred, loss, gradients = self.gradient_step(trainable_vars, x, y_true=y_true)
        if trainable_vars:
            optimizer = self.optimizer
            if optimizer is None:
                raise ValueError
            gradients = [optimizer.scale_loss(_) if _ is not None else None for _ in gradients]
            optimizer.apply_gradients([(g, v) for g, v in zip(gradients, trainable_vars) if g is not None])
        else:
            warnings.warn('The model does not have any trainable weights.')
        return y_pred, loss
    def _test_step_logs(self, x, y_true, y_pred, loss):
        logs = {}
        for metric in self.metrics:
            if metric.name == "loss":
                metric.update_state(loss)
            elif isinstance(metric, (RegularizationMetric, RegularizationMetric.Proxy)):
                metric.update_state(self.compute_regularization(metric.path))
            else:
                metric.update_state(y_true, y_pred, x=x)
            result = metric.result()
            if isinstance(result, dict):
                logs.update(result)
            else:
                logs[metric.name] = result
        return logs
    def _test_step_loss(self, x, y_true):
        self._assert_reseted_activity_regularization()
        y_pred, loss = self._compiled_compute_loss(x, y_true)
        with tf.control_dependencies([y_pred]):
            self._assert_populated_activity_regularization()
            loss = loss + self.regularization
        return y_pred, loss
    def _process_step_data(self, data):
        if self._data_type == 'labeled':
            x, y_true = data
        elif self._data_type == 'raw':
            x, y_true = data, None
        else:
            raise RuntimeError
        return x, y_true
    def train_step(self, data):
        x, y_true = self._process_step_data(data)
        self._reset_activity_regularization()
        return self._test_step_logs(x, y_true, *self._train_step_optimize(x, y_true))
    def test_step(self, data):
        x, y_true = self._process_step_data(data)
        self._reset_activity_regularization()
        return self._test_step_logs(x, y_true, *self._test_step_loss(x, y_true))
    def predict_step(self, data):
        x, _ = self._process_step_data(data)
        return self(x, training=False) if self._call_has_training_arg else self(x)
    def compute_metrics(self, x, y, y_pred, sample_weight=None):
        raise NotImplementedError
    def make_train_function(self, force=False):
        if self.train_function is not None and not force:
            return self.train_function
        @tf.autograph.experimental.do_not_convert
        def one_step_on_data(data):
            return self.train_step(data)
        @tf.autograph.experimental.do_not_convert
        def one_step_on_iterator(iterator):
            data = next(iterator)
            outputs = self.distribute_strategy.run(one_step_on_data, args=(data,))
            outputs = keras_backend.trainer.reduce_per_replica(outputs, self.distribute_strategy, reduction="auto")
            return outputs
        @tf.autograph.experimental.do_not_convert
        def multi_step_on_iterator(iterator):
            for _ in range(self.steps_per_execution):
                outputs = one_step_on_iterator(iterator)
            return outputs
        self.train_function = (
            multi_step_on_iterator if self.steps_per_execution > 1 
            else one_step_on_iterator
        )
    def make_test_function(self, force=False):
        if self.test_function is not None and not force:
            return self.test_function
        @tf.autograph.experimental.do_not_convert
        def one_step_on_data(data):
            return self.test_step(data)
        @tf.autograph.experimental.do_not_convert
        def one_step_on_iterator(iterator):
            data = next(iterator)
            outputs = self.distribute_strategy.run(one_step_on_data, args=(data,))
            outputs = keras_backend.trainer.reduce_per_replica(outputs, self.distribute_strategy, reduction="auto")
            return outputs
        @tf.autograph.experimental.do_not_convert
        def multi_step_on_iterator(iterator):
            for _ in range(self.steps_per_execution):
                outputs = one_step_on_iterator(iterator)
            return outputs
        self.test_function = (
            multi_step_on_iterator if self.steps_per_execution > 1 
            else one_step_on_iterator
        )
    def make_predict_function(self, force=False):
        if self.predict_function is not None and not force:
            return self.predict_function
        @tf.autograph.experimental.do_not_convert
        def one_step_on_data(data):
            return self.predict_step(data)
        @tf.autograph.experimental.do_not_convert
        def one_step_on_data_distributed(data):
            data = data[0]
            outputs = self.distribute_strategy.run(
                one_step_on_data, args=(data,)
            )
            outputs = keras_backend.trainer.reduce_per_replica(
                outputs,
                self.distribute_strategy,
                reduction="concat",
            )
            return outputs
        @tf.autograph.experimental.do_not_convert
        def multi_step_on_data(data):
            outputs = one_step_on_data_distributed(data[:1])
            for single_step_data in data[1:]:
                step_outputs = one_step_on_data_distributed([single_step_data])
                outputs = tree.map_structure(
                    lambda t1, t2: concat([t1, t2]), outputs, step_outputs
                )
            return outputs
        self.predict_function = (
            multi_step_on_data if self.steps_per_execution > 1 
            else one_step_on_data_distributed
        )

class MODEL(LAYER):
    __meta_base__ = Model



