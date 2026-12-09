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
# Licensed under the MIT License
# 
# - The module `v3.5.0/keras/src/trainers/compile_utils.py` was patched as follows:
#   - `MetricsList` was readapted
#   - `CompileMetrics` was subclassed with the method `update_state` readapted
# - The following have been subclassed from `v3.5.0/keras/src/metrics/confusion_metrics.py`:
#   - `_ConfusionMatrixConditionCount`
#   - `FalsePositives` into `_FalsePositives`
#   - `FalseNegatives` into `_FalseNegatives`
#   - `TrueNegatives` into `_TrueNegatives`
#   - `TruePositives` into `_TruePositives`
#   - `Precision` into `_Precision`
#   - `Recall` into `_Recall`
#   - `AUC` into `_AUC`
# - The following have been subclassed from `v3.5.0/keras/src/metrics/f_score_metrics.py`:
#   - `FBetaScore` into `_FBetaScore` 
# - The following have been inspired from `v3.5.0/keras/src/metrics/accuracy_metrics.py`:
#   - `accuracy` inspired the hereby implementation of `Accuracy`
#   - `binary_accuracy` inspired the hereby implementation of `BinaryAccuracy`
# 
# ==============================================================================
# 
# Copyright (c) 2026 Salim Nibouche
# Licensed under the MIT License
# 
# The additional code non-adapted from Keras v3.5.0
# provides new implementations of classification and ranking metrics.
# 

import tensorflow as tf, numpy as np, typing

from tensorflow import keras

from ..util import _groupby, partial, tqdm, keras_ops as ops, keras_losses
from ..operation import clip, safe_subtract, safe_multiply, safe_divide
from ..abstract import LogicalTensor
from ..logic import LogicTensor, as_logic_tensor
from ..fuzzy import FuzzyTensor, SparseFuzzyTensor
from ..collections.typing import TypedFuzzyTensor
from ..tnorm import as_tnorm_tensor, TNormTensor, AdditiveTNormTensor
from ..estimation import as_estimation_tensor, EstimationTensor, ChoquetEstimation, SugenoEstimation, WeberEstimation
from ..api import _batchable

from .nest import Nested, Nest, VARIABLE, NESTED
from .typing import TENSOR, SCALAR, FLOATING
from .nest_process import _stateless_nest
from .util import reduce_to_samplewise_values, confusion_metrics, compile_utils
from . import util

def _default_tnorm(estimation):
    if isinstance(estimation, ChoquetEstimation):
        return estimation.delta
    if isinstance(estimation, SugenoEstimation):
        return 'linear'
    if isinstance(estimation, WeberEstimation):
        return estimation.bot
    return 'linear'

class Metric(Nested, keras.Metric):
    _attributes = ('name', '_dtype', '_variables', '_metrics')
    _ignore_attributes = frozenset()
    _nest_methods = dict(
        reset_state=dict(compile=True, exclude_state=('name',)),
        update_state=dict(compile=True, exclude_state=('name',)),
        result=dict(compile=True, process_nest=_stateless_nest, exclude_state=('name',)),
        dtype=dict(compile=False),
        variables=dict(compile=False),
        _check_super_called=dict(compile=False)
    )
    def reset_state(self):
        for v in self.variables:
            v.assign(tf.where(True, 0., v))
    def __init__(self, dtype=None, name=None):
        super().__init__(dtype=dtype, name=name)
        self._built = True
    class Proxy(Nested.Proxy):
        def __call__(self, *args, **kwargs):
            self.update_state(*args, **kwargs)
            return self.result()

class Mean(keras.metrics.Mean, Metric):
    _attributes = ('name', '_dtype', 'total', 'count')
    _nest_methods = Metric._nest_methods | dict(
        reset_state=dict(compile=False),
        update_state=dict(compile=True, state=('_dtype', 'total', 'count')),
        result=dict(compile=False),
    )
    def update_state(self, values, sample_weight=None):
        values, sample_weight = reduce_to_samplewise_values(
            values, sample_weight, reduce_fn=tf.reduce_mean, dtype=self.dtype
        )
        self.total.assign(self.total + tf.reduce_sum(values))
        if tf.rank(values) >= 1:
            num_samples = tf.reshape(tf.shape(values)[:1], [])
        else:
            num_samples = 1
        if sample_weight is not None:
            num_samples = tf.reduce_sum(sample_weight)
        self.count.assign(self.count + tf.cast(num_samples, dtype=self.dtype))
    def reset_state(self):
        self.total.assign(0.0)
        self.count.assign(0)
    def result(self):
        return tf.math.divide_no_nan(
            self.total, tf.cast(self.count, dtype=self.dtype)
        )


class MetricsList(Metric):
    _attributes = ('name', '_dtype', 'metrics')
    _nest_methods = Metric._nest_methods | dict(
        reset_state=dict(compile=False),
        update_state=dict(compile=False),
        result=dict(compile=False),
    )
    def __init__(self, metrics, name="metrics_list", output_name=None):
        super().__init__(name=name)
        self.metrics = metrics
        self.output_name = output_name
    def update_state(self, y_true, y_pred, sample_weight=None, *, x=None):
        for m in self.metrics:
            m.update_state(y_true, y_pred, sample_weight=sample_weight, x=x)
    def result(self):
        return {m.name: m.result() for m in self.metrics}
    def reset_state(self):
        for m in self.metrics:
            m.reset_state()
    def get_config(self):
        raise NotImplementedError
    @classmethod
    def from_config(cls, config):
        raise NotImplementedError

class CompileMetrics(compile_utils.CompileMetrics, Metric):
    _attributes = ('name', '_dtype', 'output_names', 'built', '_flat_metrics', '_flat_weighted_metrics')
    _nest_methods = Metric._nest_methods | dict(
        reset_state=dict(compile=False),
        update_state=dict(compile=False),
        result=dict(compile=False),
        metrics=dict(compile=False),
        variables=dict(compile=False),
        _flatten_y=dict(compile=False)
    )
    def update_state(self, y_true, y_pred, sample_weight=None, *, x=None):
        if not self.built:
            raise RuntimeError
        y_true = self._flatten_y(y_true)
        y_pred = self._flatten_y(y_pred)
        for m, y_t, y_p in zip(self._flat_metrics, y_true, y_pred):
            if m:
                m.update_state(y_t, y_p, x=x)
        if sample_weight is not None:
            sample_weight = self._flatten_y(sample_weight)
            # For multi-outputs, repeat sample weights for n outputs.
            if len(sample_weight) < len(y_true):
                sample_weight = [sample_weight[0] for _ in range(len(y_true))]
        else:
            sample_weight = [None for _ in range(len(y_true))]
        for m, y_t, y_p, s_w in zip(
            self._flat_weighted_metrics, y_true, y_pred, sample_weight
        ):
            if m:
                m.update_state(y_t, y_p, sample_weight=s_w, x=x)

compile_utils.MetricsList = MetricsList
compile_utils.CompileMetrics = CompileMetrics

class _ConfusionMatrixConditionCount(confusion_metrics._ConfusionMatrixConditionCount, Metric):
    _attributes = (
        '_dtype', 'thresholds', '_thresholds_distributed_evenly', 
        '_confusion_matrix_cond', 'accumulator', '_result_index'
    )
    _nest_methods = dict(
        reset_state=dict(compile=False),
        update_state=dict(compile=True),
        result=dict(compile=False),
        dtype=dict(compile=False),
        variables=dict(compile=False),
        _check_super_called=dict(compile=False)
    )
    def __init__(
        self, confusion_matrix_cond, thresholds=None, name=None, dtype=None
    ):
        super().__init__(
            confusion_matrix_cond=confusion_matrix_cond, thresholds=thresholds,
            name=name, dtype=dtype
        )
        self._result_index = 0 if len(self.thresholds) == 1 else slice(None)
        self.thresholds = tf.constant(self.thresholds, dtype=self._dtype)
    def result(self):
        return self.accumulator[self._result_index]
    def reset_state(self):
        self.accumulator.assign(tf.where(True, 0., self.accumulator))

class _FalsePositives(confusion_metrics.FalsePositives, _ConfusionMatrixConditionCount):
    pass

class _FalseNegatives(confusion_metrics.FalseNegatives, _ConfusionMatrixConditionCount):
    pass

class _TrueNegatives(confusion_metrics.TrueNegatives, _ConfusionMatrixConditionCount):
    pass

class _TruePositives(confusion_metrics.TruePositives, _ConfusionMatrixConditionCount):
    pass

class _FBetaScore(keras.metrics.FBetaScore, Metric):
    _attributes = (
        '_built', '_dtype', 'average', 'beta', 'threshold', 'axis', '_direction', 'multi_label',
        'true_positives', 'false_positives', 'false_negatives', 'intermediate_weights'
    )
    _nest_methods = dict(
        reset_state=dict(compile=False),
        update_state=dict(compile=True),
        result=dict(compile=True, process_nest=_stateless_nest, state=(
            '_dtype', 'average', 'beta',
            'true_positives', 'false_positives', 
            'false_negatives', 'intermediate_weights'
        )),
        dtype=dict(compile=False),
        variables=dict(compile=False),
        _check_super_called=dict(compile=False)
    )
    def __init__(
        self, average=None, beta=1.0, threshold=None, multi_label=False, num_labels=None, name="fbeta_score", dtype=None,
    ):
        super(keras.metrics.FBetaScore, self).__init__(name=name, dtype=dtype)
        self._direction = "up"
        if average not in (None, "micro", "macro", "weighted"):
            raise ValueError
        if not tf.is_tensor(beta):
            beta = tf.convert_to_tensor(beta)
        if not beta.dtype.is_floating:
            raise TypeError
        with tf.control_dependencies([
            tf.Assert(tf.rank(beta) == 0, ('',)),
            tf.Assert(beta > 0., ('',)),
        ]):
            beta = tf.identity(beta)
        if threshold is not None:
            if not tf.is_tensor(threshold):
                threshold = tf.convert_to_tensor(threshold)
            if not threshold.dtype.is_floating:
                raise TypeError
            with tf.control_dependencies([
                tf.Assert(tf.rank(threshold) == 0, ('',)),
                tf.Assert((threshold > 0.) & (threshold <= 1.), ('',)),
            ]):
                threshold = tf.identity(threshold)
        self.average = average
        self.beta = beta
        self.threshold = threshold
        self.axis = None
        self._built = False
        if self.average != "micro":
            self.axis = 0
        self.multi_label = multi_label
        self.num_labels = num_labels
        if self.multi_label:
            if num_labels:
                self._build([None, num_labels], [None, num_labels])
        else:
            if num_labels:
                raise ValueError
            self._build([None, 1], [None, 1])
    def update_state(self, y_true, y_pred, sample_weight=None):
        if not self.multi_label:
            y_true = tf.expand_dims(y_true, -1)
            y_pred = tf.expand_dims(y_pred, -1)
        keras.metrics.FBetaScore.update_state(self, y_true, y_pred, sample_weight=sample_weight)
    def reset_state(self):
        for attr in ('true_positives', 'false_positives', 'false_negatives', 'intermediate_weights'):
            v = getattr(self, attr)
            v.assign(tf.where(True, 0., v))
    def result(self):
        return tf.reduce_mean(keras.metrics.FBetaScore.result(self))
    class Proxy(Metric.Proxy):
        def _build(self, y_true_shape, y_pred_shape):
            raise NotImplementedError

class _Precision(confusion_metrics.Precision, Metric):
    _attributes = (
        '_dtype', 'true_positives', 'false_positives', 'top_k', 'class_id', 
        '_direction', 'thresholds', '_thresholds_distributed_evenly', '_result_index'
    )
    _nest_methods = dict(
        reset_state=dict(compile=False),
        update_state=dict(compile=True),
        result=dict(compile=False),
        dtype=dict(compile=False),
        variables=dict(compile=False),
        _check_super_called=dict(compile=False)
    )
    def __init__(
        self, thresholds=None, top_k=None, class_id=None, name=None, dtype=None
    ):
        super().__init__(
            thresholds=thresholds, top_k=top_k, class_id=class_id,
            name=name, dtype=dtype
        )
        self._result_index = 0 if len(self.thresholds) == 1 else slice(None)
        self.thresholds = tf.constant(self.thresholds, dtype=self._dtype)
        if self.class_id is not None:
            self.class_id = tf.constant(self.class_id)
        if self.top_k is not None:
            self.top_k = tf.constant(self.top_k)
    def result(self):
        return tf.math.divide_no_nan(
            self.true_positives,
            tf.add(self.true_positives, self.false_positives),
        )[self._result_index]
    def reset_state(self):
        for attr in ('true_positives', 'false_positives'):
            v = getattr(self, attr)
            v.assign(tf.where(True, 0., v))

class _Recall(confusion_metrics.Recall, Metric):
    _attributes = (
        '_dtype', 'true_positives', 'false_negatives', 'top_k', 'class_id', 
        '_direction', 'thresholds', '_thresholds_distributed_evenly', '_result_index'
    )
    _nest_methods = dict(
        reset_state=dict(compile=False),
        update_state=dict(compile=True),
        result=dict(compile=False),
        dtype=dict(compile=False),
        variables=dict(compile=False),
        _check_super_called=dict(compile=False)
    )
    def __init__(
        self, thresholds=None, top_k=None, class_id=None, name=None, dtype=None
    ):
        super().__init__(
            thresholds=thresholds, top_k=top_k, class_id=class_id,
            name=name, dtype=dtype
        )
        self._result_index = 0 if len(self.thresholds) == 1 else slice(None)
        self.thresholds = tf.constant(self.thresholds, dtype=self._dtype)
        if self.class_id is not None:
            self.class_id = tf.constant(self.class_id)
        if self.top_k is not None:
            self.top_k = tf.constant(self.top_k)
    def result(self):
        return tf.math.divide_no_nan(
            self.true_positives,
            tf.add(self.true_positives, self.false_negatives),
        )[self._result_index]
    def reset_state(self):
        for attr in ('true_positives', 'false_negatives'):
            v = getattr(self, attr)
            v.assign(tf.where(True, 0., v))

class _AUC(confusion_metrics.AUC, Metric):
    _attributes = (
        '_built', '_dtype', #'_variables', 
        'true_positives', 'false_positives', 'true_negatives', 'false_negatives',
        '_direction', 'num_thresholds', '_thresholds_distributed_evenly', 
        '_thresholds', 'curve', 'summation_method', 
        'multi_label', 'label_weights', '_from_logits'
    )
    _nest_methods = dict(
        interpolate_pr_auc=dict(compile=False),
        reset_state=dict(compile=False),
        _eager_update_state=dict(compile=False),
        update_state=dict(compile=True),
        result=dict(compile=True, process_nest=_stateless_nest, state=(
            'true_positives', 'false_positives', 
            'true_negatives', 'false_negatives',
            'num_thresholds', 'curve', 'summation_method', 
            'multi_label', 'label_weights'
        )),
        dtype=dict(compile=False),
        variables=dict(compile=False),
        thresholds=dict(compile=False),
        _check_super_called=dict(compile=False)
    )
    def __init__(
        self, num_thresholds=200, curve="ROC", summation_method="interpolation", thresholds=None, 
        multi_label=False, num_labels=None, label_weights=None, from_logits=False, name=None, dtype=None
    ):
        super().__init__(
            num_thresholds=num_thresholds, curve=curve, summation_method=summation_method, thresholds=thresholds,
            multi_label=multi_label, num_labels=num_labels, label_weights=label_weights, from_logits=from_logits, 
            name=name, dtype=dtype
        )
        self._thresholds = tf.constant(self._thresholds, dtype=self._dtype)
        self.num_thresholds = tf.constant(self.num_thresholds)
    def _eager_update_state(self, y_true, y_pred, sample_weight=None):
        if not self._built:
            raise ValueError
        label_weights = None if self.multi_label else self.label_weights
        if self._from_logits:
            y_pred = tf.math.sigmoid(y_pred)
        variables_to_update = {
            util.ConfusionMatrix.TRUE_POSITIVES: self.true_positives,
            util.ConfusionMatrix.TRUE_NEGATIVES: self.true_negatives,
            util.ConfusionMatrix.FALSE_POSITIVES: self.false_positives,
            util.ConfusionMatrix.FALSE_NEGATIVES: self.false_negatives,
        }
        updates = util._stateless_update_confusion_matrix_variables(
            variables_to_update, y_true, y_pred, self._thresholds,
            thresholds_distributed_evenly=self._thresholds_distributed_evenly,
            sample_weight=sample_weight,
            multi_label=self.multi_label,
            label_weights=label_weights
        )
        for key, val in updates.items():
            variables_to_update[key].assign(val)
    def update_state(self, y_true, y_pred, sample_weight=None):
        self._eager_update_state(y_true, y_pred, sample_weight=sample_weight)
    def interpolate_pr_auc(self):
        dtp = tf.subtract(
            self.true_positives[: self.num_thresholds - 1],
            self.true_positives[1:],
        )
        p = tf.add(self.true_positives, self.false_positives)
        dp = tf.subtract(p[: self.num_thresholds - 1], p[1:])
        prec_slope = tf.math.divide_no_nan(dtp, tf.maximum(dp, 0))
        intercept = tf.subtract(
            self.true_positives[1:], tf.multiply(prec_slope, p[1:])
        )
        safe_p_ratio = tf.where(
            tf.logical_and(p[: self.num_thresholds - 1] > 0, p[1:] > 0),
            tf.math.divide_no_nan(
                p[: self.num_thresholds - 1], tf.maximum(p[1:], 0)
            ),
            tf.ones_like(p[1:]),
        )
        pr_auc_increment = tf.math.divide_no_nan(
            tf.multiply(
                prec_slope,
                (tf.add(dtp, tf.multiply(intercept, tf.math.log(safe_p_ratio)))),
            ),
            tf.maximum(
                tf.add(self.true_positives[1:], self.false_negatives[1:]), 0
            ),
        )
        if self.multi_label:
            by_label_auc = tf.reduce_sum(pr_auc_increment, axis=0)
            if self.label_weights is None:
                return tf.reduce_mean(by_label_auc)
            else:
                return tf.math.divide_no_nan(
                    tf.reduce_sum(tf.multiply(by_label_auc, self.label_weights)),
                    tf.reduce_sum(self.label_weights),
                )
        else:
            return tf.reduce_sum(pr_auc_increment)
    def result(self):
        if (
            self.curve == util.AUCCurve.PR
            and self.summation_method
            == util.AUCSummationMethod.INTERPOLATION
        ):
            return self.interpolate_pr_auc()
        recall = tf.math.divide_no_nan(
            self.true_positives,
            tf.add(self.true_positives, self.false_negatives),
        )
        if self.curve == util.AUCCurve.ROC:
            fp_rate = tf.math.divide_no_nan(
                self.false_positives,
                tf.add(self.false_positives, self.true_negatives),
            )
            x = fp_rate
            y = recall
        else:
            precision = tf.math.divide_no_nan(
                self.true_positives,
                tf.add(self.true_positives, self.false_positives),
            )
            x = recall
            y = precision
        if (
            self.summation_method
            == util.AUCSummationMethod.INTERPOLATION
        ):
            heights = tf.divide(
                tf.add(y[: self.num_thresholds - 1], y[1:]), 2.0
            )
        elif self.summation_method == util.AUCSummationMethod.MINORING:
            heights = tf.minimum(y[: self.num_thresholds - 1], y[1:])
        else:
            heights = tf.maximum(y[: self.num_thresholds - 1], y[1:])
        riemann_terms = tf.multiply(
            tf.subtract(x[: self.num_thresholds - 1], x[1:]), heights
        )
        if self.multi_label:
            by_label_auc = tf.reduce_sum(riemann_terms, axis=0)
            if self.label_weights is None:
                return tf.reduce_mean(by_label_auc)
            else:
                return tf.math.divide_no_nan(
                    tf.reduce_sum(tf.multiply(by_label_auc, self.label_weights)),
                    tf.reduce_sum(self.label_weights),
                )
        else:
            return tf.reduce_sum(riemann_terms)
    def thresholds(self):
        return self._thresholds
    def reset_state(self):
        for attr in ('true_positives', 'false_positives', 'true_negatives', 'false_negatives'):
            v = getattr(self, attr)
            v.assign(tf.where(True, 0., v))
    class Proxy(Metric.Proxy):
        def _build(self, shape):
            raise NotImplementedError

class Loss:
    _call_kwargs = staticmethod(('reduction',))
    _wrapped_type = staticmethod('loss')
    trainable = staticmethod(False)
    def __init__(self, /, *, reduction='linear'):
        self.reduction = as_tnorm_tensor(reduction, type=AdditiveTNormTensor)
    @staticmethod
    def _call(y_true, y_pred, *, reduction):
        raise NotImplementedError
    def _process_true(self, y_true):
        if isinstance(y_true, TypedFuzzyTensor):
            y_true = y_true.values
        if isinstance(y_true, (FuzzyTensor, SparseFuzzyTensor)):
            y_true = y_true.values
        if not tf.is_tensor(y_true):
            y_true = tf.convert_to_tensor(y_true)
        return y_true
    def _process_pred(self, y_pred):
        if isinstance(y_pred, TypedFuzzyTensor):
            y_pred = y_pred.values
        if isinstance(y_pred, (FuzzyTensor, SparseFuzzyTensor)):
            y_pred = y_pred.values
        if not tf.is_tensor(y_pred):
            y_pred = tf.convert_to_tensor(y_pred)
        return y_pred
    def _process_kwargs(self, y_true, y_pred, **kwargs):
        return y_true, y_pred, kwargs
    @classmethod
    @_batchable(
        method=True, scope=None, 
        output_type=lambda y_true, y_pred, **kwargs: ('ragged_tensor', dict(dtype=y_pred.dtype, ragged_rank=0))
    )
    def _batchable_call(cls, y_true, y_pred, **kwargs):
        return tf.reshape(cls._call(y_true, y_pred, **kwargs), [-1])
    def _process_input(self, y_true, y_pred, x=None):
        cls = type(self)
        y_true = self._process_true(y_true)
        y_pred = self._process_pred(y_pred)
        kwargs = {attr: getattr(self, attr) for attr in cls._call_kwargs}
        y_true, y_pred, kwargs = self._process_kwargs(y_true, y_pred, **kwargs)
        return y_true, y_pred, kwargs
    def __call__(self, y_true, y_pred, x=None, *, batch_size=None):
        cls = type(self)
        y_true, y_pred, kwargs = self._process_input(y_true, y_pred, x=x)
        return tf.reduce_mean(self._batchable_call(
            y_true, y_pred, **kwargs, batch_size=batch_size
        ))
    def score(self, y_true, y_pred, x=None, *, batch_size=None):
        return self.reduction.ginv(self(y_true, y_pred, x, batch_size=batch_size))
    def evaluate(self, model, dataset, *, method='score', steps_per_epoch=None, batch_size=None, epochs=1, verbose=1):
        if method not in ('loss', 'score', 'linear_score', None):
            raise ValueError
        if batch_size is not None and isinstance(dataset, tf.data.Dataset):
            raise ValueError
        if not isinstance(dataset, tf.data.Dataset):
            dataset = tf.data.Dataset.from_tensor_slices(dataset)
            if batch_size is not None:
                dataset = dataset.batch(batch_size)
        iterator = iter(dataset)
        tracker = self.tracker
        with tqdm(total=epochs, verbose=verbose and epochs > 1, desc='epoch') as _t1_:
            for epoch in range(epochs):
                step = 0
                with tqdm(total=steps_per_epoch if steps_per_epoch is not None else 1, verbose=verbose, desc='step') as _t2_:
                    while steps_per_epoch is None or step < steps_per_epoch:
                        try:
                            x, y_true = next(iterator)
                        except StopIteration:
                            if steps_per_epoch is None:
                                if epoch < epochs - 1:
                                    iterator = iter(dataset)
                                break
                            else:
                                iterator = iter(dataset)
                                continue
                        else:
                            tracker.update_state(y_true, model(x), x=x)
                            step += 1
                            _t2_.update()
                _t1_.update()
        return getattr(tracker, method) if method is not None else tracker.result()
    class BaseTracker(Metric):
        _attributes = Metric._attributes + ('_loss', '_reduction', '_type')
        _nest_methods = Metric._nest_methods | dict(
            reduce_loss=dict(compile=False),
            reduce_score=dict(compile=False),
            update_state=dict(compile=True, exclude_state=('name',)),
            reset_state=dict(compile=False),
            loss=dict(compile=False),
            score=dict(compile=False),
            linear_score=dict(compile=False),
            result=dict(compile=False),
        )
        def __init__(self, loss, dtype=None, name=None):
            if name is None:
                name = next((_ for _, cls in _loss_register.items() if isinstance(loss, cls)), None)
            super().__init__(dtype=dtype, name=name)
            self._loss = loss
            self._reduction = loss.reduction
            self._type = type(loss)._wrapped_type
            if self._type not in ('score', 'loss', 'linear_score'):
                raise ValueError
        def reduce_loss(self, loss):
            return tf.reduce_mean(loss)
        def reduce_score(self, score):
            return self._reduction.conj(tf.reshape(score, [-1]), probabilize=True, keepdims=False)
        def update_state(self, y_true, y_pred, x=None, *, sample_weight=None, batch_size=None):
            raise NotImplementedError
        @property
        def loss(self):
            raise NotImplementedError
        @property
        def score(self):
            return self._reduction.ginv(self.loss)
        @property
        def linear_score(self):
            return self._reduction.g_(self.score)
        def result(self):
            if self._type == 'loss':
                return self.loss 
            if self._type == 'score':
                return self.score
            if self._type == 'linear_score':
                return self.linear_score
            raise NotImplementedError
    class Tracker(BaseTracker, Mean):
        _attributes = Mean._attributes + ('_loss', '_reduction', '_type')
        _nest_methods = Metric._nest_methods | dict(
            reduce_loss=dict(compile=False),
            reduce_score=dict(compile=False),
            update_state=dict(compile=True),
            reset_state=dict(compile=False),
            loss=dict(compile=False),
            score=dict(compile=False),
            linear_score=dict(compile=False),
            result=dict(compile=False),
        )
        def update_state(self, y_true, y_pred, x=None, *, sample_weight=None, batch_size=None):
            cls = type(self._loss)
            y_true, y_pred, kwargs = self._loss._process_input(y_true, y_pred, x=x)
            values = self._loss._batchable_call(y_true, y_pred, **kwargs, batch_size=batch_size)
            num_samples = tf.size(values) if sample_weight is None else tf.reduce_sum(sample_weight)
            self.total.assign(self.total + tf.reduce_sum(values))
            self.count.assign(self.count + tf.cast(num_samples, dtype=self.dtype))
        @property
        def loss(self):
            return Nest.super(Loss.BaseTracker, self).result()
    @property
    def tracker(self):
        return type(self).Tracker(self)

class LossTensor(Loss, LogicalTensor):
    reduction: AdditiveTNormTensor
    @classmethod
    def _as_logical_tensor(cls, obj):
        return get_loss(obj)

class TrainableLoss(LossTensor):
    trainable = staticmethod(True)

class LossSum(TrainableLoss):
    _call_kwargs = staticmethod(('losses', 'weights'))
    losses: tuple[TrainableLoss, ...]
    weights: typing.Union[None, tf.Tensor]
    def __init__(self, /, losses, weights=None, **kwargs):
        Loss.__init__(self, **kwargs)
        self.losses = losses = tuple(losses)
        if not all(isinstance(_, Loss) and type(_).trainable for _ in losses):
            raise TypeError
        if weights is not None:
            if not tf.is_tensor(weights):
                weights = tf.convert_to_tensor(weights)
            if not weights.dtype.is_floating:
                raise TypeError
            with tf.control_dependencies([
                tf.Assert(tf.rank(weights) == 1, ('',)),
                tf.Assert(tf.size(weights) == len(losses), ('',))
            ]):
                weights = tf.identity(weights)
        self.weights = weights
    def __call__(self, y_true, y_pred, x=None, *, batch_size=None):
        results = tf.stack([_(y_true, y_pred, x=x, batch_size=batch_size) for _ in self.losses])
        return tf.reduce_sum(results, axis=0) if self.weights is None else tf.reduce_sum(safe_multiply(results, self.weights))
    class Tracker(Loss.Tracker):
        def update_state(self, y_true, y_pred, x=None, *, sample_weight=None, batch_size=None):
            values = self._loss(y_true, y_pred, x=x, batch_size=batch_size)
            num_samples = tf.size(values) if sample_weight is None else tf.reduce_sum(sample_weight)
            self.total.assign(self.total + tf.reduce_sum(values))
            self.count.assign(self.count + tf.cast(num_samples, dtype=self.dtype))

class ClassificationLoss(Loss):
    pass

class TrainableClassificationLoss(TrainableLoss, ClassificationLoss):
    __init__ = ClassificationLoss.__init__

class CrispClassificationLoss(ClassificationLoss):
    threshold_true: tf.Tensor
    def __init__(self, /, *, reduction='linear', threshold_true=1.):
        super().__init__(reduction=reduction)
        if not tf.is_tensor(threshold_true):
            threshold_true = tf.convert_to_tensor(threshold_true)
        with tf.control_dependencies([tf.Assert(tf.rank(threshold_true) == 0, ('',))]):
            self.threshold_true = tf.identity(threshold_true)
    def _process_true(self, y):
        y = ClassificationLoss._process_true(self, y)
        if not y.dtype.is_integer:
            if y.dtype.is_floating:
                y = tf.cast(y >= tf.cast(self.threshold_true, y.dtype), 'int32')
            elif y.dtype == 'bool':
                y = tf.cast(y, 'int32')
            else:
                raise TypeError
        return y

class TrainableCrispClassificationLoss(TrainableClassificationLoss, CrispClassificationLoss):
    __init__ = CrispClassificationLoss.__init__

class WrappedClassificationLoss(LossTensor, CrispClassificationLoss):
    _loss_kwargs: typing.Mapping[str, typing.Union[bool, str, None, tf.Tensor]]
    _wrapped_loss = staticmethod(None)
    _call_kwargs = staticmethod(())
    def __init__(self, /, *, reduction='linear', threshold_true=1., **kwargs):
        CrispClassificationLoss.__init__(self, reduction=reduction, threshold_true=threshold_true)
        self._loss_kwargs = kwargs
    def _process_kwargs(self, y_true, y_pred):
        return y_true, y_pred, self._loss_kwargs
    @classmethod
    @tf.function(reduce_retracing=True)
    def _call(cls, y_true, y_pred, **kwargs):
        loss_cls = cls._wrapped_loss
        if loss_cls is None:
            raise NotImplementedError
        return loss_cls(**kwargs)(y_true, y_pred)

class WrappedClassificationMetric(LossTensor, CrispClassificationLoss):
    _tracker_kwargs: typing.Mapping[str, typing.Union[bool, str, None, tf.Tensor]]
    _wrapped_tracker = staticmethod(None)
    _wrapped_type = staticmethod('score')
    _call_kwargs = staticmethod(())
    trainable = staticmethod(False)
    def __init__(self, /, *, reduction='linear', threshold_true=1., **kwargs):
        CrispClassificationLoss.__init__(self, reduction=reduction, threshold_true=threshold_true)
        self._tracker_kwargs = kwargs
    def _process_input(self, y_true, y_pred, x=None):
        y_true, y_pred, kwargs = CrispClassificationLoss._process_input(self, y_true, y_pred, x=x)
        multi_label = self._tracker_kwargs.get('multi_label')
        num_labels = self._tracker_kwargs.get('num_labels')
        if multi_label and num_labels is None:
            raise TypeError
        with tf.control_dependencies([
            tf.Assert(tf.rank(y_true) == tf.rank(y_pred), ('',)),
            tf.Assert(tf.reduce_all(tf.shape(y_true) == tf.shape(y_pred)), ('',))
        ]):
            if multi_label:
                y_true, y_pred = (tf.reshape(_, [-1, num_labels]) for _ in (y_true, y_pred))
            else:
                y_true, y_pred = (tf.reshape(_, [-1]) for _ in (y_true, y_pred))
        return y_true, y_pred, kwargs
    def __call__(self, y_true, y_pred, x=None, *, batch_size=None):
        tracker = self.tracker
        tracker.update_state(y_true, y_pred, x, batch_size=batch_size)
        return tracker.loss
    def score(self, y_true, y_pred, x=None, *, batch_size=None):
        tracker = self.tracker
        tracker.update_state(y_true, y_pred, x, batch_size=batch_size)
        return tracker.score
    class Tracker(Loss.BaseTracker):
        _attributes = ('name', '_dtype', '_loss', '_reduction', '_wrapped')
        _nest_methods = Metric._nest_methods | dict(
            reduce_loss=dict(compile=False),
            reduce_score=dict(compile=False),
            # update_state=dict(compile=True, exclude_state=('name',)),
            update_state=dict(compile=False),
            reset_state=dict(compile=False),
            loss=dict(compile=False),
            score=dict(compile=False),
            linear_score=dict(compile=False),
            result=dict(compile=False),
        )
        def __init__(self, loss, dtype=None, name=None):
            super().__init__(loss, dtype=dtype, name=name)
            self._loss = loss
            self._reduction = loss.reduction
            tracker_cls = type(loss)._wrapped_tracker
            if tracker_cls is None:
                raise NotImplementedError
            self._wrapped = tracker_cls(**loss._tracker_kwargs)
        def reduce_loss(self, loss):
            raise NotImplementedError
        def reduce_score(self, score):
            raise NotImplementedError
        def update_state(self, y_true, y_pred, x=None, *, sample_weight=None, batch_size=None):
            cls = type(self._loss)
            y_true, y_pred, kwargs = self._loss._process_input(y_true, y_pred, x=x)
            if batch_size is None:
                self._wrapped.update_state(y_true, y_pred, **kwargs, sample_weight=sample_weight)
            else:
                size = tf.shape(y_true)[0]
                batch_size = tf.cast(batch_size, size.dtype)
                for i in tf.range(0, size, batch_size):
                    self._wrapped.update_state(
                        y_true[i: i + batch_size], 
                        y_pred[i: i + batch_size], 
                        **kwargs
                    )
        def reset_state(self):
            self._wrapped.reset_state()
        def result(self):
            return self._wrapped.result()
        @property
        def loss(self):
            if self._type == 'loss':
                return self._wrapped.result()
            return self._reduction.g(self.score)
        @property
        def score(self):
            if self._type == 'score':
                return self._wrapped.result()
            if self._type == 'linear_score':
                return self._reduction.ginv_(self._wrapped.result())
            return self._reduction.ginv(self.loss)
        @property
        def linear_score(self):
            if self._type == 'linear_score':
                return self._wrapped.result()
            return self._reduction.g_(self.score)
    @classmethod
    def _batchable_call(cls, y_true, y_pred, **kwargs):
        raise NotImplementedError

class RankLoss(Loss):
    alpha: AdditiveTNormTensor
    beta:  typing.Union[None, AdditiveTNormTensor]
    gamma: typing.Union[None, tf.Tensor] = 0.
    unique: bool
    def __init__(self, /, *, alpha='linear', beta=10., gamma=..., unique=True, **kwargs):
        super().__init__(**kwargs)
        if not isinstance(alpha, (str, dict, TNormTensor)):
            alpha = dict(name='linear', scale=alpha)
        if not isinstance(beta, (type(None), str, dict, TNormTensor)):
            beta = dict(name='linear', scale=beta)
        if gamma is ...:
            gamma = type(self).gamma
        self.alpha = as_tnorm_tensor(alpha, type=AdditiveTNormTensor)
        self.beta = as_tnorm_tensor(beta, type=AdditiveTNormTensor) if beta is not None else None
        self.gamma = Nest.cast(gamma, typing.Union[None, TENSOR|SCALAR|FLOATING])
        with tf.control_dependencies([tf.Assert(tf.math.is_finite(self.alpha.bound), ('',))]):
            self.alpha = tf.identity(self.alpha)
        if beta is not None:
            with tf.control_dependencies([tf.Assert(tf.math.is_finite(self.beta.bound), ('',))]):
                self.beta = tf.identity(self.beta)
        self.unique = unique
    def _process_x(self, x):
        if x is not None:
            if isinstance(x, tuple):
                x = tf.stack(x, axis=-1)
            if not tf.is_tensor(x):
                x = tf.convert_to_tensor(x)
            if not isinstance(x, tf.Tensor) or not x.dtype.is_integer:
                raise TypeError
            with tf.control_dependencies([
                tf.Assert(tf.rank(x) == 2, ('',)),
                tf.Assert(tf.shape(x)[1] == 2, ('',))
            ]):
                x = tf.identity(x)
        return x
    def _process_y(self, y, x=None):
        if (x is None) != isinstance(y, (tf.SparseTensor, tf.RaggedTensor)):
            raise TypeError
        if x is not None:
            if not isinstance(y, tf.Tensor):
                raise TypeError
            y, _, _, _ = _groupby(y, x[:, 0])
        return y
    def _process_true(self, y, x=None):
        return self._process_y(Loss._process_true(self, y), x=x)
    def _process_pred(self, y, x=None):
        return self._process_y(Loss._process_pred(self, y), x=x)
    def _process_true_pred(self, y_true, y_pred, x=None):
        assertions = []
        x = self._process_x(x)
        y_true = self._process_true(y_true, x=x)
        y_pred = self._process_pred(y_pred, x=x)
        if isinstance(y_true, tf.SparseTensor) != isinstance(y_pred, tf.SparseTensor):
            raise TypeError
        if isinstance(y_true, tf.SparseTensor):
            assertions.extend([
                (tf.rank(y_true) == 2) & (tf.rank(y_pred) == 2),
                tf.reduce_all(tf.shape(y_true.indices) == tf.shape(y_pred.indices)),
                tf.reduce_all(y_true.indices == y_pred.indices)
            ])
            y_true, _, _, _ = _groupby(y_true.values, y_true.indices[:, 0])
            y_pred, _, _, _ = _groupby(y_pred.values, y_pred.indices[:, 0])
        else:
            if not isinstance(y_true, tf.RaggedTensor) or not isinstance(y_pred, tf.RaggedTensor):
                raise RuntimeError
            if x is None:
                assertions.extend([
                    (y_true.ragged_rank <= 1) & (y_pred.ragged_rank <= 1),
                    tf.reduce_all(tf.shape(y_true.row_splits) == tf.shape(y_pred.row_splits)),
                    tf.reduce_all(y_true.row_splits == y_pred.row_splits)
                ])
        assertions.extend([
            (tf.rank(y_true) >= 2) & (tf.rank(y_pred) == tf.rank(y_true)),
            tf.reduce_all(tf.shape(y_true.flat_values)[2:] == tf.shape(y_pred.flat_values)[2:])
        ])
        with tf.control_dependencies([tf.Assert(_, ('',)) for _ in assertions]):
            return tuple(
                tf.ragged.map_flat_values(lambda _: tf.reshape(_, tf.concat([tf.shape(_)[:1], [-1]], 0)), y) 
                for y in (y_true, y_pred)
            )
    def _rel(self, y_true):
        return tf.ragged.map_flat_values(lambda _: tf.ensure_shape(self.alpha.g_(_), [None, None]), y_true)
    def _process_input(self, y_true, y_pred, x=None):
        cls = type(self)
        y_true, y_pred = self._process_true_pred(y_true, y_pred, x=x)
        kwargs = {
            attr: (
                self._rank(y_true) if attr == 'rank_true'
                else self._rank(y_pred) if attr == 'rank_pred'
                else self._rel(y_true) if attr == 'rel'
                else getattr(self, attr)
            )
            for attr in cls._call_kwargs
        }
        y_true, y_pred, kwargs = self._process_kwargs(y_true, y_pred, **kwargs)
        return y_true, y_pred, kwargs
    @staticmethod
    @tf.function(reduce_retracing=True)
    def _rank_(y, beta, gamma, unique):
        if beta is not None:
            y = tf.ragged.map_flat_values(lambda _: tf.ensure_shape(beta.g_(_), [None, None]), y)
            y_0 = tf.expand_dims(y, 2)
            y_1 = tf.expand_dims(y, 1)
            diff = y_1 - y_0
            if gamma is None:
                return 0.5 + tf.reduce_sum(tf.math.sigmoid(diff), axis=2)
            elif unique:
                rg = tf.ragged.range(y.row_lengths()).with_row_splits_dtype(y.row_splits.dtype)
                rg_0 = tf.expand_dims(rg, 2)
                rg_1 = tf.expand_dims(rg, 1)
                neq = tf.stop_gradient(tf.math.tanh(tf.math.abs(diff)) ** (gamma + 1e-10))
                mask = tf.ragged.map_flat_values(lambda a,b: tf.where(tf.expand_dims(a, -1), 1. - b, 0.), rg_1 < rg_0, neq)
                return 1. + tf.reduce_sum(tf.math.sigmoid(diff) * neq + mask, axis=2)
            else:
                neq = tf.stop_gradient(tf.math.tanh(tf.math.abs(diff)) ** (gamma + 1e-10))
                return 1. + tf.reduce_sum(tf.math.sigmoid(diff) * neq, axis=2)
        else:
            raise NotImplementedError
    def _rank(self, y):
        return type(self)._rank_(y, self.beta, self.gamma, self.unique)
    def rank(self, y, x=None):
        y = self._process_pred(y, x=self._process_x(x))
        if isinstance(y, tf.SparseTensor):
            y, _, _, _ = _groupby(y.values, y.indices[:, 0])
        return self._rank(y)

class TrainableRankLoss(TrainableLoss, RankLoss):
    __init__ = RankLoss.__init__

class CrispRankLoss(RankLoss, CrispClassificationLoss):
    pass

class TrainableCrispRankLoss(TrainableLoss, CrispRankLoss):
    __init__ = CrispRankLoss.__init__

class Precision(WrappedClassificationMetric):
    _wrapped_tracker = staticmethod(_Precision)
    _wrapped_type = staticmethod('score')

class Recall(WrappedClassificationMetric):
    _wrapped_tracker = staticmethod(_Recall)
    _wrapped_type = staticmethod('score')

class AUC(WrappedClassificationMetric):
    _wrapped_tracker = staticmethod(partial(_AUC, curve='ROC'))
    _wrapped_type = staticmethod('score')
    class Tracker(WrappedClassificationMetric.Tracker):
        @property
        def score(self):
            return tf.nn.relu(self._wrapped.result() - 0.5) * 2.

class AP(WrappedClassificationMetric):
    _wrapped_tracker = staticmethod(partial(_AUC, curve='PR'))
    _wrapped_type = staticmethod('score')

class FBetaScore(WrappedClassificationMetric):
    _wrapped_tracker = staticmethod(_FBetaScore)
    _wrapped_type = staticmethod('score')

class F1Score(FBetaScore):
    def __init__(self, **kwargs):
        super().__raw_init__(beta=1., **kwargs)

class F2Score(FBetaScore):
    def __init__(self, **kwargs):
        super().__raw_init__(beta=2., **kwargs)

class FalseNegatives(WrappedClassificationMetric):
    _wrapped_tracker = staticmethod(_FalseNegatives)
    _wrapped_type = staticmethod('loss')

class FalsePositives(WrappedClassificationMetric):
    _wrapped_tracker = staticmethod(_FalsePositives)
    _wrapped_type = staticmethod('loss')

class TrueNegatives(WrappedClassificationMetric):
    _wrapped_tracker = staticmethod(_TrueNegatives)
    _wrapped_type = staticmethod('linear_score')

class TruePositives(WrappedClassificationMetric):
    _wrapped_tracker = staticmethod(_TruePositives)
    _wrapped_type = staticmethod('linear_score')

class Accuracy(TrainableCrispClassificationLoss):
    _call_kwargs = staticmethod(())
    _wrapped_type = staticmethod('score')
    def __init__(self, **kwargs):
        super().__raw_init__(reduction='linear', **kwargs)
    @staticmethod
    @tf.function(reduce_retracing=True)
    def _call(y_true, y_pred):
        y_true = tf.cast(y_true, y_pred.dtype)
        return 1. - tf.cast(y_pred == y_true, y_pred.dtype)

class BinaryAccuracy(TrainableCrispClassificationLoss):
    threshold: tf.Tensor
    _call_kwargs = staticmethod(('threshold',))
    _wrapped_type = staticmethod('score')
    def __init__(self,  threshold=0.5, **kwargs):
        super().__raw_init__(reduction='linear', **kwargs)
        if not tf.is_tensor(threshold):
            threshold = tf.convert_to_tensor(threshold)
        with tf.control_dependencies([tf.Assert(tf.rank(threshold) == 0, ('',))]):
            self.threshold = tf.identity(threshold)
    @staticmethod
    @tf.function(reduce_retracing=True)
    def _call(y_true, y_pred, threshold):
        dtype = y_pred.dtype
        threshold = tf.cast(threshold, dtype)
        y_pred = tf.cast(y_pred > threshold, y_true.dtype)
        return 1. - tf.cast(y_pred == y_true, dtype)

class BinaryCrossentropy(TrainableCrispClassificationLoss):
    _call_kwargs = staticmethod(())
    def __init__(self, **kwargs):
        super().__raw_init__(reduction='product', **kwargs)
    @staticmethod
    @tf.function(reduce_retracing=True)
    def _call(y_true, y_pred):
        y_true = tf.cast(y_true, y_pred.dtype)
        return - (
            safe_multiply(y_true, tf.math.log(y_pred))
        +   safe_multiply(1. - y_true,  tf.math.log(1. - y_pred))
        )

class MeanSquaredError(TrainableClassificationLoss):
    _call_kwargs = staticmethod(())
    def __init__(self, **kwargs):
        super().__raw_init__(reduction=as_tnorm_tensor('yager', u=2.), **kwargs)
    @staticmethod
    @tf.function(reduce_retracing=True)
    def _call(y_true, y_pred):
        return tf.math.square(y_true - y_pred)

class MeanAbsoluteError(TrainableClassificationLoss):
    _call_kwargs = staticmethod(())
    def __init__(self, **kwargs):
        super().__raw_init__(reduction='linear', **kwargs)
    @staticmethod
    @tf.function(reduce_retracing=True)
    def _call(y_true, y_pred):
        return tf.math.abs(y_true - y_pred)

class SemanticCrossentropy(TrainableClassificationLoss):
    _call_kwargs = staticmethod(('estimation', 'reduction'))
    estimation: EstimationTensor
    def __init__(self, estimation=dict(name='choquet', measure='probability', delta='soft_product'), reduction=None, **kwargs):
        estimation = as_estimation_tensor(estimation)
        if reduction is None:
            reduction = _default_tnorm(estimation)
        super().__raw_init__(reduction=reduction, **kwargs)
        self.estimation = estimation
    @staticmethod
    @tf.function(reduce_retracing=True)
    def _call(y_true, y_pred, *, estimation, reduction):
        logic = as_logic_tensor(estimation=dict(name='choquet', measure='probability', delta=reduction))
        return reduction.g(logic.all(
            tf.stack([y_pred, 1. - y_pred], axis=-1),
            tf.stack([y_true, 1. - y_true], axis=-1),
        ).values)

class Equivalence(TrainableClassificationLoss):
    _call_kwargs = staticmethod(('tnorm', 'reduction'))
    tnorm: AdditiveTNormTensor
    def __init__(self, tnorm='linear', reduction=None, **kwargs):
        if reduction is None:
            reduction = tnorm
        super().__raw_init__(reduction=reduction, **kwargs)
        self.tnorm = tnorm
    @staticmethod
    @tf.function(reduce_retracing=True)
    def _call(y_true, y_pred, *, tnorm, reduction):
        return reduction.g(tnorm.equivalence(y_pred, y_true).values)

class DoubleInclusion(TrainableClassificationLoss):
    _call_kwargs = staticmethod(('tnorm', 'estimation', 'reduction'))
    tnorm: AdditiveTNormTensor
    estimation: EstimationTensor
    def __init__(self, estimation=dict(name='choquet', measure='probability', delta='soft_product'), tnorm='linear', reduction=None, **kwargs):
        estimation = as_estimation_tensor(estimation)
        if reduction is None:
            reduction = _default_tnorm(estimation)
        super().__raw_init__(reduction=reduction, **kwargs)
        self.estimation = estimation
        self.tnorm = tnorm
    @staticmethod
    @tf.function(reduce_retracing=True)
    def _call(y_true, y_pred, *, tnorm, estimation, reduction):
        logic = as_logic_tensor(estimation=estimation, tnorm=tnorm)
        return reduction.g(logic.double_inclusion(
            tf.stack([y_pred, 1. - y_pred], axis=-1),
            tf.stack([y_true, 1. - y_true], axis=-1),
        ).values)

class BatchDoubleInclusion(TrainableClassificationLoss):
    _call_kwargs = staticmethod(('tnorm', 'estimation', 'reduction'))
    tnorm: AdditiveTNormTensor
    estimation: EstimationTensor
    def __init__(self, estimation=dict(name='choquet', measure='probability', delta='soft_product'), tnorm='linear', reduction=None, **kwargs):
        estimation = as_estimation_tensor(estimation)
        if reduction is None:
            reduction = _default_tnorm(estimation)
        super().__raw_init__(reduction=reduction, **kwargs)
        self.estimation = estimation
        self.tnorm = tnorm
    @staticmethod
    @tf.function(reduce_retracing=True)
    def _call(y_true, y_pred, *, tnorm, estimation, reduction):
        logic = as_logic_tensor(estimation=estimation, tnorm=tnorm)
        return reduction.g(logic.double_inclusion(y_pred, y_true, axis=0, keepdims=True).values)

class MeanRank(TrainableRankLoss):
    max_rank: typing.Union[tf.Tensor, None]
    _call_kwargs = staticmethod(('rel', 'rank_pred', 'max_rank'))
    def __init__(self, max_rank=None, **kwargs):
        super().__raw_init__(reduction='linear', **kwargs)
        self.max_rank = tf.convert_to_tensor(max_rank) if max_rank is not None else None
    @staticmethod
    @tf.function(reduce_retracing=True)
    def _call(y_true, y_pred, *, rel, rank_pred, max_rank):
        if max_rank is not None:
            max_rank = tf.cast(max_rank, y_pred.dtype)
            rank_pred = tf.ragged.map_flat_values(lambda _: tf.ensure_shape(tf.math.tanh(_ / max_rank) * max_rank, [None, None]), rank_pred)
        return tf.math.divide_no_nan(tf.reduce_sum((rank_pred - 1.) * rel, axis=1), tf.reduce_sum(rel, axis=1))

class MeanAveragePrecision(Nested, CrispRankLoss):
    _nest_methods = {
        '_batchable_call': dict(compile=False),
        '_core_call': dict(compile=False),
        '_compiled_call': dict(compile=False),
        '_call': dict(compile=False),
        '_call_kwargs': dict(compile=False),
        '_process_input': dict(compile=False),
        '_process_kwargs': dict(compile=False),
        '_process_pred': dict(compile=False),
        '_process_true': dict(compile=False),
        '_process_true_pred': dict(compile=False),
        '_process_x': dict(compile=False),
        '_process_y': dict(compile=False),
        '_rank': dict(compile=False),
        '_rank_': dict(compile=False),
        '_rel': dict(compile=False),
        '_wrapped_type': dict(compile=False),
        'evaluate': dict(compile=False),
        'rank': dict(compile=False),
        'score': dict(compile=False),
        'tracker': dict(compile=False),
        'trainable': dict(compile=False)
    }
    _attributes = ('reduction', 'threshold_true', 'alpha', 'beta', 'row_tracker')
    _wrapped_type = staticmethod('score')
    _call_kwargs = staticmethod(('reduction', 'row_tracker'))
    trainable = staticmethod(False)
    def __init__(self, /, *, reduction='linear', threshold_true=1., **kwargs):
        super().__init__(reduction=reduction, threshold_true=threshold_true, alpha='linear', beta='linear')
        self.row_tracker = _AUC(curve='PR', **kwargs)
        self._built = True
    @staticmethod
    def _core_call(y_true, y_pred, *, reduction, row_tracker):
        size = y_true.nrows(out_type='int32')
        row_lengths = y_true.row_lengths()
        array = tf.TensorArray(y_pred.dtype, size=0, dynamic_size=True)
        for i in tf.range(size):
            row_length = row_lengths[i]
            t, p = (tf.reshape(_[i], [row_length, -1]) for _ in (y_true, y_pred))
            for j in tf.range(tf.shape(t)[1]):
                row_tracker.reset_state()
                row_tracker._eager_update_state(t[:, j], p[:, j])
                array = array.write(array.size(), row_tracker.result())
        return reduction.g(tf.clip_by_value(array.stack(), 0., 1.))
    @classmethod
    @tf.function(reduce_retracing=True)
    def _compiled_call(cls, y_true, y_pred, *, reduction, row_tracker):
        row_tracker = dict(row_tracker)
        row_tracker[VARIABLE] = list(map(Nest.StatelessVariable.deserialize, row_tracker[VARIABLE]))
        row_tracker = _AUC.spawn_from_nest(row_tracker)
        return cls._core_call(y_true, y_pred, reduction=reduction, row_tracker=row_tracker)
    @classmethod
    def _call(cls, y_true, y_pred, *, reduction, row_tracker):
        row_tracker = dict(row_tracker.nest)
        row_tracker[VARIABLE] = list(map(Nest.StatelessVariable.serialize, row_tracker[VARIABLE]))
        return cls._compiled_call(y_true, y_pred, reduction=reduction, row_tracker=row_tracker)
    @classmethod
    def _batchable_call(cls, y_true, y_pred, *, batch_size=None, **kwargs):
        return cls._call(y_true, y_pred, **kwargs)
    class Tracker(Loss.Tracker):
        def update_state(self, y_true, y_pred, x=None, *, sample_weight=None, batch_size=None):
            cls = type(self._loss)
            y_true, y_pred, kwargs = self._loss._process_input(y_true, y_pred, x=x)
            values = self._loss._call(y_true, y_pred, **kwargs)
            num_samples = tf.size(values) if sample_weight is None else tf.reduce_sum(sample_weight)
            self.total.assign(self.total + tf.reduce_sum(values))
            self.count.assign(self.count + tf.cast(num_samples, dtype=self.dtype))

class NormalizedCumulativeGain(TrainableRankLoss):
    _wrapped_type = staticmethod('score')
    _call_kwargs = staticmethod(('rel', 'reduction'))
    @staticmethod
    @tf.function(reduce_retracing=True)
    def _call(y_true, y_pred, *, rel, reduction):
        return reduction.g(clip(safe_divide(
            tf.reduce_sum(rel * y_pred, axis=1),
            tf.reduce_sum(rel, axis=1)
        )))

class TopKNormalizedCumulativeGain(TrainableRankLoss):
    k: tf.Tensor
    epsilon: tf.Tensor
    _wrapped_type = staticmethod('score')
    _call_kwargs = staticmethod(('rel', 'rank_true', 'rank_pred', 'k', 'epsilon', 'reduction'))
    def __init__(self, k=1, epsilon=0.1, **kwargs):
        super().__raw_init__(**kwargs)
        self.k = tf.convert_to_tensor(k)
        self.epsilon = tf.convert_to_tensor(epsilon)
    def _process_kwargs(self, y_true, y_pred, **kwargs):
        for attr in ('k', 'epsilon'):
            kwargs[attr] = tf.cast(kwargs[attr], y_pred.dtype)
        return y_true, y_pred, kwargs
    @staticmethod
    @tf.function(reduce_retracing=True)
    def _call(y_true, y_pred, *, rel, rank_true, rank_pred, k, epsilon, reduction):
        return reduction.g(clip(safe_divide(
            tf.reduce_sum(rel * tf.math.sigmoid(1. - (rank_pred - k) / epsilon), axis=1),
            tf.reduce_sum(rel * tf.math.sigmoid(1. - (rank_true - k) / epsilon), axis=1)
        )))

class TopKAccuracy(TrainableCrispRankLoss):
    k: tf.Tensor
    epsilon: tf.Tensor
    _wrapped_type = staticmethod('score')
    _call_kwargs = staticmethod(('rel', 'rank_true', 'rank_pred', 'k', 'epsilon', 'reduction'))
    def __init__(self, k=1, epsilon=0.1, **kwargs):
        super().__raw_init__(alpha='linear', **kwargs)
        self.k = tf.convert_to_tensor(k)
        self.epsilon = tf.convert_to_tensor(epsilon)
    def _process_kwargs(self, y_true, y_pred, **kwargs):
        for attr in ('k', 'epsilon'):
            kwargs[attr] = tf.cast(kwargs[attr], y_pred.dtype)
        return y_true, y_pred, kwargs
    @staticmethod
    @tf.function(reduce_retracing=True)
    def _call(y_true, y_pred, *, rel, rank_true, rank_pred, k, epsilon, reduction):
        return reduction.g(clip(safe_divide(
            tf.reduce_sum(rel * tf.math.sigmoid(1. - (rank_pred - k) / epsilon), axis=1),
            tf.reduce_sum(rel * tf.math.sigmoid(1. - (rank_true - k) / epsilon), axis=1)
        )))

class NormalizedDiscountedCumulativeGain(TrainableRankLoss):
    _wrapped_type = staticmethod('score')
    _call_kwargs = staticmethod(('rel', 'rank_true', 'rank_pred', 'reduction'))
    @staticmethod
    @tf.function(reduce_retracing=True)
    def _call(y_true, y_pred, *, rel, rank_true, rank_pred, reduction):
        log2 = tf.constant(np.log(2), dtype=rel.dtype)
        return reduction.g(clip(safe_divide(
            tf.reduce_sum(rel / tf.math.log(rank_pred + 1.) * log2, axis=1),
            tf.reduce_sum(rel / tf.math.log(rank_true + 1.) * log2, axis=1)
        )))

class NormalizedMeanReciprocalRank(TrainableRankLoss):
    _wrapped_type = staticmethod('score')
    _call_kwargs = staticmethod(('rel', 'rank_true', 'rank_pred', 'reduction'))
    @staticmethod
    @tf.function(reduce_retracing=True)
    def _call(y_true, y_pred, *, rel, rank_true, rank_pred, reduction):
        return reduction.g(clip(safe_divide(
            tf.reduce_sum(rel / rank_pred, axis=1),
            tf.reduce_sum(rel / rank_true, axis=1)
        )))

_loss_register = {
    'crossentropy': BinaryCrossentropy,
    'binary_crossentropy': BinaryCrossentropy,
    'accuracy': Accuracy,
    'binary_accuracy': BinaryAccuracy,
    'precision': Precision,
    'recall': Recall,
    'auc': AUC,
    'roc_auc': AUC,
    'ap': AP,
    'average_precision': AP,
    'f1_score': F1Score,
    'f1': F1Score,
    'f2': F2Score,
    'f_score': FBetaScore,
    'f': FBetaScore,
    'false_positives': FalsePositives,
    'false_negatives': FalseNegatives,
    'true_positives': TruePositives,
    'true_negatives': TrueNegatives,
    'semantic_crossentropy': SemanticCrossentropy,
    'double_inclusion': DoubleInclusion,
    'equivalence': Equivalence,
    'mse': MeanSquaredError,
    'l2': MeanSquaredError,
    'mean_squared_error': MeanSquaredError,
    'mae': MeanAbsoluteError,
    'l1': MeanAbsoluteError,
    'mean_absolute_error': MeanAbsoluteError,
    'batch_double_inclusion': BatchDoubleInclusion,
    'mean_rank': MeanRank,
    'mr': MeanRank,
    'map': MeanAveragePrecision,
    'mean_average_precision': MeanAveragePrecision,
    'ncg': NormalizedCumulativeGain,
    'normalized_cumulative_gain': NormalizedCumulativeGain,
    'topk_ncg': TopKNormalizedCumulativeGain,
    'topk_normalized_cumulative_gain': TopKNormalizedCumulativeGain,
    'topk_accuracy': TopKAccuracy,
    'topk_normalized_cumulative_gain': TopKNormalizedCumulativeGain,
    'ndcg': NormalizedDiscountedCumulativeGain,
    'normalized_discounted_cumulative_gain': NormalizedDiscountedCumulativeGain,
    'nmrr': NormalizedMeanReciprocalRank,
    'normalized_mean_reciprocal_rank': NormalizedMeanReciprocalRank,
}

_type = type

def _process_loss_kwargs(type, *args, **kwargs):
    if isinstance(type, dict):
        if args or kwargs or 'type' not in type:
            raise ValueError
        type = dict(type)
        type, kwargs = type.pop('type'), type
    if isinstance(type, tuple):
        if args or kwargs or not type:
            raise ValueError
        type, *args = type
    if not isinstance(type, str):
        raise TypeError(type)
    if type not in _loss_register:
        raise ValueError
    return type, args, kwargs

def get_loss(type, *args, trainable=False, **kwargs):
    type, args, kwargs = _process_loss_kwargs(type, *args, **kwargs)
    if trainable and not issubclass(_loss_register[type], TrainableLoss):
        raise ValueError
    return _loss_register[type](*args, **kwargs)

def get_metric(type, *args, **kwargs):
    type, args, kwargs = _process_loss_kwargs(type, *args, **kwargs)
    name = kwargs.pop('name', type)
    loss = _loss_register[type](*args, **kwargs)
    return _type(loss).Tracker(loss, name=name)

class METRIC(NESTED):
    __meta_base__ = Metric
    def instanciate(self):
        if self.__meta__ is Metric:
            return get_metric(*self.__args__, **self.__kwargs__)
        return self.__meta__(*self.__args__, **self.__kwargs__)

