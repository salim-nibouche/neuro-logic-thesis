
import tensorflow as tf

from ..util import keras_backend

class _TrainableManager:
    def __init__(self, layer):
        self.layer = layer
    def __getitem__(self, item):
        return self.layer._vars_trainable[item]
    def __setitem__(self, item, value):
        var = self.layer.vars[item]
        if value and not self[item]:
            self.layer._non_trainable_variables.remove(var)
            self.layer._trainable_variables.append(var)
            self.layer._vars_trainable[item] = True
            return
        if not value and self[item]:
            self.layer._trainable_variables.remove(var)
            self.layer._non_trainable_variables.append(var)
            self.layer._vars_trainable[item] = False
            return

#
# Adapted from Keras v3.5.0 (https://github.com/keras-team/keras/blob/v3.5.0/keras/src/losses/loss.py)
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
# Modified and readapted the functions:
# - `squeeze_or_expand_to_same_rank`,
# - `apply_mask`,
# into tensorflow implementations, decorated by `tf.function`.
#
@tf.function(reduce_retracing=True)
def squeeze_or_expand_to_same_rank(x1, x2, expand_rank_1=True):
    x1_rank = tf.rank(x1)
    x2_rank = tf.rank(x2)
    x1_shape = tf.shape(x1)
    x2_shape = tf.shape(x2)
    x1_shape_is_1 = tf.reduce_all(x1_shape[-1:] == 1)
    x2_shape_is_1 = tf.reduce_all(x2_shape[-1:] == 1)
    if x1_rank == x2_rank:
        return x1, x2
    elif x1_rank == x2_rank + 1:
        if x1_shape_is_1:
            if expand_rank_1:
                if x2_rank == 1:
                    return x1, tf.expand_dims(x2, axis=-1)
                else:
                    return tf.reshape(x1, x1_shape[:-1] if x1_shape_is_1 else x1_shape), x2
            else:
                return tf.reshape(x1, x1_shape[:-1] if x1_shape_is_1 else x1_shape), x2
        else:
            return x1, x2
    elif x2_rank == x1_rank + 1:
        if x2_shape_is_1:
            if expand_rank_1:
                if x1_rank == 1:
                    return tf.expand_dims(x1, axis=-1), x2
                else:
                    return x1, tf.reshape(x2, x2_shape[:-1] if x2_shape_is_1 else x2_shape)
            else:
                return x1, tf.reshape(x2, x2_shape[:-1] if x2_shape_is_1 else x2_shape)
        else:
            return x1, x2
    else:
        return x1, x2

@tf.function(reduce_retracing=True)
def apply_mask(sample_weight, mask, dtype, reduction):
    if mask is not None:
        mask = tf.cast(mask, dtype=dtype)
        if reduction == "sum_over_batch_size":
            total = tf.cast(
                tf.reduce_prod(tf.convert_to_tensor(tf.shape(mask), dtype="int32")),
                dtype,
            )
            valid = tf.reduce_sum(mask)
            mask *= total / (valid + keras_backend.epsilon())
        if sample_weight is not None:
            sample_weight = tf.cast(sample_weight, dtype=dtype)
            mask, sample_weight = squeeze_or_expand_to_same_rank(
                mask, sample_weight
            )
            sample_weight *= mask
        else:
            sample_weight = mask
    return sample_weight

#
# Adapted from Keras v3.5.0 (https://github.com/keras-team/keras/blob/v3.5.0/keras/src/metrics/reduction_metrics.py)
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
# Modified and readapted the function:
# - `reduce_to_samplewise_values`,
# into tensorflow implementations, decorated by `tf.function`.
#
@tf.function(reduce_retracing=True)
def reduce_to_samplewise_values(values, sample_weight, reduce_fn, dtype):
    dtype = dtype or keras_backend.floatx()
    mask = getattr(values, "_keras_mask", None)
    values = tf.cast(values, dtype=dtype)
    if sample_weight is not None:
        sample_weight = tf.convert_to_tensor(sample_weight, dtype=dtype)
        if mask is not None:
            sample_weight = apply_mask(
                sample_weight, mask, dtype=dtype, reduction="sum"
            )
        values, sample_weight = squeeze_or_expand_to_same_rank(
            values, sample_weight
        )
        weight_ndim = tf.rank(sample_weight)
        values_ndim = tf.rank(values)
        if values_ndim > weight_ndim:
            values = reduce_fn(
                values, axis=tf.range(weight_ndim, values_ndim)
            )
        else:
            values = values
        values = values * sample_weight
        if values_ndim > 1:
            sample_weight = reduce_fn(
                sample_weight, axis=tf.range(1, weight_ndim)
            )
        else:
            sample_weight = sample_weight
    values_ndim = tf.rank(values)
    if values_ndim > 1:
        values = reduce_fn(values, axis=tf.range(1, values_ndim))
    else:
        values = values
    return values, sample_weight

import importlib.util
SPEC = importlib.util.find_spec('keras.src.metrics.confusion_metrics')
confusion_metrics = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(confusion_metrics)
del SPEC

import importlib.util
SPEC = importlib.util.find_spec('keras.src.metrics.metrics_utils')
metrics_utils = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(metrics_utils)
del SPEC

import importlib.util
SPEC = importlib.util.find_spec('keras.src.trainers.compile_utils')
compile_utils = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(compile_utils)
del SPEC

_filter_top_k = tf.function(metrics_utils._filter_top_k, reduce_retracing=True)

def flip(x, axis=None):
    if axis is None:
        return tf.reverse(x, tf.range(tf.rank(x)))
    return tf.reverse(x, [axis])

#
# Adapted from Keras v3.5.0 (https://github.com/keras-team/keras/blob/v3.5.0/keras/src/metrics/metrics_utils.py)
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
# Modified and readapted the function:
# - `_update_confusion_matrix_variables_optimized`,
# - `update_confusion_matrix_variables`,
# into tensorflow implementations, decorated by `tf.function`.
# Additionally, `ConfusionMatrix`, `AUCCurve`, and `AUCSummationMethod`
# have been patched.
#
@tf.function(reduce_retracing=True)
def _update_confusion_matrix_variables_optimized(
    variables_to_update, y_true, y_pred, thresholds, 
    multi_label=False, sample_weights=None, label_weights=None, thresholds_with_epsilon=False,
):
    num_thresholds = tf.shape(thresholds)[0]
    if sample_weights is None:
        sample_weights = 1.0
    else:
        sample_weights = tf.broadcast_to(
            tf.cast(sample_weights, dtype=y_pred.dtype), tf.shape(y_pred)
        )
        if not multi_label:
            sample_weights = tf.reshape(sample_weights, [-1])
    if label_weights is None:
        label_weights = 1.0
    else:
        label_weights = tf.expand_dims(label_weights, 0)
        label_weights = tf.broadcast_to(label_weights, tf.shape(y_pred))
        if not multi_label:
            label_weights = tf.reshape(label_weights, [-1])
    weights = tf.cast(
        tf.multiply(sample_weights, label_weights), y_true.dtype
    )
    y_pred = tf.clip_by_value(y_pred, 0., 1.)
    y_true = tf.cast(tf.cast(y_true, "bool"), y_true.dtype)
    if not multi_label:
        y_true = tf.reshape(y_true, [-1])
        y_pred = tf.reshape(y_pred, [-1])
    true_labels = tf.multiply(y_true, weights)
    false_labels = tf.multiply((1. - y_true), weights)
    bucket_indices = (
        tf.math.ceil(y_pred * (tf.cast(num_thresholds, dtype=y_pred.dtype) - 1))
        - 1
    )
    if thresholds_with_epsilon:
        bucket_indices = tf.maximum(bucket_indices, 0)
    bucket_indices = tf.cast(bucket_indices, "int32")
    if multi_label:
        true_labels = tf.transpose(true_labels)
        false_labels = tf.transpose(false_labels)
        bucket_indices = tf.transpose(bucket_indices)
        def gather_bucket(label_and_bucket_index):
            label, bucket_index = (
                label_and_bucket_index[0],
                label_and_bucket_index[1],
            )
            return tf.math.unsorted_segment_sum(
                data=label,
                segment_ids=bucket_index,
                num_segments=num_thresholds,
            )
        tp_bucket_v = tf.vectorized_map(
            gather_bucket,
            (true_labels, bucket_indices),
        )
        fp_bucket_v = tf.vectorized_map(
            gather_bucket, (false_labels, bucket_indices)
        )
        tp = tf.transpose(flip(tf.cumsum(flip(tp_bucket_v), axis=1)))
        fp = tf.transpose(flip(tf.cumsum(flip(fp_bucket_v), axis=1)))
    else:
        tp_bucket_v = tf.math.unsorted_segment_sum(
            data=true_labels,
            segment_ids=bucket_indices,
            num_segments=num_thresholds,
        )
        fp_bucket_v = tf.math.unsorted_segment_sum(
            data=false_labels,
            segment_ids=bucket_indices,
            num_segments=num_thresholds,
        )
        tp = flip(tf.cumsum(flip(tp_bucket_v)))
        fp = flip(tf.cumsum(flip(fp_bucket_v)))
    if (
        ConfusionMatrix.TRUE_NEGATIVES in variables_to_update
        or ConfusionMatrix.FALSE_NEGATIVES in variables_to_update
    ):
        if multi_label:
            total_true_labels = tf.reduce_sum(true_labels, axis=1)
            total_false_labels = tf.reduce_sum(false_labels, axis=1)
        else:
            total_true_labels = tf.reduce_sum(true_labels)
            total_false_labels = tf.reduce_sum(false_labels)
    updates = dict()
    if ConfusionMatrix.TRUE_POSITIVES in variables_to_update:
        variable = variables_to_update[ConfusionMatrix.TRUE_POSITIVES]
        updates[ConfusionMatrix.TRUE_POSITIVES] = variable + tp
    if ConfusionMatrix.FALSE_POSITIVES in variables_to_update:
        variable = variables_to_update[ConfusionMatrix.FALSE_POSITIVES]
        updates[ConfusionMatrix.FALSE_POSITIVES] = variable + fp
    if ConfusionMatrix.TRUE_NEGATIVES in variables_to_update:
        variable = variables_to_update[ConfusionMatrix.TRUE_NEGATIVES]
        tn = total_false_labels - fp
        updates[ConfusionMatrix.TRUE_NEGATIVES] = variable + tn
    if ConfusionMatrix.FALSE_NEGATIVES in variables_to_update:
        variable = variables_to_update[ConfusionMatrix.FALSE_NEGATIVES]
        fn = total_true_labels - tp
        updates[ConfusionMatrix.FALSE_NEGATIVES] = variable + fn
    return updates

@tf.function(reduce_retracing=True)
def _update_confusion_matrix_variables(
    variables_to_update, y_true, y_pred, thresholds, 
    top_k=None, class_id=None, sample_weight=None, 
    multi_label=False, label_weights=None, thresholds_distributed_evenly=False
):
    if not tf.is_tensor(thresholds) or not thresholds.dtype.is_floating:
        raise TypeError
    if multi_label and label_weights is not None:
        raise ValueError
    if variables_to_update is None:
        return
    if not any(
        key for key in variables_to_update if key in list(ConfusionMatrix)
    ):
        raise ValueError
    variable_dtype = list(variables_to_update.values())[0].dtype
    y_true = tf.cast(y_true, dtype=variable_dtype)
    y_pred = tf.cast(y_pred, dtype=variable_dtype)
    if thresholds_distributed_evenly:
        thresholds_with_epsilon = thresholds[0] < 0.0 or thresholds[-1] > 1.0
    thresholds = tf.cast(thresholds, dtype=variable_dtype)
    num_thresholds = tf.shape(thresholds)[0]
    if multi_label:
        one_thresh = tf.rank(thresholds) == 1
    else:
        one_thresh = tf.constant(True)
    invalid_keys = [
        key for key in variables_to_update if key not in list(ConfusionMatrix)
    ]
    if invalid_keys:
        raise ValueError
    y_pred, y_true = squeeze_or_expand_to_same_rank(y_pred, y_true)
    if sample_weight is not None:
        sample_weight = tf.expand_dims(
            tf.cast(sample_weight, dtype=variable_dtype), axis=-1
        )
        _, sample_weight = squeeze_or_expand_to_same_rank(
            y_true, sample_weight, expand_rank_1=False
        )
    if top_k is not None:
        y_pred = _filter_top_k(y_pred, top_k)
    if class_id is not None:
        with tf.control_dependencies([tf.Assert(tf.rank(y_pred) != 1)]):
            y_true = y_true[..., class_id, None]
            y_pred = y_pred[..., class_id, None]
    if thresholds_distributed_evenly:
        return _update_confusion_matrix_variables_optimized(
            variables_to_update,
            y_true,
            y_pred,
            thresholds,
            multi_label=multi_label,
            sample_weights=sample_weight,
            label_weights=label_weights,
            thresholds_with_epsilon=thresholds_with_epsilon,
        )
    pred_shape = tf.shape(y_pred)
    num_predictions = pred_shape[0]
    if tf.rank(y_pred) == 1:
        num_labels = 1
    else:
        num_labels = tf.reduce_prod(pred_shape[1:], axis=0)
    thresh_label_tile = tf.where(one_thresh, num_labels, 1)
    if multi_label:
        predictions_extra_dim = tf.expand_dims(y_pred, 0)
        labels_extra_dim = tf.expand_dims(tf.cast(y_true, dtype="bool"), 0)
    else:
        predictions_extra_dim = tf.reshape(y_pred, [1, -1])
        labels_extra_dim = tf.reshape(tf.cast(y_true, dtype="bool"), [1, -1])
    if multi_label:
        thresh_pretile_shape = [num_thresholds, 1, -1]
        thresh_tiles = [1, num_predictions, thresh_label_tile]
        data_tiles = [num_thresholds, 1, 1]
    else:
        thresh_pretile_shape = [num_thresholds, -1]
        thresh_tiles = [1, num_predictions * num_labels]
        data_tiles = [num_thresholds, 1]
    thresh_tiled = tf.tile(
        tf.reshape(thresholds, thresh_pretile_shape), thresh_tiles
    )
    preds_tiled = tf.tile(predictions_extra_dim, data_tiles)
    pred_is_pos = tf.greater(preds_tiled, thresh_tiled)
    label_is_pos = tf.tile(labels_extra_dim, data_tiles)
    if sample_weight is not None:
        sample_weight = tf.broadcast_to(
            tf.cast(sample_weight, dtype=y_pred.dtype), tf.shape(y_pred)
        )
        weights_tiled = tf.tile(
            tf.reshape(sample_weight, thresh_tiles), data_tiles
        )
    else:
        weights_tiled = None
    if label_weights is not None and not multi_label:
        label_weights = tf.expand_dims(label_weights, 0)
        label_weights = tf.broadcast_to(label_weights, tf.shape(y_pred))
        label_weights_tiled = tf.tile(
            tf.reshape(label_weights, thresh_tiles), data_tiles
        )
        if weights_tiled is None:
            weights_tiled = label_weights_tiled
        else:
            weights_tiled = tf.multiply(weights_tiled, label_weights_tiled)
    def weighted_assign_add(label, pred, weights, var):
        label_and_pred = tf.cast(tf.logical_and(label, pred), dtype=var.dtype)
        if weights is not None:
            label_and_pred *= tf.cast(weights, dtype=var.dtype)
        return (var + tf.reduce_sum(label_and_pred, 1))
    loop_vars = {
        ConfusionMatrix.TRUE_POSITIVES: (label_is_pos, pred_is_pos),
    }
    update_tn = ConfusionMatrix.TRUE_NEGATIVES in variables_to_update
    update_fp = ConfusionMatrix.FALSE_POSITIVES in variables_to_update
    update_fn = ConfusionMatrix.FALSE_NEGATIVES in variables_to_update
    if update_fn or update_tn:
        pred_is_neg = tf.logical_not(pred_is_pos)
        loop_vars[ConfusionMatrix.FALSE_NEGATIVES] = (label_is_pos, pred_is_neg)
    if update_fp or update_tn:
        label_is_neg = tf.logical_not(label_is_pos)
        loop_vars[ConfusionMatrix.FALSE_POSITIVES] = (label_is_neg, pred_is_pos)
        if update_tn:
            loop_vars[ConfusionMatrix.TRUE_NEGATIVES] = (
                label_is_neg,
                pred_is_neg,
            )
    return {
        matrix_cond: weighted_assign_add(label, pred, weights_tiled, variables_to_update[matrix_cond])
        for matrix_cond, (label, pred) in loop_vars.items() if matrix_cond in variables_to_update
    }

def _stateless_update_confusion_matrix_variables(
    variables_to_update, y_true, y_pred, thresholds, 
    top_k=None, class_id=None, sample_weight=None, 
    multi_label=False, label_weights=None, thresholds_distributed_evenly=False
):
    from .nest import Nest
    _variables_to_update = {
        key: _ if isinstance(_, tf.Tensor)
        else _.value if isinstance(_, Nest.StatelessVariable) 
        else (_.value if isinstance(_, (keras_backend.Variable, Nest.Variable)) else _).value() 
        for key, _ in variables_to_update.items()
    }
    return _update_confusion_matrix_variables(
        _variables_to_update, y_true, y_pred, thresholds, 
        top_k=top_k, class_id=class_id, sample_weight=sample_weight, 
        multi_label=multi_label, label_weights=label_weights, 
        thresholds_distributed_evenly=thresholds_distributed_evenly,
    )

def update_confusion_matrix_variables(
    variables_to_update, y_true, y_pred, thresholds, 
    top_k=None, class_id=None, sample_weight=None, 
    multi_label=False, label_weights=None, thresholds_distributed_evenly=False
):
    updates = _stateless_update_confusion_matrix_variables(
        variables_to_update, y_true, y_pred, thresholds, 
        top_k=top_k, class_id=class_id, sample_weight=sample_weight, 
        multi_label=multi_label, label_weights=label_weights, 
        thresholds_distributed_evenly=thresholds_distributed_evenly,
    )
    for key, val in updates.items():
        variables_to_update[key].assign(val)

class Enum(type):
    def __new__(meta, name, bases, attrs):
        attrs['__items__'] = tuple(
            (key, val) for key, val in attrs.items() 
            if key[:1] != '_' and isinstance(val, (str, int))
        )
        return super().__new__(meta, name, bases, attrs)
    def __iter__(cls):
        return (val for _, val in cls.__items__)

class ConfusionMatrix(metaclass=Enum):
    TRUE_POSITIVES = "tp"
    FALSE_POSITIVES = "fp"
    TRUE_NEGATIVES = "tn"
    FALSE_NEGATIVES = "fn"

class AUCCurve(metaclass=Enum):
    ROC = "ROC"
    PR = "PR"
    @staticmethod
    def from_str(key):
        if key in ("pr", "PR"):
            return AUCCurve.PR
        elif key in ("roc", "ROC"):
            return AUCCurve.ROC
        else:
            raise ValueError

class AUCSummationMethod(metaclass=Enum):
    INTERPOLATION = "interpolation"
    MAJORING = "majoring"
    MINORING = "minoring"
    @staticmethod
    def from_str(key):
        if key in ("interpolation", "Interpolation"):
            return AUCSummationMethod.INTERPOLATION
        elif key in ("majoring", "Majoring"):
            return AUCSummationMethod.MAJORING
        elif key in ("minoring", "Minoring"):
            return AUCSummationMethod.MINORING
        else:
            raise ValueError

metrics_utils._filter_top_k = _filter_top_k
metrics_utils._update_confusion_matrix_variables_optimized = _update_confusion_matrix_variables_optimized
metrics_utils.update_confusion_matrix_variables = update_confusion_matrix_variables
metrics_utils.ConfusionMatrix = ConfusionMatrix
metrics_utils.AUCCurve = AUCCurve
metrics_utils.AUCSummationMethod = AUCSummationMethod
confusion_metrics.metrics_utils = metrics_utils
confusion_metrics.squeeze_or_expand_to_same_rank = squeeze_or_expand_to_same_rank
