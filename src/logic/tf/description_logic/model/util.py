
import tensorflow as tf

from ...api import batch_predict

def _get_edges(relation):
    if isinstance(relation.values.values, tf.SparseTensor):
        return tf.boolean_mask(relation.values.values.indices, relation.values.values.values == 1.)
    return tf.where(relation.values.values == 1.)

def _fill_na(x):
    return tf.where(~tf.math.is_finite(x), tf.constant(0.0, dtype=x.dtype), x)

@tf.function(reduce_retracing=True)
def _compute_entity_similarity(X, Y, feature_register, vocabulary_similarity_matrix, vocabulary_index, similarity_aggregate):
    X = tf.gather(feature_register, X)
    Y = tf.gather(feature_register, Y)
    X = tf.expand_dims(X, 2).with_row_splits_dtype(tf.int32)
    Y = tf.expand_dims(Y, 1).with_row_splits_dtype(tf.int32)
    shape = tf.broadcast_dynamic_shape(tf.shape(X), tf.shape(Y))
    X = tf.broadcast_to(X, shape)
    Y = tf.broadcast_to(Y, shape)
    Z = tf.gather(vocabulary_index, tf.ragged.stack([X, Y], axis=-1))
    sim = tf.ragged.map_flat_values(lambda _: tf.gather_nd(vocabulary_similarity_matrix, _), Z)
    if similarity_aggregate == 'min-max':
        sim = tf.minimum(
            _fill_na(tf.reduce_min(_fill_na(tf.reduce_max(sim, axis=-1)), axis=-1)),
            _fill_na(tf.reduce_min(_fill_na(tf.reduce_max(sim, axis=-2)), axis=-1))
        )
    elif similarity_aggregate == 'mean-max':
        sim = tf.add(
            _fill_na(tf.reduce_mean(_fill_na(tf.reduce_max(sim, axis=-1)), axis=-1)),
            _fill_na(tf.reduce_mean(_fill_na(tf.reduce_max(sim, axis=-2)), axis=-1))
        ) / 2.
    elif similarity_aggregate == 'mean':
        sim = _fill_na(tf.reduce_mean(_fill_na(tf.reduce_mean(sim, axis=-1)), axis=-1))
    elif similarity_aggregate == 'max':
        sim = _fill_na(tf.reduce_max(_fill_na(tf.reduce_max(sim, axis=-1)), axis=-1))
    elif similarity_aggregate == 'min':
        sim = _fill_na(tf.reduce_min(_fill_na(tf.reduce_min(sim, axis=-1)), axis=-1))
    else:
        raise NotImplementedError
    return tf.clip_by_value(sim, 0., 1.)

def _compute_entity_similarity_cross(
    X, Y, feature_register, vocabulary_similarity_matrix, 
    vocabulary_index, similarity_aggregate,
    batch_size=None, processes=1
):
    X_shape, Y_shape = tf.shape(X), tf.shape(Y)
    X, Y = tf.reshape(X, [-1]), tf.reshape(Y, [-1])
    i, j = tf.meshgrid(tf.range(tf.size(X)), tf.range(tf.size(Y)))
    I = tf.stack([tf.reshape(i, [-1]), tf.reshape(j, [-1])], axis=1)
    sim = batch_predict(
        _compute_entity_similarity, tf.gather(X, I[:, 0]), tf.gather(Y, I[:, 1]), 
        kwargs=dict(
            feature_register=feature_register, vocabulary_similarity_matrix=vocabulary_similarity_matrix, 
            vocabulary_index=vocabulary_index, similarity_aggregate=similarity_aggregate
        ),
        output_type=dict(type='tensor', dtype=vocabulary_similarity_matrix.dtype), 
        batch_size=batch_size, processes=processes
    )
    sim = tf.scatter_nd(I, sim, [tf.size(X), tf.size(Y)])
    return tf.reshape(sim, tf.concat([X_shape, Y_shape], 0))

def _compute_entity_similarity_nd(
    X, Y, feature_register, vocabulary_similarity_matrix, 
    vocabulary_index, similarity_aggregate,
    batch_size=None, processes=1
):
    shape = tf.broadcast_dynamic_shape(tf.shape(X), tf.shape(Y))
    X, Y = tf.reshape(tf.broadcast_to(X, shape), [-1]), tf.reshape(tf.broadcast_to(Y, shape), [-1])
    sim = batch_predict(
        _compute_entity_similarity, X, Y, 
        kwargs=dict(
            feature_register=feature_register, vocabulary_similarity_matrix=vocabulary_similarity_matrix, 
            vocabulary_index=vocabulary_index, similarity_aggregate=similarity_aggregate
        ),
        output_type=dict(type='tensor', dtype=vocabulary_similarity_matrix.dtype), 
        batch_size=batch_size, processes=processes
    )
    return tf.reshape(sim, shape)


