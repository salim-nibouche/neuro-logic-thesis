
import tensorflow as tf, numpy as np, pandas as pd
from typing import Union
from collections.abc import Sequence as _Sequence

from ...util import hashable
from ...config import ncpu
from ...api import (
    fuzzy_dot,
    fuzzy_inclusion,
    fuzzy_double_inclusion,
    fuzzy_symmetric_inclusion,
    fuzzy_intersection,
    fuzzy_union,
    fuzzy_link,
    fuzzy_cover,
    fuzzy_jaccard,
    fuzzy_jaccard_inclusion,
    fuzzy_overlap,
    fuzzy_dice
)
from ...normalization import as_normalization_tensor, Normalization
from ...model import (
    Nest, LogicModel, TENSOR, SCALAR, INT32,
    Weight, WEIGHT, SparseWeight, SPARSE_WEIGHT,
    NormalizationModel, NORMALIZATION
)

from ..ontology import Ontology, Relation, Class, Sequence

class RelationModel(LogicModel):
    fuzzy_input = False
    static_build = True
    _nest_methods = LogicModel._nest_methods | dict(
        gather=LogicModel._nest_methods['call'] | dict(fuzzy_input=False),
        gather_nd=LogicModel._nest_methods['call'] | dict(fuzzy_input=False),
        call=dict(compile=False),
        typed_call=dict(compile=False)
    )
    _attributes = ('ontology', 'source', 'target') + LogicModel._attributes
    def __init__(
        self, 
        /, 
        ontology: Ontology, 
        *, 
        source: Union[None, Sequence, pd.Index, np.ndarray, _Sequence] = None, 
        target: Union[None, Sequence, pd.Index, np.ndarray, _Sequence] = None, 
        **kwargs
    ):
        super().__init__(**kwargs)
        self.ontology = ontology
        self.source = ontology.sub_domain(source) if source is not None else None
        self.target = ontology.sub_domain(target) if target is not None else None
    def gather(self, X, Y=None, *, training=False):
        raise NotImplementedError
    def gather_nd(self, X, Y, *, training=False):
        raise NotImplementedError
    def call(self, X, *, training=False):
        if isinstance(X, tuple):
            if len(X) != 2:
                raise ValueError
            X, Y = X
            if not tf.is_tensor(X):
                X = tf.convert_to_tensor(X)
            if not tf.is_tensor(Y):
                Y = tf.convert_to_tensor(Y)
            if not X.dtype.is_integer or not Y.dtype.is_integer:
                raise ValueError
            X, Y = (tf.cast(_, 'int64') for _ in (X, Y))
            return self.gather_nd(X, Y, training=training)
        else:
            if not tf.is_tensor(X):
                X = tf.convert_to_tensor(X)
            if not X.dtype.is_integer:
                raise ValueError
            X = tf.cast(X, 'int64')
            Y = tf.cast(self.target.index, 'int64') if self.target is not None else None
            return self.gather(X, Y, training=training)
    def typed_call(self, /, source=None, target=None, *, indices=None, training=False):
        ontology = self.ontology
        source = self.source if source is None else ontology.sub_domain(source)
        target = self.target if target is None else ontology.sub_domain(target)
        default_index = tf.range(ontology.domain.size, dtype='int64')
        source_index = tf.cast(source.index, 'int64') if source is not None else default_index
        target_index = tf.cast(target.index, 'int64') if target is not None else default_index
        source = source if source is not None else ontology.domain
        target = target if target is not None else ontology.domain
        if indices is None:
            indices = (None, None)
        if isinstance(indices, tuple):
            X, Y = (
                tf.gather(I, _) if _ is not None else None 
                for _, I in zip(indices, (source_index, target_index))
            )
            if X is None:
                X = source_index
            method = 'gather'
        else:
            X, Y = (
                tf.gather(I, _) for _, I in zip(
                    tf.unstack(indices, axis=-1, num=2), 
                    (source_index, target_index)
                )
            )
            if not X.dtype.is_integer:
                raise TypeError
            method = 'gather_nd'
        return Relation(
            (
                self.gather(X, Y, training=training) 
                if method == 'gather' else
                tf.SparseTensor(
                    values=self.gather_nd(X, Y, training=training),
                    indices=tf.cast(indices, 'int64'), 
                    dense_shape=tf.cast([source.size, target.size], 'int64')
                )
            ),
            source, target
        )
    def dataset(
        self, /, relation, *, split=None, source_search=None, target_search=None, target_space=None, 
        dual=False, merge_method='batch', unstack=True, seed=None, batch_size=32, drop_remainder=False
    ):
        if isinstance(self, (Ontology, Ontology.Proxy)):
            ontology = self
        elif isinstance(self, (RelationModel, RelationModel.Proxy)):
            ontology = self.ontology
        else:
            raise TypeError
        return ontology.relation_dataset(
            relation, split=split, source_search=source_search, target_search=target_search, 
            target_space=target_space, merge_method=merge_method, dual=dual, 
            unstack=unstack, seed=seed, batch_size=batch_size, drop_remainder=drop_remainder
        )

class FeatureCompositionModel(RelationModel):
    _nest_methods = LogicModel._nest_methods | dict(
        _gather_cache=LogicModel._nest_methods['call'] | dict(fuzzy_input=False),
        _gather_nd_cache=LogicModel._nest_methods['call'] | dict(fuzzy_input=False),
        gather=dict(compile=False),
        gather_nd=dict(compile=False),
        feature=dict(compile=False),
        feature_nd=dict(compile=False),
        call=dict(compile=False),
        typed_call=dict(compile=False)
    )
    _method_register = {
        'dot': fuzzy_dot,
        'inclusion': fuzzy_inclusion,
        'double_inclusion': fuzzy_double_inclusion,
        'symmetric_inclusion': fuzzy_symmetric_inclusion,
        'intersection': fuzzy_intersection,
        'union': fuzzy_union,
        'link': fuzzy_link,
        'cover': fuzzy_cover,
        'jaccard': fuzzy_jaccard,
        'jaccard_inclusion': fuzzy_jaccard_inclusion,
        'overlap': fuzzy_overlap,
        'dice': fuzzy_dice
    }
    _density_normalize_default = NORMALIZATION(
        adapt=1., discretize_ratio=0.1, kernel='linear', bandwidth=0.33, 
        autoinit=True, meta='density_normalization'
    )
    def __init__(
        self, 
        *args, 
        method: Union[None, str] = 'inclusion', 
        normalize: Union[None, _density_normalize_default, NORMALIZATION(autoinit=True)] = None, 
        operation_batch_size: Union[None, TENSOR | SCALAR | INT32] = 8,
        composition_batch_size: Union[None, TENSOR | SCALAR | INT32] = None,
        processes: Union[None, ..., int] = ncpu, 
        **kwargs
    ):
        if method not in type(self)._method_register:
            raise NotImplementedError
        super().__init__(*args, **kwargs)
        self.method = method
        self.normalize = normalize
        self.operation_batch_size = operation_batch_size
        self.composition_batch_size = composition_batch_size
        self.processes = processes
    def feature(self, X, Y=None, *, training=False):
        if not tf.is_tensor(X):
            X = tf.convert_to_tensor(X)
        if not X.dtype.is_integer:
            raise ValueError
        if Y is not None:
            if not tf.is_tensor(Y):
                Y = tf.convert_to_tensor(Y)
            if not Y.dtype.is_integer:
                raise ValueError
        X = tf.cast(X, 'int64')
        Y = (
            tf.cast(Y, 'int64') if Y is not None
            else tf.cast(self.target.index, 'int64') if self.target is not None 
            else None
        )
        return Nest.super(FeatureCompositionModel, self).gather(X, Y, training=training)
    def feature_nd(self, X, Y, *, training=False):
        if not tf.is_tensor(X):
            X = tf.convert_to_tensor(X)
        if not tf.is_tensor(Y):
            Y = tf.convert_to_tensor(Y)
        if not X.dtype.is_integer or not Y.dtype.is_integer:
            raise ValueError
        X, Y = (tf.cast(_, 'int64') for _ in (X, Y))
        return Nest.super(FeatureCompositionModel, self).gather_nd(X, Y, training=training)
    def gather(self, X, Y, *, training=False):
        f_1, f_2, shape, normalize = self._gather_cache(X, Y, training=training)
        with self.logic_scope:
            return tf.reshape(Nest.type(self)._method_register[self.method](
                f_1, f_2, 
                normalize=normalize, 
                batch_size=self.composition_batch_size, 
                batch_processes=self.processes * 2
            ).values, shape)
    def _gather_cache(self, X, Y=None, *, training=False):
        if Y is None:
            Y = (
                self.target.index if self.target is not None 
                else tf.range(self.ontology.domain.size)
            )
        indices = tf.reverse(tf.reshape(tf.stack(tf.meshgrid(Y, X), axis=-1), [-1, 2]), [1])
        f_1, f_2, normalize = self._gather_nd_cache(*tf.unstack(indices, axis=-1, num=2), training=training)
        return f_1, f_2, tf.concat([tf.shape(X), tf.shape(Y), [-1]], 0), normalize
    def gather_nd(self, X, Y, *, training=False):
        f_1, f_2, normalize = self._gather_nd_cache(X, Y, training=training)
        with self.logic_scope:
            return Nest.type(self)._method_register[self.method](
                f_1, f_2, 
                normalize=normalize, 
                batch_size=self.composition_batch_size, 
                batch_processes=self.processes * 2
            ).values
    def _gather_nd_cache(self, X, Y, *, training=False):
        indices = tf.stack([X, Y], axis=-1)
        source, idx = tf.unique(tf.reshape(indices, [-1]), out_idx='int64')
        idx = tf.reshape(idx, tf.shape(indices))
        f = Nest.super(FeatureCompositionModel, self).gather(source, training=training)
        I_1, I_2 = tf.unstack(idx, axis=-1, num=2)
        f_1, f_2 = tf.gather(f, I_1), tf.gather(f, I_2)
        normalize = self.normalize
        if self.method in ('double_inclusion', 'symmetric_inclusion') and normalize is not None:
            normalize = normalize(f)
            normalize = normalize.gather(I_1), normalize.gather(I_2)
        return f_1, f_2, normalize

class SimilarityModel(RelationModel):
    pass

class FeatureSimilarityModel(SimilarityModel, FeatureCompositionModel):
    _method_register = {
        'double_inclusion': fuzzy_double_inclusion,
        'intersection': fuzzy_intersection,
        'link': fuzzy_link,
        'jaccard': fuzzy_jaccard,
        'overlap': fuzzy_overlap,
        'dice': fuzzy_dice
    }

class SubsumptionModel(RelationModel):
    pass

class FeatureSubsumptionModel(SubsumptionModel, FeatureCompositionModel):
    _method_register = {
        'inclusion': fuzzy_inclusion,
        'jaccard_inclusion': fuzzy_jaccard_inclusion
    }
