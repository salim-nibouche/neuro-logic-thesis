
import tensorflow as tf, numpy as np, pandas as pd, inspect
from typing import Union

from ...model import (
    _register_nest_alias, _cast_argument,
    TENSOR, SPARSE, SCALAR, SEQUENCE, MATRIX, FLOATING,
    Weight, WEIGHT, SparseWeight, SPARSE_WEIGHT,
    ActivationBase, ACTIVATION
)
from ...operation import safe_multiply
from ...fuzzy import SparseFuzzyTensor
from ...util import partial, sparse_minimum, sparse_maximum

from ..ontology import Ontology, EProperty as _EProperty, Relation, Loss, LOSS

from .ontology import OntologyNamespace, ONTOLOGY_NAMESPACE

class EPropertyBase(OntologyNamespace):
    _nest_methods = OntologyNamespace._nest_methods | dict(typed_tensor=dict(compile=False))
    @classmethod
    def _tensor_from_state(cls, state, cache):
        values = super()._tensor_from_state(state, cache)
        ontology = state['_dict']['ontology']
        with tf.control_dependencies([tf.Assert(
            (tf.rank(values) == 2) 
        &   tf.reduce_all(tf.shape(values, out_type='int64') == ontology.domain.size), 
        ('',))]):
            return tf.identity(values)
    @property
    def typed_tensor(self):
        return _EProperty(
            self.tensor, 
            self.ontology.domain, self.ontology.domain, 
            validate=False
        )

class DistanceBase(EPropertyBase):
    @property
    def typed_tensor(self):
        return _EProperty(
            self.tensor, 
            self.ontology.domain, self.ontology.domain, 
            domain=LOSS, validate=False
        )

class E_PROPERTY(ONTOLOGY_NAMESPACE):
    __meta_base__ = EPropertyBase
    def __init__(self, *args, meta=None, **kwargs):
        if 'ontology' not in kwargs and args and isinstance(args[0], Ontology):
            args, kwargs = args[1:], dict(ontology=args[0], **kwargs)
        if meta is None:
            if 'values' in kwargs:
                meta = Distance
            elif len(args) == 1:
                meta = Distance
                args, kwargs = (), dict(values=args[0], **kwargs)
        super(E_PROPERTY, self).__init__(*args, meta=meta, **kwargs)
    @classmethod
    def cast(cls, obj):
        try:
            values = _cast_argument(None, obj, EPropertyLayer._state_annotations['values'])
        except AssertionError:
            return super(E_PROPERTY, cls).cast(obj)
        else:
            return E_PROPERTY(values=values, meta=EPropertyLayer)

class DISTANCE(E_PROPERTY):
    __meta_base__ = DistanceBase
    def __init__(self, *args, meta=None, **kwargs):
        if 'ontology' not in kwargs and args and isinstance(args[0], Ontology):
            args, kwargs = args[1:], dict(ontology=args[0], **kwargs)
        if meta is None:
            if 'values' not in kwargs and args:
                args, kwargs = args[1:], dict(values=args[0], **kwargs)
            if any(_ in kwargs for _ in ('activations', 'alpha', 'beta', 'gamma', 'bias')):
                meta = DistanceCombine
            else:
                meta = Distance
        super(E_PROPERTY, self).__init__(*args, meta=meta, **kwargs)
    @classmethod
    def cast(cls, obj):
        try:
            values = _cast_argument(None, obj, Distance._state_annotations['values'])
        except AssertionError:
            return super(E_PROPERTY, cls).cast(obj)
        else:
            return DISTANCE(values=values, meta=Distance)

class EPropertyLayer(EPropertyBase):
    _values_default = dict(autoinit=True, initializer='zeros', activation='exp', constraint=('min_max', 5.))
    values: Union[str, pd.Series, _EProperty, SPARSE | MATRIX | FLOATING, SPARSE_WEIGHT(**_values_default)]
    def build(self, /, input_shape=None):
        ontology = self.ontology
        size = ontology.domain.size
        values = self.values
        if isinstance(values, str):
            self.values = values = ontology.e[values]
        if isinstance(values, pd.Series):
            self.values = tf.sparse.reorder(tf.SparseTensor(
                indices=tf.constant(
                    np.stack([
                        ontology.domain.value_to_index(values.index.get_level_values(_)) 
                        for _ in ('source', 'target')
                    ], axis=-1), 
                    dtype='int64'
                ),
                values=tf.constant(values.values, dtype=dtype),
                dense_shape=tf.cast([ontology.domain.size] * 2, 'int64')
            ))
        else:
            assertions = []
            if isinstance(values, _EProperty):
                assertions.append(tf.reduce_all(values.context.values[:, 0] == ontology.domain.id))
                values = values.values
                if isinstance(values, SparseFuzzyTensor):
                    values = values.values
                if not isinstance(values, tf.SparseTensor):
                    raise TypeError
            assertions.append(
                (tf.rank(values.dense_shape) == 1) 
            &   (tf.size(values.dense_shape) == 2) 
            &   tf.reduce_all(values.dense_shape == size)
            )
            with tf.control_dependencies([tf.Assert(_, ('',)) for _ in assertions]):
                if isinstance(values, tf.SparseTensor):
                    self.values = tf.identity(values)
                elif not values._built:
                    self.values.dense_shape = tf.identity(values.dense_shape)
        super().build(input_shape)
    def constructor(self):
        return self.values

class Distance(EPropertyLayer, DistanceBase):
    def build(self, /, input_shape=None):
        if isinstance(self.values, _EProperty) and not(
            isinstance(self.values.domain, Loss) 
        and isinstance(self.values.values, tf.SparseTensor)
        ):
            raise TypeError
        super().build(input_shape)

class DistanceCombine(DistanceBase):
    _alpha_default = dict(autoinit=True, initializer='zeros', activation='exp', constraint=('min_max', 5.))
    _beta_default = dict(autoinit=True, initializer='zeros', activation='sigmoid', constraint=('min_max', 5.))
    values: tuple[Union[str, E_PROPERTY(autoinit=True)], ...] = inspect._void
    activations: tuple[Union[None, ACTIVATION(autoinit=True)], ...] = inspect._void
    alpha: Union[None, pd.Series, TENSOR | FLOATING | SEQUENCE, WEIGHT(**_alpha_default)] = None
    beta: Union[None, pd.Series, TENSOR | FLOATING | SEQUENCE, WEIGHT(**_beta_default)] = None
    gamma: Union[None, pd.Series, WEIGHT(**_alpha_default), TENSOR | FLOATING | SEQUENCE] = None
    bias: Union[None, DISTANCE(autoinit=True)] = None
    aggregation: frozenset(('sum', 'min', 'max')) = 'sum'
    def build(self, /, input_shape=None):
        ontology = self.ontology
        if getattr(self, 'values', inspect._void) is inspect._void:
            self.values = tuple(ontology.e)
        size = len(self.values)
        if not size:
            raise ValueError
        if getattr(self, 'activations', inspect._void) is inspect._void:
            self.activations = (None,) * size
        if len(self.activations) != size:
            raise ValueError
        for attr in ('alpha', 'beta', 'gamma'):
            weight = getattr(self, attr)
            if weight is None:
                continue
            if isinstance(weight, pd.Series):
                if not (all(isinstance(_, str) for _ in self.values) and sorted(weight.index) == sorted(self.values)):
                    raise ValueError
                weight = tf.constant(weight.loc[list(self.values)].values, dtype=self.variable_dtype)
            if isinstance(weight, Weight):
                if not weight.shape:
                    weight.shape = (size,)
                elif weight.shape != (size,):
                    raise ValueError
            else:
                with tf.control_dependencies([tf.Assert(tf.size(weight) == size, ('',))]):
                    setattr(self, attr, tf.cast(weight, self.variable_dtype))
        concepts = [ontology.e[_] for _ in self.values if isinstance(_, str)]
        relations = [_ for _ in concepts if isinstance(_, Relation)]
        assertions = [
            tf.reduce_all([r.values.default_value == 0. for r in relations]),
            tf.reduce_all([
                tf.reduce_all(c.context.values[:, 0] == ontology.domain.id) 
            &   (c.context.rank == 2) 
                for c in concepts
            ])
        ]
        def _as_sparse(c):
            c = c.values
            if isinstance(c, SparseFuzzyTensor):
                c = c.values
            if not isinstance(c, tf.SparseTensor):
                raise TypeError
            return tf.identity(c)
        with tf.control_dependencies([tf.Assert(_, ('',)) for _ in assertions]):
            self.values = tuple(Distance(ontology=ontology, values=_as_sparse(ontology.e[_])) if isinstance(_, str) else _ for _ in self.values)
        super().build(input_shape)
    def constructor(self):
        def _f(activation, alpha, beta, gamma, dist):
            if activation is not None:
                dist = activation(dist)
            if beta is not None:
                dist = dist + (activation(beta) if activation is not None else beta)
            if gamma is not None:
                dist = dist + gamma
            if alpha is not None:
                dist = safe_multiply(dist, alpha)
            return dist
        size = len(self.values)
        weights = [
            (None,) * size if getattr(self, attr) is None 
            else tf.unstack(getattr(self, attr), num=size)
            for attr in ('alpha', 'beta', 'gamma')
        ]
        distances = [
            tf.sparse.map_values(partial(_f, *item), _) 
            for *item, _ in zip(self.activations, *weights, self.values, strict=True)
        ]
        if self.aggregation == 'sum':
            dist = distances[0]
            for i in range(1, len(distances)):
                dist = tf.sparse.add(dist, distances[i])
        elif self.aggregation == 'min':
            dist = distances[0]
            _inf = tf.constant(float('inf'), dtype=dist.dtype)
            for i in range(1, len(distances)):
                dist = sparse_minimum(dist, distances[i], default=_inf)
        elif self.aggregation == 'max':
            dist = distances[0]
            _inf = tf.constant(0., dtype=dist.dtype)
            for i in range(1, len(distances)):
                dist = sparse_maximum(dist, distances[i], default=_0)
        else:
            raise ValueError
        if self.bias is not None:
            dist = tf.sparse.add(dist, self.bias)
        return dist

