
import tensorflow as tf, numpy as np, pandas as pd, inspect
from typing import Union
from collections.abc import Sequence as _Sequence

from ...tnorm import TNormTensor, AdditiveTNormTensor, as_tnorm_tensor
from ...normalization import as_normalization_tensor
from ...estimation import as_estimation_tensor
from ...config import ncpu
from ...model import (
    _register_nest_alias, _cast_argument,
    TENSOR, SPARSE, SCALAR, SEQUENCE, MATRIX, FLOATING, INTEGER, INT32,
    Weight, WEIGHT, SparseWeight, SPARSE_WEIGHT,
    ActivationBase, Activation, ActivationLayer, ACTIVATION,
    TNORM, ADDITIVE_TNORM, RESTRICTION, ESTIMATION,
    NormalizationModel, NORMALIZATION
)

from ..ontology import Relation, Class, VProperty, EProperty, Ontology, Domain, Sequence, LOSS
from ..dijkstra import dijkstra_distance

from .relation import RelationModel, FeatureCompositionModel, FeatureSubsumptionModel, FeatureSimilarityModel
from .distance import EPropertyLayer, Distance, DistanceCombine, E_PROPERTY, DISTANCE

class Neighborhood(RelationModel):
    _alpha_annotation = DistanceCombine._state_annotations['alpha']
    _beta_annotation = DistanceCombine._state_annotations['beta']
    _gamma_annotation = DistanceCombine._state_annotations['gamma']
    _generator_default = dict(type='aczel-alsina', u=-np.log(1.5), scale=np.log(2)**(-2/3), tensorinit=True)
    def __init__(
        self,
        /, 
        ontology: Ontology, 
        e: Union[
            None, 
            tuple[Union[str, Relation], ...], 
            dict[str, Union[str, Relation]]
        ] = None, 
        *, 
        alpha: _alpha_annotation = None, 
        beta: _beta_annotation = None, 
        gamma: _gamma_annotation = None, 
        bias: Union[None, DISTANCE(autoinit=True)] = None, 
        combine_aggregation: frozenset(('min', 'max', 'sum')) = 'min',
        dim: Union[None, int] = None, 
        generator: ADDITIVE_TNORM(autoinit=True) = _generator_default, 
        target: Union[None, Sequence, pd.Index, np.ndarray, _Sequence] = None, 
        depth: Union[None, TENSOR | SCALAR | FLOATING, TENSOR | SCALAR | INTEGER] = None, 
        max_dist: Union[None, TENSOR | SCALAR | FLOATING, TENSOR | SCALAR | INTEGER] = None,
        operation_batch_size: Union[None, TENSOR | SCALAR | INT32] = 8,
        processes: Union[None, ..., int] = ncpu, 
        estimation: ESTIMATION(autoinit=True) = inspect._void,
        universal_estimation: ESTIMATION(autoinit=True) = inspect._void,
        existential_estimation : ESTIMATION(autoinit=True) = inspect._void,
        tnorm: TNORM(autoinit=True) = dict(tensorinit=True, type='linear'),
        restriction: Union[ADDITIVE_TNORM(autoinit=True), RESTRICTION(autoinit=True)] = dict(
            tensorinit=True, type='product'
        ),
        multiplication: Union[ADDITIVE_TNORM(autoinit=True), RESTRICTION(autoinit=True)] = dict(
            tensorinit=True, type='product'
        ),
        **kwargs
    ): 
        if all(_ is inspect._void for _ in (estimation, universal_estimation, existential_estimation)):
            universal_estimation = dict(
                tensorinit=True, type='choquet', 
                measure='probability', delta='soft_product'
            )
            existential_estimation = dict(
                tensorinit=True, type='sugeno', 
                measure='possibility', diamond='minimum'
            )
        target = ontology.sub_domain(target) if target is not None else None
        if depth is not None and depth.dtype.is_integer:
            depth = tf.cast(depth, depth.dtype.name.replace('int', 'float'))
        if max_dist is not None and max_dist.dtype.is_integer:
            max_dist = tf.cast(max_dist, max_dist.dtype.name.replace('int', 'float'))
        e = (
            [key for key, val in ontology.e.items() if isinstance(val, Relation)]
            if e is None else list(e) if not isinstance(e, dict) else e
        )
        alias = ['_%d' % i for i in range(len(e))]
        if isinstance(e, dict):
            alias = list(e.keys())
            e = [val if val is not ... else key for key, val in e.items()]
        if not all(
            (isinstance(key, str) and key in ontology.e and isinstance(ontology.e[key], Relation)) 
            or isinstance(key, Relation) for key in e
        ):
            raise KeyError([
                key if isinstance(key, str) else type(key) for key in e if not(
                    (isinstance(key, str) and key in ontology.e and isinstance(ontology.e[key], Relation)) 
                    or isinstance(key, Relation) 
                )
            ])
        ontology = Ontology(domain=ontology.domain, v={}, e={
            key: ontology.e[_] if isinstance(_, str) else _ for key, _ in zip(alias, e)
        })
        activation = ACTIVATION(method='g', kwargs=dict(tnorm=generator), tensorinit=isinstance(generator, TNormTensor)).instanciate()
        distance = DistanceCombine(
            ontology=ontology, activations=[activation] * len(e), 
            alpha=alpha, beta=beta, gamma=gamma, bias=bias, aggregation=combine_aggregation
        )
        kernel = Weight(
            shape=[(target.size if target is not None else ontology.domain.size).numpy(), dim], 
            initializer='glorot_uniform'
        ) if dim is not None else None
        super().__init__(
            ontology=ontology, target=target, tnorm=tnorm, restriction=restriction, multiplication=multiplication,
            universal_estimation=universal_estimation, existential_estimation=existential_estimation, 
            estimation=estimation, **kwargs
        )
        cache = locals()
        for attr in ['distance', 'generator', 'kernel', 'depth', 'max_dist', 'operation_batch_size', 'processes']:
            setattr(self, attr, cache[attr])
    def gather(self, X, Y=None, *, training=False):
        o, generator, edge_dist = (
            getattr(self, _) for _ in ('ontology', 'generator', 'distance')
        )
        source, idx = tf.unique(tf.reshape(X, [-1]), out_idx='int64')
        idx = tf.reshape(idx, tf.shape(X))
        target = (
            tf.cast(Y, 'int64') if Y is not None
            else tf.cast(self.target.index, 'int64') if self.target is not None
            else None
        )
        max_dist = (
            tf.math.minimum(self.max_dist, generator.bound) 
            if self.max_dist is not None else generator.bound
        )
        d = dijkstra_distance(
            edge_dist, source=source, target=target,
            max_dist=max_dist, depth=self.depth, dense=True,
            processes=self.processes, batch_size=self.operation_batch_size
        )
        n = generator.ginv(d)
        return tf.gather(n, idx)
    def gather_nd(self, X, Y, *, training=False):
        o, generator, edge_dist = (
            getattr(self, _) for _ in ('ontology', 'generator', 'distance')
        )
        source, idx = tf.unique(tf.reshape(X, [-1]), out_idx='int64')
        idx = tf.reshape(idx, tf.shape(X))
        target, idx_ = tf.unique(tf.reshape(Y, [-1]), out_idx='int64')
        idx_ = tf.reshape(idx_, tf.shape(Y))
        max_dist = (
            tf.math.minimum(self.max_dist, generator.bound) 
            if self.max_dist is not None else generator.bound
        )
        d = dijkstra_distance(
            edge_dist, source=source, target=target,
            max_dist=max_dist, depth=self.depth,
            processes=self.processes, batch_size=self.operation_batch_size
        )
        n = generator.ginv(d)
        return tf.gather_nd(n, tf.stack([idx, idx_], axis=-1))
    def as_distance(self, weight):
        if isinstance(weight, Relation):
            return weight.to_distance(tnorm=self.generator)
        return self.generator.g(weight)
    def as_weight(self, distance):
        if isinstance(distance, EProperty):
            return distance.to_relation(tnorm=self.generator)
        return self.generator.ginv(distance)
    @property
    def edge_dist(self):
        return self.distance.typed_tensor
    @property
    def adj(self):
        return self.distance.typed_tensor.to_relation(tnorm=self.generator.tensor)

class NeighborhoodComposition(FeatureCompositionModel, Neighborhood):
    pass

class NeighborhoodSubsumption(FeatureSubsumptionModel, NeighborhoodComposition):
    pass

class NeighborhoodSimilarity(FeatureSimilarityModel, NeighborhoodComposition):
    def compute_layer_regularization(self, /, *, universality=None, regularity=None, convexity=None): #TODO: make more general and avaiable for subsumption 
        loss = []
        if universality is not None:
            num = 30
            tnorm = as_tnorm_tensor('product', dtype='float32')
            a = tf.range(num, dtype='float32') / float(num)
            a, b = tf.expand_dims(a, 0), tf.expand_dims(a, 1)
            u = 1. - tf.reduce_min(tnorm.residuum(tf.minimum(a, b), self.universal_estimation.tensor.bbot(a, b)).values)
            loss.append(u * universality)
        if regularity is not None:
            loss.append(tf.reduce_sum([_.regularity_regularization() for _ in (
                self.generator.tensor,
                self.tnorm.tensor, self.aggregation.tensor, 
                self.universal_estimation.tensor.bbot,
            )]) * regularity)
        if convexity is not None:
            loss.append(tf.reduce_sum([_.convexity_regularization() for _ in (
                self.universal_estimation.tensor.bbot,
            )]) * convexity)
        if not loss:
            return
        if len(loss) == 1:
            return loss[0]
        return loss
