
import tensorflow as tf
from typing import Union

from ...model import AdditiveTNormModel
from ...api import fuzzy_dot
from ...model import (
    TENSOR, SCALAR, FLOATING,
    Weight, WEIGHT,
    ADDITIVE_TNORM
)

from .relation import RelationModel
from .neighborhood import NeighborhoodComposition, NeighborhoodSimilarity

class RandomRelation(RelationModel):
    def __init__(
        self, 
        /, 
        *args, 
        generator: ADDITIVE_TNORM(type='linear', autoinit=True) = ..., 
        trainable: bool = False, 
        **kwargs
    ):
        super().__init__(*args, trainable=trainable, **kwargs)
        self.generator = generator
    def gather(self, X, Y=None, *, training=False):
        generator = self.generator
        bound = generator.bound
        shape = (
            tf.shape(Y) if Y is not None
            else [self.target.size] if self.target is not None 
            else [self.ontology.domain.size]
        )
        with tf.control_dependencies([
            tf.Assert(tf.math.is_finite(bound), ('',))
        ]):
            return generator.ginv(
                 tf.stop_gradient(tf.random.uniform(
                    tf.concat([tf.shape(X, out_type='int32'), tf.cast(shape, 'int32')], 0),
                    dtype=self.variable_dtype
                ))
            *   bound
            )
    def gather_nd(self, X, Y, *, training=False):
        generator = self.generator
        bound = generator.bound
        shape = tf.shape(X)
        with tf.control_dependencies([
            tf.Assert(tf.math.is_finite(bound), ('',)),
            tf.Assert(tf.rank(Y) == tf.rank(X), ('',)),
            tf.Assert(tf.reduce_all(tf.shape(Y) == shape), ('',))
        ]):
            return generator.ginv(
                tf.stop_gradient(tf.random.uniform(shape, dtype=self.variable_dtype))
            *   bound
            )

class ConstantRelation(RelationModel):
    def __init__(
        self, 
        /, 
        *args, 
        value: Union[TENSOR | SCALAR | FLOATING, WEIGHT(shape=(), autoinit=True)] = 1., 
        trainable: bool = False, 
        **kwargs
    ):
        super().__init__(*args, trainable=trainable, **kwargs)
        self.value = value
    def gather(self, X, Y=None, *, training=False):
        shape = (
            tf.shape(Y) if Y is not None
            else [self.target.size] if self.target is not None 
            else [self.ontology.domain.size]
        )
        return tf.fill(
            tf.concat([tf.shape(X, out_type='int32'), tf.cast(shape, 'int32')], 0),
            tf.cast(self.value, self.variable_dtype)
        )
    def gather_nd(self, X, Y, *, training=False):
        shape = tf.shape(X)
        with tf.control_dependencies([
            tf.Assert(tf.rank(Y) == tf.rank(X), ('',)),
            tf.Assert(tf.reduce_all(tf.shape(Y) == shape), ('',))
        ]):
            return tf.fill(shape, tf.cast(self.value, self.variable_dtype))

class HammingSimilarity(NeighborhoodComposition):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, method=None, **kwargs)
    def _composition_method(f, g, **kwargs):
        return ~fuzzy_dot(f, g, operation='^', estimation='any', **kwargs)
    _method_register = {None: _composition_method}
    _composition_method = staticmethod(_composition_method)



