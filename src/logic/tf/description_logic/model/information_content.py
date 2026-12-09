
import tensorflow as tf, numpy as np, pandas as pd
import spacy

from typing import Union
from collections.abc import Sequence as _Sequence

from .relation import RelationModel
from ..ontology import Ontology, Relation, VProperty, Sequence
from ...tnorm import AdditiveTNormTensor
from ...model import ADDITIVE_TNORM
from ...config import ncpu
from ...util import mp_numpymap

from .util import _get_edges, _compute_entity_similarity_cross, _compute_entity_similarity_nd

class InformationContent(RelationModel):
    #TODO: Implement a `lazy` option for large ontologies
    _nest_methods = RelationModel._nest_methods | dict(
        gather=dict(compile=False),
        gather_nd=dict(compile=False),
    )
    def __init__(
        self, 
        /, 
        ontology: Ontology,
        *,
        feature: Union[str, list[str, ...]] = 'has_label',
        hierarchy: Union[str, list[str, ...]] = 'has_subclass',
        concept: Union[None, Sequence, pd.Index, np.ndarray, _Sequence] = None, 
        vocabulary: Union[None, Sequence, pd.Index, np.ndarray, _Sequence] = None, 
        normalize: bool = False,
        generator: AdditiveTNormTensor = 'product', 
        method: frozenset({'resnik', 'jiang-conrath', 'lin'}) = 'resnik',
        similarity_aggregate: frozenset({'min-max', 'mean-max', 'mean', 'max', 'min'}) = 'min-max',
        processes: int = ncpu,
        **kwargs
    ):
        feature = [feature] if isinstance(feature, str) else list(feature)
        hierarchy = [hierarchy] if isinstance(hierarchy, str) else list(hierarchy)
        concept = ontology.sub_domain(concept) if concept is not None else None
        vocabulary = ontology.sub_domain(vocabulary) if vocabulary is not None else None
        if not all(
            isinstance(key, str) and key in ontology.e and isinstance(ontology.e[key], Relation)
            for key in feature + hierarchy
        ):
            raise KeyError
        lexicon_ontology = Ontology(domain=ontology.domain, v={}, e={key: ontology.e[key] for key in feature})
        hierarchy_ontology = Ontology(domain=ontology.domain, v={}, e={key: ontology.e[key] for key in hierarchy})
        ontology = Ontology(domain=ontology.domain, v={}, e={key: ontology.e[key] for key in feature + hierarchy})
        super().__init__(ontology, **kwargs)
        self.feature = feature
        self.hierarhcy = hierarchy
        self.concept = concept
        self.vocabulary = vocabulary
        self.normalize = normalize
        self.generator = generator
        self.method = method
        self.similarity_aggregate = similarity_aggregate
        self.processes = processes
        self.corpus = corpus = tf.concat([_get_edges(lexicon_ontology.e[key].filter(source=concept, target=vocabulary)) for key in feature], 0)
        corpus_pandas = pd.DataFrame(ontology.domain.values.to_numpy()[corpus.numpy()], columns=['class', 'word'])
        hierarchy = hierarchy_ontology.py().recursive_neighborhood(
            source=concept.values if concept is not None else None, 
            max_depth=None, processes=processes, chunksize=100
        )
        if concept is not None:
            hierarchy = hierarchy[hierarchy.index.get_level_values('target').map(set(concept.values).__contains__)]
        sub_classes = hierarchy.groupby('source').apply(lambda _: set(_.index.get_level_values('target').tolist())).to_dict()
        super_classes = hierarchy.groupby('target').apply(lambda _: set(_.index.get_level_values('source').tolist())).to_dict()
        corpus_pandas['super_class'] = corpus_pandas['class'].map(super_classes.__getitem__)
        corpus_ = corpus_pandas.explode('super_class')[['word', 'super_class']]
        corpus_['size'] = corpus_['word'].apply(corpus_.groupby('word').size().to_dict().__getitem__)
        senses = corpus_.groupby('word')['super_class'].apply(set).to_dict()
        N = len(corpus_pandas)
        if normalize:
            freq = corpus_.groupby('super_class')['size'].apply(lambda _: (_ ** (-1.)).sum())
            freq /= freq.max()
        else:
            freq = corpus_.groupby('super_class').size() / N
        ic = pd.Series(generator.g(tf.constant(freq.values, dtype=generator.dtype)), index=freq.index)
        self.freq = VProperty.from_py(freq.reindex(ontology.domain.values).fillna(0.), ontology.domain, dtype='float32')
        self.ic = VProperty.from_py(ic.reindex(ontology.domain.values).fillna(float(generator.bound.numpy())), ontology.domain, dtype='float32')
        self.super_classes = tf.ragged.constant(
            pd.Series(super_classes).reindex(ontology.domain.values)
            .fillna('').map(lambda _: list(map(ontology.domain.index_mapping.__getitem__, _))).values
        )
        self.senses = tf.ragged.constant(
            pd.Series(senses).reindex(ontology.domain.values)
            .fillna('').map(lambda _: list(map(ontology.domain.index_mapping.__getitem__, _))).values
        )
        self.concept_indices = concept_indices = (
            tf.cast(concept.index, 'int32') if concept is not None and concept.index is not None 
            else tf.constant(np.unique(corpus[:, 0].numpy()), dtype='int32')
        )
        _concept_index = dict(map(reversed, enumerate(concept_indices.numpy())))
        self.concept_index = tf.constant([_concept_index.get(i, -1) for i in range(len(ontology.domain.values))], dtype='int32')
        dim = len(concept_indices)
        I = tf.constant(np.stack(np.triu_indices(dim), axis=-1), dtype='int32')
        X = tf.gather(concept_indices, I)
        self.concept_similarity_matrix = tf.scatter_nd(
            I,
            type(self)._compute_concept_similarity(X, self.ic.values, self.super_classes, self.method, self.processes), 
            [dim, dim]
        )
        self.concept_similarity_matrix = tf.maximum(self.concept_similarity_matrix, tf.transpose(self.concept_similarity_matrix))
        self.vocabulary_indices = vocabulary_indices = (
            tf.cast(vocabulary.index, 'int32') if vocabulary is not None and vocabulary.index is not None 
            else tf.constant(np.unique(corpus[:, 1].numpy()), dtype='int32')
        )
        _vocabulary_index = dict(map(reversed, enumerate(vocabulary_indices.numpy())))
        self.vocabulary_index = tf.constant([_vocabulary_index.get(i, -1) for i in range(len(ontology.domain.values))], dtype='int32')
        dim = len(vocabulary_indices)
        I = tf.constant(np.stack(np.triu_indices(dim), axis=-1), dtype='int32')
        X = tf.gather(vocabulary_indices, I)
        self.vocabulary_similarity_matrix = tf.scatter_nd(
            I,
            type(self)._compute_word_similarity(X, self.senses, self.concept_similarity_matrix, self.concept_index, self.processes), 
            [dim, dim]
        )
        self.vocabulary_similarity_matrix = tf.maximum(self.vocabulary_similarity_matrix, tf.transpose(self.vocabulary_similarity_matrix))
        entity_feature = pd.DataFrame(
            tf.concat([_get_edges(lexicon_ontology.e[key].filter(source=None, target=vocabulary)) for key in feature], 0).numpy(), 
            columns=['class', 'word']
        )
        self.feature_register = tf.ragged.constant(
            entity_feature.groupby('class')['word'].apply(set).reindex(np.arange(len(ontology.domain.values))).fillna('').apply(list),
            dtype='int32'
        )
    @staticmethod
    def _compute_super_ic(item, ic, super_classes):
        x, y = item
        super_xy = list(super_classes[x] & super_classes[y])
        return ic[super_xy].max() if super_xy else 0.
    @classmethod
    def _compute_concept_similarity(cls, X, ic, super_classes, method, processes):
        X, ic = X.numpy(), ic.numpy().astype('float32')
        Z = np.unique(X.flatten())
        super_classes = dict(zip(Z, map(set, tf.gather(super_classes, Z).numpy())))
        super_ic = mp_numpymap(
            cls._compute_super_ic, X, const_args=(ic, super_classes), dtype='float32',
            processes=processes, chunksize=300
        )
        if method == 'resnik':
            return np.tanh(super_ic / 5.)
        if method == 'jiang-conrath':
            return 1. / (ic[X[:, 0]] + ic[X[:, 1]] - 2. * super_ic)
        if method == 'lin':
            return 2. * super_ic / (ic[X[:, 0]] + ic[X[:, 1]])
        raise NotImplementedError
    @staticmethod
    def _compute_word_similarity_worker(item, senses, concept_similarity_matrix, concept_index):
        x, y = item
        x_senses, y_senses = senses[x], senses[y]
        if len(x_senses) and len(y_senses):
            product = np.stack(np.meshgrid(concept_index[x_senses], concept_index[y_senses], indexing='ij'), axis=-1).reshape(-1, 2)
            return concept_similarity_matrix[product[:, 0], product[:, 1]].max()
        return 0.
    @classmethod
    def _compute_word_similarity(cls, X, senses, concept_similarity_matrix, concept_index, processes):
        X = X.numpy()
        concept_similarity_matrix, concept_index = concept_similarity_matrix.numpy().astype('float32'), concept_index.numpy()
        Z = np.unique(X.flatten())
        senses = dict(zip(Z, map(list, tf.gather(senses, Z).numpy())))
        return mp_numpymap(
            cls._compute_word_similarity_worker, X, const_args=(senses, concept_similarity_matrix, concept_index), dtype='float32',
            processes=processes, chunksize=100
        )
    def gather(self, X, Y=None, *, training=False):
        if Y is None:
            Y = (
                self.target.index if self.target is not None 
                else tf.range(self.ontology.domain.size)
            )
        return _compute_entity_similarity_cross(
            X, Y, 
            self.feature_register, self.vocabulary_similarity_matrix, 
            self.vocabulary_index, self.similarity_aggregate
        )
    def gather_nd(self, X, Y, *, training=False):
        return _compute_entity_similarity_nd(
            X, Y, 
            self.feature_register, self.vocabulary_similarity_matrix, 
            self.vocabulary_index, self.similarity_aggregate
        )




