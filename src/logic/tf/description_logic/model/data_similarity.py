
import tensorflow as tf, numpy as np, pandas as pd
import spacy

from Levenshtein import distance as levenshtein
from typing import Union
from collections.abc import Sequence as _Sequence

from .relation import RelationModel
from ..ontology import Ontology, Relation, VProperty, Sequence
from .util import _get_edges, _compute_entity_similarity_cross
from ...config import ncpu
from ...util import nlp, mp_numpymap

def _star_levenshtein(item):
    return levenshtein(*item)

def _levenshtein_similarity_matrix(data, processes, chunksize=1000, verbose=0):
    dim = len(data)
    I = np.stack(np.triu_indices(dim), axis=-1).astype('int32')
    dist = np.zeros((dim, dim), dtype='float32')
    dist[I[:, 0], I[:, 1]] = mp_numpymap(
        _star_levenshtein, data.values[I], dtype='float32', 
        processes=processes, chunksize=chunksize, verbose=verbose
    )
    dist = tf.constant(np.maximum(dist, dist.T), dtype='float32')
    size = tf.constant(data.str.len().values, dtype='float32')
    return tf.clip_by_value(
        1. - tf.math.divide_no_nan(dist, tf.expand_dims(size, 0) + tf.expand_dims(size, 1)),
        0., 1.
    )

def _spacy_similarity_matrix(data, corpus):
    corpus_nlp = spacy.load(corpus)
    data = np.stack(data.apply(lambda _: corpus_nlp(_).vector).tolist())
    data = tf.constant(data, dtype='float32')
    norm = tf.norm(data, ord=2, axis=1, keepdims=True)
    data = tf.math.divide_no_nan(data, norm)
    return tf.clip_by_value(data @ tf.transpose(data), 0., 1.)

class DataSimilarity(RelationModel):
    #TODO: Implement a `lazy` option for large ontologies
    def __init__(
        self, 
        /, 
        ontology: Ontology,
        *,
        attribute: Union[None, str, list[str, ...]] = 'label',
        attribute_method: Union[None, dict[str, str]] = None,
        feature: Union[None, str, list[str, ...]] = None,
        feature_method: Union[None, dict[str, str]] = None,
        concept: Union[None, Sequence, pd.Index, np.ndarray, _Sequence] = None, 
        token: Union[None, Sequence, pd.Index, np.ndarray, _Sequence] = None, 
        remove_stop: bool = True, 
        remove_punct: bool = True, 
        lower: bool = True,
        lemmatize: bool = False, 
        stemming: bool = False, 
        unidecode: bool = False, 
        max_len: Union[None, int] = None, 
        chars: Union[None, str] = None, 
        fill: str = ' ',
        prefix_separator: str = ':',
        corpus: str = 'en_core_web_md',
        lang: str = 'en',
        processes: int = ncpu,
        **kwargs
    ):
        concept_similarity_matrix = {}
        token_similarity_matrix = {}
        token_register = {}
        token_indices = {}
        concept = ontology.sub_domain(concept) if concept is not None else None
        token = ontology.sub_domain(token) if token is not None else None
        concept_index = (
            tf.constant([concept.index_mapping.get(_, -1) for _ in ontology.domain.values], dtype='int32') 
            if concept is not None else tf.range(len(ontology.domain.values), dtype='int32')
        )
        token_index = (
            tf.constant([token.index_mapping.get(_, -1) for _ in ontology.domain.values], dtype='int32') 
            if token is not None else tf.range(len(ontology.domain.values), dtype='int32')
        )
        if attribute is not None:
            if isinstance(attribute, str):
                attribute = [attribute]
            if attribute_method is None:
                attribute_method = {}
            for attr in attribute:
                method = attribute_method.get(attr)
                if (method in ('spacy_similarity', 'string_levenshtein') 
                or  method.startswith('token_levenshtein') 
                or  method.startswith('token_spacy_similarity')
                ):
                    data = ontology.v[attr].pandas()
                    if data.map(type).unique()[0] is bytes:
                        data = data.map(lambda _: _.decode('utf-8')).fillna('')
                    if concept is not None:
                        data = data.loc[concept.values]
                    data = nlp(
                        data, corpus=corpus, lang=lang,
                        remove_stop=remove_stop, remove_punct=remove_punct,
                        lower=lower, lemmatize=lemmatize, stemming=stemming, unidecode=unidecode,
                        max_len=max_len, chars=chars, fill=fill,
                        tokenizer=None, token_attributes=None, return_nlp=False,
                        chunksize=100, processes=processes, verbose=0
                    )
                    if method == 'spacy_similarity':
                        concept_similarity_matrix[attr] = _spacy_similarity_matrix(data, corpus)
                    elif method == 'string_levenshtein':
                        concept_similarity_matrix[attr] = _levenshtein_similarity_matrix(data, processes, chunksize=1000)
                    elif method.startswith('token_levenshtein') or method.startswith('token_spacy_similarity'):
                        assert method.split(':')[0] in ('token_levenshtein', 'token_spacy_similarity') and method.count(':') <= 1
                        similarity_aggregate = 'min-max' if ':' not in method else method.split(':')[-1]
                        method = method.split(':')[0]
                        data = data.str.split(' ')
                        data_ = data.explode()
                        vocab = data_.unique()
                        if method == 'token_levenshtein':
                            vocab_similarity_matrix = _levenshtein_similarity_matrix(pd.Series(vocab), processes, chunksize=10000)
                        elif method == 'token_spacy_similarity':
                            vocab_similarity_matrix = _spacy_similarity_matrix(pd.Series(vocab), corpus)
                        else:
                            raise NotImplementedError
                        vocab_index = dict(map(reversed, enumerate(vocab)))
                        data_i = tf.ragged.constant(data.map(lambda _: list(map(vocab_index.__getitem__, _))).tolist(), dtype='int32')
                        concept_similarity_matrix[attr] = _compute_entity_similarity_cross(
                            tf.range(len(data)), tf.range(len(data)), 
                            data_i, vocab_similarity_matrix, tf.range(len(vocab)), similarity_aggregate,
                            batch_size=1024, processes=processes
                        )
                    else:
                        raise NotImplementedError
                elif method == 'cosine':
                    data = ontology.v[attr].values
                    if concept is not None and concept.index is not None:
                        data = tf.gather(data, concept.index)
                    data = tf.cast(data, 'float32')
                    data = tf.reshape(data, [tf.shape(data)[0], -1])
                    data = tf.math.divide_no_nan(data, tf.norm(data, ord=2, axis=1, keepdims=True))
                    concept_similarity_matrix[attr] = tf.clip_by_value(data @ tf.transpose(data), 0., 1.)
                elif method == 'dot':
                    data = ontology.v[attr].values
                    if concept is not None and concept.index is not None:
                        data = tf.gather(data, concept.index)
                    data = tf.cast(data, 'float32')
                    data = tf.reshape(data, [tf.shape(data)[0], -1])
                    concept_similarity_matrix[attr] = tf.math.sigmoid(data @ tf.transpose(data))
                else:
                    raise NotImplementedError
        if feature is not None:
            if isinstance(feature, str):
                feature = [feature]
            if feature_method is None:
                feature_method = {}
            if not all(
                isinstance(key, str) and key in ontology.e and isinstance(ontology.e[key], Relation)
                for key in feature
            ):
                raise KeyError
            for tag in feature:
                method = attribute_method.get(tag)
                data = _get_edges(ontology.e[tag].filter(source=concept, target=token))
                data = pd.DataFrame(ontology.domain.values.to_numpy()[data.numpy()], columns=['entity', 'token'])
                if method.startswith('spacy_similarity') or method.startswith('levenshtein'):
                    assert method.split(':')[0] in ('spacy_similarity', 'levenshtein') and method.count(':') <= 1
                    similarity_aggregate = 'min-max' if ':' not in method else method.split(':')[-1]
                    method = method.split(':')[0]
                    data['token'] = data['token'].str.split(prefix_separator).str[-1].str.strip()
                    data = data.groupby('entity')['token'].apply(set)
                    data = data.reindex((concept if concept is not None else ontology.domain).values).fillna('')
                    data = data.apply(list)
                    data_ = data.explode()
                    vocab = data_.unique()
                    if method == 'spacy_similarity':
                        token_similarity_matrix[tag] = _spacy_similarity_matrix(pd.Series(vocab), corpus)
                    elif method == 'levenshtein':
                        token_similarity_matrix[tag] = _levenshtein_similarity_matrix(pd.Series(vocab), processes)
                    else:
                        raise NotImplementedError
                    vocab_index = dict(map(reversed, enumerate(vocab)))
                    token_register[tag] = tf.ragged.constant(data.map(lambda _: list(map(vocab_index.__getitem__, _))).tolist(), dtype='int32')
                    token_indices[tag] = tf.constant(list(map(ontology.domain.index_mapping.__getitem__, vocab)), dtype='int32')
                    concept_similarity_matrix['feature', tag] = _compute_entity_similarity_cross(
                        tf.range(len(data)), tf.range(len(data)), 
                        token_register[tag], token_similarity_matrix[tag], tf.range(len(vocab)), similarity_aggregate,
                        batch_size=1000, processes=1
                    )
                else:
                    raise NotImplementedError
        super().__init__(ontology, **kwargs)
        self.attribute = attribute
        self.attribute_method = attribute_method
        self.feature = feature
        self.feature_method = feature_method
        self.concept = concept
        self.token = token
        self.concept_index = concept_index
        self.token_index = token_index
        self.corpus = corpus
        self.lang = lang
        self.concept_similarity_matrix = concept_similarity_matrix
        self.token_similarity_matrix = token_similarity_matrix
        self.token_register = token_register
        self.token_indices = token_indices
    def gather(self, X, Y=None, *, training=False):
        if Y is None:
            Y = (
                self.target.index if self.target is not None 
                else tf.range(self.ontology.domain.size)
            )
        X_shape, Y_shape = tf.shape(X), tf.shape(Y)
        X, Y = tf.reshape(X, [-1]), tf.reshape(Y, [-1])
        X_, Y_ = tf.gather(self.concept_index, X), tf.gather(self.concept_index, Y)
        i, j = tf.meshgrid(tf.range(tf.size(X)), tf.range(tf.size(Y)))
        I = tf.stack([tf.reshape(i, [-1]), tf.reshape(j, [-1])], axis=1)
        sim = []
        for key, matrix in self.concept_similarity_matrix.items():
            sim.append(tf.gather_nd(matrix, tf.stack([tf.gather(X_, I[:, 0]), tf.gather(Y_, I[:, 1])], axis=-1)))
        sim = tf.reduce_mean(sim, axis=0)
        sim = tf.scatter_nd(I, sim, [tf.size(X), tf.size(Y)])
        return tf.reshape(tf.clip_by_value(sim, 0., 1.), tf.concat([X_shape, Y_shape], 0))
    def gather_nd(self, X, Y, *, training=False):
        shape = tf.broadcast_dynamic_shape(tf.shape(X), tf.shape(Y))
        X, Y = tf.reshape(tf.broadcast_to(X, shape), [-1]), tf.reshape(tf.broadcast_to(Y, shape), [-1])
        I = tf.stack([tf.gather(self.concept_index, X), tf.gather(self.concept_index, Y)], axis=-1)
        sim = []
        for key, matrix in self.concept_similarity_matrix.items():
            sim.append(tf.gather_nd(matrix, I))
        sim = tf.reduce_mean(sim, axis=0)
        return tf.reshape(tf.clip_by_value(sim, 0., 1.), shape)



