
import sys, os, json

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
OPERATION_BATCH_SIZE = 16
COMPOSITION_BATCH_SIZE = None

import numpy as np
import pandas as pd, tensorflow as tf, inspect, threading, warnings, traceback
import re, itertools
from tensorflow import keras
from collections import defaultdict, OrderedDict
from functools import reduce
from src.utils import recursive_search, hashable
from src.utils.data import save, load, DATA_PATH as data_path
from src.utils.plot import lines_plot, hist_plot, scatter_plot, box_plot, bar_plot, matrix_plot, row_plot, column_plot, grid_plot, lines_show, hist_show, scatter_show, box_show, bar_show, matrix_show, row_show, column_show, grid_show, show_notebook, show_html, fuzzy_lines_plot, fuzzy_lines_show, identity_plot, identity_show, tab_plot, tab_show, external_legend, external_color_bar, remove_plot_border, remove_xaxis, remove_yaxis, stack_plots
from bokeh.models import Range1d
from bokeh.models import Arrow, NormalHead
from bokeh.palettes import Category10
from src.utils.multiprocessing import mp_imap, Pool, Manager, get_context
from src.utils.multiprocessing import ncpu as NCPU
try:
    ncpu
except:
    from src.utils.multiprocessing import ncpu
from src.utils import partial, rpartial
from src.utils.slurm import sbatch, async_sbatch, scp, clear_cache, FileArg, EvalArg
from src.utils.tqdm import tqdm
from ipywidgets import Output, VBox, HBox, GridBox, Layout
from src.utils.tree import Tree
from src.utils.hyperopt import Space, Trials
from src.ontology.ontology import Ontology, PartialOntology
from src.ontology.knowledge.wordnet.extend import wordnet_extend, ngram_extend, load_own
from src.ontology.hyperparams import construct as construct_graph
from src.logic.tf import *
import src.logic.tf.description_logic as dl
_merge_series = lambda x, y: pd.DataFrame(x).merge(y, left_index=True, right_index=True)
merge_series = lambda *args: reduce(_merge_series, args)
from tqdm import tqdm as _tqdm
_tqdm.pandas()

def save_parquet_ontology(o, path):
    data = {'v': o.v.reset_index().copy(), 'e': o.e.reset_index().copy()}
    for key in ('v', 'e'):
        data[key].to_parquet(path + '.%s.parquet' % key, index=False)

def load_parquet_ontology(path):
    data = {
        key: pd.read_parquet(path + '.%s.parquet' % key) 
        for key in ('v', 'e')
    }
    data['v'] = data['v'].set_index('vertex')
    data['e'] = data['e'].set_index(['source', 'target', 'tag'])
    return Ontology(data['v'], data['e'])

def save_parquet_alignment(a, path):
    a.reset_index(name='score').to_parquet(path + '.a.parquet', index=False)

def load_parquet_alignment(path):
    return pd.read_parquet(path + '.a.parquet').set_index(['source', 'target'])['score']

def cache_load_ontology(ontology, feature='wordnet', sample=False, *, scope=None):
    if sample:
        raise ValueError
    frame = inspect.currentframe()
    try:
        if scope is None:
            scope = frame.f_back.f_locals
    finally:
        del frame
    scope['o'] = o = load_parquet_ontology(os.path.join(ROOT, 'data', 'ontology', '%s_%s' % (ontology, feature)))
    if not(set(o.e.columns) & {'out_degree', 'in_degree', 'degree'}):
        print('Computing edge degrees.')
        deg = defaultdict(int)
        for s, t, p in o.e.index:
            deg[s, p] += 1
        o.e['out_degree'] = o.e.index.droplevel('target').map(deg.__getitem__).values
        deg = defaultdict(int)
        for s, t, p in o.e.index:
            deg[t, p] += 1
        o.e['in_degree'] = o.e.index.droplevel('source').map(deg.__getitem__).values
        o.e['degree'] = o.e['in_degree'] + o.e['out_degree']
    scope['a'] = a = load_parquet_alignment(os.path.join(ROOT, 'data', 'ontology', ontology))
    predicate = {}
    predicates = []
    if ontology == 'anatomy':
        predicates.extend([
            'is_subclass', 'has_subclass', 'is_part_of', 'has_part',
            'has_label', 'is_label', 'has_synonym', 'is_synonym'
        ])
        predicate['lexical'] = {
            'has_label', 'is_label', 'has_synonym', 'is_synonym'
        }
        predicate['hierarchy'] = {
            'is_subclass', 'has_subclass', 'is_part_of', 'has_part'
        }
    elif ontology == 'job':
        predicates.extend([
            'broader', 'narrower', 'has_clabel', 'is_clabel',
            'is_qualif', 'has_qualif', 'is_skill', 'has_skill', 
            'has_optional_skill', 'is_optional_skill', 'has_specific_skill', 'is_specific_skill', 
            'is_related_optional_skill', 'has_related_optional_skill',
        ])
        predicate['lexical'] = {
            'is_clabel',
            'has_clabel',
        }
        predicate['hierarchy'] = {
            'has_theme',
            'is_theme',
            'broader',
            'narrower',
        }
        predicate['relation'] = {
            'is_skill',
            'has_skill',
            'has_optional_skill',
            'is_optional_skill',
            'has_specific_skill',
            'is_specific_skill',
            'is_qualif',
            'has_qualif',
            'is_related_optional_skill',
            'has_related_optional_skill',
            'is_related_skill',
            'has_related_skill'
        }
    else:
        raise NotImplementedError
    if feature == 'wordnet':
        predicates.extend([
            'sense', 'related', #'semantic'
            'similar', 'derivation', 'hypernym', 'participle', 'pertainym',
            'holo_part', 'holo_substance', 'antonym', 'mero_part', 'mero_substance', 'hyponym',
        ])
        scope['o'] = o = o.filter(vinfo=['type', 'ontology', 'label', 'canonicalForm', 'definition', 'partOfSpeech'])
        predicate['sense'] = {
            'isLexicalizedSenseOf', 'sense'
        }
        predicate['semantic'] = {
            'similar', 'derivation', 'hypernym', 'participle', 'pertainym',
            'holo_part', 'holo_substance', 'antonym', 'mero_part', 'mero_substance', 'hyponym'
        }
        predicate['related'] = {
            'also', 'attribute', 'causes', 'domain_topic', 'entails', 'exemplifies',
            'instance_hypernym', 'is_caused_by', 'other', 
        }
        predicate['ignored'] = {
            'mero_member', 'has_domain_topic', 'is_exemplified_by', 
            'holo_member', 'has_domain_region', 'domain_region', 'instance_hyponym', 'is_entailed_by'
        }
    elif feature == 'ngram':
        scope['o'] = o = o.filter(vinfo=['type', 'ontology', 'label'])
    else:
        raise NotImplementedError
    scope['predicates'] = predicates
    o.e['predicate'] = o.tag.map({t: next((alias for alias, vals in predicate.items() if t in vals), '') for t in o.tag.unique()}.__getitem__).values
    def _build_predicate(alias):
        indices = tf.boolean_mask(o.tf.e['predicate'].values.indices, o.tf.e['predicate'].values.values == alias)
        values = tf.ones(tf.shape(indices)[:1], dtype='float32')
        dense_shape = o.tf.e['predicate'].values.dense_shape
        sparse = tf.SparseTensor(indices=indices, values=values, dense_shape=dense_shape)
        return dl.Relation(sparse, o.tf.domain, o.tf.domain)
    o._tf = o.tf.update(e={alias: _build_predicate(alias) for alias in predicate})
    for c in filter(bool, o.v['ontology'].unique()):
        scope[c.upper()] = o.tf.domain.sequence(o.vertex[o.vfilter(ontology=c)])
    for c in filter(bool, o.v['type'].unique()):
        scope[c.upper()] = o.tf.domain.sequence(o.vertex[o.vfilter(type=c)])
    for n, r in ((n, r) for n, r in o.tf.e.items() if isinstance(r, dl.Relation)):
        scope[n.upper()] = r
    scope['A'] = A = o.tf.relation_from_pandas(a)
    if feature == 'ngram':
        ngram = o.vertex[o.vfilter(type='ngram')]
        NGRAM1 = o.tf.domain.sequence(ngram[np.vectorize(lambda _: _.count(' ') == 1)(ngram)])
        scope['FEATURE'] = NGRAM1
        scope['KNOWLEDGE'] = NGRAM1
    elif feature == 'wordnet':
        ngram = o.vertex[o.vfilter(type='ngram')]
        NGRAM1 = o.tf.domain.sequence(ngram[np.vectorize(lambda _: _.count(' ') == 1)(ngram)])
        scope['FEATURE'] = NGRAM1 | scope['LEXICALCONCEPT']
        scope['KNOWLEDGE'] = NGRAM1 | scope['WORDNET']
    else:
        raise NotImplementedError

def build_dataset(
    ontology, feature='ngram', *, scope=None, small=False, source_search='uniform', target_search='neighborhood', 
    batch_size=4, merge_method='batch', processes=NCPU, drop_remainder=False, dual=True, split=None, seed=None,
):
    frame = inspect.currentframe()
    try:
        if scope is ...:
            scope = frame.f_back.f_locals
    finally:
        del frame
    if scope is None:
        scope = {}
    cache_load_ontology(ontology, feature=feature, sample=small, scope=scope)
    o = scope['o']
    A = scope['A']
    if ontology == 'anatomy':
        hierarchy = dict(has_subclass=1., is_subclass=1., is_part_of=1., has_part=1.)
        target_space = (scope['MOUSE'] & scope['CLASS'], scope['HUMAN'] & scope['CLASS'])
        scope['SOURCE_ONTOLOGY'] = scope['HUMAN']
        scope['TARGET_ONTOLOGY'] = scope['MOUSE']
    elif ontology == 'job':
        A = A.filter(scope['JOB'], scope['OCCUPATION'] | scope['OCCUPATION_GROUP'])
        hierarchy = dict(narrower=1., broader=1.)
        target_space = (scope['ESCO'] & (scope['OCCUPATION'] | scope['OCCUPATION_GROUP']), scope['ROME'] & scope['JOB'])
        scope['SOURCE_ONTOLOGY'] = scope['ROME']
        scope['TARGET_ONTOLOGY'] = scope['ESCO']
    else:
        raise NotImplementedError
    scope['TARGET_CLASS'], scope['SOURCE_CLASS'] = target_space
    if split is not None and split.get('method') in ('bfs', 'dfs') and not any(_ in split for _ in 'name alpha beta gamma'.split()):
        split = split | dict(name=list(hierarchy))
    if not dual:
        target_space, _ = target_space
    if isinstance(source_search, str):
        source_search = dict(method=source_search)
    if isinstance(target_search, str):
        target_search = dict(method=target_search)
    source_search = dict(source_search)
    target_search = dict(target_search)
    if source_search['method'] == 'uniform':
        pass
    elif source_search['method'] in ('bfs', 'dfs'):
        if not any(_ in source_search for _ in 'name alpha beta gamma'.split()):
            source_search['name'] = list(hierarchy)
    else:
        raise NotImplementedError
    if target_search['method'] == 'neighborhood':
        tnorm = target_search.get('tnorm')
        if tnorm is None:
            tnorm = dict(name='aczel-alsina', u=-np.log(1.5), scale=np.log(2)**(-2/3))
        target_search['tnorm'] = as_tnorm_tensor(tnorm)
        if not any(_ in target_search for _ in 'name alpha beta gamma'.split()):
            target_search['gamma'] = hierarchy
        target_search = dict(window=1., max_dist=3., processes=processes, sample=5) | target_search
    elif target_search['method'] == 'uniform':
        target_search = dict(sample=15) | target_search
    else:
        raise NotImplementedError
    kwargs = dict(
        source_search=source_search, target_search=target_search, target_space=target_space, unstack=True, 
        batch_size=batch_size, drop_remainder=drop_remainder, dual=dual, merge_method=merge_method
    )
    return o.tf.relation_dataset(A, **kwargs, split=split, seed=seed)

def compute_tree(o, filter=None, path=None, property=None):
    if filter is not None:
        o = o[filter]
    hierarchy_tree = Tree(o.e.index.droplevel('tag').to_frame().reset_index(drop=True).groupby('target', group_keys=False)['source'].apply(tuple).to_dict())
    maximal = tuple(hierarchy_tree.maximal(hierarchy_tree.nodes()))
    if len(maximal) > 1:
        hierarchy_tree[None] = maximal
        hierarchy_tree = Tree(hierarchy_tree.tree, root=None)
    else:
        root, = maximal
        hierarchy_tree = Tree(hierarchy_tree.tree, root=root)
    hierarchy_tree.p['size'] = hierarchy_tree.apply(lambda n: {n}).cumul(lambda *args: set.union(*args)).apply(len)
    if property is not None:
        for key, col in property.items():
            hierarchy_tree.p[key] = o.v.loc[list(hierarchy_tree.nodes() - {None}), col].to_dict() | {None: ''}
    if path is not None:
        save(hierarchy_tree.to_json(), os.path.expanduser(os.path.join('~/manuscrit', path)))
    return hierarchy_tree

def load_random_relation(ontology, feature, batch_size=4, sample=5):
    scope = {}
    dataset = build_dataset(
        ontology, feature, scope=scope, small=True, 
        split=dict(ratio=(0.1, 0.1, 0.8), method='uniform'), seed=(None, 0, 0),
        batch_size=batch_size, sample=sample
    )
    return dl.RandomRelation(ontology=scope['o'].tf, generator=dict(type='yager'), trainable=True), dataset
register_model('random_relation', load_random_relation)

@register_model('supervised_neighborhood_similarity')
def load_supervised_neighborhood_similarity_framework(
    ontology, feature='ngram', *, dataset=None, method='double_inclusion', 
    tnorm_config=dict(num=30, meta='piecewise'), initializer=dict(), 
    gamma=..., bias=frozenset(), max_dist=10., depth=5,
    estimation=dict(type='choquet', measure='probability', delta=dict(initializer='product')),
    normalize=dict(type='density', kernel='gaussian', bandwidth=..., adapt=..., pow=...),
    operation_config=dict(orientation=True, epsilon=1e-4, epsilon_0=0., varepsilon=0., clip=100.)
):
    if dataset is None:
        dataset = {}
    scope = {}
    dataset = build_dataset(ontology, feature=feature, scope=scope, processes=ncpu, **dataset)
    o, predicates, FEATURE, KNOWLEDGE, SOURCE_ONTOLOGY, TARGET_ONTOLOGY = (scope[_] for _ in (
        'o', 'predicates', 'FEATURE', 'KNOWLEDGE', 'SOURCE_ONTOLOGY', 'TARGET_ONTOLOGY'
    ))
    for _ in (dataset if isinstance(dataset, (list, tuple)) else (dataset,)):
        _.scope = scope
    tnorm_config = TNORM(**(dict(
        num=30, scale=..., meta='piecewise',
        length=dict(activation=dict(method='softmax', tnorm='linear'))
    ) | tnorm_config))
    e = OrderedDict(
        ('%s_%d' % (key, axis), _.filter((SOURCE_ONTOLOGY if axis == 0 else TARGET_ONTOLOGY) | KNOWLEDGE))
        for key, _ in ((key, o.tf.e[key]) for key in predicates) for axis in range(2)
    )
    alpha = None if feature != 'wordnet' else pd.Series({key: float(key not in ('sense_0', 'sense_1')) for key in e})
    if bias == 'weight':
        bias = SPARSE_WEIGHT(
            indices=tf.constant(o.e.index.droplevel('tag').unique().map(lambda x: [o.vindex[_] for _ in x]).tolist(), dtype='int64'),
            dense_shape=tf.stack([tf.cast(o.tf.domain.size, 'int64')] * 2),
            initializer='glorot_uniform', activation='exp', constraint=('min_max', 5.)
        )
    elif bias:
        bias = frozenset(bias)
        bias_values, bias_activations = [], []
        for item in bias:
            v, a = item if isinstance(item, tuple) else (item, None)
            if v == 'in_degree':
                bias_values.append(dl.EProperty.from_py(
                    1. / o.e.loc[o.tag.isin(set(predicates)), 'in_degree'].droplevel('tag'), 
                    o.tf.domain, dtype='float32'
                ))
                bias_activations.append(ACTIVATION(
                    a, kwargs=dict(tnorm=(tnorm_config * TNORM(initializer='soft_product', meta='piecewise')).instanciate())
                ))
            elif v == 'out_degree':
                bias_values.append(dl.EProperty.from_py(
                    1. / o.e.loc[o.tag.isin(set(predicates)), 'out_degree'].droplevel('tag'),
                    o.tf.domain, dtype='float32'
                ))
                bias_activations.append(ACTIVATION(
                    a, kwargs=dict(tnorm=(tnorm_config * TNORM(initializer='soft_product', meta='piecewise')).instanciate())
                ))
            else:
                raise NotImplementedError
        bias = dl.DISTANCE(
            ontology=o.tf,
            values=bias_values,
            activations=bias_activations,
            alpha=dict(initializer=1. / (tf.math.log(10.) * 8), constraint='non_neg', activation=None)
        ).instanciate()
    else:
        bias = None
    def _process_initializer(initializer):
        if isinstance(initializer, str):
            initializer = dict(name=initializer)
        elif isinstance(initializer, tuple):
            initializer = dict(zip(('name', 'u', 'scale'), initializer))
        return as_tnorm_tensor(initializer)
    initializer = dict(
        generator=dict(name='hamacher', u=5., scale=50.),
        tnorm='linear',
        aggregation='product'
    ) | initializer
    initializer = {key: _process_initializer(val) for key, val in initializer.items()}
    if issubclass(tnorm_config.__meta__, Nest.type('piecewise_additive')):
        initializer['generator'] = as_tnorm_tensor('piecewise', values=initializer['generator'], num=tnorm_config.num, ceil=max_dist)
    generator = tnorm_config * TNORM(initializer=initializer['generator'], scale=max_dist, meta='piecewise')
    tnorm = tnorm_config * TNORM(initializer=initializer['tnorm'], scale=None, meta='piecewise')
    aggregation = TNORM(
        alpha=tnorm_config * TNORM(initializer=initializer['aggregation'], meta='piecewise'), 
        beta=tnorm_config * TNORM(initializer=initializer['aggregation'], meta='piecewise'), 
        meta='pseudo'
    )
    estimation = ESTIMATION(**{
        key: (
            val if key in ('type', 'measure') 
            else tnorm_config * TNORM(**val, meta='piecewise')
        ) 
        for key, val in dict(estimation).items()
    })
    model_kwargs = dict(
        ontology=o.tf, e=e, operation_config=operation_config,
        alpha=alpha, gamma=gamma, bias=bias, target=FEATURE, method=method,
        generator=generator, depth=depth, max_dist=max_dist, 
        tnorm=tnorm, estimation=estimation, normalize=normalize, aggregation=aggregation, 
        operation_batch_size=OPERATION_BATCH_SIZE, composition_batch_size=COMPOSITION_BATCH_SIZE, processes=ncpu
    )
    return dl.NeighborhoodSimilarity(**model_kwargs), dataset


def _graph_dataset_generator(vindex, train_data, batch_size=32, seed=0):
    X_train, label_train = train_data
    labels = np.unique(label_train)
    rng = np.random.default_rng(seed=seed)
    while True:
        I = rng.permutation(len(X_train))
        X = []
        Y = []
        label = []
        for x in labels:
            positive = X_train[label_train == x]
            negative = X_train[label_train != x]
            positive_sample = positive[rng.choice(len(positive), size=len(positive))]
            negative_sample = negative[rng.choice(len(negative), size=len(positive))]
            X.append(np.dstack((positive,positive)).flatten())
            Y.append(np.dstack((positive_sample, negative_sample)).flatten())
            label.append(np.dstack((np.ones(len(positive_sample)), np.zeros(len(negative_sample)))).flatten())
        X = np.concatenate(X)
        Y = np.concatenate(Y)
        label = np.concatenate(label)
        assert len(X) == len(X_train) * 2
        X = X[np.dstack((I * 2, I * 2 + 1)).flatten()]
        Y = Y[np.dstack((I * 2, I * 2 + 1)).flatten()]
        label = label[np.dstack((I * 2, I * 2 + 1)).flatten()]
        data = np.vectorize(vindex.get)(np.stack([X, Y], axis=1))
        for i in range(0, len(X), batch_size):
            yield (data[i:i+batch_size, 0], data[i:i+batch_size, 1]), label[i:i+batch_size]

def compute_graph_dataset(o, train_data, batch_size=32, seed=0):
    from types import SimpleNamespace
    d = tf.data.Dataset.from_generator(
        partial(_graph_dataset_generator, o.vindex, train_data, batch_size, seed),
        output_signature=(
            (tf.TensorSpec(shape=(None,), dtype='int64'), tf.TensorSpec(shape=(None,), dtype='int64')),
            tf.TensorSpec(shape=(None,), dtype='float32')
        )
    )
    d.steps_per_epoch = int(np.floor(len(train_data[0]) / batch_size * 2))
    d.config = SimpleNamespace(o=o, train_data=train_data, batch_size=batch_size, seed=seed)
    return d

@register_model('graph_classification_neighborhood_similarity')
def load_graph_classification_neighborhood_similarity_framework(
    dataset, *, #split=0.5, seed=(None,0), batch_size=64,
    method='double_inclusion', 
    train=frozenset({'distance', 'generator'}),
    regularizer=None,
    tnorm_config=dict(num=30, meta='piecewise'), 
    max_dist=10., depth=5,
    operation_config=dict(orientation=True, epsilon=1e-4, epsilon_0=0., varepsilon=0., clip=100.)
):
    if not isinstance(dataset, dict) or not(set(dataset) <= {'graph', 'split', 'seed', 'batch_size'}):
        raise TypeError
    graph = dataset['graph']
    split = dataset.get('split', 0.5)
    seed = dataset.get('seed', (None, 0))
    batch_size = dataset.get('batch_size', 64)
    
    train = frozenset(train)
    if not(train <= {'distance', 'generator', 'tnorm', 'estimation', 'aggregation', 'normalize'}):
        raise ValueError
    if isinstance(split, (float, np.number)):
        split = (split, 1. - split)
    if abs(sum(split) - 1.) > 1e-3:
        raise ValueError
    seed = tuple(seed)
    if len(seed) != len(split):
        raise ValueError
    
    if graph in ('citeseer', 'cora', 'DD6'):
        sep = ' ' if graph == 'DD6' else ','
        e = pd.DataFrame([
            line.split(sep)[:2] for line in load(
                os.path.expanduser('~/manuscript/data/%s/%s.edges' % ((graph,)*2)), how='text'
            ).split('\n') if line
        ], columns=['source', 'target']).map(int).assign(tag='')
        v = pd.DataFrame([
            line.split(sep) for line in load(
                os.path.expanduser('~/manuscript/data/%s/%s.node_labels' % ((graph,)*2)), how='text'
            ).split('\n') if line
        ], columns=['vertex', 'label']).map(int)
        o = Ontology(v, e)
    elif graph == 'KKI':
        sep = ','
        e = pd.DataFrame([
            line.split(sep)[:2] for line in load(
                os.path.expanduser('~/manuscript/data/%s/%s.edges' % ((graph,)*2)), how='text'
            ).split('\n') if line
        ], columns=['source', 'target']).map(int).assign(tag='')
        vmax = len(set(e['source']) | set(e['target']))
        v = pd.DataFrame([
            [i + 1, line] for i, line in enumerate(load(
                os.path.expanduser('~/manuscript/data/%s/%s.node_labels' % ((graph,)*2)), how='text'
            ).split('\n')) if line
        ], columns=['vertex', 'label']).map(int)
        o = Ontology(v, e)
    else:
        raise NotImplementedError
    rng = np.random.default_rng(seed=seed[-1])
    dataset = [[] for _ in split]
    for x, group in o.v.groupby('label'):
        vertices = rng.permutation(group.index)
        cursor = 0
        for i, ratio in enumerate(split[:-1]):
            size = int(np.ceil(len(vertices) * ratio))
            dataset[i].append(vertices[cursor: cursor + size])
            cursor += size
        dataset[i + 1].append(vertices[cursor:])
    dataset = tuple(map(np.concatenate, dataset))
    assert sum(map(len, dataset)) == len(o.vertex) and not len(o.vertex.difference(np.concatenate(dataset)))
    dataset = tuple(
        compute_graph_dataset(o, (data, o.v.loc[data, 'label'].values), batch_size=batch_size, seed=s)
        for s, data in zip(seed, dataset, strict=True)
    )
    
    # train_data = np.concatenate(o.v.groupby('label').apply(lambda _: rng.choice(_.index, size=int(np.ceil(len(_) * split))), include_groups=False).values)
    # test_data = o.vertex.difference(train_data)
    # dataset = (
    #     compute_graph_dataset(o.vindex, (train_data, o.v.loc[train_data, 'label'].values), batch_size=batch_size, seed=seed[0]),
    #     compute_graph_dataset(o.vindex, (test_data, o.v.loc[test_data, 'label'].values), batch_size=batch_size, seed=seed[1]),
    # )
    
    indices = np.array(list(map(list, 
        set(map(tuple, o.tf.e[''].values.values.indices.numpy())) 
    |   set(map(tuple, o.tf.e[''].transpose().values.values.indices.numpy()))
    )))

    tnorm_config = TNORM(**(dict(
        num=30, scale=..., meta='piecewise',
        length=dict(activation=dict(method='softmax', tnorm='linear'))
    ) | tnorm_config))
    
    kwargs = dict(
        generator=as_tnorm_tensor(name='hamacher', u=5., scale=50.),
    )
    if method == 'double_inclusion' or method == 'inclusion':
        kwargs |= dict(
            tnorm='linear',
            # aggregation='product',
            estimation=as_estimation_tensor('choquet', measure='probability', delta='soft_product')
            # estimation=as_estimation_tensor('choquet', measure='probability')
        )
    elif method == 'jaccard':
        kwargs |= dict(
            tnorm='product',
            estimation=as_estimation_tensor('choquet', measure='probability')
        )
    elif method == 'crisp_jaccard':
        assert not train
        N = dl.NeighborhoodSimilarity(
            o.tf, e=[o.tf.e[''], o.tf.e[''].transpose()], 
            gamma=[1., 1.], method='jaccard', 
            generator=as_tnorm_tensor('yager', u=-10., scale=1.5), tnorm='product',
            estimation=as_estimation_tensor('choquet', measure='probability'),
            depth=1, max_dist=1., operation_config=operation_config,
            operation_batch_size=None, composition_batch_size=None, processes=1
        )
        return N, dataset
    else:
        raise NotImplementedError
    if 'generator' in train:
        kwargs['generator'] = tnorm_config * TNORM(initializer=kwargs['generator'], scale=max_dist, meta='piecewise')
    if 'tnorm' in train:
        kwargs['tnorm'] = tnorm_config * TNORM(initializer=kwargs['tnorm'], scale=None, meta='piecewise')
    if 'aggregation' in train:
        if method == 'jaccard':
            raise
        kwargs['aggregation'] = TNORM(
            alpha=tnorm_config * TNORM(initializer='soft_product', meta='piecewise'), 
            beta=tnorm_config * TNORM(initializer='soft_product', meta='piecewise'), 
            meta='pseudo'
        )
    if 'estimation' in train:
        if method == 'jaccard':
            raise ValueError
        kwargs['estimation'] = ESTIMATION('choquet', measure='probability', delta=tnorm_config * TNORM(initializer='soft_product', meta='piecewise'))
    if 'normalize' in train:
        kwargs['normalize'] = NORMALIZATION(type='density', kernel='gaussian', bandwidth=..., adapt=..., pow=...)
    
    N = dl.NeighborhoodSimilarity(
        ontology=o.tf, e=[o.tf.e[''], o.tf.e[''].transpose()], 
        gamma=[0., 0.] if 'distance' in train else [1., 1.],
        bias=dl.DISTANCE(
            ontology=o.tf,
            values=SPARSE_WEIGHT(
                initializer='glorot_uniform', activation='exp',
                dense_shape=o.tf.e[''].values.values.dense_shape, indices=indices
            )).instanciate() if 'distance' in train else None, 
        method=method, **kwargs, regularizer=regularizer,
        depth=depth, max_dist=max_dist, operation_config=operation_config,
        operation_batch_size=None, composition_batch_size=None, processes=1
    )
    return N, dataset


def load_classification_dataset(name='digits', batch_size=64, flatten=True, repeat=1, seed=(None, 0)):
    rng = np.random.default_rng(seed=seed[-1])
    if name in ('digits', 'iris'):
        from sklearn import datasets
        data = getattr(datasets, 'load_' + name)()
        X = data['data'].astype('float32')
        if name == 'digits':
            X = X - X.min()
            X = X / X.max()
        else:
            X = X - X.min(axis=0, keepdims=True)
            X = X / X.max(axis=0, keepdims=True)
        Y = tf.one_hot(data['target'], data['target'].max() + 1)
        I = rng.permutation(len(X))
        X = tf.gather(X, I)
        Y = tf.gather(Y, I)
        split = 0, int(len(X) * 0.7), int(len(X) * 0.8), len(X)
        X_train, X_dev, X_test = (X[split[i]: split[i+1]] for i in range(3))
        Y_train, Y_dev, Y_test = (Y[split[i]: split[i+1]] for i in range(3))
    elif name == 'mushroom':
        data = load(os.path.expanduser('~/manuscript/data/mushroom/agaricus-lepiota.data'), how='text')
        data = pd.DataFrame([line.split(',') for line in data.split('\n') if line])
        classes = data.apply(set).apply(sorted)
        for col in data.columns:
            data[col] = data[col].apply(dict(map(reversed, enumerate(classes[col]))).__getitem__)
        X = data[data.columns[1:]].values
        X = tf.concat([tf.one_hot(data[col].values, data[col].max() + 1) for col in data.columns[1:]], -1)
        Y = tf.one_hot(data[data.columns[0]].values, data[data.columns[0]].max() + 1)
        I = rng.permutation(len(X))
        X = tf.gather(X, I)
        Y = tf.gather(Y, I)
        split = 0, int(len(X) * 0.7), int(len(X) * 0.8), len(X)
        X_train, X_dev, X_test = (X[split[i]: split[i+1]] for i in range(3))
        Y_train, Y_dev, Y_test = (Y[split[i]: split[i+1]] for i in range(3))
    elif name == 'diabetes':
        data = load(os.path.expanduser('~/manuscript/data/diabetes/diabetes_prediction_dataset.csv'))
        classes = {}
        categorical = {'gender', 'hypertension', 'heart_disease', 'smoking_history', 'diabetes'}
        X = []
        for col in data.columns:
            if col in categorical:
                classes[col] = sorted(set(data[col].values))
                data[col] = data[col].apply(dict(map(reversed, enumerate(classes[col]))).__getitem__)
                if col != 'diabetes':
                    X.append(tf.one_hot(data[col].values, data[col].max() + 1))
                else:
                    Y = tf.one_hot(data[col].values, data[col].max() + 1)
            else:
                data[col] = data[col] - data[col].min()
                data[col] = data[col] / data[col].max()
                X.append(tf.expand_dims(data[col].values.astype('float32'), 1))
        X = tf.concat(X, -1)
        I = rng.permutation(len(X))
        X = tf.gather(X, I)
        Y = tf.gather(Y, I)
        split = 0, int(len(X) * 0.7), int(len(X) * 0.8), len(X)
        X_train, X_dev, X_test = (X[split[i]: split[i+1]] for i in range(3))
        Y_train, Y_dev, Y_test = (Y[split[i]: split[i+1]] for i in range(3))
    elif name.endswith('mnist'):
        data = np.load(os.path.expanduser('~/manuscript/data/medmnist/%s.npz') % name)
        X_train, X_dev, X_test = ((data[_] / data[_].max()).astype('float32') for _ in ['train_images', 'val_images', 'test_images'])
        Y_train, Y_dev, Y_test = (tf.one_hot(data[_].reshape((-1,)), data[_].max() + 1) for _ in ['train_labels', 'val_labels', 'test_labels'])
    else:
        raise NotImplementedError
    if flatten:
        X_train, X_dev, X_test = (tf.reshape(_, [_.shape[0], -1]) for _ in (X_train, X_dev, X_test))
    batch_shape = (batch_size, *X_train.shape[1:])
    nclasses = Y_train.shape[1]
    steps_per_epoch = len(X_train) // batch_size
    dataset = (
        tf.data.Dataset.from_tensor_slices((X_train, Y_train))
        .shuffle(len(X_train), reshuffle_each_iteration=True, seed=seed[0])
        .batch(batch_size, drop_remainder=True).repeat()
    )
    dataset.steps_per_epoch = steps_per_epoch * repeat
    dataset.nclasses = nclasses
    dataset.batch_shape = dataset.build_shape = batch_shape
    dataset_dev = tf.data.Dataset.from_tensor_slices((X_dev, Y_dev)).batch(batch_size)
    dataset_test = tf.data.Dataset.from_tensor_slices((X_test, Y_test)).batch(batch_size)
    dataset_dev.steps_per_epoch = dataset_dev.cardinality().numpy()
    dataset_test.steps_per_epoch = dataset_test.cardinality().numpy()
    return (dataset, dataset_dev, dataset_test)

@register_model('classification_semantic_nn')
def load_classification_semantic_nn_framework(
    dataset, *, #split=0.5, seed=(None,0), batch_size=64,
    method='dense', 
    units=(),
    train=frozenset({'tnorm', 'measure', 'estimation', 'normalize', 'batch_norm', 'input', 'output'}),
    initializer=None,
    regularizer=None,
    operation_config=dict(orientation=True, epsilon=1e-4, epsilon_0=0., varepsilon=0., clip=100.)
):
    if not isinstance(dataset, dict) or not(set(dataset) <= {'name', 'seed', 'repeat', 'batch_size'}):
        raise TypeError
    name = dataset['name']
    seed = dataset.get('seed', (None, 0))
    batch_size = dataset.get('batch_size', 64)
    repeat = dataset.get('repeat', 1)
    
    dataset = load_classification_dataset(name, batch_size=batch_size, repeat=repeat, seed=seed)
    
    train = frozenset(train)
    if not(train <= {'tnorm', 'measure', 'estimation', 'normalize', 'batch_norm', 'input', 'output'}):
        raise ValueError
    
    regularizer = dict(regularizer) if regularizer is not None else dict()
    activity_regularizer = {
        key: regularizer.pop(key)
        for key in list(regularizer) if key.startswith('range')
    }
    estimation_regularizer = {
        key: regularizer.pop(key)
        for key in set(regularizer) & {'convexity', 'regularity', 'universality', 'concavity'}
    }
    tnorm_regularizer = {
        key: estimation_regularizer[key]
        for key in set(estimation_regularizer) & {'regularity'}
    }
    dense_regularizer = regularizer or None
    activity_regularizer = activity_regularizer or None
    estimation_regularizer = estimation_regularizer or None
    tnorm_regularizer = tnorm_regularizer or None
    
    from src.logic.tf.model import (
        Sequential, Dense, PropositionalDense, SemanticLayer, NegationExpand, BatchNormalization, 
        ActivationLayer, TNormLayer, ProbabilizeLayer
    )

    if initializer is None: initializer = dict()
    initializer = dict(tnorm='soft_product', delta='soft_product', normalize='linear') | initializer
    
    tnorm = dict(
        # 30, length=WEIGHT(activation=dict(method='softmax', tnorm='linear')), 
        initializer=initializer['tnorm'], regularizer=tnorm_regularizer, type='piecewise'
    ) if 'tnorm' in train else as_tnorm_tensor(initializer['tnorm'])
    measure = MEASURE(
        type='decomposable', 
        tnorm=NILPOTENT_TNORM(
            30, length=WEIGHT(activation=dict(method='softmax', tnorm='linear')), 
            initializer='linear', regularizer=estimation_regularizer, type='piecewise'
        )
    ) if 'measure' in train else 'probability'
    estimation = ESTIMATION(
        measure=measure, 
        delta=TNORM(
            30, length=WEIGHT(activation=dict(method='softmax', tnorm='linear')), 
            initializer=initializer['delta'], regularizer=estimation_regularizer, type='piecewise'
        )
    ) if 'estimation' in train else as_estimation_tensor(name='choquet', delta=initializer['delta'], measure='probability')
    normalize = NORMALIZATION(
        type='scaling',
        tnorm=TNORM(
            30, length=WEIGHT(activation=dict(method='softmax', tnorm='linear')), 
            initializer=initializer['normalize'], regularizer=tnorm_regularizer, type='piecewise'
        )
    ) if 'normalize' in train else None
    
    layers = []
    for hidden_method, hidden_units in units:
        if hidden_method == 'dense':
            layers.extend([
                Dense(hidden_units, use_bias='batch_norm' not in train, activation=None, kernel_regularizer=dense_regularizer), 
                *([BatchNormalization()] if 'batch_norm' in train else []), 
                ActivationLayer('relu')
            ])
        elif hidden_method == 'propositional_dense':
            layers.extend([
                NegationExpand(),
                PropositionalDense(hidden_units, signed=False, use_bias='batch_norm' not in train, use_negation=False, kernel_regularizer=dense_regularizer), 
                *([BatchNormalization(), ActivationLayer('sigmoid')] if 'batch_norm' in train else [TNormLayer('ginv_', dict(regularizer=tnorm_regularizer, type='piecewise'))]),
            ])
        elif not isinstance(hidden_method, (tuple, list)):
            if 'input' in train and not layers:
                layers.append(TNormLayer('ginv_', dict(initializer='linear', regularizer=tnorm_regularizer, type='piecewise')))
            layers.extend([
                NegationExpand(),
                SemanticLayer(hidden_units, method=hidden_method, tnorm=tnorm, estimation=estimation, normalize=normalize, activity_regularizer=activity_regularizer),
                *([BatchNormalization(), ActivationLayer('sigmoid')] if 'batch_norm' in train else []) 
            ])
        else:
            if 'input' in train and not layers:
                layers.append(TNormLayer('ginv_', dict(initializer='linear', regularizer=tnorm_regularizer, type='piecewise')))
            layers.extend([
                NegationExpand(),
                [
                    SemanticLayer(u, method=m, tnorm=tnorm, estimation=estimation, normalize=normalize, activity_regularizer=activity_regularizer)
                    for u, m in zip(hidden_units, hidden_method, strict=True)
                ],
                *([BatchNormalization(), ActivationLayer('sigmoid')] if 'batch_norm' in train else []) 
            ])
    if method == 'dense':
        layers.append(Dense(dataset[0].nclasses, activation='softmax'))
    elif method == 'propositional_dense':
        layers.extend([
            NegationExpand(),
            PropositionalDense(dataset[0].nclasses, signed=False, use_bias=True, use_negation=False),
            BatchNormalization(),
            ActivationLayer('softmax')
            # ProbabilizeLayer(dict(regularizer=tnorm_regularizer, type='piecewise'))
        ])
    else:
        if 'input' in train and not layers:
            layers.append(TNormLayer('ginv_', dict(initializer='linear', regularizer=tnorm_regularizer, type='piecewise')))
        layers.extend([
            NegationExpand(),
            SemanticLayer(dataset[0].nclasses, method=method, tnorm=tnorm, estimation=estimation, normalize=normalize, activity_regularizer=activity_regularizer),
            *([BatchNormalization(), ActivationLayer('sigmoid')] if 'batch_norm' in train else []), 
            # BatchNormalization(),
            # ActivationLayer('softmax')
            # ActivationLayer('sigmoid'),
            ProbabilizeLayer(tnorm=dict(regularizer=tnorm_regularizer, type='piecewise') if 'output' in train else None)
        ])
    return Sequential(layers, operation_config=operation_config), dataset


