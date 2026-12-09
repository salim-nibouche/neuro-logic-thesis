
import numpy as np, pandas as pd, warnings
import graph_tool.all as gt
from collections import defaultdict
from functools import partial
from ..util import get_dtype, fillna
from ...utils.collection import SetProduct, SetProductCollection
from ...utils.multiprocessing import mp_imap, ncpu
from ...utils import hashable

_dtype_to_ctype = defaultdict(lambda: 'python::object')
_dtype_to_ctype.update({
    'b': 'bool',
    'i': 'int64_t',
    'u': 'int64_t',
    'f': 'double',
    'S': 'string',
    'U': 'string'
})
_dtype_default = defaultdict(lambda: None)
_dtype_default.update({
    'b': False,
    'i': 0,
    'u': 0,
    'f': 0.,
    'S': b'',
    'U': ''
})
_ctype_alias = {
    'uint8_t': 'bool',
    'short': 'int16_t',
    'int': 'int32_t',
    'long': 'int64_t',
    'long long': 'int64_t',
    'float': 'double',
    'object': 'python::object'
}
class _WeakKey:
    def __init__(self, obj):
        self.id = id(obj)
    def __hash__(self):
        return hash(self.id)
    def __eq__(self, other):
        return self.id == other.id
class PropertyManager:
    def __init__(self, ontology, graph, type):
        from weakref import WeakKeyDictionary, WeakValueDictionary, ref
        self._t = type
        self._o = ref(ontology)
        self._g = ref(graph)
        self._o_cache = WeakValueDictionary()
        self._g_cache = defaultdict(WeakKeyDictionary)
        self._hashable_cache = defaultdict(dict)
    @property
    def _df(self):
        return getattr(self._o(), self._t)
    @property
    def _df_dtype(self):
        return getattr(self._o(), '%sdtype' % self._t)
    @property
    def _new_gp(self):
        return getattr(self._g(), 'new_%sp' % self._t)
    def __call__(self, property, type=None):
        if hashable(property):
            if property in self._df.keys():
                dtype = self._df_dtype[property]
                property = self._df[property]
            else:
                dtype = np.dtype(property.__class__).kind
                if type is None:
                    type = _dtype_to_ctype[dtype]
                type = _ctype_alias.get(type, type)
                try:
                    return self._hashable_cache[type][property]
                except KeyError:
                    result = self._new_gp(type, val=property)
                    self._hashable_cache[type] = {property: result}
                    return result
        else:
            dtype = ...
        key = _WeakKey(property)
        if (
                dtype is ...
            and isinstance(property, pd.Series)
            and not (property.index == (index := self._df.index)).all()
            ):
            property = property.loc[index]
        if isinstance(property, (pd.Series, np.ndarray)):
            dtype = property.dtype.kind if dtype is ... else dtype
        else:
            dtype = get_dtype(property)
        if type is None:
            type = _dtype_to_ctype[dtype]
        type = _ctype_alias.get(type, type)
        cache = True
        if key in self._o_cache:
            try:
                return self._g_cache[type][key]
            except KeyError:
                for stored_key in self._o_cache.keys():
                    if stored_key == key:
                        key = stored_key
                        break
                else:
                    raise KeyError
        else:
            try:
                self._o_cache[key] = property
            except TypeError:
                cache = False
        if isinstance(property, (pd.Series, np.ndarray)):
            if not isinstance(property, pd.Series):
                property = pd.Series(property)
            property = property.where((~property.isna()) & (property != ''), _dtype_default[dtype])
            result = self._new_gp(type, vals=property.values)
        else:
            property = list(map(partial(fillna, _dtype_default[dtype]), property))
            result = self._new_gp(type, vals=property)
        if cache:
            self._g_cache[type][key] = result
        return result

def dijkstra_distance(
    O, source=None, target=None, couples=None, distance=None, max_dist=None, filter_inf=False, dual=False,
    dtype='float32', verbose=0, processes=ncpu, chunksize=100, **kwargs
):
    if couples is not None and (source is not None or target is not None):
        raise ValueError
    kwargs['method'] = kwargs.pop('pchild_method', None)
    G = O.gt
    distance = O.gt_ep(1. if distance is None else distance, 'double')
    if isinstance(couples, SetProduct):
        source, target = couples._source, couples._target
        couples = None
    if couples is not None:
        if isinstance(couples, SetProductCollection.Union):
            iproducts = tuple(
                (
                    set(map(O.vindex.__getitem__, s)), 
                    set(map(O.vindex.__getitem__, t))
                )
                for s,t in couples._products
            )
            index_couples = SetProductCollection(*iproducts).expanded.union
            if index_couples.expand_axis == 1:
                index_couples = index_couples.dual
                dual_ = True
                dual = not dual
            else:
                dual_ = False
            groups = list(index_couples.iterlines())
        else:
            index_couples = np.array([
                [O.vindex[source], O.vindex[target]]
                for source, target in couples
            ], dtype='int32')
            if len(np.unique(index_couples[:, 0])) > len(np.unique(index_couples[:, 1])):
                index_couples = np.flip(index_couples, axis=1)
                dual_ = True
                dual = not dual
            else:
                dual_ = False
            indices = np.unique(index_couples, axis=0)
            source_indices, split_indices = np.unique(indices[:, 0], return_index=True)
            target_groups = np.split(indices[:, 1], split_indices[1:])
            groups = list(zip(source_indices, target_groups, strict=True))
            del source_indices, target_groups, split_indices
        d = mp_imap(
            _shortest_distance_couples_, groups,
            const_args=(G, distance, max_dist, dual, filter_inf, dtype),
            processes=processes, chunksize=chunksize, verbose=verbose, **kwargs
        )
        columns = ['source', 'target', 'distance'] if not dual_ else ['target', 'source', 'distance']
        if filter_inf:
            d = [[], [], []]
            for source, targets, distances in d:
                d[0].append(np.repeat(source, len(targets)).astype('int32'))
                d[1].append(targets)
                d[2].append(distances)
            for i in range(3):
                d[i] = np.concatenate(d[i])
            d = dict(zip(columns, d))
            d['source'] = O.v.index[d['source'].values]
            d['target'] = O.v.index[d['target'].values]
            return d.set_index(['source', 'target'])['distance']
        elif isinstance(couples, (set, dict, SetProductCollection.Union)):
            d = [[], [], []]
            for (source, targets), distances in zip(groups, d):
                d[0].append(np.repeat(source, len(targets)).astype('int32'))
                d[1].append(targets)
                d[2].append(distances)
            for i in range(3):
                d[i] = np.concatenate(d[i])
            d = dict(zip(columns, d))
            d = pd.DataFrame(d)
            d['source'] = O.v.index[d['source'].values]
            d['target'] = O.v.index[d['target'].values]
            d = d.set_index(['source', 'target'])['distance']
            return d
        else:
            d = {
                (source, target): dist
                for (source, targets), distances in zip(groups, d) 
                for target, dist in zip(targets, distances)
            }
            d = [d[source, target] for source, target in index_couples]
            index = pd.MultiIndex.from_tuples(map(tuple, couples), names=['source', 'target'])
            d = pd.Series(d, name='distance', index=index, dtype=dtype)
            return d
    elif source is not None and hashable(source) and target is not None and hashable(target):
        return np.dtype(dtype).type(gt.shortest_distance(
            G, source=O.vindex[source], target=O.vindex[target], 
            directed=True, weights=distance, max_dist=max_dist
        ))
    else:
        if source is not None and hashable(source):
            source = [source]
        if target is not None and hashable(target):
            target = [target]
        if (source is not None and not len(source)) or (target is not None and not len(target)):
            return pd.Series(dtype=dtype, index=pd.MultiIndex.from_tuples([], names=['source', 'target']), name='distance')
        if (   (source is None and target is not None)
            or (source is not None and target is not None and len(target) < len(source))
            ):
            source, target = target, source
            dual_ = True
            dual = not dual
        else:
            dual_ = False
        source, source_indices = _process_source_indices_(O, source)
        target, target_indices = _process_target_indices_(O, target)
        args = (target_indices, G, distance, max_dist, dual, dtype)
        processes = min(processes, int(np.ceil(len(source_indices) / chunksize)))
        if not filter_inf:
            d = np.concatenate(list(mp_imap(
                _shortest_distance_, source_indices, const_args=args,
                processes=processes, chunksize=chunksize, verbose=verbose, **kwargs
            )))
            index_names = ['source', 'target'] if not dual_ else ['target', 'source']
            index = pd.MultiIndex.from_product([source, target], names=index_names)
            d = pd.Series(d, name='distance', index=index)
            if dual_:
                d = d.swaplevel('target', 'source').sort_index()
            return d
        else:
            args += (np.asarray(target),)
            frames = []
            items = mp_imap(
                _shortest_distance_filter_, source_indices, const_args=args,
                processes=processes, chunksize=chunksize, verbose=verbose, **kwargs
            )
            for s, df in zip(source, items):
                df['source'] = s
                frames.append(df)
            d = pd.concat(frames)
            if dual_:
                d = d.rename(columns={'source': 'target', 'target': 'source'})
            return d.set_index(['source', 'target'])['distance']

def dijkstra_distance_row_iterator(
    O, source=None, target=None, distance=None, max_dist=None, dual=False,
    dtype='float32', verbose=0, processes=ncpu, chunksize=100, **kwargs
):
    if isinstance(dtype, pd.SparseDtype):
        raise TypeError
    G = O.gt
    distance = O.gt_ep(1. if distance is None else distance, 'double')
    source_indices = list(map(O.vindex.__getitem__, source))
    target_indices = list(map(O.vindex.__getitem__, target))
    args = (target_indices, G, distance, max_dist, dual, dtype)
    kwargs['method'] = kwargs.pop('pchild_method', None)
    yield from mp_imap(
        _shortest_distance_, source_indices, const_args=args,
        processes=processes, chunksize=chunksize, verbose=verbose, **kwargs
    )

def _process_source_indices_(O, vertices):
        vertices = (
            O.nodes() if vertices is None
            else [vertices] if hashable(vertices)
            else np.unique(vertices)
        )
        indices = list(map(O.vindex.__getitem__, vertices))
        return vertices, indices

def _process_target_indices_(O, vertices):
    if vertices is None:
        vertices = O.nodes()
        indices = None
    elif hashable(vertices):
        vertices = [vertices]
        indices = [O.vindex[vertices]]
    else:
        vertices = np.unique(vertices)
        indices = list(map(O.vindex.__getitem__, vertices))
    return vertices, indices

def _shortest_distance_(source, target, G, distance, max_dist, dual, dtype):
    if dual:
        G.set_reversed(True)
    gt_num_threads = gt.openmp_get_num_threads()
    gt.openmp_set_num_threads(1)
    try:
        d = gt.shortest_distance(
            G, source=source, target=target, 
            directed=True, weights=distance, max_dist=max_dist
        )
    finally:
        gt.openmp_set_num_threads(gt_num_threads)
        if dual:
            G.set_reversed(False)
    d = np.array(d.fa if isinstance(d, gt.PropertyMap) else d).astype(dtype if dtype != 'sparse' else 'float')
    if dtype == 'sparse':
        d = pd.array(d, dtype=pd.SparseDtype('float', np.inf))
    return d

def _shortest_distance_filter_(source, target, G, distance, max_dist, dual, dtype, targets):
    if dual:
        G.set_reversed(True)
    gt_num_threads = gt.openmp_get_num_threads()
    gt.openmp_set_num_threads(1)
    try:
        d = gt.shortest_distance(
            G, source=source, target=target, 
            directed=True, weights=distance, max_dist=max_dist
        )
    finally:
        gt.openmp_set_num_threads(gt_num_threads)
        if dual:
            G.set_reversed(False)
    d = np.array(d.fa if isinstance(d, gt.PropertyMap) else d).astype(dtype)
    if np.all(filter := ~np.isinf(d)):
        return pd.DataFrame({'target': targets, 'distance': d})
    return pd.DataFrame({'target': targets[filter], 'distance': d[filter]})

def _shortest_distance_couples_(couples, G, distance, max_dist, dual, filter_inf, dtype):
    source, target = couples
    if dual:
        G.set_reversed(True)
    gt_num_threads = gt.openmp_get_num_threads()
    gt.openmp_set_num_threads(1)
    try:
        d = gt.shortest_distance(G, source=source, target=target, directed=True, weights=distance, max_dist=max_dist)
    finally:
        gt.openmp_set_num_threads(gt_num_threads)
        if dual:
            G.set_reversed(False)
    if filter_inf:
        d = np.array(d).astype(dtype)
        filt = np.isfinite(d)
        d = d[filt]
        target = target[filt]
        return source, target, d
    else:
        return np.array(d).astype(dtype)

def shortest_paths(O, source, target):
    return pd.DataFrame([O.v.index[path] for path in gt.topology.all_shortest_paths(O.gt, O.vindex[source], O.vindex[target])]).drop_duplicates().values

def shortest_paths_view(O, source, target):
    paths = pd.DataFrame([O.v.index[path] for path in gt.topology.all_shortest_paths(O.gt, O.vindex[source], O.vindex[target])]).drop_duplicates()
    edges = pd.concat([paths[[i, i+1]].rename(columns={i: 'source', i+1: 'target'}) for i in paths.columns[:-1]], axis=0, ignore_index=True).drop_duplicates()
    nodes = set(edges['source']) | set(edges['target'])
    edges = set(map(tuple, edges.values))
    return O[O.vfilter(vertex=nodes), pd.Series(O.e.index.droplevel('tag').map(edges.__contains__).values, index=O.e.index)]

def degree(O, dir='out', weight=None):
    weight_property = O.gt_ep(1. if weight is None else weight, type='double')
    degree = O.gt.degree_property_map(dir, weight=weight_property).fa
    degree = np.array(degree).astype('int' if weight is None else 'float')
    return pd.Series(degree, index=O.v.index, name=dir + '_degree')

def pagerank(O, damping=0.85, pers=None, weight=None, epsilon=1e-06, max_iter=None, dtype='float32'):
    if pers is not None:
        pers = O.gt_vp(pers, 'double')
    if weight is not None:
        weight = O.gt_ep(weight, 'double')
    vp = gt.pagerank(
        O.gt, damping=damping, pers=pers, weight=weight, 
        epsilon=epsilon, max_iter=max_iter
    )
    return pd.Series(np.array(vp.fa).astype(dtype), index=O.v.index, name='pagerank')

def betweenness(O, pivots=None, weight=None, norm=True, dtype='float32'):
    if weight is not None:
        weight = O.gt_ep(weight, 'double')
    vp, ep = gt.betweenness(O.gt, pivots=pivots, weight=weight, norm=norm)
    return (
        pd.Series(np.array(vp.fa).astype(dtype), index=O.v.index, name='vertex_betweenness'),
        pd.Series(np.array(ep.fa).astype(dtype), index=O.e.index, name='edge_betweenness')
    )

def closeness(O, weight=None, source=None, norm=True, harmonic=False, dtype='float32'):
    if weight is not None:
        weight = O.gt_ep(weight, 'double')
    if source is not None:
        source = O.vindex[source]
    vp = gt.closeness(
        O.gt, weight=weight, source=source, 
        norm=norm, harmonic=harmonic
    )
    return pd.Series(np.array(vp.fa).astype(dtype), index=O.v.index, name='closeness')
    
def eigenvector(O, weight=None, epsilon=1e-06, max_iter=None, dtype='float32'):
    if weight is not None:
        weight = O.gt_ep(weight, 'double')
    ee, x = gt.eigenvector(O.gt, weight=weight, epsilon=epsilon, max_iter=max_iter)
    return np.dtype(dtype).type(ee), pd.Series(np.array(x.fa).astype(dtype), index=O.v.index, name='eigenvector')

def katz(O, alpha=0.01, beta=None, weight=None, epsilon=1e-06, max_iter=None, norm=True, dtype='float32'):
    if beta is not None:
        beta = O.gt_vp(beta, 'double')
    if weight is not None:
        weight = O.gt_ep(weight, 'double')
    vp = gt.katz(
        O.gt, alpha=alpha, beta=beta, weight=weight, 
        epsilon=epsilon, max_iter=max_iter, norm=norm
    )
    return pd.Series(np.array(vp.fa).astype(dtype), index=O.v.index, name='katz')

def hits(O, weight=None, epsilon=1e-06, max_iter=None, dtype='float32'):
    if weight is not None:
        weight = O.gt_ep(weight, 'double')
    ee, x, y = gt.hits(O.gt, weight=weight, epsilon=epsilon, max_iter=max_iter)
    return (
        np.dtype(dtype).type(ee), 
        pd.Series(np.array(x.fa).astype(dtype), index=O.v.index, name='hits_authority'), 
        pd.Series(np.array(y.fa).astype(dtype), index=O.v.index, name='hits_hub')
    )

def eigentrust(O, trust_map, norm=False, epsilon=1e-06, max_iter=0, ret_iter=False, dtype='float32'):
    if trust_map is not None:
        trust_map = O.gt_ep(trust_map, 'double')
    vp = gt.eigentrust(
        O.gt, trust_map, norm=norm, 
        epsilon=epsilon, max_iter=max_iter, ret_iter=ret_iter
    )
    return pd.Series(np.array(vp.fa).astype(dtype), index=O.v.index, name='eigentrust')

def trust_transitivity(O, trust_map, source=None, target=None, dtype='float32'):
    if trust_map is not None:
        trust_map = O.gt_ep(trust_map, 'double')
    isource = O.vindex[source] if source is not None else None
    itarget = O.vindex[target] if target is not None else None
    vp = gt.trust_transitivity(O.gt, trust_map, source=isource, target=itarget)
    if source is None and target is None:
        index = pd.MultiIndex.from_product([O.v.index, O.v.index], names=['source', 'target'])
        return pd.Series(
            np.concatenate([np.array(v, dtype=dtype) for v in vp]),
            index=index, name='trust_transitivity'
        )
    elif source is None:
        index = pd.MultiIndex.from_product([O.v.index, [target]], names=['source', 'target'])
        return pd.Series(np.array(vp.fa).astype(dtype), index=O.v.index, name='trust_transitivity')
    elif target is None:
        index = pd.MultiIndex.from_product([[source], O.v.index], names=['source', 'target'])
        return pd.Series(np.array(vp.fa).astype(dtype), index=O.v.index, name='trust_transitivity')
    else:
        return np.dtype(dtype).type(vp)

def local_clustering(O, weight=None, undirected=True, dtype='float32'):
    if weight is not None:
        weight = O.gt_ep(weight, 'double')
    vp = gt.local_clustering(O.gt, weight=weight, undirected=undirected)
    return pd.Series(np.array(vp.fa).astype(dtype), index=O.v.index, name='local_clustering')

def global_clustering(O, weight=None, ret_counts=False, sampled=False, m=1000, dtype='float32'):
    if weight is not None:
        weight = O.gt_ep(weight, 'double')
    return np.dtype(dtype).type(gt.global_clustering(
        O.gt, weight=weight, ret_counts=ret_counts, 
        sampled=sampled, m=m
    ))

def extended_clustering(O, max_depth=3, undirected=True, dtype='float32'):
    vps = gt.extended_clustering(O.gt, max_depth=max_depth, undirected=undirected)
    return pd.DataFrame(
        {'extended_clustering_%d' % (i + 1) : np.array(vp.fa).astype(dtype) for i, vp in enumerate(vps)},
        index=O.v.index
    )

_centrality_dict_ = {
'pagerank': pagerank,
'betweenness': betweenness,
'closeness': closeness,
'eigenvector': eigenvector,
'katz': katz,
'hits': hits,
'eigentrust': eigentrust,
'trust_transitivity': trust_transitivity,
'local_clustering': local_clustering,
'global_clustering': global_clustering,
'extended_clustering': extended_clustering,
}

def centrality(O, name, *args, processes=ncpu, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gt_num_threads = gt.openmp_get_num_threads()
        gt.openmp_set_num_threads(processes)
        try:
            return _centrality_dict_[name](O, *args, **kwargs)
        finally:
            gt.openmp_set_num_threads(gt_num_threads)



