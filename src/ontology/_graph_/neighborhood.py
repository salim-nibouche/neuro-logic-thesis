
import warnings, random, builtins
import numpy as np, pandas as pd, graph_tool.all as gt
from itertools import tee, chain, islice, product
from collections import defaultdict

from ...logic.fuzzy import AdditiveTNorm, ProductTNorm, as_tnorm, _numpy_, _fill_na_
from ...logic.integral import _measure_dict_, _integral_dict_, as_restriction, Measure, Integral, as_meta_integral, as_meta_measure
from ...utils.math import mod_hash
from ...utils.collection import SetProduct, SetProductCollection
from ...utils.resource import ncpu
from ...utils.multiprocessing import mp_imap, get_context
from ...utils import hashable, identity, rpartial
from ...utils.debug import verbose_wrap

class DijkstraNeighborhood:
    @classmethod
    def _process_isubset_(cls, O, subset):
        if subset is not None:
            subset = cls._process_subset_(O, subset)
            if not isinstance(subset, (set, frozenset)):
                subset = set(subset)
            if not(subset <= O.node_set()):
                raise KeyError
            subset = np.where(O.v.index.map(subset.__contains__).values)[0]
        return subset
    @classmethod
    def _process_distance_weight_(cls, O, gen, distance, weight):
        if distance is None and weight is None:
            distance = 1.
        if distance is None == weight is None:
            raise ValueError
        if distance is None:
            if hashable(weight) and not isinstance(weight, float) and weight in O.e.keys():
                weight = O.e[weight]
            distance = gen.g(weight)
        if weight is None:
            if hashable(distance) and not isinstance(distance, float) and distance in O.e.keys():
                distance = O.e[distance]
            elif isinstance(distance, (list, tuple)):
                distance_dic = defaultdict(lambda:defaultdict(lambda:1.))
                distance_params = distance
                distance = np.ones(len(O.e))
                for item in distance_params:
                    if isinstance(item, str):
                        distance *= O.e[item].values
                    else:
                        item = dict(item)
                        for value in item['values']:
                            if isinstance(value, list): 
                                value = tuple(value)
                            distance_dic[item['column']][value] *= item['distance']
                for col in distance_dic.keys():
                    if col == 'tag':
                        distance *= O.e.index.get_level_values('tag').map(distance_dic[col]).values
                    else:
                        distance *= O.e[col].map(distance_dic[col]).values
                distance = pd.Series(distance, index=O.e.index, name='distance')
            weight = gen.ginv(distance)
        return distance, weight
    properties=frozenset({
        'o', 'tnorm', 'distance', 'weight', 'source', 'target', 'subset', 'dual', 'max_dist', 
        'dtype', 'verbose', 'processes', 'chunksize', 'pchild_method'
    })
    def __init__(
        self, O, tnorm='hamacher', distance=None, weight=None, 
        source=None, subset=None, dual=False, max_dist=None, dtype='float32',
        verbose=0, processes=ncpu, chunksize=100, pchild_method=None
    ):
        self._gen = gen = as_tnorm(tnorm, type=AdditiveTNorm)
        self._subset = subset = type(self)._process_isubset_(O, subset)
        target = O.v.index if subset is None else O.v.index[subset]
        super().__init__(O, source=source, target=target, dtype=dtype)
        self._distance, self._weight = type(self)._process_distance_weight_(
            O, gen, distance, weight
        )
        self._dual = dual
        self._max_dist = max_dist
        self._verbose, self._processes, self._chunksize, self._pchild_method = (
             verbose, processes, chunksize, pchild_method
        )
    def set(self, **kwargs):
        if 'distance' in kwargs and 'weight' in kwargs:
            raise ValueError
        super().set(**kwargs)
    def __reversed__(self):
        return self(dual=not self.dual)
    @property
    def T(self):
        return self(source=self.target, target=self.source, dual=not self.dual)
    @property
    def shallow(self):
        other = object.__new__(type(self))
        for attr in ('_gen', '_distance', '_weight', '_dual', '_max_dist', '_subset'):
            setattr(other, attr, getattr(self, attr))
        return other
    def g(self, weight):
        return self._gen.g(weight)
    def ginv(self, distance):
        return self._gen.ginv(distance)
    @property
    def distance(self):
        return self._distance
    @distance.setter
    def distance(self, value):
        self._distance, self._weight = type(self)._process_distance_weight_(
            self._o, self._gen, value, None
        )
    @property
    def weight(self):
        return self._weight
    @weight.setter
    def weight(self, value):
        self._distance, self._weight = type(self)._process_distance_weight_(
            self._o, self._gen, None, weight
        )
    @property
    def tnorm(self):
        return self._gen
    @tnorm.setter
    def tnorm(self, value):
        self._gen = gen = as_tnorm(value, type=AdditiveTNorm)
        self._distance, self._weight = type(self)._process_distance_weight_(
            self._o, gen, self._distance, None
        )
    @property
    def dual(self):
        return self._dual
    @dual.setter
    def dual(self, value):
        self._dual = bool(value)
    @property
    def max_dist(self):
        m, M = self._max_dist, self.g(0)
        return (M if np.isfinite(M) else m) if m is None else (M if m > M else m)
    @max_dist.setter
    def max_dist(self, value):
        self._max_dist = value
    @property
    def subset(self):
        return self._subset
    @subset.setter
    def subset(self, value):
        O = self._o
        self._subset = type(self)._process_isubset_(O, value)
        self._target = O.v.index if value is None else O.v.index[self._subset]
    @property
    def target(self):
        return self._target
    @target.setter
    def target(self, value):
        O = self._o
        self._target = type(self)._process_subset_(O, value, 'target')
        if value is not None:
            subset = set(self._target)
            if not(subset <= O.node_set()):
                raise KeyError
            self._subset = np.where(O.v.index.map(subset.__contains__).values)[0]
        else:
            self._subset = None
    @property
    def verbose(self):
        return self._verbose
    @verbose.setter
    def verbose(self, value):
        self._verbose = value
    @property
    def processes(self):
        return self._processes
    @processes.setter
    def processes(self, value):
        self._processes = value
    @property
    def chunksize(self):
        return self._chunksize
    @chunksize.setter
    def chunksize(self, value):
        self._chunksize = value
    @property
    def pchild_method(self):
        return self._pchild_method
    @pchild_method.setter
    def pchild_method(self, value):
        self._pchild_method = value
    def iter_distance(self, source):
        return self.o.dijkstra_distance_row_iterator(
            source=source, target=self.target, distance=self.distance, 
            dual=self.dual, max_dist=self.max_dist, dtype=self.dtype,
            verbose=self.verbose, processes=self.processes, 
            chunksize=self.chunksize, pchild_method=self.pchild_method
        )
    def iter(self, source):
        return map(self.ginv, self.iter_distance(source))
    def __iter__(self):
        return self.iter(self.source)
    def __getitem__(self, source):
        if isinstance(source, slice):
            if source != slice(None):
                raise NotImplementedError
            source = self.source
        if hashable(source):
            source = [source]
        if len(source) < len(self.target):
            weight = list(self.iter(source))
            if len(weight) == 1:
                return pd.Series(weight[0], index=pd.Index(self.target, name='target'), name=source[0])
            return pd.DataFrame(
                np.stack(weight, axis=-1), 
                columns=pd.Index(source, name='source'), 
                index=pd.Index(self.target, name='target')
            )
        else:
            weight = self(source=self.target, target=source, dual=not self.dual)[self.target].transpose()
            weight.index.name = 'source'
            weight.columns.name = 'target'
            return weight

class ExponentialDijkstraNeighborhood(DijkstraNeighborhood):
    def __init__(
        self, O, u=0, scale=1, distance=None, weight=None, 
        source=None, subset=None, dual=False, max_dist=None, dtype='float32',
        verbose=0, processes=ncpu, chunksize=100, pchild_method=None
    ):
        tnorm = as_tnorm('aczel-alsina', u=u, scale=scale)
        super().__init__(
            O, tnorm, distance=distance, weight=weight, source=source, 
            subset=subset, dual=False, max_dist=max_dist, dtype=dtype, 
            verbose=verbose, processes=processes, chunksize=chunksize, pchild_method=pchild_method
        )

@verbose_wrap
def neighborhood(
        O, source, weight=None, distance=None, tnorm='product', max_dist=None, 
        verbose=0, processes=ncpu, chunksize=100, pchild_method=None
    ):
    tnorm = as_tnorm(tnorm, type=AdditiveTNorm)
    if weight is None and distance is None:
        distance = 1.
    if weight is None == distance is None:
        raise ValueError
    if weight is not None:
        if hashable(weight) and weight in O.e.keys():
            weight = O.e[weight]
        distance = tnorm.g(weight)
    d = O.dijkstra_distance(
        source, distance=distance, max_dist=max_dist, verbose=verbose,
        processes=processes, chunksize=chunksize, pchild_method=pchild_method
    )
    d = d.to_frame()
    d['weight'] = tnorm.ginv(d['distance'].values)
    return d

_similarity_default_ = {
    'residuum' : 'product',
    'conjonction' : None,
    'dual' : (False,False,False),
    'integral' : 'choquet',
    'measure' : {'name':'probability', 'atom': 'uniform', 'transform': 'identity'},
    'bound' : None,
    'power' : 1,
    'type' : 'float16'
}
_neighborhood_default_ = {
    'tnorm' : 'hamacher',
    'subset' : None,
    'max_dist' : None
}
_normalize_default_ = {
    'degree': {'u': 0, 'min_degree' : 1, 'dual':False},
    'proba': {'dual':False},
    'sphere': {'step':0.2, 'scale':'log'}
}
_optimize_memory_default_ = {
    'com' : False,
    'split': 'auto',
    'search' : 'local',
    'sample_size' : np.infty
}

def _set_default_(dic, default):
    result = default.copy()
    if dic:
        result.update(dic)
    return result

@verbose_wrap
def neighborhood_similarity(
        O, source=None, target=None, couples=None, vertices=None, dict_cache=None,
        weight=None, distance=None, normalize=False, similarity=None, neighborhood=None, 
        explainability=False, cache=None, optimize_memory=False, return_generator=False, 
        processes=ncpu, openmp_num_threads=1, chunksize=100, pchild_method=None, verbose=0, num_couples=None
    ):
    G = O.gt
    
    verbose('process arguments')
    if openmp_num_threads is None:
        openmp_num_threads = gt.openmp_get_num_threads()
    (
        weight, distance, vertices, couples, couples_len, 
        similarity, neighborhood, normalize, processes, optimize_memory, cache,
        input_data, dist_processes, _normalize_
    ) = _process_arguments_(
        O, weight, distance, vertices, source, target, couples, num_couples,
        similarity, neighborhood, normalize, processes, openmp_num_threads, optimize_memory, cache
    )
    if dict_cache is True:
        dict_cache = {}
    if dict_cache is not None:
        dict_cache_manager = get_context(pchild_method).Manager() if processes > 1 else builtins
        dict_cache['neighborhood'] = neighborhood
    
    dual = similarity['dual']
    
    tqdm_kwargs = {'verbose': verbose}
    if couples_len is not None:
        tqdm_kwargs['total'] = couples_len
    
    ## without memory optimization
    if not optimize_memory:
        
        oriented_vertices = [(v,False) for v in vertices]
        if any(dual[:2]) or dict_cache is not None:
            oriented_vertices.extend((v,True) for v in vertices)
        
        if len(cache) > 0:
            verbose('unpack cache')
            input_data_, distances, normalize_, norm, dual_ = cache
            del cache[:]
            if (input_data != 'distance' or input_data_ != 'distance' 
                    or set(distances.keys())!=set(vertices) 
                    or any(dual_) != any(dual[:2])):
                verbose('recompute distances')
                del distances
                distances = list(mp_imap(
                    _neighbor_distances_, oriented_vertices,
                    const_args=(G, O.vindex, distance, neighborhood, openmp_num_threads),
                    processes=dist_processes, chunksize=chunksize, verbose=verbose, method=pchild_method
                ))
                distances = dict(zip(oriented_vertices, distances))
            if dict_cache is not None:
                dict_cache['distance'] = distances
                distances = dict_cache_manager.dict(distances)
            if (input_data != 'distance' or input_data_ != 'distance'
                   or normalize_ != normalize
                   or (norm is not None and set(norm.keys()) != set(vertices))
                   or dual_[0] != dual[0]):
                del norm
                if _normalize_ is not None:
                    verbose('recompute norm')
                    norm = list(mp_imap(
                        _normalize_['function'], vertices, const_args=(G, O.vindex, *_normalize_['args']), 
                        const_kwargs={**_normalize_['kwargs'], 'distances':distances, 'dual':dual[0], 'neighborhood':neighborhood},
                        processes=_normalize_['processes'], chunksize=chunksize, verbose=verbose, method=pchild_method
                    ))
                    norm = dict(zip(vertices, norm))
                else:
                    norm = None
            if dict_cache is not None and norm is not None:
                    dict_cache['norm'] = norm
                    norm = dict_cache_manager.dict(norm)
        else:
            verbose('compute distances')
            distances = list(mp_imap(
                _neighbor_distances_, oriented_vertices, 
                const_args=(G, O.vindex, distance, neighborhood, openmp_num_threads),
                processes=dist_processes, chunksize=chunksize, verbose=verbose, method=pchild_method
            ))
            distances = dict(zip(oriented_vertices, distances))
            if dict_cache is not None:
                dict_cache['distance'] = distances
                distances = dict_cache_manager.dict(distances)
                
            if _normalize_ is not None:
                verbose('compute norm')
                norm = list(mp_imap(
                    _normalize_['function'], vertices, const_args=(G, O.vindex, *_normalize_['args']),
                    const_kwargs={**_normalize_['kwargs'], 'distances':distances, 'dual':dual[0], 'neighborhood':neighborhood},
                    processes=_normalize_['processes'], chunksize=chunksize, verbose=verbose, method=pchild_method
                ))
                norm = dict(zip(vertices, norm))
                if dict_cache is not None:
                    dict_cache['norm'] = norm
                    norm = dict_cache_manager.dict(norm)
            else:
                norm = None
        
        cache.extend([input_data, distances, normalize, norm, dual[:2]])
        
        verbose('compute weights')
        weights = list(mp_imap(
            _neighbor_weights_from_distances_, oriented_vertices,
            const_args=(distances, G, neighborhood),
            processes=processes, chunksize=chunksize, verbose=verbose, method=pchild_method
        ))
        weights = dict(zip(oriented_vertices, weights))
        
        if dict_cache is not None:
            dict_cache['weight'] = weights
            weights = dict_cache_manager.dict(weights)
            dict_cache['measure'] = dict_cache_manager.dict()
            dict_cache['integral'] = dict_cache_manager.dict()
            dict_cache['measure_atoms'] = dict_cache_manager.dict()
        
        verbose('compute rows')
        vertex_list = O.v.index if explainability else None
        sim = mp_imap(
            _neighbor_similarity_row_, couples,
            const_args=(G, neighborhood, weights, norm, explainability, dict_cache, vertex_list),
            const_kwargs=similarity, processes=processes, chunksize=chunksize,
            method=pchild_method, **tqdm_kwargs
        )
        
    ## with memory optimization
    else:
        com = bool(optimize_memory.pop('com'))
        split = optimize_memory.pop('split')
        
        op_queue = _compute_opertations_queue_(couples, vertices, 
            optimize_memory, chunksize, cache, verbose and not com)
        
        if not com:
            
            verbose('compute operation queue')
            
            if len(cache) == 0:
                for _ in op_queue:
                    pass
            
            operations, inmemory = cache
            operations = [op for op in operations if not isinstance(op, _New_Vertex_)]
            vertex_order = [op[0] for op in operations if isinstance(op, _Del_Vertex_)]
            
            weights = {}
            norm = {} if _normalize_ is not None else None
            
            gt_num_threads = gt.openmp_get_num_threads()
            gt.openmp_set_num_threads(1)
            
            try:
                if split == 'auto':

                    if dict_cache is not None:
                        dict_cache['distance'] = dict_cache_manager.dict()
                        dict_cache['weight'] = dict_cache_manager.dict()
                        dict_cache['norm'] = dict_cache_manager.dict()
                        dict_cache['measure'] = dict_cache_manager.dict()
                        dict_cache['integral'] = dict_cache_manager.dict()
                        dict_cache['measure_atoms'] = dict_cache_manager.dict()

                    verbose('compute rows')
                    sim = mp_imap(
                        _neighbor_similarity_operation_, operations,
                        const_args=(
                            vertex_order,
                            weights, norm, explainability,
                            G, O.vindex, distance, neighborhood,
                            _normalize_, similarity,
                            dict_cache, O.v.index if explainability else None
                        ),
                        processes=processes, method=pchild_method,
                        chunksize=min(
                            max(len(operations)//(2*processes), 100), 
                            10**6 if optimize_memory['search']=='global' 
                            else inmemory
                        ),
                        verbose=verbose
                    )
                    sim = filter(lambda x: x is not None, sim)

                else:
                    raise NotImplementedError
            finally:
                gt.openmp_set_num_threads(gt_num_threads)
        
        else:
            raise NotImplementedError
    
    if return_generator:
        return sim
    
    verbose('create and return output dataframe')
    
    df = pd.DataFrame(
        sim, 
        columns = [
            'source', 'target', 'score', '>_inclusion', '<_inclusion',
            *(
                col % i for col in ('common_%d', '<_missing_%d', '>_missing_%d') 
                for i in range(1,explainability+1)
            )
        ]
    )
    df.set_index(['source','target'], inplace = True)
    for col in ['score', '>_inclusion', '<_inclusion']:
        df[col] = df[col].astype('float')
    
    if dict_cache is not None:
        for key in dict_cache:
            if not isinstance(dict_cache[key], (dict, Neighborhood)):
                dict_cache[key] = dict(dict_cache[key])
    return df


def _process_arguments_(
        O, weight, edge_dist, vertices, source, target, couples, couples_len,
        similarity, neighborhood, normalize, processes, openmp_num_threads, optimize_memory, cache
    ):
    
    if (source is not None or target is not None) and couples is not None:
        raise ValueError
    if couples is None:
        if target is None or source is None: vertices = O.v.index
        if target is None: target = O.v.index
        if source is None: source = O.v.index
        couples = product(source, target)
        couples_len, old_couples_len = len(source) * len(target), couples_len
        if old_couples_len is not None and old_couples_len != couples_len:
            warnings.warn('wrong num_couples provided: %d instead of %d' % (
                old_couples_len, couples_len
            ))
        if vertices is not None: vertices = set(chain(source, target))
    else:
        try:
            couples_len, old_couples_len = len(couples), couples_len
            if old_couples_len is not None and old_couples_len != couples_len:
                warnings.warn('wrong num_couples provided: %d instead of %d' % (
                    old_couples_len, couples_len
                ))
        except TypeError:
            pass
    if vertices is None:
        if isinstance(couples, (list, tuple, set, dict, np.ndarray, pd.Series, pd.Index)):
            vertices = list(set(chain.from_iterable(couples)))
        elif isinstance(couples, SetProductCollection.Union):
            vertices = list(set.union(*chain.from_iterable(couples._products)))
        elif isinstance(couples, SetProduct):
            vertices = list(set.union(couples._source, couples._target))
        else:
            couples, couples_copy = tee(couples)
            vertices = list(set(chain.from_iterable(couples_copy)))
    
    G = O.gt
    
    dist_processes = max(processes // openmp_num_threads, 1)
    
    if cache is None:
        cache = []
    
    similarity = _set_default_(similarity, _similarity_default_)
    
    normalize = None if not normalize else {'method': normalize} if isinstance(normalize, str) else normalize
    if normalize:
        normalize = _set_default_(normalize, _normalize_default_[normalize['method']])
        normalize_kwargs = normalize.copy()
        normalize_method = normalize_kwargs.pop('method')
    
    optimize_memory = None if not optimize_memory else _set_default_(optimize_memory, _optimize_memory_default_)
    if optimize_memory and optimize_memory['split'] not in {'auto', 'linear', 'lattice'}:
        warnings.warn('Unknown split method %s ; defaults to `auto`'%repr(optimize_memory['split']))
        optimize_memory['split'] = 'auto'
    
    input_data = 'neighborhood'
    if isinstance(neighborhood, DijkstraNeighborhood):
        if edge_dist is not None or weight is not None:
            raise ValueError
        edge_dist = neighborhood.distance
        weight = neighborhood.weight
    else:
        if not isinstance(neighborhood, dict):
            neighborhood = dict(neighborhood)
        if edge_dist is not None:
            if 'distance' in neighborhood:
                raise ValueError
            neighborhood['distance'] = edge_dist
            input_data = 'distance'
        elif weight is not None:
            if 'weight' in neighborhood:
                raise ValueError
            neighborhood['weight'] = weight
            input_data = 'weight'
    neighborhood = DijkstraNeighborhood(O, **neighborhood).shallow
    edge_dist = O.gt_ep(neighborhood.distance, 'double')
    weight = O.gt_ep(neighborhood.weight, 'double')
    
    mlog = ProductTNorm._g
    
    if not normalize:
        _normalize_ = None
    elif normalize_method == 'degree':
        if 'u' in normalize_kwargs:
            normalize_kwargs['gamma'] = np.exp(-np.exp(normalize_kwargs.pop('u')))
        min_degree = normalize_kwargs.pop('min_degree')
        norm_dual = bool(normalize_kwargs.pop('dual')) != bool(similarity['dual'][0])
        degree = G.degree_property_map('out' if not norm_dual else 'in', weight=weight).fa
        degree = np.maximum(np.array(degree), min_degree)
        degree = dict(zip(O.v.index, degree))
        degree = O.e.index.get_level_values('source' if not norm_dual else 'target').map(degree.__getitem__)
        min_degree = np.min(degree)
        gamma = normalize_kwargs.pop('gamma') if min_degree > 1 else normalize_kwargs.pop('gamma') * min_degree
        degree_weight = gamma / degree
        _normalize_ = {
            'function': _normalize_degree_,
            'args': (O.gt_ep(mlog(degree_weight), 'double'), O.gt_ep(mlog(gamma), 'double')),
            'kwargs': normalize_kwargs | {'openmp_num_threads': openmp_num_threads},
            'processes': dist_processes
        }
    elif normalize_method == 'proba':
        norm_dual = bool(normalize_kwargs.pop('dual')) != bool(similarity['dual'][0])
        degree = G.degree_property_map('out' if not norm_dual else 'in', weight=weight).fa
        degree = dict(zip(O.v.index, degree))
        degree = O.e.index.get_level_values('source' if not norm_dual else 'target').map(degree.__getitem__)
        proba = np.array(weight.fa) / (degree + 1e-10) + 1e-10
        _normalize_ = {
            'function': _normalize_proba_,
            'args': (O.gt_ep(mlog(proba), 'double'),),
            'kwargs': normalize_kwargs | {'openmp_num_threads': openmp_num_threads},
            'processes': dist_processes
        }
    elif normalize_method == 'sphere':
        _normalize_ = {
            'function': _normalize_sphere_,
            'args': (edge_dist, neighborhood.max_dist),
            'kwargs': normalize_kwargs | {'openmp_num_threads': openmp_num_threads},
            'processes': processes
        }
    else:
        raise NotImplementedError
    
    if not isinstance(similarity['integral'], (tuple, list)):
        similarity['integral'] = (similarity['integral'],)
    similarity['measure'] = dict(similarity['measure']) | similarity.pop('meta_measure', {})
    atom = similarity['measure'].pop('atom', 'uniform')
    transform = similarity['measure'].pop('transform', None)
    similarity['measure'] = as_meta_measure(**similarity['measure'])
    similarity['integral'] = as_meta_integral(similarity['integral'][0], similarity['measure'], *similarity['integral'][1:])
    match atom:
        case 'uniform' | {'type': 'uniform'}:
            if (subset := neighborhood.subset) is not None:
                atom = np.ones(len(subset), dtype=similarity['type'])
            else:
                atom = np.ones(len(O.v.index), dtype=similarity['type'])
        case ('centrality', name, {**kwargs}) | {'type': 'centrality', 'name': name, **kwargs}:
            max_value = kwargs.pop('max', None)
            min_value = kwargs.pop('min', None)
            ctransform = kwargs.pop('transform', None)
            negate = kwargs.pop('negate', True)
            kwargs.setdefault('dtype', similarity['type'])
            kwargs['processes'] = processes
            match name:
                case 'pagerank' | 'closeness' | 'katz' | 'local_clustering':
                    c = O.centrality(name, **kwargs).values
                case 'betweenness':
                    c, _ = O.centrality(name, **kwargs)
                    c = c.values
                case 'eigenvector':
                    _, c = O.centrality(name, **kwargs)
                    c = c.values
                case 'hits':
                    raise NotImplementedError
                case 'trust_transitivity' | 'eigentrust':
                    raise NotImplementedError
                case 'extended_clustering':
                    raise NotImplementedError
                case _:
                    raise NotImplementedError
            if (subset := neighborhood.subset) is not None:
                c = c[subset]
            c = _fill_na_(c)
            match ctransform:
                case None | 'identity' | ('identity',):
                    ctransform = identity
                case ('power', power):
                    ctransform = rpartial(np.power, power)
                case ('restriction', restriction, u):
                    if not isinstance(restriction, Restriction):
                        if isinstance(restriction, str):
                            restriction = {'name': restriction}
                        if not isinstance(restriction, dict):
                            restriction = dict(restriction)
                        restriction = as_restriction(**restriction)
                    ctransform = rpartial(restriction.power, u)
                case _:
                    raise ValueError
            cmin, cmax = np.min(c), np.max(c)
            if cmin == cmax:
                c = np.ones_like(c)
            elif max_value is not None or min_value is not None:
                if max_value is None: max_value = cmax
                if min_value is None: min_value = cmin
                c = min_value + (max_value - min_value) * ((c - cmin) / (cmax - cmin))
            atom = ctransform(1 - c if negate else c)
        case ('degree', {**kwargs}) | {'type': 'degree', **kwargs}:
            max_value = kwargs.pop('max', None)
            min_value = kwargs.pop('min', None)
            ctransform = kwargs.pop('transform', 'inverse')
            negate = kwargs.pop('negate', True)
            degree = O.degree(**kwargs).values
            if (subset := neighborhood.subset) is not None:
                degree = degree[subset]
            match ctransform:
                case 'linear' | ('linear',):
                    c = 1 - degree / np.max(degree)
                case 'inverse' | ('inverse',):
                    c = 1 / np.maximum(degree, 1)
                case ('power', power):
                    c = np.power(np.maximum(degree, 1), -power)
                case ('tnorm', tnorm):
                    tnorm = as_tnorm(tnorm, type=AdditiveTNorm)
                    c = 1 - tnorm.ginv(degree)
                case _:
                    raise ValueError
            if not negate:
                c = 1 - c
            cmin, cmax = np.min(c), np.max(c)
            if cmin == cmax:
                c = np.ones_like(c)
            elif max_value is not None or min_value is not None:
                if max_value is None: max_value = cmax
                if min_value is None: min_value = cmin
                c = min_value + (max_value - min_value) * ((c - cmin) / (cmax - cmin))
            atom = c
        case _:
            raise ValueError
    match transform:
        case None | 'identity' | ('identity',):
            transform = identity
        case ('power', power):
            transform = rpartial(np.power, power)
        case ('restriction', restriction, u):
            if not isinstance(restriction, Restriction):
                if isinstance(restriction, str):
                    restriction = {'name': restriction}
                if not isinstance(restriction, dict):
                    restriction = dict(restriction)
                restriction = as_restriction(**restriction)
            transform = rpartial(restriction.power, u)
        case _:
            raise ValueError
    similarity['measure'] = (transform, atom)
    
    if similarity['conjonction'] is None:
        similarity['conjonction'] = similarity['residuum']
    for key in ('residuum', 'conjonction'):
        similarity[key] = as_tnorm(similarity[key], type=AdditiveTNorm)
    if similarity['bound']:
        similarity['bound'] = (*similarity['bound'][:2], as_tnorm(similarity['bound'][2], type=AdditiveTNorm))
    
    return (
        weight, edge_dist, vertices, couples, couples_len,
        similarity, neighborhood, normalize, processes, optimize_memory, cache,
        input_data, dist_processes, _normalize_
    )


def _neighbor_distances_(source, G, vindex, edge_dist, neighborhood, openmp_num_threads):
    source, dual = source
    isource = vindex[source]
    if dual:
        G.set_reversed(True)
    gt_num_threads = gt.openmp_get_num_threads()
    gt.openmp_set_num_threads(openmp_num_threads)
    try:
        d = gt.shortest_distance(
            G, source=isource, target=None, directed=True, 
            weights=edge_dist, max_dist=neighborhood.max_dist
        )
    finally:
        gt.openmp_set_num_threads(gt_num_threads)
        if dual:
            G.set_reversed(False)
    d = np.array(d.fa).astype('float32')
    if neighborhood.subset is not None:
        d = d[neighborhood.subset]
    return d

def _neighbor_weights_(source, G, vindex, edge_dist, neighborhood, openmp_num_threads):
    source, dual = source
    isource = vindex[source]
    if dual:
        G.set_reversed(True)
    gt_num_threads = gt.openmp_get_num_threads()
    gt.openmp_set_num_threads(openmp_num_threads)
    try:
        src_d =  gt.shortest_distance(
            G, source=isource, target=None, directed=True, 
            weights=edge_dist, max_dist=neighborhood.max_dist
        )
    finally:
        gt.openmp_set_num_threads(gt_num_threads)
        if dual:
            G.set_reversed(False)
    src_d = np.array(src_d.fa).astype('float32')
    if neighborhood.subset is not None:
        src_d = src_d[neighborhood.subset]
    src_weight = neighborhood.ginv(src_d)
    return src_weight

def _neighbor_weights_from_distances_(source, distances, G, neighborhood):
    return neighborhood.ginv(distances[source])

def _normalize_degree_(source, G, vindex, degree_mlog, correction_mlog, 
        distances=None, dual=False, neighborhood=None, openmp_num_threads=1):
    isource = vindex[source]
    if dual:
        G.set_reversed(True)
    gt_num_threads = gt.openmp_get_num_threads()
    gt.openmp_set_num_threads(openmp_num_threads)
    try:
        degree_mlog = gt.shortest_distance(
            G, source=isource, target=None, directed=True, 
            weights=degree_mlog, max_dist=None, negative_weights=False
        )
        correction_mlog = gt.shortest_distance(
            G, source=isource, target=None, directed=True, 
            weights=correction_mlog, max_dist=None, negative_weights=False
        )
    finally:
        gt.openmp_set_num_threads(gt_num_threads)
        if dual:
            G.set_reversed(False)
    degree_mlog = np.array(degree_mlog.fa).astype('float32')
    correction_mlog = np.array(correction_mlog.fa).astype('float32')
    norm = np.exp(- degree_mlog + correction_mlog)
    if neighborhood.subset is not None:
        norm = norm[neighborhood.subset]
    return norm / np.max(norm)

def _normalize_proba_(source, G, vindex, proba_mlog,
        distances=None, dual=False, neighborhood=None, openmp_num_threads=1):
    isource = vindex[source]
    if dual:
        G.set_reversed(True)
    gt_num_threads = gt.openmp_get_num_threads()
    gt.openmp_set_num_threads(openmp_num_threads)
    try:
        proba_mlog = gt.shortest_distance(
                G, source=isource, target=None, directed=True, 
                weights=proba_mlog, max_dist=None, negative_weights=False
            )
    finally:
        gt.openmp_set_num_threads(gt_num_threads)
        if dual:
            G.set_reversed(False)
    proba_mlog = np.array(proba_mlog.fa).astype('float32')
    norm = np.exp(-proba_mlog)
    if neighborhood.subset is not None:
        norm = norm[neighborhood.subset]
    return norm / np.max(norm)

def _normalize_sphere_(source, G, vindex, edge_dist, max_dist, step=0.2, scale='log',
        distances=None, dual=False, neighborhood=None, openmp_num_threads=1):
    if distances is None or (source,dual) not in distances:
        isource = vindex[source]
        if dual:
            G.set_reversed(True)
        gt_num_threads = gt.openmp_get_num_threads()
        gt.openmp_set_num_threads(openmp_num_threads)
        try:
            src_d =  gt.shortest_distance(
                G, source=isource, target=None, directed=True, 
                weights=edge_dist, max_dist=max_dist
            )
        finally:
            gt.openmp_set_num_threads(gt_num_threads)
            if dual:
                G.set_reversed(False)
        src_d = np.array(src_d.fa).astype('float32')
        if neighborhood.subset is not None:
            src_d = src_d[neighborhood.subset]
    else:
        src_d = distances[source, dual]
    if scale in {'log', 'logarithmic'}:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            src_d = np.log(src_d)
    elif scale in {'linear', 'identity'} or scale is None:
        pass
    elif callable(scale):
        src_d = scale(src_d)
    else:
        raise NotImplementedError
    assert not np.any(np.isnan(src_d))
    key = mod_hash(src_d, step)
    key_unique, hist = np.unique(key, return_counts=True)
    hist = dict(zip(key_unique,hist))
    norm = 1 / np.vectorize(hist.__getitem__)(key)
    return norm / np.max(norm)

def _neighbor_similarity_row_(x, G, neighborhood, weights, norm, explainability, dict_cache, vertices,
    residuum=ProductTNorm, conjonction=ProductTNorm, dual=(False,False,False),
    integral=None, measure=None, bound=None, power=1, type='float16'):
    
    source, target = x
    source_, target_ = x
    
    source_, target_ = (source_, dual[0]), (target_, dual[0])
    source, target = (source, dual[1]), (target, dual[1])
    
    weights_source, weights_target = weights[source], weights[target]
    weights_source_, weights_target_ = weights[source_], weights[target_]
    
    source_measure = weights_source_.copy()
    target_measure = weights_target_.copy()
    
    imp_out = residuum[weights_source_, weights_target]
    imp_in = residuum[weights_target_, weights_source]
    
    transform, atom = measure
    source_chi = [atom] + ([norm[source[0]]] if norm is not None else [])
    target_chi = [atom] + ([norm[target[0]]] if norm is not None else [])
    integral_source = integral(transform(source_measure), *source_chi)
    integral_target = integral(transform(target_measure), *target_chi)
    
    if dict_cache is not None:
        if source[0] not in dict_cache['measure']:
            dict_cache['measure'][source[0]] = source_measure
            dict_cache['integral'][source[0]] = integral_source
            dict_cache['measure_atoms'][source[0]] = [transform(source_measure), *source_chi]
        if target[0] not in dict_cache['measure']:
            dict_cache['measure'][target[0]] = target_measure
            dict_cache['integral'][target[0]] = integral_target
            dict_cache['measure_atoms'][target[0]] = [transform(target_measure), *target_chi]
    
    sim_out = 1-integral_source(1-imp_out)
    sim_in = 1-integral_target(1-imp_in)
    
    if power != 1:
        sim_out = sim_out ** power
        sim_in  = sim_in  ** power
    if bound is not None:
        sim_out = bound[2](1-bound[2](1-sim_out, 1-bound[0]), bound[1])
        sim_in  = bound[2](1-bound[2](1-sim_in,  1-bound[0]), bound[1])
    
    sim_all = conjonction(sim_out, sim_in)
    
    sim_out, sim_in, sim_all = map(getattr(np,type), (sim_out, sim_in, sim_all))
    
    if explainability:
        out_func = 1-integral_source.explain(1-imp_out)
        in_func  = 1-integral_target.explain(1-imp_in)
        expl = []
        for func in [
                conjonction(conjonction.cast(out_func), conjonction.cast(in_func)),
                conjonction(conjonction.cast(out_func), conjonction.cast(1-in_func)), 
                conjonction(conjonction.cast(1-out_func), conjonction.cast(in_func))]:
            partition = np.argpartition(func, list(range(-explainability,0)))
            top_matches_indexes = list(reversed(partition[-explainability:]))
            top_vertices = (
                vertices[top_matches_indexes] 
                if neighborhood.subset is None
                else vertices[neighborhood.subset[top_matches_indexes]]
            )
            top_matches = list(zip(
                top_vertices, 
                getattr(np,type)(func[top_matches_indexes])
            ))
            expl += top_matches
    else:
        expl = []
    
    if dual[2]:
        return [*x, sim_all, sim_in, sim_out] + expl
    else:
        return [*x, sim_all, sim_out, sim_in] + expl

class _Operation_(tuple):
    pass
class _New_Vertex_(_Operation_):
    pass
class _Compute_Edge_(_Operation_):
    pass
class _Del_Vertex_(_Operation_):
    pass

def _set_edge_order_(inmemory, remaining, 
                     edges, edge_dic, vertex_dic, cache, verbose, print_step="1%", 
                     sample_size=np.infty, search='global'):
    
    if isinstance(print_step, str):
        print_step = print_step.strip()
        if print_step[-1] == '%':
            print_step = int(np.ceil(len(remaining)/100*float(print_step[:-1])))
        else:
            print_step = int(print_step)
    
    _i_ = 0
    inmemory_length = 0
    inmemory_max = 0
    
    inmemory_history = []
    
    while len(inmemory) != 0 or len(remaining) != 0:
        
        if search == 'local':
            if len(inmemory) == 0:
                inmemory.add(remaining.pop())
            search_space = list(inmemory)
        else:
            if search != 'global':
                warnings.warn('Wrong search method %s. Global search chosen by default.'%repr(search))
            search_space = list(inmemory|remaining)
        
        if len(search_space) > sample_size:
            search_space = random.sample(search_space, sample_size)
        
        i = np.argmin([len(vertex_dic[x] - inmemory) for x in search_space])
        v = search_space[i]
        e = edge_dic[v] & edges
        
        new = (vertex_dic[v] & remaining) - {v}
        
        for w in vertex_dic[v] - {v}:
            vertex_dic[w].remove(v)
        if v in vertex_dic[v]:
            vertex_dic[v].remove(v)
        
        edges.difference_update(e)
        if v in inmemory:
            inmemory.remove(v)
        else:
            remaining.remove(v)
        inmemory.update(new)
        remaining.difference_update(new)
        
        def other(f):
            return f[0] if f[1] == v else f[1]
        e = list(sorted(e, key=other))
        
        yield _New_Vertex_((v,))
        yield from (_Compute_Edge_(f) for f in e if other(f) not in new)
        for w in sorted(new):
            yield _New_Vertex_((w,))
        yield from (_Compute_Edge_(f) for f in e if other(f) in new)
        yield _Del_Vertex_((v,))
        
        inmemory_history.append(len(inmemory))
        if verbose > 0:
            _i_ += 1
            if _i_ % print_step == 0:
                print('\rinmemory = %d    remaining = %d'%(len(inmemory),len(remaining)) + ' '*6, end='', flush=True)
    
    inmemory_history = np.array(inmemory_history)
    
    if verbose > 0 and _i_ > 0:
        print('\ninmemory_mean = %d +/- %d    inmemory_max = %d'%(inmemory_history.mean(), inmemory_history.std(), inmemory_history.max()), flush=True)
    
    cache[1] = min(int(inmemory_history.mean() + inmemory_history.std()),
               int(inmemory_history.max()))

def _get_edge_set_(couples):
    if isinstance(couples, (list, tuple, set, np.ndarray, pd.Series, pd.core.indexes.base.Index)):
        return set(couples)
    else:
        couples, couples_copy = tee(couples)
        return set(couples_copy)

def _compute_opertations_queue_(couples, vertices, mem_op_kwargs, 
        chunksize, cache, verbose, print_step='1%'):
    
    if len(cache) == 0:
        cache.extend([[], chunksize])
    
    operations, inmemory = cache
    
    if len(operations) == 0:
        
        edge_set = _get_edge_set_(couples)
        
        vertex_dic = {v : set() for v in vertices}
        edge_dic = {v : set() for v in vertices}
        
        for s,t in edge_set:
            
            vertex_dic[s].add(t)
            vertex_dic[t].add(s)
            
            edge_dic[s].add((s,t))
            edge_dic[t].add((s,t))
        
        for op in _set_edge_order_(
                set(), set(vertices), edge_set.copy(), edge_dic, vertex_dic,
                cache, verbose, print_step=print_step, search=mem_op_kwargs['search'],
                sample_size=mem_op_kwargs['sample_size']):
            operations.append(op)
            yield op
        
        operations_set = set(map(tuple,operations))
        operations_set_ = edge_set | {(x,) for x in vertices}
        
        assert operations_set == operations_set_, (set(islice(operations_set - operations_set_,10)), 
                                                   set(islice(operations_set_ - operations_set,10)))
        
        del operations_set, operations_set_, edge_dic, vertex_dic, edge_set
        
        inmemory = cache[1]
    else:
        yield from operations

def _neighbor_similarity_operation_(op, vertex_order,
        weights, norm, explainability, G, vindex, edge_dist, neighborhood,
        _normalize_, similarity, dict_cache, vertices):
    
    dual = similarity['dual']
    
    if len(op) == 2:
        
        source, target = op
        
        oriented_vertices = [(source,False), (target,False)]
        if any(dual[:2]) or dict_cache is not None:
            oriented_vertices.extend([(source,True), (target,True)])
        
        distances = {}
        
        for v in oriented_vertices:
            if v not in weights:
                distances[v] = _neighbor_distances_(v, G, vindex, edge_dist, neighborhood, openmp_num_threads)
                weights[v] = _neighbor_weights_from_distances_(v, distances, G, neighborhood)
        
        for v in [source, target]:
            if norm is not None and v not in norm:
                norm[v] = _normalize_['function'](
                    v, G, vindex, *_normalize_['args'], **_normalize_['kwargs'], 
                    distances=distances, dual=dual[0], neighborhood=neighborhood
                )
        
        if dict_cache is not None:
            for v in oriented_vertices:
                if v not in dict_cache['weight']:
                    dict_cache['weight'][v] = weights[v]
                if v not in dict_cache['distance']:
                    dict_cache['distance'][v] = distances[v]
            for v in [source, target]:
                if 'norm' in dict_cache and v not in dict_cache['norm']:
                    dict_cache['norm'][v] = norm[v]
        
        return _neighbor_similarity_row_(
            op, G, neighborhood, weights, norm, explainability, dict_cache, vertices, **similarity
        )
    
    else:
        
        v, = op
        
        if not True:
            weights.pop((v,False), None)
            weights.pop((v,True), None)
            if norm is not None:
                norm.pop(v, None)
        
        else:
            i = vertex_order.index(v)
            to_remove = vertex_order[:i+1]
            vertex_order = vertex_order[i+1:]
            assert v in to_remove
            for w in to_remove:
                weights.pop((w,False), None)
                weights.pop((w,True), None)
                if norm is not None:
                    norm.pop(w, None)
        
        return None

