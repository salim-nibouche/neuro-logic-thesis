
import os, warnings

import numpy as np, pandas as pd

from functools import reduce, partial
from collections import defaultdict, OrderedDict
from diskcache import Cache
from time import sleep as _sleep_

from .ontology import Ontology, PartialOntology, BaseOntology

from ..logic.fuzzy import as_tnorm, AdditiveTNorm
from ..utils.nlp import FasttextModel
from ..utils.tqdm import tqdm
from ..utils.resource import ncpu
from ..utils.data import DATA_PATH, save, load
from ..utils.debug import verbose_wrap
from ..utils.file_lock import Lock
from ..utils.identifier import bytes_encode, bytes_decode, to_bytes
from ..utils import deep_copy, sorted_tuple

ONTOLOGY_PATH = os.path.join(DATA_PATH, 'ontology')
CACHE_PATH = os.path.join(DATA_PATH, 'ontology_cache')
CACHE_DEFAULT_SETTINGS = dict(
    eviction_policy='least-recently-used', 
    size_limit=2**35
)

def _process_params_(hp):
    
    hp = deep_copy(hp)
    cache_key = []
    
    paths = hp['file_name']
    if isinstance(paths, str):
        paths = [paths]
    hp['file_name'] = [os.path.join(ONTOLOGY_PATH, path) for path in paths]
    cache_key.append(sorted_tuple(paths))
    
    hp.setdefault('abs', False)
    if not isinstance(hp['abs'], bool):
        raise ValueError
    cache_key.append(hp['abs'])
    
    hp['label'] = tuple(label_col) if (label_col := hp.get('label')) is not None else ()
    cache_key.append(hp['label'])
    
    vfilter = dict(vfilter) if (vfilter := hp.get('vsubgraph')) is not None else {}
    vfilter = {
        key: [tuple(x) if isinstance(x, list) else x for x in value] 
        for key, value in vfilter.items()
    }
    hp['vsubgraph'] = vfilter
    cache_key.append(sorted_tuple((key, tuple(value)) for key, value in vfilter.items()))
    
    efilter = dict(efilter) if (efilter := hp.get('esubgraph')) is not None else {}
    efilter = {
        key: [tuple(x) if isinstance(x, list) else x for x in value] 
        for key, value in efilter.items()
    }
    hp['esubgraph'] = efilter
    cache_key.append(sorted_tuple((key, tuple(value)) for key, value in efilter.items()))
    
    hp.setdefault('vinfo', None)
    cache_key.append(sorted_tuple(vinfo) if (vinfo := hp['vinfo']) is not None else None)
    
    hp.setdefault('einfo', None)
    cache_key.append(sorted_tuple(einfo) if (einfo := hp['einfo']) is not None else None)
    
    return hp, tuple(cache_key)

def _retrieve_or_cache_(cache, cache_key, fun, lifespan=240, sleep=0.3):
    while True:
        if cache_key in cache:
            try:
                return cache[cache_key]
            except KeyError:
                pass
        else:
            lock_path = os.path.join(CACHE_PATH, bytes_encode(to_bytes(hash(cache_key))) + '.lock')
            lock = Lock(lock_path, lifespan=lifespan)
            if lock.acquire(block=False):
                try:
                    if cache_key in cache:
                        warnings.warn('item at cache %r computed without locking' % cache_key)
                        return cache[cache_key]
                    cache[cache_key] = result = fun()
                    return result
                finally:
                    lock.release()
        _sleep_(sleep)

def _construct_cached_(hp, cache_key):
    O = reduce(BaseOntology.__or__, map(load, hp['file_name']))
    O = Ontology(O.drop_partial_edges())
    if hp['abs']:
        O = abs(O)
    if hp['label']:
        O.v['label'] = sum(
            (O.v[col] for col in hp['label']), 
            pd.Series(np.repeat('', len(O.v)), index=O.v.index)
        )
    filt = {}
    if hp['vsubgraph']:
        filt['v'] = hp['vsubgraph']
    if hp['esubgraph']:
        filt['e'] = hp['esubgraph']
    if hp['vinfo'] is not None:
        filt['vinfo'] = hp['vinfo']
    if hp['einfo'] is not None:
        filt['einfo'] = hp['einfo']
    if filt:
        O = O.filter(**filt)
    O._cache_key = cache_key
    return O

def _get_cache_():
    return Cache(CACHE_PATH)

@verbose_wrap
def construct(hp, checkpoint=None, verbose=0, ncpu=ncpu):
    verbose('process parameters')
    hp, cache_key = _process_params_(hp)
    verbose('load and merge canonical ontologies')
    cache_settings = {} if os.path.isdir(CACHE_PATH) else CACHE_DEFAULT_SETTINGS
    with Cache(CACHE_PATH, **cache_settings) as cache:
        O = _retrieve_or_cache_(cache, cache_key, partial(_construct_cached_, hp, cache_key))
    if len(hp.get('min_degree', ())) > 0 or len(hp.get('max_degree',())) > 0:
        verbose('computing degree map')
        degree = O.degree()
        filt = tuple(
            (O.v[col] != val) | (degree >= min_degree)
            for col, val, min_degree in hp.get('min_degree', ())
        )
        filt += tuple(
            (O.v[col] != val) | (degree < max_degree)
            for col, val, max_degree in hp.get('max_degree',())
        )
        O = O[filt]
    verbose('computing base distances')
    if 'distance' not in O.e.keys():
        O.e['distance'] = 1.
    if hp.get('base_distance'):
        distance_dic = defaultdict(lambda:defaultdict(lambda:1.))
        for item in hp['base_distance']:
            for value in item['values']:
                distance_dic[item['column']][tuple(value) if isinstance(value, list) else value] *= item['distance']
        for col in distance_dic.keys():
            if col == 'tag':
                O.e['distance'] *= O.e.index.get_level_values('tag').map(distance_dic[col])
            else:
                O.e['distance'] *= O.e[col].map(distance_dic[col])
    verbose.close()
    return O



