
import numpy as np
import pandas as pd

from .hierarchical import divisive_tree, _hybrid_divide_

from ...utils.multiprocessing import mp_imap
from ...utils.debug import Debug
from ...utils.resource import ncpu

from hdbscan import HDBSCAN

def worker(item, kwargs):
    
    i,(I,X) = item
    
    hdb = HDBSCAN(**kwargs)
    hdb.fit(X)
    
    return pd.Series([((i,x) if x != -1 else -1) for x in hdb.labels_], index=I)

def hybrid_hdbscan(
        X, max_size=np.infty, max_childs=5, 
        cluster_metric='inertia',
        n_jobs=min(5,ncpu), ncpu=ncpu, pchild_method=None, verbose=0,
        **kwargs):
    
    debug = Debug(bool(verbose))
    
    if max_size is None:
        max_size = np.infty
    
    debug('k-means\n')
    
    tree = divisive_tree(
        _hybrid_divide_, tuple(range(len(X))), 
        ncpu=ncpu//n_jobs, pchild=pchild_method,
        args=(X, max_size, max_childs, cluster_metric, n_jobs)
    )
    
    debug('\nhdbscan clustering\n')
    
    series = pd.Series().append(list(mp_imap(
        worker, enumerate((I,X[I]) for I in map(list,tree.outer_nodes())), const_args=(kwargs,),
        processes=ncpu, chunksize=1, print_step='1%', total=len(tree.outer_nodes())
    )))
    
    noise_indexes = series.index[series == -1]
    series[noise_indexes] = np.stack(
        [
            np.full(len(noise_indexes), -1), 
            np.arange(len(noise_indexes))
        ], axis=1
    ).tolist()
    series[noise_indexes] = series[noise_indexes].apply(tuple)
    
    dic = dict(map(reversed, enumerate(series.unique())))
    series = series.apply(dic.__getitem__)
    
    return series.sort_index().tolist()
