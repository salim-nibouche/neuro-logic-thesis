
import numpy as np
import pandas as pd

from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.metrics import pairwise_distances

import scipy.cluster.hierarchy as shc
import scipy.spatial.distance as scipy_distance

from itertools import product, repeat, combinations, islice
from heapq import nsmallest 

from .metric import ClusterMetric

from ...utils.tree import Tree, divisive_tree, agglomerative_tree
from ...utils import sorted_tuple, rpartial, join_sorted, hashable
from ...utils.multiprocessing import mp_imap_unordered, mp_imap, get_context
from ...utils.tqdm import Tqdm, tqdm
from ...utils.debug import Debug
from ...utils.resource import ncpu

from time import sleep

def _distance_(couple, metric):
    return getattr(scipy_distance, metric)(*couple)


def cluster_distance(x, y, method='complete', metric='euclidean', n_jobs=ncpu, verbose=0):
    
    if len(x)*len(y) >= 10**6:
        x = np.asarray(x)
        y = np.asarray(y)

        chunksize = 10000
        chunks = ((x[i*chunksize:(i+1)*chunksize], y[j*chunksize:(j+1)*chunksize])
            for i in range(int(np.ceil(len(x)/chunksize)))
            for j in range(int(np.ceil(len(y)/chunksize))))
    else:
        chunks = ((x,y),)
    
    if method == 'single':
        chunk_distances = (
            np.min(pairwise_distances(i, Y=j, metric=metric, n_jobs=n_jobs))
            for i,j in chunks
        )
        return min(chunk_distances)
    elif method == 'complete':
        chunk_distances = (
            np.max(pairwise_distances(i, Y=j, metric=metric, n_jobs=n_jobs))
            for i,j in chunks
        )
        return max(chunk_distances)
    elif method == 'average':
        chunk_distances = (
            np.sum(pairwise_distances(i, Y=j, metric=metric, n_jobs=n_jobs))
            for i,j in chunks
        )
        return sum(chunk_distances) / (len(x) * len(y))
    elif method == 'centroid':
        centroids = (
            np.mean(x, axis=0, keepdims=False),
            np.mean(y, axis=0, keepdims=False)
        )
        return _distance_(centroids, metric)
    elif method == 'ward':
        centroids = (
            np.mean(x, axis=0, keepdims=False),
            np.mean(y, axis=0, keepdims=False)
        )
        return (_distance_(centroids, metric) 
            * np.sqrt(2*len(x)*len(y)/(len(x)+len(y))))
    else:
        raise NotImplementedError(method)

def cluster_distance_(x, y, method='complete', metric='euclidean'):
    
    if not callable(metric):
        metric = rpartial(_distance_, metric)
    
    if method == 'single':
        return min(map(metric, product(x,y)))
    elif method == 'complete':
        return max(map(metric, product(x,y)))
    elif method == 'average':
        return sum(map(metric, product(x,y))) / (len(x) * len(y))
    elif method == 'centroid':
        centroids = (np.mean(z, axis=0, keepdims=False) for z in (x,y))
        return metric(tuple(centroids))
    elif method == 'ward':
        centroids = (np.mean(z, axis=0, keepdims=False) for z in (x,y))
        return metric(centroids)*np.sqrt(2*len(x)*len(y)/(len(x)+len(y)))
    else:
        raise NotImplementedError(method)


_cumulative_methods_ = ['single', 'complete', 'average', 'weighted', 'centroid', 'median', 'ward']
_precomputable_methods_ = ['single', 'complete', 'average', 'weighted', 'centroid', 'median', 'ward']

def cluster_distance_from_precomputed(distance_matrix, method='complete'):
    
    if method == 'single':
        return np.min(distance_matrix)
    elif method == 'complete':
        return np.max(distance_matrix)
    elif method == 'average':
        return np.mean(distance_matrix)
    else:
        raise NotImplementedError


def cluster_distance_cumulative(d_km, d_lm, d_kl, k_len, l_len, m_len, method):
    """ return dist((kl), m) """
    match method:
        case 'single':
            return np.minimum(d_km, d_lm)
        case 'complete':
            return np.maximum(d_km, d_lm)
        case 'average':
            return (k_len * d_km + l_len * d_lm) / (k_len + l_len)
        case 'weighted':
            return (d_km + d_lm) / 2
        case 'centroid':
            kl_len = k_len + l_len
            return np.sqrt(
                (
                    k_len * d_km**2 + l_len * d_lm**2
                    - k_len * l_len / kl_len * d_kl**2
                )
                /   kl_len
            )
        case 'median':
            return np.sqrt(d_km**2 / 2 + d_lm**2 / 2 - d_kl**2 / 4)
        case 'ward':
            return np.sqrt(
                (
                    (k_len + m_len)  * d_km**2
                    + (l_len + m_len) * d_lm**2
                    - m_len * d_kl**2
                )
                / (k_len + l_len + m_len)
            )
        case _:
            raise NotImplementedError

def _divide_(I, X, max_size, n_jobs):
    if len(I) > max_size:
        I = np.array(list(I))
        km = KMeans(
            n_clusters=2,
            # n_jobs=n_jobs
        )
        km.fit(X[I])
        I_1 = I[km.labels_ == 0]
        I_2 = I[km.labels_ == 1]
        return tuple(sorted(I_1)), tuple(sorted(I_2))
    else:
        return ()

def divisive_clustering_tree(X, /, *, max_size=1, method='complete', metric='euclidean', 
        n_jobs=min(5,ncpu), ncpu=ncpu, pchild_method=None, verbose=0):
    
    def loss_func(I):
        if tree.is_inner(I):
            I_1, I_2 = map(list, tree[I])
            return cluster_distance(X[I_1], X[I_2], method=method, metric=metric, 
                        n_jobs=ncpu, verbose=0)
        else:
            return 0
    
    debug = Debug(bool(verbose))
    
    debug('kmeans')
    tree = divisive_tree(
        _divide_, tuple(range(len(X))), 
        ncpu=ncpu//n_jobs, pchild=pchild_method,
        args=(X, max_size, n_jobs)
    )
    
    debug('loss')
    dist = {}
    loss = {node : 0 for node in tree.outer_nodes()}
    index = dict(map(reversed, enumerate(tree.outer_nodes())))
    
    def compute_dist(x,y):
        if x in index and y in index:
            x,y = sorted((x,y), key=index.__getitem__)
        elif x not in index:
            x,y = y,x
        k,l,m = *tree[y], x
        ki,li,mi = map(index.__getitem__, (k,l,m))
        km,lm,kl = map(sorted_tuple, ((ki,mi),(li,mi),(ki,li)))
        return cluster_distance_cumulative(
            dist[km], dist[lm], dist[kl], 
            len(X[list(k)]), len(X[list(l)]), len(X[list(m)]), 
            method)
    def get_loss(node):
        if node not in loss:
            loss[node] = compute_dist(*tree[node])
        return loss[node]
    
    iterator = tree.agglomerative_iterator(get_loss)
    
    for x,y in tqdm(iterable=combinations(iterator.nodes, 2), 
            total=len(iterator.nodes)*(len(iterator.nodes)-1)//2, verbose=verbose):
        x,y = sorted((x,y), key=index.__getitem__)
        i,j = map(index.__getitem__, (x,y))
        dist[i,j] = cluster_distance(X[list(x)], X[list(y)], 
            method=method, metric=metric, n_jobs=ncpu, verbose=0)
    for node in iterator.parents:
        loss[node] = dist[sorted_tuple(map(index.__getitem__, tree[node]))]
    
    while len(iterator.nodes) > 1:
        index[next(iterator)] = len(index)
        for x,y in combinations(iterator.nodes, 2):
            i,j = sorted_tuple(map(index.__getitem__, (x,y)))
            if (i,j) not in dist:
                dist[i,j] = compute_dist(x,y)
        for node in iterator.parents:
            if node not in loss:
                loss[node] = dist[sorted_tuple(map(index.__getitem__, tree[node]))]
    
    del debug
    
    tree.p['loss'] = tree.new_property(loss)
    tree.p['index'] = tree.new_property(index)
    tree.p['size'] = tree.apply(len)
    tree.p['label'] = tree.index().apply(lambda x: ''.join(map(str,x)))
    
    return tree

class AgglomerativeMerge:
    
    def __init__(self, X, d_matrix, size, max_step, max_size, max_loss, method, metric, 
            n_jobs, chunksize, verbose):
        self.X = X
        self.d_matrix = d_matrix
        self.size = size
        self.max_step = max_step
        self.max_size = max_size
        self.max_loss = max_loss
        self.method = method
        self.metric = metric
        self.n_jobs = n_jobs
        self.chunksize = chunksize
        self.verbose = verbose
        if max_step > 0:
            self.compute_dist()

            self.couples = set(combinations(range(len(X)), 2))
            self.new_couples = []
            self.best_couples = nsmallest(self.chunksize, self.couples, key=self.dist.__getitem__)
    
    def compute_dist(self):
        if self.d_matrix is None:
            d_matrix = pairwise_distances(self.X, metric=self.metric, n_jobs=self.n_jobs)
        else:
            d_matrix = self.d_matrix
        couples = map(sorted_tuple, combinations(range(len(self.X)),2))
        self.dist = {couple : d_matrix[couple] for couple in couples}
    
    def compute_distances(self, couples, cluster, tree):
        for i,j in couples:
            self.dist[i,j] = cluster_distance_(
                self.X[list(cluster[i])], self.X[list(cluster[j])],
                method=self.method, metric=self.metric
            )
    
    def stop_condition(self, remaining, cluster, tree, best_couple):
        return (
            sum(len(cluster[x]) for x in best_couple) > self.max_size
        or  self.dist[best_couple] > self.max_loss
        )
    
    def __call__(self, remaining, cluster, tree):
        if len(cluster) - len(self.X) >= self.max_step:
            return ()
        self.compute_distances(self.new_couples, cluster, tree)
        
        if self.best_couples:
            max_best_dist = max(map(self.dist.__getitem__, self.best_couples))
            new_best_couples = [x for x in self.new_couples if self.dist[x] <= max_best_dist]
            new_best_couples = (
                nsmallest(self.chunksize, new_best_couples, key=self.dist.__getitem__)
                if len(new_best_couples) > 2*self.chunksize
                else sorted(new_best_couples, key=self.dist.__getitem__)
            )
            self.best_couples = join_sorted(self.best_couples, new_best_couples, 
                key=self.dist.__getitem__)
            self.best_couples = list(islice(self.best_couples, self.chunksize))
            del max_best_dist, new_best_couples
        else:
            self.best_couples = nsmallest(self.chunksize, self.couples, key=self.dist.__getitem__)
        
        best_couple = self.best_couples[0]
        best_couple_set = set(best_couple)
        x,y = best_couple
        
        i = len(cluster)
        self.new_couples = [sorted_tuple((i,j)) for j in remaining if j not in best_couple_set]
        self.couples.difference_update((sorted_tuple((x,j)) for j in remaining))
        self.couples.difference_update((sorted_tuple((y,j)) for j in remaining))
        self.couples.update(self.new_couples)
        self.size[i] = self.size[x] + self.size[y]
        
        self.best_couples = [t for t in self.best_couples if x not in t and y not in t]
        
        if self.stop_condition(remaining, cluster, tree, best_couple):
            return ()
        else:
            return best_couple

class PrecomputableAgglomerativeMerge(AgglomerativeMerge):
    
    def compute_dist(self):
        if self.d_matrix is None:
            self.d_matrix = pairwise_distances(self.X, metric=self.metric, n_jobs=self.n_jobs)
        couples = map(sorted_tuple, combinations(range(len(self.X)),2))
        self.dist = {couple : self.d_matrix[couple] for couple in couples}
    
    def compute_distances(self, couples, cluster, tree):
        for i,j in couples:
            self.dist[i,j] = cluster_distance_from_precomputed(
                self.d_matrix[[[k] for k in cluster[i]], list(cluster[j])], 
                method=self.method
            )

class CumulativeAgglomerativeMerge(AgglomerativeMerge):
    
    def compute_dist(self):
        if self.d_matrix is None:
            d_matrix = pairwise_distances(self.X, metric=self.metric, n_jobs=self.n_jobs)
        else:
            d_matrix = self.d_matrix
        couples = map(sorted_tuple, combinations(range(len(self.X)),2))
        self.dist = {couple : d_matrix[couple] for couple in couples}
    
    def compute_distances(self, couples, cluster, tree):
        for i,j in couples:
            i,j = sorted_tuple((i,j))
            k,l,m = *tree[j], i
            km,lm,kl = map(sorted_tuple, ((k,m),(l,m),(k,l)))
            self.dist[i,j] = cluster_distance_cumulative(
                self.dist[km], self.dist[lm], self.dist[kl],
                self.size[k], self.size[l], self.size[m],
                self.method
            )

def agglomerative_clustering_tree(X, /, *, d_matrix=None, size=None,
        method='complete', metric='euclidean', max_step=np.infty, max_size=np.infty, max_loss=np.infty, 
        ncpu=ncpu, chunksize=None, verbose=0):
    
    if chunksize is None:
        chunksize = len(X)
    
    debug = Debug(bool(verbose))
    
    debug('agglomerate')
    size = (
        dict(enumerate(size)) 
        if size is not None 
        else {i:1 for i in range(len(X))}
    )
    
    merge = (
        CumulativeAgglomerativeMerge if method in _cumulative_methods_
        else PrecomputableAgglomerativeMerge if method in _precomputable_methods_
        else AgglomerativeMerge
    )
    merge = merge(X, d_matrix, size, max_step, max_size, max_loss, method, metric, 
        ncpu, chunksize, verbose)
    
    tree = agglomerative_tree(merge, list(range(len(X))), verbose=verbose)
    
    if tree.root is None:
        merge.dist[tree[None]] = np.infty
    
    debug('loss')
    tree.p['loss'] = tree.apply(lambda i: merge.dist[tree[i]] if tree.is_inner(i) else 0)
    del debug
    
    tree.p['size'] = tree.new_property(merge.size)
    tree.p['label'] = tree.index().apply(lambda x: ''.join(map(str,x)))
    
    return tree

def cut_tree(tree, loss='loss', height=None, num=None, chunksize=1000):
    if height is None == num is None:
        raise ValueError
    loss = tree.p[loss] if hashable(loss) else loss
    if height is not None:
        if not isinstance(height, (float,int)):
            raise TypeError
        parent_dic = tree.parent
        def is_cut_node(node):
            return (
                loss[node] <= height 
            and (node not in parent_dic or loss[parent_dic[node]] > height)
            )
        cut_nodes = set(filter(is_cut_node, tree.nodes()))
        remaining = cut_nodes.copy()
        while remaining:
            cut_nodes.difference_update(discard := list(tree.parents_iterator(remaining.pop())))
            remaining.difference_update(discard)
    else:
        if not isinstance(num, int):
            raise TypeError
        if num < 1:
            raise ValueError
        iterator = tree.agglomerative_iterator(loss, chunksize=chunksize)
        while len(iterator.nodes) > num:
            next(iterator)
        cut_nodes = iterator.nodes
        assert len(cut_nodes) == num
    subtrees = {cut_node : tree.sub_tree(cut_node) for cut_node in cut_nodes}
    cut_nodes = set.union(*(subtree.nodes() for subtree in subtrees.values()))
    tree = tree.copy()
    tree.tree = {node:childs for node,childs in tree.tree.items()
                    if node not in cut_nodes}
    return tree, subtrees


def tree_to_linkage(tree, chunksize=1000):
    
    nodes = list(tree.outer_nodes())
    nodes.extend(tree.agglomerative_iterator(tree.p['loss'], chunksize=chunksize))
    
    index = dict(map(reversed, enumerate(nodes)))
    
    Z = [
            [
                index[tree[n][0]], 
                index[tree[n][1]],
                tree.p['loss'][n],
                tree.p['size'][n]
            ]
        for n in nodes if tree.is_inner(n)]
    
    Z = np.array(Z)
    
    return Z, index

def linkage_to_tree(Z):
    tree = {}
    loss = {}
    size = {}
    for i,row in enumerate(Z):
        node = len(Z)+1+i
        assert row[0]%1 == 0. and row[1]%1 == 0. and row[3]%1 == 0. 
        tree[node] = (int(row[0]), int(row[1]))
        loss[node] = row[2]
        size[node] = int(row[3])
    t = Tree()
    t.tree = tree
    t.root = max(tree)
    t.p['loss'] = t.new_property(loss)
    t.p['size'] = t.new_property(size)
    t.p['loss'].update({node:0 for node in t.outer_nodes()})
    t.p['size'].update({node:1 for node in t.outer_nodes()})
    return t


def labels_to_tree(X, labels, root='', method='complete', metric='euclidean', 
                   n_jobs=ncpu, verbose=0):
    
    debug = Debug(bool(verbose))
    
    t = Tree()
    
    debug('tree')
    
    node_set = set.union(*(
            {label[:i] for i in range(len(root)+1, len(label)+1)
                    if label[:len(root)] == root and len(label) > len(root)}
        for label in labels))
    
    df = pd.DataFrame({'target': list(node_set)})
    df['source'] = df['target'].str.slice(stop=-1)
    
    t.tree = dict(df.groupby('source')['target'].apply(sorted_tuple))
    t.root = root
    
    debug('prop')
    
    loss = {label:0 for label in labels}
    size = {label:1 for label in labels}
    cluster = {label:[i] for i,label in enumerate(labels)}
    with Tqdm(total=len(t.tree), print_step='1%') as _p_:
        for node in filter(t.is_inner, t):
            loss[node] = cluster_distance(*(X[cluster[child]] for child in t[node]), 
                            method=method, metric=metric, n_jobs=n_jobs, verbose=verbose)
            cluster[node] = sum(map(cluster.get, t[node]), [])
            size[node] = len(cluster[node])
            for child in t[node]:
                del cluster[child]
            _p_.update()
    
    t.p['loss'] = t.new_property(loss)
    t.p['size'] = t.new_property(size)
    
    return t

def divisive_clustering(X, /, *, max_size=1, method='complete', metric='euclidean', 
        n_jobs=min(5,ncpu), ncpu=ncpu, pchild_method=None, verbose=0, linkage=True):
    debug = Debug(bool(verbose))
    debug('tree')
    tree = divisive_clustering_tree(X, max_size=max_size, method=method, metric=metric,
        n_jobs=n_jobs, ncpu=ncpu, pchild_method=pchild_method, verbose=verbose)
    debug('labels')
    labels = pd.Series(np.full(len(X), ''))
    for I in tree.outer_nodes():
        labels.iloc[list(I)] = tree.p['label'][I]
    labels = labels.values
    if linkage:
        debug('linkage')
        Z, index = tree_to_linkage(tree)
    del debug
    if linkage:
        return labels, tree, Z, index
    else:
        return labels, tree

    
def agglomerative_clustering(
    X, /, *, d_matrix=None, max_step=np.infty, max_size=np.infty, method='complete', metric='euclidean', 
    ncpu=ncpu, verbose=0, linkage=True
):
    debug = Debug(bool(verbose))
    debug('tree')
    tree = agglomerative_clustering_tree(
        X, d_matrix=d_matrix, max_step=max_step, max_size=max_size, method=method, metric=metric,
        ncpu=ncpu, verbose=verbose
    )
    debug('labels')
    labels = pd.Series(np.full(len(X), ''))
    for i, I in enumerate(tree.outer_nodes()):
        labels.iloc[list(I)] = tree.p['label'][i]
    labels = labels.values
    if linkage:
        debug('linkage')
        Z, index = tree_to_linkage(tree)
    del debug
    if linkage:
        return labels, tree, Z, index
    else:
        return labels, tree


def _agglomerative_(label, X, labels0, labels, loss, size, lock, method, metric):
    
    X_ = X[labels0==label]
    Z_ = shc.linkage(X_, method=method, metric=metric)
    tree_ = linkage_to_tree(Z_)
    tree_.p['label'] = tree_.index().apply(lambda x: ''.join(map(str,x)))
    labels_ = np.array(list(map(tree_.p['label'].get, range(len(X_)))))
    indices = np.where(labels0==label)[0]
    loss_ = {label+tree_.p['label'][node] : tree_.p['loss'][node] for node in tree_.nodes()}
    size_ = {label+tree_.p['label'][node] : tree_.p['size'][node] for node in tree_.nodes()}

    with lock:
        for i,j in enumerate(indices):
            labels[j] += labels_[i]
        loss.update(loss_)
        size.update(size_)

def hierarchical_clustering(X, /, *, max_size=np.infty, method='complete', metric='euclidean', 
        linkage=False, n_jobs=min(5,ncpu), ncpu=ncpu, pchild_method=None, verbose=0):
    
    debug = Debug(bool(verbose))
    
    if max_size is None:
        max_size = np.infty
    
    debug('divisive clustering')
    method_ = method if method not in {'weighted', 'median'} else 'ward'
    labels0, tree = divisive_clustering(X, max_size=max_size, method=method_, metric=metric, 
        linkage=False, n_jobs=n_jobs, ncpu=ncpu, pchild_method=pchild_method, verbose=verbose)
    
    debug('agglomerative clustering\n')
    
    loss = {tree.p['label'][node] : tree.p['loss'][node] for node in tree.nodes()}
    size = {tree.p['label'][node] : tree.p['size'][node] for node in tree.nodes()}
    
    labels = list(labels0.copy())
    context = get_context(pchild_method)
    manager = context.Manager()
    labels = manager.list(labels)
    loss = manager.dict(loss)
    size = manager.dict(size)
    list(mp_imap_unordered(_agglomerative_, set(labels0),
        const_args=(X, labels0, labels, loss, size, context.Lock(), method, metric),
        processes=ncpu, chunksize=1, method=pchild_method, verbose=verbose, print_step=1))
    labels = list(labels)
    loss = dict(loss)
    size = dict(size)
    
    debug('unification')
    
    label_set = set(labels)
    divide_func = lambda label: (label+'0', label+'1') if label not in label_set else ()
    t = divisive_tree(divide_func, '')
    t.p['loss'] = t.new_property(loss)
    t.p['size'] = t.new_property(size)
    
    if linkage:
        debug('linkage')
        z, idx = tree_to_linkage(t)
        idx_rev = dict(map(reversed,idx.items()))
        labels_rev = dict(map(reversed,enumerate(labels)))
        replace_func = lambda x: labels_rev[idx_rev[x]] if x < len(X) else x
        z[:,0] = np.vectorize(replace_func)(z[:,0])
        z[:,1] = np.vectorize(replace_func)(z[:,1])
    
    del debug
    
    if linkage:
        return labels, t, z
    else:
        return labels, t
    


def _hybrid_divide_(I, X, max_size, max_childs, cluster_metric, n_jobs):
    if len(I) > max_size:
        I = np.array(list(I))
        X_I = X[I]
        if cluster_metric != 'inertia':
            cls_metric = getattr(ClusterMetric(X_I), cluster_metric)
        best_score = -np.infty
        for n_clusters in range(2, max_childs+1):
            km = KMeans(
                n_clusters=n_clusters,
                # n_jobs=n_jobs
            )
            km.fit(X_I)
            score = -km.inertia_ if cluster_metric == 'inertia' else cls_metric(km.labels_)
            if score >= best_score:
                best_km = km
            del km
        labels = best_km.labels_
        clusters = (I[labels == label] for label in sorted(np.unique(labels)))
        return tuple(map(sorted_tuple, clusters))
    else:
        return ()

def hybrid_hierarchical_clustering(X, /, *, max_size=np.infty, max_childs=5, 
        cluster_metric='inertia', method='complete', metric='euclidean', 
        linkage=False, n_jobs=min(5,ncpu), ncpu=ncpu, pchild_method=None, verbose=0):
    
    debug = Debug(bool(verbose))
    
    if max_size is None:
        max_size = np.infty
    
    debug('k-means\n')
    method_ = method if method not in {'weighted', 'median'} else 'ward'
    
    tree = divisive_tree(
        _hybrid_divide_, tuple(range(len(X))), 
        ncpu=ncpu//n_jobs, pchild=pchild_method,
        args=(X, max_size, max_childs, cluster_metric, n_jobs)
    )
    
    debug('\ntop-level agglomerative clustering\n')
    
    clusters = list(tree.outer_nodes())
    d_matrix = {}
    with tqdm(total=len(clusters)*(len(clusters)-1)//2, verbose=verbose) as _t_:
        for i,j in map(sorted_tuple, combinations(range(len(clusters)), 2)):
            d_matrix[i,j] = cluster_distance(X[list(clusters[i])], X[list(clusters[j])],
                method=method_, metric=metric, n_jobs=ncpu, verbose=0)
            _t_.update()
    d_matrix = [
        [
            d_matrix[sorted_tuple((i,j))] if i != j else 0
            for i in range(len(clusters))
        ]
        for j in range(len(clusters))
    ]
    d_matrix = np.array(d_matrix)
    size = list(map(len, clusters))
    
    tree = agglomerative_clustering_tree(clusters, d_matrix=d_matrix, size=size,
        method=method_, metric=metric, ncpu=ncpu, verbose=verbose)
    
    labels0 = pd.Series(np.full(len(X), ''))
    for i, I in enumerate(clusters):
        labels0.iloc[list(I)] = tree.p['label'][i]
    labels0 = labels0.values
    
    debug('\nbottom-level agglomerative clustering\n')
    
    loss = {tree.p['label'][node] : tree.p['loss'][node] for node in tree.nodes()}
    size = {tree.p['label'][node] : tree.p['size'][node] for node in tree.nodes()}
    
    context = get_context(pchild_method)
    manager = context.Manager()
    
    labels = list(labels0.copy())
    labels = manager.list(labels)
    loss = manager.dict(loss)
    size = manager.dict(size)
    list(mp_imap_unordered(_agglomerative_, set(labels0),
        const_args=(X, labels0, labels, loss, size, context.Lock(), method, metric),
        processes=ncpu, chunksize=1, method=pchild_method, verbose=verbose, print_step=1))
    labels = list(labels)
    loss = dict(loss)
    size = dict(size)
    
    debug('unification')
    
    label_set = set(labels)
    divide_func = lambda label: (label+'0', label+'1') if label not in label_set else ()
    t = divisive_tree(divide_func, '')
    t.p['loss'] = t.new_property(loss)
    t.p['size'] = t.new_property(size)
    
    if linkage:
        debug('linkage')
        z, idx = tree_to_linkage(t)
        idx_rev = dict(map(reversed,idx.items()))
        labels_rev = dict(map(reversed,enumerate(labels)))
        replace_func = lambda x: labels_rev[idx_rev[x]] if x < len(X) else x
        z[:,0] = np.vectorize(replace_func)(z[:,0])
        z[:,1] = np.vectorize(replace_func)(z[:,1])
    
    del debug
    
    if linkage:
        return labels, t, z
    else:
        return labels, t
    

def _cluster_(node, tree, labels):
    return (node, np.where(labels.str.slice(stop=len(node))==node)[0])

def correct_tree(tree, X, labels, method='complete', metric='euclidean', 
                 n_jobs=ncpu, verbose=0):
    
    labels = pd.Series(labels)
    labels = labels.apply(lambda x: ''.join(filter(str.isdigit, x)))
    class Cluster:
        def __init__(self, labels):
            self.dic = {}
            self.labels = labels
        def __getitem__(self, item):
            if item not in self.dic:
                self.dic[item] = np.where(self.labels.str.slice(stop=len(item))==item)[0]
            return self.dic[item]
        def __setitem__(self, item, value):
            self.dic[item] = value
        def __delitem__(self, item):
            if item in self.dic:
                del self.dic[item]
    
    cluster = Cluster(labels)
    
    i = 0
    
    tree_copy = tree.copy()
    
    for node in filter(tree_copy.is_inner, tree_copy):
        
        if tree.p['loss'][node] < max(map(tree.p['loss'].get, tree[node])):
            
            print(node)
            
            sub_tree = tree.sub_tree(node)
            
            cut_height = max(tree.p['loss'][n] for n in sub_tree.nodes()
                             if n != node and tree.p['loss'][n] <= tree.p['loss'][node])
            cut_height = (cut_height+tree.p['loss'][node])/2
            
            cuttree, _ = cut_tree(sub_tree, cut_height)
            
            for n in filter(node.__ne__, cuttree.inner_nodes()):
                del tree[n]
                del cluster[n]
            
            remaining = cuttree.outer_nodes().copy()
            
            while len(remaining) > 2:
                
                distances = {(n,m):cluster_distance(X[cluster[n]], X[cluster[m]],
                                        method=method, metric=metric, n_jobs=n_jobs)
                             for n,m in combinations(remaining, 2)}
                
                n,m = min(distances, key=distances.get)
                
                tree.tree[i] = (n,m)
                cluster[i] = np.concatenate([cluster[n], cluster[m]])
                tree.p['loss'].prop[i] = distances[n,m]
                tree.p['size'].prop[i] = len(cluster[i])
                
                remaining.remove(n)
                remaining.remove(m)
                remaining.add(i)
                
                i += 1
            
            n,m = remaining
            tree[node] = (n,m)
            tree.p['loss'][node] = cluster_distance(X[cluster[n]], X[cluster[m]],
                                method=method, metric=metric, n_jobs=n_jobs)
            assert set(cluster[node]) == set(cluster[n]) | set(cluster[m])
            assert tree.p['size'][node] == len(cluster[node])
            
    rename_dic = tree.index().apply(lambda x: ''.join(map(str,x))).prop
    
    tree.rename_nodes(rename_dic)
    labels = labels.map(rename_dic)
    
    return tree, labels
    





