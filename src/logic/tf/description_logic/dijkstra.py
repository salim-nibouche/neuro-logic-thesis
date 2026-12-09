
import tensorflow as tf, numpy as np
import graph_tool.all as gt
from ..util import partial, mp_imap, get_context
from ..config import ncpu

_cache = dict()

def _update_cache(**kwargs):
    _cache.update(kwargs)

def _update_weight(weights):
    _cache['g'].ep['distance'] = _cache['g'].new_ep('double', vals=weights)

def _get_edge_index(edge_to_index, source, target):
    if source == target:
        return -1
    return edge_to_index[target, source]

def _shortest_path_from_pred(pred, target, depth):
    paths = [target]
    while len(paths) <= depth + 1:
        cursor = pred[paths[-1]]
        if np.all(cursor == paths[-1]):
            break
        paths.append(cursor)
    return np.stack(paths, axis=-1)

def _path_worker_cached(source):
    g, edge_to_index, target, max_dist, depth = (
        _cache[_] for _ in ('g', 'edge_to_index', 'target', 'max_dist', 'depth')
    )
    return _path_worker(source, g, edge_to_index, target, max_dist, depth)

def _path_worker(source, g, edge_to_index, target, max_dist, depth):
    gt_num_threads = gt.openmp_get_num_threads()
    gt.openmp_set_num_threads(1)
    try:
        d, pred_map = gt.shortest_distance(
            g, source=source, target=target, 
            weights=g.ep['distance'], max_dist=max_dist,
            directed=True, pred_map=True
        )
    finally:
        gt.openmp_set_num_threads(gt_num_threads)
    pred = np.array(pred_map.fa).astype('int32')
    paths = _shortest_path_from_pred(pred, target, depth)
    if paths.shape[1] == 1:
        return (
            np.array([], dtype='int32'), 
            np.zeros(target.shape, dtype='int32'), 
            target == source
        )
    paths[paths[:, -1] != source] = -1
    paths = np.vectorize(partial(_get_edge_index, edge_to_index))(
        paths[:, :-1],
        paths[:, 1:]
    )[:, ::-1]
    mask = paths != -1
    path_lengths = np.sum(mask, axis=-1, keepdims=False).astype('int32')
    return (
        paths[mask].astype('int32'), 
        path_lengths,
        (target == source) | (path_lengths > 0)
    )

@tf.py_function(Tout=(tf.TensorSpec(shape=[None], dtype='int32'), tf.TensorSpec(shape=[None], dtype='int32'), tf.TensorSpec(shape=[None], dtype='bool')))
def _py_dijkstra_path(distance, source, target, max_dist, depth, batch_size, processes, verbose):
    weights = distance.values.numpy()
    edges = distance.indices.numpy()
    matrix_shape = distance.dense_shape.numpy()
    processes = int(processes.numpy())
    max_dist = max_dist.numpy()
    if not np.isfinite(max_dist):
        max_dist = None
    update = False
    if processes > 1:
        if 'pool' in _cache and _cache.get('processes') == processes:
            pool = _cache['pool']
        else:
            if 'pool' in _cache:
                _cache['pool'].close()
            pool = get_context('spawn').Pool(processes=processes)
            pool.__enter__()
            _cache['pool'] = pool
            _cache['processes'] = processes
            update = True
    if 'edges' in _cache and _cache['edges'].shape == edges.shape and np.all(_cache['edges'] == edges):
        edge_to_index = _cache['edge_to_index']
        g = _cache['g']
    else:
        edge_to_index = dict(map(reversed, enumerate(map(tuple, edges))))
        g = gt.Graph(directed=True)
        g.add_vertex(matrix_shape[0])
        if len(edges):
            g.add_edge_list(edges)
        _cache.update(g=g, edges=edges, edge_to_index=edge_to_index)
        update = True
    g.ep['distance'] = g.new_ep('double', vals=weights)
    if processes > 1:
        shared_cache = dict(
            target=target.numpy(), max_dist=max_dist, depth=depth.numpy()
        )
        if update:
            shared_cache.update(g=g, edge_to_index=edge_to_index)
        try:
            pool.applymap_async(_update_cache, kwds=shared_cache).get()
            if not update:
                pool.applymap_async(_update_weight, args=(weights,)).get()
            values, row_lenths, mask = map(np.concatenate, zip(*pool.imap(
                _path_worker_cached, source.numpy(), chunksize=int(batch_size.numpy()), verbose=int(verbose.numpy())
            )))
        except:
            pool.close()
            del _cache['pool']
            raise
    else:
        values, row_lenths, mask = map(np.concatenate, zip(*mp_imap(
            _path_worker, source.numpy(), const_args=(g, edge_to_index, target.numpy(), max_dist, depth.numpy()),
            processes=processes, chunksize=int(batch_size.numpy()), verbose=int(verbose.numpy())
        )))
    return (
        tf.constant(values, dtype='int32'), 
        tf.constant(row_lenths, dtype='int32'),
        tf.constant(mask)
    )

@tf.function(reduce_retracing=True)
def _dijkstra_distance(distance, source, target, dense, max_dist, depth, batch_size, processes, verbose):
    path_values, row_lengths, mask = _py_dijkstra_path(distance, source, target, max_dist, depth, batch_size, processes, verbose)
    path_values, row_lengths, mask = (tf.ensure_shape(_, [None]) for _ in (path_values, row_lengths, mask))
    paths = tf.RaggedTensor.from_row_lengths(path_values, tf.cast(row_lengths, 'int64'), validate=False)
    dense_shape = [tf.size(source, out_type=tf.int64), tf.size(target, out_type=tf.int64)]
    if dense:
        values = tf.reduce_sum(tf.gather(distance.values, paths), axis=-1, keepdims=False)
        values = tf.where(mask, values, float('inf'))
        return tf.reshape(values, dense_shape)
    else:
        indices = tf.transpose(tf.unravel_index(indices=tf.reshape(tf.where(mask), [-1]), dims=dense_shape))
        values = tf.reduce_sum(tf.gather(distance.values, tf.ragged.boolean_mask(paths, mask)), axis=-1, keepdims=False)
        return tf.SparseTensor(values=values, indices=indices, dense_shape=dense_shape)

def dijkstra_distance(distance, source=None, target=None, *, dense=True, max_dist=None, depth=None, batch_size=8, processes=ncpu, verbose=0):
    if not isinstance(distance, (tf.SparseTensor, tf.Tensor)) or not isinstance(dense, bool):
        raise TypeError
    if isinstance(distance, tf.Tensor):
        dense_shape = tf.shape(distance, out_type='int64')
        mask = tf.math.is_finite(distance)
        indices = tf.where(mask)
        values = tf.boolean_mask(distance, mask)
        distance = tf.SparseTensor(values=values, indices=indices, dense_shape=dense_shape)
    if source is None:
        source = tf.range(distance.dense_shape[0])
    if target is None:
        target = tf.range(distance.dense_shape[1])
    if max_dist is None:
        max_dist = float('inf')
    if depth is None:
        depth = float('inf')
    if batch_size is None:
        batch_size = 8
    if processes is None:
        processes = ncpu
    if not tf.is_tensor(source):
        source = tf.convert_to_tensor(source)
    if not tf.is_tensor(target):
        target = tf.convert_to_tensor(target)
    if not tf.is_tensor(processes):
        processes = tf.convert_to_tensor(processes)
    if not tf.is_tensor(batch_size):
        batch_size = tf.convert_to_tensor(batch_size)
    if not tf.is_tensor(verbose):
        verbose = tf.convert_to_tensor(verbose)
    if not all(_.dtype.is_integer for _ in (source, target, processes, batch_size)):
        raise TypeError
    if verbose.dtype.is_floating:
        raise TypeError
    with tf.control_dependencies([tf.Assert(
        (distance.dense_shape[0] == distance.dense_shape[1])
    &   (tf.rank(source) == 1)
    &   (tf.rank(target) == 1)
    &   (tf.rank(max_dist) == 0)
    &   (tf.rank(depth) == 0)
    &   (tf.rank(processes) == 0)
    &   (tf.rank(batch_size) == 0)
    &   (tf.rank(verbose) == 0), 
        ('',)
    )]):
        source = tf.cast(source, 'int32')
        target = tf.cast(target, 'int32')
        max_dist = tf.cast(max_dist, 'float32')
        depth = tf.cast(depth, 'float32')
        processes = tf.cast(processes, 'int32')
        batch_size = tf.cast(batch_size, 'int32')
        verbose = tf.cast(verbose, 'int32')
        return _dijkstra_distance(distance, source, target, dense, max_dist, depth, batch_size, processes, verbose)
