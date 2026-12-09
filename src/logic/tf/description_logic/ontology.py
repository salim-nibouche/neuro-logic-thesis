
import tensorflow as tf, pandas as pd, numpy as np, typing, types, itertools

from ..collections.util import (
    _field_repr, _eager_method, LogicalTensor, AbstractFuzzyTensor, FuzzyTensor, SparseFuzzyTensor, 
    hashable, partial, identity, dataset_merge, _gen_spawn,
    safe_multiply, sparse_maximum, sparse_minimum, sparse_restrict_to
)
from ..collections.domain import _default_dtype, CachedExtensionType, Domain, StructuredDomain, Sequence, Index, Fuzzy, Loss, FUZZY, LOSS
from ..collections.set import TensorSet
from ..collections.typing import ContextName, FiniteContext, TypedTensor, TypedFuzzyTensor, Element, _cross_gather
from .dijkstra import dijkstra_distance

def _apply_values(fun, values):
    return (
        tf.sparse.map_values(fun, values) if isinstance(values, tf.SparseTensor)
        else fun(values)
    )

class Node(Element):
    pass

class VProperty(TypedTensor):
    VERTEX = staticmethod(ContextName.from_py('vertex'))
    @property
    def vertex(self):
        return self.context.py()['vertex']
    def __init__(self, /, values, vertex, domain=None, *, validate=True):
        cls = type(self)
        if isinstance(vertex, Domain):
            context = FiniteContext.from_items([[cls.VERTEX, vertex]])
        elif isinstance(vertex, tf.Tensor):
            context = FiniteContext(tf.expand_dims(cls.VERTEX.id, 0), tf.expand_dims(vertex, 0))
        else:
            raise NotImplementedError
        super().__raw_init__(values, context=context, domain=domain, validate=validate)
    def apply(self, /, values=None, context=None, domain=None, *, validate=True):
        cls = type(self)
        assertions = []
        values = self.values if values is None else tf.nest.map_structure(values, self.nested_values) if callable(values) else values
        if context is not None:
            assertions.extend([
                context.rank == 1,
                context.keys[0] == cls.VERTEX.id
            ])
        context = self.context if context is None else context
        domain = self.domain if domain is None else domain
        with tf.control_dependencies([tf.Assert(_, ('',)) for _ in assertions]):
            return cls(values, context.values[0], domain=domain, validate=validate)
    @classmethod
    @_eager_method
    def from_py(cls, /, values, domain, dtype=None, *, convert_index=True):
        if isinstance(dtype, str) and dtype.startswith('fuzzy'):
            dtype = dtype.replace('fuzzy', 'float')
            cls = Class
        if isinstance(values, pd.Index):
            values = pd.Series(np.ones(len(values), dtype='float32'), index=values)
        domain_index = domain.values
        if isinstance(values, pd.Series):
            if len(values) < len(domain_index):
                indices = (
                    domain.value_to_index(values.index) 
                    if convert_index else values.index
                )
                values = tf.sparse.reorder(tf.SparseTensor(
                    values=tf.constant(values.values, dtype=dtype),
                    indices=tf.expand_dims(tf.constant(indices, dtype='int64'), 1),
                    dense_shape=[tf.cast(domain.size, 'int64')]
                ))
            else:
                if convert_index:
                    if len(values.index.difference(domain_index)):
                        raise IndexError
                    values = values.reindex(domain_index).values
                else:
                    values = values.reindex(pd.RangeIndex(len(domain_index))).values
                values = tf.constant(values, dtype=dtype)
        else:
            values = tf.constant(values, dtype=dtype)
        return cls(values, domain)
    def __getitem__(self, item):
        if not isinstance(item, tuple):
            item = item,
        item += (slice(None),) * (1 - len(item))
        if len(item) != 1 or not all(isinstance(_, (Element, slice, Sequence)) for _ in item):
            raise ValueError
        if sum(isinstance(_, (slice, Sequence)) for _ in item) == 1:
            values, context = type(self)._getitem(self.values, item, self.context)
            return self.apply(values=values, context=context)
        else:
            return _cross_gather(self.values, item, self.context, scalar=True)
    @_eager_method
    def reindex(self, vertex):
        cls = type(self)
        if not isinstance(vertex, Sequence):
            raise TypeError
        index = tf.constant(self.vertex.value_to_index(vertex.values), dtype='int32')
        values = tf.nest.map_structure(lambda _: (
                _[index] if isinstance(_, (FuzzyTensor, SparseFuzzyTensor))
                else tf.gather(_, index) 
            ),
            self.values
        )
        return cls(values, vertex, domain=self.domain, validate=False)
    def transpose(self, /, perm=None):
        if perm is not None:
            raise ValueError
        return self

class Class(VProperty, TypedFuzzyTensor):
    def __init__(self, /, values, vertex, domain=FUZZY, *, validate=True):
        if not isinstance(domain, Fuzzy):
            raise TypeError
        super().__raw_init__(values, vertex, domain=domain, validate=validate)
    def filter(self, /, vertex=None):
        if vertex is None:
            return tf.identity(self)
        if not isinstance(vertex, tf.Tensor):
            vertex = self.vertex.sub_domain(vertex)
            vertex = vertex.index
        else:
            if not vertex.dtype.is_integer:
                raise TypeError
            with tf.control_dependencies([tf.Assert(tf.rank(vertex) == 1, ('',))]):
                vertex = tf.identity(vertex)
        values = self.values.values
        if isinstance(values, tf.SparseTensor):
            vertex = TensorSet(tf.cast(vertex, 'int64'))
            mask = vertex.contains(tf.reshape(values.indices, [-1]))
            values = tf.SparseTensor(
                values=tf.boolean_mask(values.values, mask),
                indices=tf.boolean_mask(values.indices, mask),
                dense_shape=values.dense_shape
            )
        else:
            values = tf.scatter_nd(tf.expand_dims(vertex, 1), tf.gather(values, vertex), tf.shape(values))
        return self.apply(values=values, validate=False)

class EProperty(TypedTensor):
    SOURCE = staticmethod(ContextName.from_py('source'))
    TARGET = staticmethod(ContextName.from_py('target'))
    @property
    @_eager_method
    def source(self):
        return self.context.py()['source']
    @property
    @_eager_method
    def target(self):
        return self.context.py()['target']
    def __init__(self, values, source, target, domain=None, *, validate=True):
        cls = type(self)
        if isinstance(source, Domain) and isinstance(target, Domain):
            context = FiniteContext.from_items([[cls.SOURCE, source], [cls.TARGET, target]])
        elif isinstance(source, tf.Tensor) and isinstance(target, tf.Tensor):
            context = FiniteContext(tf.stack([cls.SOURCE.id, cls.TARGET.id]), tf.stack([source, target]))
        else:
            raise NotImplementedError
        super().__raw_init__(values, context=context, domain=domain, validate=validate)
    def apply(self, /, values=None, context=None, domain=None, *, validate=True):
        cls = type(self)
        assertions = []
        values = self.values if values is None else tf.nest.map_structure(values, self.nested_values) if callable(values) else values
        if context is not None:
            assertions.extend([
                context.rank == 2,
                (context.keys[0] == cls.SOURCE.id) & (context.keys[1] == cls.TARGET.id)
            ])
        context = self.context if context is None else context
        domain = self.domain if domain is None else domain
        with tf.control_dependencies([tf.Assert(_, ('',)) for _ in assertions]):
            return cls(values, context.values[0], context.values[1], domain=domain, validate=validate)
    @classmethod
    @_eager_method
    def from_py(cls, /, values, domain, dtype=None, *, convert_index=True):
        if isinstance(dtype, str) and dtype.startswith('fuzzy'):
            dtype = dtype.replace('fuzzy', 'float')
            cls = Relation
        domain_index = domain.values
        if isinstance(values, pd.Index):
            values = pd.Series(np.ones(len(values), dtype='float32'), index=values)
        if isinstance(values, pd.Series):
            if values.index.nlevels != 2:
                raise IndexError
            if len(values) < len(domain_index) ** 2:
                indices = np.stack([
                    values.index.get_level_values(_)
                    for _ in values.index.names
                ], axis=-1)
                if convert_index:
                    indices = domain.value_to_index(indices)
                values = tf.sparse.reorder(tf.SparseTensor(
                    values=tf.constant(values.values, dtype=dtype),
                    indices=tf.constant(indices, dtype='int64'),
                    dense_shape=[tf.cast(domain.size, 'int64')] * 2
                ))
            else:
                if convert_index:
                    if len(values.index.intersection(domain_index)) < len(domain_index) ** 2:
                        raise IndexError
                    index = pd.MultiIndex.from_product([domain_index] * 2)
                    values = values.reindex(index).values
                else:
                    if not values.index.is_monotonic_decreasing:
                        values = values.sort_index()
                    values = values.values
                values = tf.constant(values.reshape([len(domain_index)] * 2), dtype=dtype)
        elif isinstance(values, pd.DataFrame):
            if not values.index.is_unique or not values.columns.is_unique:
                raise IndexError
            if values.shape[0] != len(domain_index) or values.shape[1] != len(domain_index):
                raise IndexError
            if convert_index:
                if any(
                    len(getattr(values, _).intersection(domain_index)) < len(domain_index)
                    for _ in ['index', 'columns']
                ):
                    raise IndexError
                values = values.reindex(index=domain_index, columns=domain_index).values
            else:
                values = values.reindex(
                    index=pd.RangeIndex(len(domain_index)), 
                    columns=pd.RangeIndex(len(domain_index))
                ).values
            values = tf.constant(values, dtype=dtype)
        else:
            values = tf.constant(values, dtype=dtype)
        return cls(values, domain, domain)
    def __getitem__(self, item):
        if not isinstance(item, tuple):
            item = item,
        item += (slice(None),) * (2 - len(item))
        if len(item) != 2 or not all(isinstance(_, (Element, slice, Sequence)) for _ in item):
            raise ValueError
        if sum(isinstance(_, (slice, Sequence)) for _ in item) == 2:
            values, context = type(self)._getitem(self.values, item, self.context)
            return self.apply(values=values, context=context)
        elif sum(isinstance(_, (slice, Sequence)) for _ in item) == 1:
            values, context = type(self)._getitem(self.values, item, self.context)
            return VProperty(values, context.values[0], domain=self.domain, validate=False)
        else:
            return _cross_gather(self.values, item, self.context, scalar=True)
    @_eager_method
    def reindex(self, source, target):
        cls = type(self)
        if not isinstance(source, Sequence):
            raise TypeError
        if not isinstance(target, Sequence):
            raise TypeError
        source_index = tf.constant(self.source.value_to_index(source.values), dtype='int32')
        target_index = tf.constant(self.target.value_to_index(target.values), dtype='int32')
        values = tf.nest.map_structure(lambda _: (
                _[source_index, target_index] if isinstance(_, (FuzzyTensor, SparseFuzzyTensor))
                else tf.gather(tf.gather(_, source_index), target_index, axis=1)
            ),
            self.values
        )
        return cls(values, source, target, domain=self.domain, validate=False)
    def to_relation(self, /, tnorm='product'):
        if not isinstance(self.domain, Loss) or not isinstance(self.values, (tf.Tensor, tf.SparseTensor)):
            raise TypeError
        from ..tnorm import as_tnorm_tensor, AdditiveTNormTensor
        tnorm = as_tnorm_tensor(tnorm, type=AdditiveTNormTensor)
        values = _apply_values(tnorm.ginv, self.values)
        values = SparseFuzzyTensor(values) if isinstance(values, tf.SparseTensor) else FuzzyTensor(values)
        return Relation(values, self.context.values[0], self.context.values[1], validate=False)
    def dijkstra_distance(self, /, source=None, target=None, dense=True, **kwargs):
        if not isinstance(self.domain, Loss) or not isinstance(self.values, (tf.Tensor, tf.SparseTensor)):
            raise TypeError
        if source is not None and (not isinstance(source, Sequence) or source.index is None):
            raise TypeError
        if target is not None and (not isinstance(target, Sequence) or target.index is None):
            raise TypeError
        test = self.context.values[0, 0] == self.context.values[1, 0]
        if source is not None:
            test = test & (source._super_domain.id == self.context.values[0, 0])
        if target is not None:
            test = test & (target._super_domain.id == self.context.values[1, 0])
        with tf.control_dependencies([tf.Assert(test, ('',))]):
            distance = dijkstra_distance(
                self.values,
                source=source.index if source is not None else None, 
                target=target.index if target is not None else None,
                dense=dense, **kwargs
            )
        return type(self)(
            distance, 
            source if source is not None else self.source, 
            target if target is not None else self.target,
            domain=LOSS
        )
    def transpose(self, /, perm=None):
        if perm is not None:
            raise ValueError
        return type(self)(
            (
                tf.sparse.transpose(self.values) if isinstance(self.values, tf.SparseTensor)
                else tf.transpose(self.values)
            ),
            self.context.values[1], self.context.values[0], domain=self.domain, validate=False
        )

class Relation(EProperty, TypedFuzzyTensor):
    def __init__(self, values, source, target, domain=FUZZY, *, validate=True):
        if not isinstance(domain, Fuzzy):
            raise TypeError
        super().__raw_init__(values, source, target, domain=domain, validate=validate)
    def __getitem__(self, item):
        if not isinstance(item, tuple):
            item = item,
        item += (slice(None),) * (2 - len(item))
        if len(item) != 2 or not all(isinstance(_, (Element, slice, Sequence)) for _ in item):
            raise ValueError
        if sum(isinstance(_, (slice, Sequence)) for _ in item) == 2:
            values, context = type(self)._getitem(self.values, item, self.context)
            return self.apply(values=values, context=context)
        elif sum(isinstance(_, (slice, Sequence)) for _ in item) == 1:
            values, context = type(self)._getitem(self.values, item, self.context)
            return Class(values, context.values[0], domain=self.domain, validate=False)
        else:
            return _cross_gather(self.values, item, self.context, scalar=True)
    def to_distance(self, /, tnorm='product'):
        from ..tnorm import as_tnorm_tensor, AdditiveTNormTensor
        tnorm = as_tnorm_tensor(tnorm, type=AdditiveTNormTensor)
        return EProperty(
            _apply_values(tnorm.g, self.values.values), 
            self.context.values[0], self.context.values[1], 
            domain=LOSS, validate=False
        )
    def transitive_closure(self, /, source=None, target=None, tnorm='product', dense=True, **kwargs):
        from ..tnorm import as_tnorm_tensor, AdditiveTNormTensor
        tnorm = as_tnorm_tensor(tnorm, type=AdditiveTNormTensor)
        edge_dist = self.to_distance(tnorm=tnorm)
        distance = edge_dist.dijkstra_distance(source=source, target=target, dense=dense, **kwargs)
        return distance.to_relation(tnorm=tnorm)
    def filter(self, /, source=None, target=None, *, indices=None):
        if (source is not None or target is not None) and indices is not None:
            raise ValueError
        if source is not None:
            if not isinstance(source, tf.Tensor):
                source = self.source.sub_domain(source)
                source = source.index
            else:
                if not source.dtype.is_integer:
                    raise TypeError
                with tf.control_dependencies([tf.Assert(tf.rank(source) == 1, ('',))]):
                    source = tf.identity(source)
        if target is not None:
            if not isinstance(target, tf.Tensor):
                target = self.target.sub_domain(target)
                target = target.index
            else:
                if not target.dtype.is_integer:
                    raise TypeError
                with tf.control_dependencies([tf.Assert(tf.rank(target) == 1, ('',))]):
                    target = tf.identity(target)
        values = self.values.values
        if indices is not None:
            if isinstance(values, tf.SparseTensor):
                indices = TensorSet(tf.cast(indices, 'int64'))
                mask = indices.contains(tf.reshape(values.indices, [-1]))
                values = tf.SparseTensor(
                    values=tf.boolean_mask(values.values, mask),
                    indices=tf.boolean_mask(values.indices, mask),
                    dense_shape=values.dense_shape
                )
            else:
                values = tf.scatter_nd(indices, tf.gather_nd(values, indices), tf.shape(values))
        else:
            if source is not None:
                if isinstance(values, tf.SparseTensor):
                    source = TensorSet(tf.cast(source, 'int64'))
                    mask = source.contains(values.indices[:, 0])
                    values = tf.SparseTensor(
                        values=tf.boolean_mask(values.values, mask),
                        indices=tf.boolean_mask(values.indices, mask),
                        dense_shape=values.dense_shape
                    )
                else:
                    mask = tf.expand_dims(tf.scatter_nd(
                        tf.expand_dims(source, 1), 
                        tf.ones_like(source, dtype='bool'),
                        tf.shape(values)
                    ), 1)
                    values = tf.where(mask, values, 0.)
            if target is not None:
                if isinstance(values, tf.SparseTensor):
                    target = TensorSet(tf.cast(target, 'int64'))
                    mask = target.contains(values.indices[:, 1])
                    values = tf.SparseTensor(
                        values=tf.boolean_mask(values.values, mask),
                        indices=tf.boolean_mask(values.indices, mask),
                        dense_shape=values.dense_shape
                    )
                else:
                    mask = tf.expand_dims(tf.scatter_nd(
                        tf.expand_dims(target, 1), 
                        tf.ones_like(target, dtype='bool'),
                        tf.shape(values)
                    ), 0),
                    values = tf.where(mask, values, 0.)
        return self.apply(values=values, validate=False)

class Graph(LogicalTensor):
    vertex: Sequence
    edge: Relation
    def __init__(self, vertex, edge):
        self.vertex = vertex
        with tf.control_dependencies([tf.Assert(
            (edge.context.values[0, 0] == vertex.id)
        &   (edge.context.values[1, 0] == vertex.id)
        , ('',))]):
            self.edge = tf.identity(edge)
    @_eager_method
    def py(self, /, tnorm=None):
        from ....ontology import Ontology
        vertex = self.vertex.values
        vdf = pd.DataFrame({'vertex': vertex})
        edf = self.edge.pandas().reset_index(name='weight').assign(tag='')
        if tnorm is not None:
            from ..tnorm import as_tnorm_tensor, AdditiveTNormTensor
            tnorm = as_tnorm_tensor(tnorm, type=AdditiveTNormTensor)
            edf['distance'] = tnorm.g(edf['weight'].values).numpy()
        return Ontology(vdf, edf)
    @_eager_method
    def gt(self, /, tnorm=None):
        o = self.py(tnorm=tnorm)
        g = o.gt
        g.ep['weight'] = o.gt_ep('weight')
        if tnorm is not None:
            g.ep['distance'] = o.gt_ep('distance')
        return g
    @classmethod
    @_eager_method
    def from_py(cls, ontology):
        from ....ontology import Ontology, PartialOntology
        if not isinstance(ontology, PartialOntology):
            raise TypeError
        vertex = Sequence.from_py(ontology.vertex)
        vertex_to_index = ontology.vindex
        edge = ontology.edges().map(lambda e: tuple(map(vertex_to_index.__getitem__, e)))
        edge = tf.constant(edge.to_frame().values, dtype='int64')
        dense_shape = tf.constant([len(ontology.vertex)] * 2, dtype='int64')
        edge = Relation(
            tf.sparse.reorder(tf.SparseTensor(
                values=tf.ones([len(ontology)], dtype='float32'), 
                indices=edge, dense_shape=dense_shape
            )), 
            vertex, vertex
        )
        return cls(vertex, edge)
    @_eager_method
    def node(self, value):
        if not hashable(value):
            raise TypeError
        return Node(self.vertex.value_to_index(value), self.vertex)
    def distance(self, /, *, alpha=None, beta=None, gamma=None, tnorm='product'):
        from ..tnorm import as_tnorm_tensor, AdditiveTNormTensor
        tnorm = as_tnorm_tensor(tnorm, type=AdditiveTNormTensor)
        adj = self.edge.values
        if isinstance(adj, SparseFuzzyTensor):
            with tf.control_dependencies([tf.Assert(adj.default_value == 0., ('',))]):
                adj = tf.identity(adj)
        def _f(adj):
            dist = tnorm.g(adj)
            if beta is not None:
                dist = dist + tnorm.g(beta)
            if gamma is not None:
                dist = dist + gamma
            if alpha is not None:
                dist = alpha(dist) if callable(alpha) else safe_multiply(dist, alpha)
            return dist
        return EProperty(
            _apply_values(_f, adj.values),
            adj.context.values[0], adj.context.values[1],
            domain=LOSS, validate=False
        )
    def relation(self, /, *, alpha=None, beta=None, gamma=None, tnorm='product'):
        if alpha is None and beta is None and gamma is None:
            return tf.identity(self.edge)
        from ..tnorm import as_tnorm_tensor, AdditiveTNormTensor
        tnorm = as_tnorm_tensor(tnorm, type=AdditiveTNormTensor)
        return self.distance(alpha=alpha, beta=beta, gamma=gamma, tnorm=tnorm).to_relation(tnorm=tnorm)
    def neighborhood(
        self, /, name=None, *, alpha=None, beta=None, gamma=None, 
        source=None, target=None, tnorm='product', **kwargs
    ):
        from ..tnorm import as_tnorm_tensor, AdditiveTNormTensor
        tnorm = as_tnorm_tensor(tnorm, type=AdditiveTNormTensor)
        return self.distance(
            name=name, alpha=alpha, beta=beta, gamma=gamma, tnorm=tnorm
        ).dijkstra_distance(
            source=source, target=target, **kwargs
        ).to_relation(tnorm=tnorm)
    def dijkstra_distance(
        self, /, name=None, *, alpha=None, beta=None, gamma=None, 
        source=None, target=None, tnorm='product', **kwargs
    ):
        return self.distance(
            name=name, alpha=alpha, beta=beta, gamma=gamma, tnorm=tnorm
        ).dijkstra_distance(
            source=source, target=target, **kwargs
        )
    @_eager_method
    def reorder(self, /, subset=None, *, method='uniform', seed=None):
        if not isinstance(method, str) or method not in ('uniform', 'dfs', 'bfs'):
            raise ValueError
        subset = self.vertex if subset is None else subset
        return_type = 'values'
        if tf.is_tensor(subset):
            if not isinstance(subset, tf.Tensor) or not subset.dtype.is_integer:
                raise TypeError
            return_type = subset.dtype
            subset = subset.numpy()
            if len(subset.shape) != 1:
                raise ValueError
            subset = self.vertex.values[subset]
        if isinstance(subset, Domain):
            subset = subset.values
            return_type = 'domain'
        if isinstance(subset, TypedTensor):
            subset = subset.numpy()
            if len(subset.shape) != 1:
                raise ValueError
            return_type = 'tensor'
        subset_set = set(subset)
        if len(subset_set) != len(subset):
            raise ValueError
        gen = np.random.default_rng(seed=seed) if not isinstance(seed, np.random.Generator) else seed
        if method == 'uniform':
            vertices = list(subset)
            gen.shuffle(vertices)
        else:
            from graph_tool.search import dfs_iterator, bfs_iterator
            o = self.py()
            o = type(o)(o.v.iloc[gen.permutation(len(o.v))], o.e.iloc[gen.permutation(len(o.e))])
            vertices = []
            search_set = set()
            array = (dfs_iterator if method == 'dfs' else bfs_iterator)(o.gt, array=True)
            for x, y in zip(o.v.index[array[:,0]], o.v.index[array[:,1]]):
                if x not in search_set:
                    if x in subset_set:
                        vertices.append(x)
                    search_set.add(x)
                assert y not in search_set
                if y in subset_set:
                    vertices.append(y)
                search_set.add(y)
            vertices_set = set(vertices)
            remaining = [x for x in subset if x not in vertices_set]
            if remaining:
                gen.shuffle(remaining)
                vertices.extend(remaining)
        vertices = pd.Index(vertices)
        if return_type == 'values':
            return vertices.values
        if return_type == 'domain':
            return self.vertex.sequence(vertices)
        if return_type == 'tensor':
            return self.vertex.ground_from_py(vertices)
        return tf.constant(self.vertex.value_to_index(vertices), dtype=return_type)
    @_eager_method
    def sample(self, /, size=None, *, source=None, method='uniform', seed=None):
        if not isinstance(method, str) or method not in ('uniform', 'dfs', 'bfs'):
            raise ValueError
        if tf.is_tensor(source):
            if not isinstance(source, tf.Tensor) or not source.dtype.is_integer:
                raise TypeError
            source = source.numpy()
            if len(source.shape) != 1:
                raise ValueError
            source = self.vertex.values[source]
        if isinstance(source, Domain):
            source = source.values
        if isinstance(source, TypedTensor):
            source = source.numpy()
            if len(source.shape) != 1:
                raise ValueError
        gen = np.random.default_rng(seed=seed) if not isinstance(seed, np.random.Generator) else seed
        if method == 'uniform':
            source = self.vertex.values if source is None else source
            if size is None:
                vertices = list(source)
                gen.shuffle(vertices)
            else:
                vertices = list(source[gen.choice(len(source), size=size, replace=False)])
        else:
            from graph_tool.search import dfs_iterator, bfs_iterator
            from itertools import islice
            o = self.py()
            o = type(o)(o.v.iloc[gen.permutation(len(o.v))], o.e.iloc[gen.permutation(len(o.e))])
            if source is not None:
                source = source[gen.choice(len(source))]
                (source,), = np.where(o.v.index == source)
            array = (dfs_iterator if method == 'dfs' else bfs_iterator)(
                o.gt, source=source, array=size is None
            )
            if size is not None:
                array = np.array([list(map(int, _)) for _ in islice(array, max(size - 1, 1))])
            vertices = o.v.index[array[:1, 0]].append(o.v.index[array[:, 1]]) if len(array) else []
            if vertices is not None:
                vertices = vertices[:size]
        return self.vertex.ground_from_py(pd.Index(vertices))

class Ontology(LogicalTensor):
    domain: Sequence
    v: typing.Mapping[str, VProperty]
    e: typing.Mapping[str, EProperty]
    def __init__(self, /, domain, v, e):
        self.domain = domain
        with tf.control_dependencies([tf.Assert(
            tf.reduce_all([c.context.values[0, 0] == domain.id for c in v.values()])
        &   tf.reduce_all([r.context.values[0, 0] == domain.id for r in e.values()])
        &   tf.reduce_all([r.context.values[1, 0] == domain.id for r in e.values()])
        , ('',))]):
            self.v, self.e = tf.nest.map_structure(tf.identity, (v, e))
    def property_from_pandas(self, values, dtype=None):
        if isinstance(values, pd.Index):
            values = pd.Series(np.ones(len(values), dtype='float32'), index=values)
        if not (
            isinstance(values, pd.DataFrame) 
        or  (isinstance(values, pd.Series) and values.index.nlevels in (1, 2))
        ):
            raise TypeError
        if isinstance(values, pd.DataFrame) or values.index.nlevels == 2:
            return EProperty.from_py(values, self.domain, dtype=dtype)
        return VProperty.from_py(values, self.domain, dtype=dtype)
    def class_from_pandas(self, values, dtype=None):
        if isinstance(values, pd.Index):
            values = pd.Series(np.ones(len(values), dtype='float32'), index=values)
        if not isinstance(values, pd.Series) or values.index.nlevels != 1:
            raise TypeError
        return Class.from_py(values, self.domain, dtype=dtype)
    def relation_from_pandas(self, values, dtype=None):
        if isinstance(values, pd.Index):
            values = pd.Series(np.ones(len(values), dtype='float32'), index=values)
        if not(
            isinstance(values, pd.DataFrame) 
        or  (isinstance(values, pd.Series) and values.index.nlevels == 2)
        ):
            raise TypeError
        return Relation.from_py(values, self.domain, dtype=dtype)
    def filter_keys(self, v=None, e=None):
        if v is None and e is None:
            return self
        if v is None:
            v = list(self.v.keys())
        if e is None:
            e = list(self.e.keys())
        if not isinstance(v, list) or not isinstance(e, list):
            raise TypeError
        return type(self)(
            self.domain, 
            {key: self.v[key] for key in v}, 
            {key: self.e[key] for key in e}
        )
    def update(self, v=None, e=None):
        if v is None and e is None:
            return self
        return type(self)(
            self.domain, 
            {**self.v, **v} if v is not None else self.v, 
            {**self.e, **e} if e is not None else self.e
        )
    @_eager_method
    def py(self, /, tnorm=None):
        from ....ontology import Ontology
        vertex = self.domain.values
        vdf = (
            pd.concat([c.pandas() for c in self.v.values()], axis=1, keys=list(self.v.keys())).fillna(0.)
            if len(self.v) else pd.DataFrame({'vertex': vertex})
        )
        edf = (
            pd.concat([r.pandas() for r in self.e.values() if isinstance(r, Relation)], axis=0, keys=list(self.e.keys()), names=['tag'])
                .fillna(0.).to_frame(name='weight').reorder_levels(['source', 'target', 'tag'])
            if any(isinstance(r, Relation) for r in self.e.values())
            else pd.DataFrame(columns=['source', 'target', 'tag'])
        )
        if tnorm is not None:
            from ..tnorm import as_tnorm_tensor, AdditiveTNormTensor
            tnorm = as_tnorm_tensor(tnorm, type=AdditiveTNormTensor)
            edf['distance'] = tnorm.g(edf['weight'].values).numpy()
        return Ontology(vdf.reset_index([]), edf)
    @_eager_method
    def gt(self, /, tnorm=None):
        o = self.py(tnorm=tnorm)
        g = o.gt
        for name in self.v:
            g.vp[name] = o.gt_vp(name)
        g.ep['weight'] = o.gt_ep('weight')
        for name in self.e:
            g.ep[name + '_weight'] = o.gt_ep(o.e['weight'].where(o.tag == name, 0.))
        if tnorm is not None:
            g.ep['distance'] = o.gt_ep('distance')
            for name in self.e:
                g.ep[name + '_distance'] = o.gt_ep(o.e['distance'].where(o.tag == name, np.inf))
        return g
    @classmethod
    @_eager_method
    def from_py(cls, ontology, v=None, e=None):
        from ....ontology import Ontology, PartialOntology
        if not isinstance(ontology, PartialOntology):
            raise TypeError
        if v is None:
            v = dict()
        if e is None:
            e = dict()
        domain = Sequence.from_py(ontology.vertex)
        instance_to_index = ontology.vindex
        v = {name: VProperty.from_py(ontology.v[name].values, domain, dtype=dtype) for name, dtype in v.items()}
        edge = ontology.edges().map(lambda e: tuple(map(instance_to_index.__getitem__, e)))
        edf = ontology.e.reset_index('tag').set_index(edge).sort_index()
        dense_shape = tf.constant([len(ontology.vertex)] * 2, dtype='int64')
        tags = ontology.tag.value_counts().to_dict()
        e = {
            (name[0] if isinstance(name, tuple) else name): 
            EProperty.from_py(edf.index[edf['tag'] == name], domain, dtype=dtype, convert_index=False)
            if name in tags else
            EProperty.from_py(edf.loc[edf['tag'] == name[0], name[1]], domain, dtype=dtype, convert_index=False)
            if isinstance(name, tuple) and len(name) == 2 and name[0] in tags else
            EProperty.from_py(edf[name], domain, dtype=dtype, convert_index=False)
            for name, dtype in e.items()
        }
        return cls(domain, v, e)
    def _distance(self, /, name=None, *, alpha=None, beta=None, gamma=None, tnorm='product'):
        if name is None and not any(isinstance(_, dict) for _ in (alpha, beta, gamma)):
            name = [name for name, ep in self.e.items() if isinstance(ep, Relation)]
        if name is not None:
            if hashable(name):
                name = [name]
            if not all(isinstance(self.e[_], Relation) for _ in name):
                raise TypeError
            if not len(name):
                return (
                    tf.SparseTensor(
                        values=tf.constant([], dtype=tnorm.dtype), 
                        indices=tf.zeros([0, 2], dtype='int64'), 
                        dense_shape=[tf.cast(self.domain.size, 'int64')]
                    ),
                    self.domain
                )
            if alpha is not None:
                if callable(alpha):
                    alpha = {_: alpha for _ in name}
                else:
                    if not tf.is_tensor(alpha):
                        alpha = tf.convert_to_tensor(alpha)
                    alpha = tf.broadcast_to(alpha, [len(name)])
                    alpha = dict(zip(name, tf.unstack(alpha, num=len(name))))
            if beta is not None:
                if not tf.is_tensor(beta):
                    beta = tf.convert_to_tensor(beta)
                beta = tf.broadcast_to(beta, [len(name)])
                beta = dict(zip(name, tf.unstack(beta, num=len(name))))
            if gamma is not None:
                if not tf.is_tensor(gamma):
                    gamma = tf.convert_to_tensor(gamma)
                gamma = tf.broadcast_to(gamma, [len(name)])
                gamma = dict(zip(name, tf.unstack(gamma, num=len(name))))
            if alpha is None and beta is None and gamma is None:
                alpha = {_: None for _ in name}
            return self._distance(alpha=alpha, beta=beta, gamma=gamma, tnorm=tnorm)
        if alpha is None:
            alpha = dict()
        if beta is None:
            beta = dict()
        if gamma is None:
            gamma = dict()
        if not all(isinstance(_, dict) for _ in (alpha, beta, gamma)):
            raise TypeError
        def _f(alpha, beta, gamma, adj):
            dist = tnorm.g(adj)
            if beta is not None:
                dist = dist + tnorm.g(beta)
            if gamma is not None:
                dist = dist + gamma
            if alpha is not None:
                dist = alpha(dist) if callable(alpha) else safe_multiply(dist, alpha)
            return dist
        adjency = {key: self.e[key] for key in set(alpha) | set(beta) | set(gamma)}
        context = next(iter(adjency.values())).context
        sparse = all(isinstance(_.values, SparseFuzzyTensor) for _ in adjency.values())
        test = []
        if sparse:
            test.append(tf.reduce_all([adj.values.default_value == 0. for adj in adjency.values()]))
        test.extend([
            tf.reduce_all(context.values[0] == context.values[1]),
            tf.reduce_all([tf.reduce_all(adj.context.values == context.values) for adj in list(adjency.values())[1:]])
        ])
        with tf.control_dependencies([tf.Assert(_, ('',)) for _ in test]):
            if not sparse:
                adjency = {
                    key: (
                        adj.apply(values=adj.values.dense, validate=False) 
                        if isinstance(adj.values, SparseFuzzyTensor) 
                        else adj
                    )
                    for key, adj in adjency.items()
                }
            distances = tuple(
                _apply_values(partial(_f, alpha.get(key), beta.get(key), gamma.get(key)), adj.values.values)
                for key, adj in adjency.items()
            )
            if sparse:
                dist = distances[0]
                _inf = tf.constant(float('inf'), dtype=dist.dtype)
                for _ in distances[1:]:
                    dist = sparse_minimum(dist, _, default=_inf)
            else:
                dist = tf.reduce_min(list(distances), axis=0)
            return dist, context
    def distance(self, /, name=None, *, alpha=None, beta=None, gamma=None, tnorm='product'):
        from ..tnorm import as_tnorm_tensor, AdditiveTNormTensor
        tnorm = as_tnorm_tensor(tnorm, type=AdditiveTNormTensor)
        dist, context = self._distance(name=name, alpha=alpha, beta=beta, gamma=gamma, tnorm=tnorm)
        return EProperty(dist, context.values[0], context.values[1], domain=LOSS, validate=False)
    def relation(self, /, name=None, *, alpha=None, beta=None, gamma=None, tnorm='product'):
        if alpha is None and beta is None and gamma is None:
            if name is None:
                name = [name for name, ep in self.e.items() if isinstance(ep, Relation)]
            if hashable(name):
                name = [name]
            if not all(isinstance(self.e[_], Relation) for _ in name):
                raise TypeError
            if len(name):
                tensors = [self.e[_] for _ in name]
                context = tensors[0].context
                sparse = all(isinstance(_.values, SparseFuzzyTensor) for _ in tensors)
                test = []
                if sparse:
                    test.append(tf.reduce_all([_.values.default_value == 0. for _ in tensors]))
                test.extend([
                    tf.reduce_all(context.values[0] == context.values[1]),
                    tf.reduce_all([tf.reduce_all(_.context.values == context.values) for _ in tensors[1:]])
                ])
                with tf.control_dependencies([tf.Assert(_, ('',)) for _ in test]):
                    if sparse:
                        adj = tensors[0].values.values
                        for _ in tensors[1:]:
                            adj = sparse_maximum(adj, _.values.values)
                    else:
                        adj = tf.reduce_max([
                            _.values.dense.values if isinstance(_, SparseFuzzyTensor) else _.values.values 
                            for _ in tensors
                        ], axis=0)
                    return Relation(adj, context.values[0], context.values[1], validate=False)
        from ..tnorm import as_tnorm_tensor, AdditiveTNormTensor
        tnorm = as_tnorm_tensor(tnorm, type=AdditiveTNormTensor)
        dist, context = self._distance(name=name, alpha=alpha, beta=beta, gamma=gamma, tnorm=tnorm)
        adj = _apply_values(tnorm.ginv, dist)
        adj = SparseFuzzyTensor(adj) if isinstance(adj, tf.SparseTensor) else FuzzyTensor(adj)
        return Relation(adj, context.values[0], context.values[1], validate=False)
    def eye(self, /, domain=None, dtype='float32'):
        if domain is None:
            indices = tf.range(tf.cast(self.domain.size, 'int64'))
        elif isinstance(domain, tf.Tensor):
            if not domain.dtype.is_integer:
                raise TypeError
            indices = tf.cast(domain, 'int64')
        else:
            indices = tf.cast(self.sub_domain(domain).index, 'int64')
        return Relation(
            tf.SparseTensor(
                values=tf.ones([tf.size(indices)], dtype=dtype), 
                indices=tf.tile(tf.expand_dims(indices, 1), [1, 2]),
                dense_shape=[tf.cast(self.domain.size, 'int64')] * 2
            ), 
            self.domain, self.domain, validate=False
        )
    def block(self, /, source=None, target=None, dtype='float32', *, dense=False):
        if source is None:
            source_indices = tf.range(tf.cast(self.domain.size, 'int64'))
        elif isinstance(source, tf.Tensor):
            if not source.dtype.is_integer:
                raise TypeError
            source_indices = tf.cast(source, 'int64')
        else:
            source_indices = tf.cast(self.sub_domain(source).index, 'int64')
        if target is None:
            target_indices = tf.range(tf.cast(self.domain.size, 'int64'))
        elif isinstance(target, tf.Tensor):
            if not target.dtype.is_integer:
                raise TypeError
            target_indices = tf.cast(target, 'int64')
        else:
            target_indices = tf.cast(self.sub_domain(target).index, 'int64')
        if dense:
            return Relation(
                tf.cast(
                    tf.expand_dims(tf.scatter_nd(
                        tf.expand_dims(source_indices, 1), 
                        tf.ones_like(source_indices, dtype='bool'),
                        [self.domain.size]
                    ), 1)
                &   tf.expand_dims(tf.scatter_nd(
                        tf.expand_dims(target_indices, 1), 
                        tf.ones_like(target_indices, dtype='bool'),
                        [self.domain.size]
                    ), 0),
                    dtype
                ),
                self.domain, self.domain, validate=False
            )
        else:
            indices = tf.reverse(tf.reshape(tf.stack(tf.meshgrid(
                target_indices, source_indices
            ), axis=-1), [-1, 2]), [1])
            return Relation(
                tf.SparseTensor(
                    values=tf.ones(tf.shape(indices)[:1], dtype=dtype), 
                    indices=tf.cast(indices, 'int64'), 
                    dense_shape=[tf.cast(self.domain.size, 'int64')] * 2
                ),
                self.domain, self.domain, validate=False
            )
    def graph(self, /, name=None, *, alpha=None, beta=None, gamma=None, tnorm='product'):
        return Graph(self.domain, self.relation(name=name, alpha=alpha, beta=beta, gamma=gamma, tnorm=tnorm))
    @_eager_method
    def node(self, value):
        if not hashable(value):
            raise TypeError
        return Node(self.domain.value_to_index(value), self.domain)
    def sub_domain(self, /, values=None):
        return self.domain.sub_domain(values)
    def neighborhood(
        self, /, name=None, *, alpha=None, beta=None, gamma=None, 
        source=None, target=None, tnorm='product', **kwargs
    ):
        from ..tnorm import as_tnorm_tensor, AdditiveTNormTensor
        tnorm = as_tnorm_tensor(tnorm, type=AdditiveTNormTensor)
        return self.distance(
            name=name, alpha=alpha, beta=beta, gamma=gamma, tnorm=tnorm
        ).dijkstra_distance(
            source=source, target=target, **kwargs
        ).to_relation(tnorm=tnorm)
    def dijkstra_distance(
        self, /, name=None, *, alpha=None, beta=None, gamma=None, 
        source=None, target=None, tnorm='product', **kwargs
    ):
        return self.distance(
            name=name, alpha=alpha, beta=beta, gamma=gamma, tnorm=tnorm
        ).dijkstra_distance(
            source=source, target=target, **kwargs
        )
    @_eager_method
    def reorder(self, /, subset=None, *, e=None, method='uniform', seed=None):
        if e is None:
            e = [name for name, ep in self.e.items() if isinstance(ep, Relation)]
        return self.graph(name=e).reorder(
            subset=subset, method=method, seed=seed
        )
    @_eager_method
    def sample(self, /, size=None, *, e=None, source=None, method='uniform', seed=None):
        if e is None:
            e = [name for name, ep in self.e.items() if isinstance(ep, Relation)]
        return self.graph(name=e).sample(
            size=size, source=source, method=method, seed=seed
        )
    def _process_relation(self, relation):
        if isinstance(relation, pd.Series):
            relation = (
                self.domain.value_to_index(np.stack([
                    relation.index.get_level_values(_) 
                    for _ in relation.index.names
                ], axis=-1)),
                relation.values
            )
        if isinstance(relation, tuple):
            indices, values = relation
            indices = tf.cast(indices, 'int64')
            if not tf.is_tensor(values):
                values = tf.convert_to_tensor(values)
            dense_shape = tf.cast(tf.repeat(self.domain.size, 2), 'int64')
            relation = tf.SparseTensor(indices=indices, values=values, dense_shape=dense_shape)
        assertions = []
        if isinstance(relation, TypedFuzzyTensor):
            assertions.extend([
                relation.context.rank == 2,
                relation.context.values[0, 0] == self.domain.id,
                relation.context.values[1, 0] == self.domain.id
            ])
            relation = relation.values
        if isinstance(relation, SparseFuzzyTensor):
            assertions.extend([
                relation.default_value == 0.
            ])
            relation = relation.values
        if not isinstance(relation, tf.SparseTensor) or not relation.dtype.is_floating:
            raise TypeError
        assertions.extend([
            tf.rank(relation) == 2,
            tf.reduce_all(tf.shape(relation, out_type=self.domain.size.dtype) == self.domain.size)
        ])
        with tf.control_dependencies([tf.Assert(_, ('',)) for _ in assertions]):
            return tf.identity(relation)
    @staticmethod
    def _relation_sample_neighborhood_get_sample(gen, sample_size, sample):
        if len(sample) <= sample_size:
            return sample
        return sample.iloc[gen.choice(len(sample), size=sample_size, replace=False)]
    @staticmethod
    def _relation_sample_neighborhood_worker(item, o, kwargs, sample_size, window):
        s, T, V, gen = item
        max_dist = kwargs.get('max_dist')
        sample = [o.dijkstra_distance(source=t, **kwargs).droplevel('source') + v for t, v in zip(T, V, strict=True)]
        sample = pd.concat(sample, ignore_index=True, axis=1).fillna(np.inf).min(axis=1)
        if max_dist is None:
            max_dist = np.inf
        sample = sample.reset_index(name='distance').groupby(np.round(np.minimum(sample.values, max_dist) / window), group_keys=False).apply(
            partial(Ontology._relation_sample_neighborhood_get_sample, gen, sample_size)
        )
        sample['source'] = s
        return (
            sample.loc[
                ~sample['target'].apply(set(T).__contains__), 
                ['source', 'target', 'distance']
            ]
            .reset_index(drop=True)
            .astype({'source': 'int32', 'target': 'int32', 'distance': 'float32'})
        )
    @staticmethod
    def _relation_split_filter(relation, domain, axis):
        indices, values = relation.indices, relation.values
        if axis is None:
            mask = list(map(set(zip(*domain.numpy().T)).__contains__, zip(*indices.numpy().T)))
        else:
            mask = np.vectorize(set(domain.numpy()).__contains__)(indices[:, int(axis == 1)].numpy())
        mask = tf.constant(mask, dtype='bool')
        indices, values = (tf.boolean_mask(_, mask) for _ in (indices, values))
        return tf.SparseTensor(indices=indices, values=values, dense_shape=relation.dense_shape)
    @_eager_method
    def relation_split(self, /, relation, ratio=None, *, size=None, axis=0, seed=None, method='uniform', **kwargs):
        relation = self._process_relation(relation)
        gen = np.random.default_rng(seed=seed) if not isinstance(seed, np.random.Generator) else seed
        if ratio is not None and size is not None:
            raise ValueError
        if ratio is None and size is None:
            ratio = 0.5
        if ratio is not None and (isinstance(ratio, (int, float, np.number)) or tf.is_tensor(ratio)):
                ratio = (ratio, 1. - ratio)
        if ratio is not None and not isinstance(ratio, (tuple, list)):
            raise TypeError
        if axis is None:
            domain = TensorSet.unique(relation.indices).values
        else:
            if not isinstance(axis, (int, np.integer)) or axis not in (0, 1):
                raise ValueError
            domain, _ = tf.unique(relation.indices[:, int(axis == 1)])
        if ratio is not None:
            ratio = tf.stack(ratio).numpy()
            if len(ratio.shape) != 1 or ratio.shape[0] < 2 or abs(ratio.sum() - 1.) > 1e-2:
                raise ValueError
            split_size = np.floor(len(domain) * ratio[:-1])
            split_size = [*split_size, len(domain) - split_size.sum()]
        else:
            split_size = size.numpy() if tf.is_tensor(size) else np.asarray(size)
            if len(split_size.shape) != 1 or split_size.dtype.kind != 'i':
                raise TypeError
            if not (split_size >= 0).all() and split_size.sum() == len(domain):
                raise ValueError
        split_index = list(map(int, np.cumsum([0, *split_size])))
        if method == 'uniform':
            if kwargs:
                raise ValueError
            domain = tf.gather(domain, gen.permutation(len(domain)))
        elif method in ('bfs', 'dfs'):
            domain = self.graph(**kwargs).reorder(domain, method=method, seed=gen)
        else:
            raise NotImplementedError
        domain = tuple(
            domain[split_index[i]: split_index[i + 1]] 
            for i in range(len(split_size))
        )
        relation = tuple(
            type(self)._relation_split_filter(relation, _, axis) 
            for _ in domain
        )
        return relation
    @_eager_method
    def relation_sample(self, /, relation, *, method='uniform', seed=None, **kwargs):
        relation = self._process_relation(relation)
        gen = np.random.default_rng(seed=seed) if not isinstance(seed, np.random.Generator) else seed
        if method == 'uniform':
            sample_size = kwargs.pop('sample', 1)
            target = kwargs.pop('target', None)
            axis = kwargs.pop('axis', 0)
            if kwargs:
                raise ValueError
            if axis is None:
                if not isinstance(target, (list, tuple)):
                    target = (target, target)
                source, target = map(self.sub_domain, target)
                sample = tf.constant(gen.choice(len(source) * len(target), size=sample_size, replace=True), dtype='int64')
                sample = tf.stack([tf.gather(source.index, sample % len(source)), tf.gather(target.index, sample // len(source))], -1)
                indices = tf.concat([relation.indices, sample], 0)
                values = tf.concat([relation.values, tf.zeros([sample_size], dtype=relation.dtype)], 0)
            else:
                if axis not in (0, 1):
                    raise ValueError
                target = self.sub_domain(target)
                sample = tf.constant(gen.choice(target.index.numpy(), size=len(relation.values) * sample_size, replace=True), dtype='int64')
                indices = tf.concat([relation.indices, tf.stack([tf.tile(relation.indices[:, int(axis == 1)], [sample_size]), sample], axis=1)], 0)
                values = tf.concat([relation.values, tf.zeros([tf.size(relation.values) * sample_size], dtype=relation.dtype)], 0)
            return Relation(
                SparseFuzzyTensor(tf.sparse.reorder(tf.SparseTensor(
                    indices=indices,
                    values=values,
                    dense_shape=tf.cast([self.domain.size] * 2, 'int64')
                ))),
                self.domain, self.domain
            )
        if method == 'neighborhood':
            from ..tnorm import as_tnorm_tensor, AdditiveTNormTensor
            processes = kwargs.pop('processes', 1)
            chunksize = kwargs.pop('chunksize', 100)
            max_dist = kwargs.pop('max_dist', None)
            axis = kwargs.pop('axis', 1)
            if axis not in (0, 1):
                raise ValueError
            if tf.is_tensor(max_dist):
                max_dist = max_dist.numpy()
            window = kwargs.pop('window', 1.)
            if tf.is_tensor(window):
                window = window.numpy()
            sample_size = kwargs.pop('sample', 1)
            tnorm = as_tnorm_tensor(kwargs.pop('tnorm', 'product'))
            distance = pd.Series(
                tnorm.g(relation.values).numpy().astype('float32'), 
                index=pd.MultiIndex.from_arrays(
                    relation.indices.numpy().T.astype('int32'),
                    names=['source', 'target']
                )
            )
            source = distance.index.get_level_values('target' if axis == 1 else 'source').unique()
            source = self.domain.sequence(self.domain.values[source])
            graph_kwargs = {key: kwargs.pop(key, None) for key in ('name', 'alpha', 'beta', 'gamma')}
            graph = self.graph(**graph_kwargs, tnorm=tnorm)
            edge = graph.edge.values.values
            from ....ontology import Ontology as _Ontology
            dim = edge.dense_shape[0].numpy()
            v = pd.DataFrame({'vertex': np.arange(len(self.domain), dtype='int32')})
            e = pd.DataFrame(edge.indices.numpy().astype('int32'), columns=['source', 'target'])
            e['distance'] = tnorm.g(edge.values).numpy().astype('float32')
            e['tag'] = ''
            o = _Ontology(v, e)
            o.gt
            target = kwargs.pop('target', None)
            if target is not None:
                target = self.sub_domain(target)
            dijkstra_kwargs = dict(
                target=self.domain.value_to_index(target.values) if target is not None else None,
                distance='distance', max_dist=max_dist, filter_inf=False, 
                processes=1
            )
            from ....utils.multiprocessing import mp_imap
            distance = (
                distance.reset_index(name='distance').groupby('source' if axis == 1 else 'target', group_keys=False)
                .apply(
                    lambda _: pd.Series(_.to_dict('series')).apply(lambda _: _.values),
                    include_groups=False
                )
                .reset_index()
            )
            distance = distance.assign(gen=gen.spawn(len(distance))).values
            data = mp_imap(
                Ontology._relation_sample_neighborhood_worker,
                distance, const_args=(o, dijkstra_kwargs, sample_size, window), 
                processes=processes, chunksize=chunksize, **kwargs
            )
            data = pd.concat(list(data), ignore_index=True) if data else pd.DataFrame(columns=['source', 'target', 'distance'])
            if axis == 0:
                data = data.rename(columns={'source': 'target', 'target': 'source'})
            indices = tf.concat([relation.indices, tf.constant(data[['source', 'target']].values, dtype='int64')], 0)
            values = tf.concat([relation.values, tnorm.ginv(tf.constant(data['distance'].values, dtype=relation.dtype))], 0)
            return Relation(
                SparseFuzzyTensor(tf.sparse.reorder(tf.SparseTensor(
                    indices=indices,
                    values=values,
                    dense_shape=tf.cast([self.domain.size] * 2, 'int64')
                ))),
                self.domain, self.domain
            )
        raise NotImplementedError
    @staticmethod
    @tf.function(reduce_retracing=True)
    def _batch_sample(sample, order, batch_size, drop_remainder):
        size = tf.size(order, out_type=batch_size.dtype)
        remainder = size % batch_size
        order =  order[:-remainder] if drop_remainder & (remainder != 0) else order
        rowids = sample.indices[:, 0]
        ragged_indices, ragged_values = (
            tf.gather(tf.RaggedTensor.from_value_rowids(_, rowids, sample.dense_shape[0], validate=False), order)
            for _ in (sample.indices, sample.values)
        )
        batch_row_starts = ragged_values.row_starts()[: : batch_size]
        return tuple(
            tf.RaggedTensor.from_row_starts(_.values, batch_row_starts, validate=False)
            for _ in (ragged_indices, ragged_values)
        )
    @_eager_method
    def relation_dataset(
        self, /, relation, *, split=None, source_search=None, target_search=None, target_space=None, dual=False, 
        unstack=False, seed=None, batch_size=32, merge_method='batch', drop_remainder=False, repeat=...
    ):
        relation = self._process_relation(relation)
        if unstack:
            def process_dataset(d):
                steps_per_epoch, config = d.steps_per_epoch, d.config
                d = d.map(lambda indices, values: (tuple(tf.unstack(indices, axis=1, num=2)), values))
                d.steps_per_epoch, d.config = steps_per_epoch, config
                return d
            d = self.relation_dataset(
                relation, split=split, source_search=source_search, target_search=target_search, target_space=target_space, dual=dual,
                seed=seed, batch_size=batch_size, merge_method=merge_method, drop_remainder=drop_remainder, repeat=repeat
            )
            return process_dataset(d) if split is None else tuple(map(process_dataset, d))
        if split is not None:
            if not isinstance(split, dict):
                split = dict(ratio=split, **(source_search if source_search is not None else {}))
            if not isinstance(seed, (list, tuple)):
                gen = (
                    seed if callable(seed)
                    else partial(np.random.default_rng, seed=seed) if not isinstance(seed, np.random.Generator) 
                    else partial(identity, seed)
                )
                if 'seed' not in split:
                    split['seed'] = gen()
                split_size = len(split.get('ratio', (None, None)))
                seed = [_gen_spawn(gen, split_size, i) for i in range(split_size)]
            elif 'seed' not in split:
                split = split | dict(seed=seed[-1])
            relations = self.relation_split(relation, **split)
            return tuple(
                self.relation_dataset(
                    r, source_search=source_search, target_search=target_search, target_space=target_space, dual=dual,
                    seed=g, batch_size=batch_size, merge_method=merge_method, drop_remainder=drop_remainder, repeat=repeat
                )
                for r, g in zip(relations, seed, strict=True)
            )
        gen = (
            seed if callable(seed)
            else partial(np.random.default_rng, seed=seed) if not isinstance(seed, np.random.Generator) 
            else partial(identity, seed)
        )
        if dual:
            source_search, source_search_dual = source_search if isinstance(source_search, tuple) else (source_search,) * 2
            target_search, target_search_dual = target_search if isinstance(target_search, tuple) else (target_search,) * 2
            target_space, target_space_dual = target_space if isinstance(target_space, tuple) else (target_space,) * 2
            dataset = self.relation_dataset(
                relation, source_search=source_search, target_search=target_search, target_space=target_space,
                seed=_gen_spawn(gen, 2, 0), batch_size=batch_size, merge_method=merge_method, 
                drop_remainder=drop_remainder, repeat=repeat
            )
            dataset_dual = self.relation_dataset(
                tf.sparse.transpose(relation), source_search=source_search_dual, 
                target_search=target_search_dual, target_space=target_space_dual,
                seed=_gen_spawn(gen, 2, 1), batch_size=batch_size, merge_method=merge_method, 
                drop_remainder=drop_remainder, repeat=repeat
            )
            return dataset_merge(dataset, dataset_dual, method=merge_method)
        source_search = dict() if source_search is None else dict(source_search)
        target_search = dict() if target_search is None else dict(target_search)
        if target_space is not None:
            if 'target' in target_search:
                raise ValueError
            target_search['target'] = target_space
        source, _ = tf.unique(relation.indices[:, 0])
        if batch_size is None:
            batch_size = tf.size(source)
        batch_size = tf.cast(batch_size, 'int32')
        repeat = None if repeat is ... else 1 if repeat is None else int(repeat)
        drop_remainder = tf.cast(drop_remainder, 'bool')
        method = source_search.pop('method', 'uniform')
        if method == 'uniform':
            if source_search:
                raise ValueError
            compile_reorder = lambda source_gen: source_gen.permutation
        elif method in ('bfs', 'dfs'):
            source_graph = self.graph(**source_search)
            compile_reorder = lambda source_gen: partial(source_graph.reorder, method=method, seed=source_gen)
        else:
            raise NotImplementedError
        def iterator(source, relation, gen):
            gen = gen()
            reorder = compile_reorder(*gen.spawn(1))
            for epoch in itertools.islice(itertools.count(), None, repeat):
                sample = self.relation_sample(relation, seed=gen, **target_search).values.values
                order = tf.constant(reorder(source), dtype=source.dtype)
                yield from zip(*type(self)._batch_sample(sample, order, batch_size, drop_remainder))
        def dataset(source, relation, gen):
            d = tf.data.Dataset.from_generator(
                partial(iterator, source, relation, gen),
                output_signature=(
                    tf.TensorSpec(shape=(None, 2), dtype='int64'),
                    tf.TensorSpec(shape=(None,), dtype=relation.dtype)
                )
            )
            d.steps_per_epoch = int(tf.cond(
                drop_remainder, 
                lambda: tf.math.floor(tf.size(source) / batch_size),
                lambda: tf.math.ceil(tf.size(source) / batch_size),
            ).numpy())
            d.config = types.SimpleNamespace(source=source, relation=relation, generator=gen)
            return d
        return dataset(source, relation, gen)



