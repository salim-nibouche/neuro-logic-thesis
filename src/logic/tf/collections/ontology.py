
import tensorflow as tf, pandas as pd, numpy as np, typing
from .util import (
    _field_repr, _eager_method, LogicalTensor, AbstractFuzzyTensor, FuzzyTensor, SparseFuzzyTensor, hashable, partial,
    safe_multiply, sparse_maximum, sparse_minimum
)
from .domain import _default_dtype, CachedExtensionType, Domain, StructuredDomain, Sequence, Index, Fuzzy, FUZZY
from .typing import ContextName, FiniteContext, TypedTensor, TypedFuzzyTensor, Element, _cross_gather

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
        values = self._values if values is None else tf.nest.map_structure(values, self._nested_values) if callable(values) else values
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
    def from_py(cls, domain, values, dtype):
        if isinstance(dtype, str) and dtype.startswith('fuzzy'):
            dtype = dtype.replace('fuzzy', 'float')
            cls = Class
        return cls(tf.constant(values, dtype=dtype), domain)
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
        

class Class(VProperty, TypedFuzzyTensor):
    def __init__(self, /, values, vertex, domain=FUZZY, *, validate=True):
        if not isinstance(domain, Fuzzy):
            raise TypeError
        super().__raw_init__(values, vertex, domain=domain, validate=validate)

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
        values = self._values if values is None else tf.nest.map_structure(values, self._nested_values) if callable(values) else values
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
    def from_py(cls, domain, indices, values, dtype):
        if isinstance(dtype, str) and dtype.startswith('fuzzy'):
            dtype = dtype.replace('fuzzy', 'float')
            cls = Relation
        return cls(
                tf.sparse.reorder(tf.SparseTensor(
                    values=(
                        tf.ones([len(indices)], dtype=dtype) 
                        if values is None else tf.constant(values, dtype=dtype)
                    ), 
                    indices=tf.constant(indices, dtype='int64'), 
                    dense_shape=tf.constant([len(domain)] * 2, dtype='int64')
                )), 
                domain, domain
            )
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
    def transitive_closure(
        self, /, source=None, target=None, tnorm='product', backend='tf', **kwargs
    ):
        if not isinstance(self.values, SparseFuzzyTensor):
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
        if backend == 'tf':
            with tf.control_dependencies([tf.Assert(test, ('',))]):
                values = self.values.transitive_closure(
                    source=source.index if source is not None else None, 
                    target=target.index if target is not None else None,
                    tnorm=tnorm, **kwargs
                )
        elif backend == 'py':
            if not tf.executing_eagerly():
                raise RuntimeError
            if not test.numpy():
                raise ValueError
            from ....ontology import Ontology
            from ..tnorm import as_tnorm_tensor
            tnorm = as_tnorm_tensor(tnorm)
            bound = tnorm.bound.numpy()
            max_dist = kwargs.pop('max_dist', None)
            max_dist = bound if max_dist is None else np.minimum(max_dist, bound)
            if not np.isfinite(max_dist):
                max_dist = None
            dense = bool(kwargs.pop('dense', False))
            sparse = self.values.values
            dim = sparse.dense_shape[0].numpy()
            v = pd.DataFrame({'vertex': np.arange(dim)})
            e = pd.DataFrame(sparse.indices.numpy(), columns=['source', 'target'])
            e['distance'] = tnorm.g(sparse.values).numpy()
            e['tag'] = ''
            o = Ontology(v, e)
            values = o.dijkstra_distance(
                source=source.index.numpy() if source is not None else None, 
                target=target.index.numpy() if target is not None else None,
                distance='distance', max_dist=max_dist, filter_inf=not dense, **kwargs
            )
            indices_0 = values.index.get_level_values('source')
            indices_1 = values.index.get_level_values('target')
            if source is not None:
                indices_0 = source.value_to_index(source.super_domain.values[indices_0])
            if target is not None:
                indices_1 = target.value_to_index(target.super_domain.values[indices_1])
            values = SparseFuzzyTensor(tf.sparse.reorder(tf.SparseTensor(
                indices=tf.constant(np.stack([indices_0, indices_1], axis=1), dtype='int64'),
                values=tnorm.ginv(tf.constant(values.values, dtype=sparse.dtype)),
                dense_shape=[
                    sparse.dense_shape[0] if source is None else tf.cast(source.size, 'int64'),
                    sparse.dense_shape[1] if target is None else tf.cast(target.size, 'int64')
                ]
            )))
            if dense:
                values = values.dense
        else:
            raise NotImplementedError
        return type(self)(
            values, 
            source if source is not None else self.source, 
            target if target is not None else self.target
        )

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
    def py(self):
        from ....ontology import Ontology
        vertex = self.vertex.values
        vdf = pd.DataFrame({'vertex': vertex})
        edf = self.edge.pandas().reset_index(name='weight').assign(tag='')
        return Ontology(vdf, edf)
    @_eager_method
    def gt(self):
        o = self.py()
        g = o.gt
        g.ep['weight'] = o.gt_ep('weight')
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
    def neighborhood(
        self, /, *, alpha=None, beta=None, beta_=None, source=None, target=None, tnorm='product', **kwargs
    ):
        adj = self.edge
        if not isinstance(adj.values, SparseFuzzyTensor):
            raise TypeError
        if alpha is not None or beta is not None or beta_ is not None:
            from ..tnorm import as_tnorm_tensor
            tnorm = as_tnorm_tensor(tnorm)
            def _f(adj):
                dist = tnorm.g(adj)
                if beta is not None:
                    dist = dist + tnorm.g(beta)
                if alpha is not None:
                    dist = alpha(dist) if callable(alpha) else safe_multiply(dist, alpha)
                if beta_ is not None:
                    dist = dist + beta_
                return tnorm.ginv(dist)
            adj = adj.apply(values=SparseFuzzyTensor(
                tf.sparse.map_values(_f, adj.values.values)
            ), validate=False)
        return adj.transitive_closure(source=source, target=target, tnorm=tnorm, **kwargs)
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
        if tf.is_tensor(subset):
            if not isinstance(subset, tf.Tensor) or not subset.dtype.is_integer:
                raise TypeError
            subset = subset.numpy()
            if len(subset.shape) != 1:
                raise ValueError
            subset = self.vertex.values[subset]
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
    def __init__(self, domain, v, e):
        self.domain = domain
        with tf.control_dependencies([tf.Assert(
            tf.reduce_all([c.context.values[0, 0] == domain.id for c in v.values()])
        &   tf.reduce_all([r.context.values[0, 0] == domain.id for r in e.values()])
        &   tf.reduce_all([r.context.values[1, 0] == domain.id for r in e.values()])
        , ('',))]):
            self.v, self.e = tf.nest.map_structure(tf.identity, (v, e))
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
            self.v | v if v is not None else self.v, 
            self.e | e if e is not None else self.e
        )
    @_eager_method
    def py(self):
        from ....ontology import Ontology
        vertex = self.domain.values
        vdf = pd.concat([c.pandas() for c in self.v.values()], axis=1, keys=list(self.v.keys())).fillna(0.)
        edf = pd.concat([r.pandas() for r in self.role.values()], axis=0, keys=list(self.role.keys()), names=['tag'])
        return Ontology(vdf.reset_index([]), edf.fillna(0.).to_frame(name='weight').reorder_levels(['source', 'target', 'tag']))
    @_eager_method
    def gt(self):
        o = self.py()
        g = o.gt
        for name in self.v:
            g.vp[name] = o.gt_vp(name)
        for name in self.e:
            g.ep[name] = o.gt_ep((o.tag == name) * o.e['weight'])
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
        v = {name: VProperty.from_py(domain, ontology.v[name].values, dtype) for name, dtype in v.items()}
        edge = ontology.edges().map(lambda e: tuple(map(instance_to_index.__getitem__, e)))
        edf = ontology.e.reset_index('tag').set_index(edge).sort_index()
        edge = np.stack([edf.index.get_level_values(_) for _ in edf.index.names], axis=-1)
        dense_shape = tf.constant([len(ontology.vertex)] * 2, dtype='int64')
        tags = ontology.tag.value_counts().to_dict()
        e = {
            (name[0] if isinstance(name, tuple) else name): 
            EProperty.from_py(
                domain, edf.index[edf['tag'] == name].to_frame().values, None, dtype
            )
            if name in tags else
            EProperty.from_py(
                domain, edf.index[edf['tag'] == name[0]].to_frame().values, 
                edf.loc[edf['tag'] == name[0], name[1]].values, dtype
            )
            if isinstance(name, tuple) and len(name) == 2 and name[0] in tags else
            EProperty.from_py(domain, edge, edf[name].values, dtype)
            for name, dtype in e.items()
        }
        return cls(domain, v, e)
    def graph(self, /, name=None, *, alpha=None, beta=None, beta_=None, tnorm='product'):
        if name is not None:
            if alpha is not None or beta is not None or beta_ is not None:
                raise ValueError
            if hashable(name):
                return Graph(self.domain, self.e[name])
            else:
                return self.graph(alpha={_: None for _ in name})
        from ..tnorm import as_tnorm_tensor
        tnorm = as_tnorm_tensor(tnorm)
        if alpha is None and beta is None and beta_ is None:
            alpha = beta = beta_ = {name: None for name, ep in self.e.items() if isinstance(ep, Relation)}
        if alpha is None:
            alpha = dict()
        if beta is None:
            beta = dict()
        if beta_ is None:
            beta_ = dict()
        adjency = {key: self.e[key] for key in set(alpha) | set(beta) | set(beta_)}
        if not all(isinstance(_.values, SparseFuzzyTensor) for _ in adjency.values()):
            raise TypeError
        def _f(alpha, beta, beta_, adj):
            dist = tnorm.g(adj)
            if beta is not None:
                dist = dist + tnorm.g(beta)
            if alpha is not None:
                dist = alpha(dist) if callable(alpha) else safe_multiply(dist, alpha)
            if beta_ is not None:
                dist = dist + beta_
            return dist
        context = next(iter(adjency.values())).context
        with tf.control_dependencies([
            tf.Assert(tf.reduce_all([adj.values.default_value == 0. for adj in adjency.values()]), ('',)),
            tf.Assert(tf.reduce_all(context.values[0] == context.values[1]), ('',)),
            tf.Assert(tf.reduce_all([tf.reduce_all(adj.context.values == context.values) for adj in list(adjency.values())[1:]]), ('',))
        ]):
            adjency = tuple(
                tf.sparse.map_values(partial(_f, alpha.get(key), beta.get(key), beta_.get(key)), adj.values.values)
                for key, adj in adjency.items()
            )
            adj = adjency[0]
            _inf = tf.constant(float('inf'), dtype=adj.dtype)
            for _ in adjency[1:]:
                adj = sparse_minimum(adj, _, default=_inf)
            adj = tf.sparse.map_values(tnorm.ginv, adj)
            adj = Relation(SparseFuzzyTensor(adj), context.values[0], context.values[1], validate=False)
            return Graph(self.domain, adj)
    @_eager_method
    def node(self, value):
        if not hashable(value):
            raise TypeError
        return Node(self.domain.value_to_index(value), self.domain)
    def sub_domain(self, values):
        if isinstance(values, Domain):
            if not isinstance(values, Sequence) or values.index is None:
                raise TypeError
            with tf.control_dependencies([tf.Assert(values._super_domain.id == self.domain.id, ('',))]):
                return tf.identity(values)
        if values is None:
            values = self.domain.values
        if isinstance(values, tf.Tensor):
            if not values.dtype.is_integer:
                raise TypeError
            values = self.domain.values[values.numpy()]
        return self.domain.sequence(values)
    def neighborhood(
        self, /, name=None, *, alpha=None, beta=None, beta_=None, source=None, target=None, tnorm='product', **kwargs
    ):
        return self.graph(name=name, alpha=alpha, beta=beta, beta_=beta_, tnorm=tnorm).neighborhood(
            source=source, target=target, tnorm=tnorm, **kwargs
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
        s, t, v, gen = item
        max_dist = kwargs.get('max_dist')
        sample = o.dijkstra_distance(source=t, **kwargs)
        if max_dist is None:
            max_dist = np.inf
        sample = sample.reset_index(name='distance').groupby(np.round(np.minimum(sample.values, max_dist) / window), group_keys=False).apply(
            partial(Ontology._relation_sample_neighborhood_get_sample, gen, sample_size)
        )
        sample['source'] = s
        sample['distance'] += v
        return sample.loc[sample['target'] != t, ['source', 'target', 'distance']].reset_index(drop=True)
    @_eager_method
    def relation_sample(self, /, relation, *, method='uniform', seed=None, **kwargs):
        relation = self._process_relation(relation)
        gen = np.random.default_rng(seed=seed) if not isinstance(seed, np.random.Generator) else seed
        if method == 'uniform':
            sample_size = kwargs.pop('sample', 1)
            target = self.sub_domain(kwargs.pop('target', None))
            if kwargs:
                raise ValueError
            sample = tf.constant(gen.choice(target.index.numpy(), size=len(relation.values) * sample_size, replace=True), dtype='int64')
            indices = tf.concat([relation.indices, tf.stack([tf.tile(relation.indices[:, 0], [sample_size]), sample], axis=1)], 0)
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
            from ..tnorm import as_tnorm_tensor
            processes = kwargs.pop('processes', 1)
            chunksize = kwargs.pop('chunksize', 100)
            max_dist = kwargs.pop('max_dist', None)
            if tf.is_tensor(max_dist):
                max_dist = max_dist.numpy()
            window = kwargs.pop('window', 1.)
            if tf.is_tensor(window):
                window = window.numpy()
            sample_size = kwargs.pop('sample', 1)
            tnorm = as_tnorm_tensor(kwargs.pop('tnorm', 'product'))
            distance = pd.Series(
                tnorm.g(relation.values).numpy(), 
                index=pd.MultiIndex.from_arrays(
                    list(map(pd.Index(self.domain.values).__getitem__, relation.indices.numpy().T)),
                    names=['source', 'target']
                )
            )
            source = distance.index.get_level_values('target').unique()
            source = self.domain.sequence(source)
            graph_kwargs = {key: kwargs.pop(key, None) for key in ('name', 'alpha', 'beta', 'beta_')}
            graph = self.graph(**graph_kwargs, tnorm=tnorm)
            edge = graph.edge.values.values
            from ....ontology import Ontology as _Ontology
            dim = edge.dense_shape[0].numpy()
            v = pd.DataFrame({'vertex': self.domain.values})
            e = pd.DataFrame(edge.indices.numpy(), columns=['source', 'target']).map(self.domain.values.__getitem__)
            e['distance'] = tnorm.g(edge.values).numpy()
            e['tag'] = ''
            o = _Ontology(v, e)
            target = kwargs.pop('target', None)
            if target is not None:
                target = self.sub_domain(target)
            dijkstra_kwargs = dict(
                target=target.values if target is not None else None,
                distance='distance', max_dist=max_dist, filter_inf=False, 
                processes=1
            )
            from ....utils.multiprocessing import mp_imap
            distance = distance.reset_index(name='distance').assign(gen=gen.spawn(len(distance))).values
            data = mp_imap(
                Ontology._relation_sample_neighborhood_worker,
                distance, const_args=(o, dijkstra_kwargs, sample_size, window), 
                processes=processes, chunksize=chunksize, **kwargs
            )
            data = pd.concat(list(data), ignore_index=True)
            indices = tf.concat([relation.indices, tf.constant(self.domain.value_to_index(data[['source', 'target']].values), dtype='int64')], 0)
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
        self, /, relation, *, split=None, source_search=None, target_search=None, dual=False, 
        unstack=False, seed=None, batch_size=32, drop_remainder=False
    ):
        relation = self._process_relation(relation)
        gen = np.random.default_rng(seed=seed) if not isinstance(seed, np.random.Generator) else seed
        if unstack:
            return self.relation_dataset(
                relation, split=split, source_search=source_search, target_search=target_search, dual=dual,
                seed=gen, batch_size=batch_size, drop_remainder=drop_remainder
            ).map(lambda indices, values: (tuple(tf.unstack(indices, axis=1, num=2)), values))
        if dual:
            source_search, source_search_dual = source_search if isinstance(source_search, tuple) else (source_search,) * 2
            target_search, target_search_dual = target_search if isinstance(target_search, tuple) else (target_search,) * 2
            gen, gen_dual = gen.spawn(2)
            dataset = self.relation_dataset(
                relation, split=split, source_search=source_search, target_search=target_search, 
                unstack=unstack,seed=gen, batch_size=batch_size, drop_remainder=drop_remainder
            )
            dataset_dual = self.relation_dataset(
                tf.sparse.transpose(relation), split=split, source_search=source_search_dual, target_search=target_search_dual, 
                unstack=unstack, seed=gen_dual, batch_size=batch_size, drop_remainder=drop_remainder
            )
            return tf.data.Dataset.zip(dataset, dataset_dual).map(lambda _: tf.nest.map_structure(lambda a, b: tf.concat([a, b], 0), *_))
        source_search = dict() if source_search is None else dict(source_search)
        target_search = dict() if target_search is None else dict(target_search)
        source, _ = tf.unique(relation.indices[:, 0])
        if batch_size is None:
            batch_size = tf.size(source)
        batch_size = tf.cast(batch_size, 'int32')
        drop_remainder = tf.cast(drop_remainder, 'bool')
        method = source_search.pop('method', 'uniform')
        source_gen, = gen.spawn(1)
        if method == 'uniform':
            if source_search:
                raise ValueError
            reorder = source_gen.permutation
        elif method in ('bfs', 'dfs'):
            source_graph = self.graph(**source_search)
            reorder = partial(source_graph.reorder, method=method, seed=source_gen)
        else:
            raise NotImplementedError
        def filter_source(source, indices, values):
            mask = np.vectorize(set(source.numpy()).__contains__)(indices[:, 0].numpy())
            return tuple(tf.boolean_mask(_, mask) for _ in (indices, values))
        def iterator(source, relation, gen):
            sample = self.relation_sample(relation, seed=gen, **target_search).values.values
            order = reorder(source)
            yield from zip(*type(self)._batch_sample(sample, order, batch_size, drop_remainder))
        def dataset(source, relation, gen):
            return tf.data.Dataset.from_generator(
                partial(iterator, source, relation, gen),
                output_signature=(
                    tf.TensorSpec(shape=(None, 2), dtype='int64'),
                    tf.TensorSpec(shape=(None,), dtype=relation.dtype)
                )
            )
        if split is None:
            return dataset(source, relation, gen)
        else:
            if isinstance(split, (int, float, np.number)) or tf.is_tensor(split):
                split = (split, 1. - split)
            if not isinstance(split, tuple):
                raise TypeError
            split = tf.stack(split).numpy()
            if len(split.shape) != 1 or split.shape[0] < 2 or abs(split.sum() - 1.) > 1e-2:
                raise ValueError
            split_size = [*(len(source) * split[:-1]), len(source) - size.sum()]
            split_index = np.cumsum([0, *split_size])
            source = reorder(source)
            source = tuple(
                source[split_index[i]: split_index[i + 1]] 
                for i in range(len(split))
            )
            relation = tuple(
                self._process_relation(filter_source(_, relation.indices, relation.values)) 
                for _ in source
            )
            gen = tuple(gen.spawn(len(split)))
            return tuple(dataset(*args) for args in zip(source, relation, gen))



