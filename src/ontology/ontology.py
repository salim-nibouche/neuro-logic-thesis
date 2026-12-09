
import sys, os, warnings, rdflib
import numpy as np, pandas as pd
from functools import reduce, partial
from collections import OrderedDict, defaultdict

from .util import (
    get_dtype, str_format as _str_format, element_or_tuple as _element_or_tuple_,
    outer_merge as _outer_merge_, inner_merge as _inner_merge_, 
    _tab_, _underline_, _row_filt_
)
from ..utils import iterable, hashable, reversed_tuple, sorted_tuple, rpartial
from ..utils.data import pandas_state

class BaseOntology:
    
    def __init__(self, *args, **kwargs):
        if not args:
            vdf = pd.DataFrame({'vertex': []}).set_index('vertex', drop=True)
            edf = pd.DataFrame({'source': [], 'target':[], 'tag':[]}).set_index(['source', 'target', 'tag'], drop=True)
        elif len(args) == 1:
            other = args[0]
            if isinstance(other, BaseOntology):
                vdf, edf = pd.DataFrame(other.v), pd.DataFrame(other.e)
                kwargs.setdefault('vtype', other.vdtype)
                kwargs.setdefault('etype', other.edtype)
            elif isinstance(other, rdflib.graph.Graph) or (
                isinstance(other, pd.DataFrame) and set(other.keys()) == {'source', 'target', 'predicate'}
                and other['predicate'].apply(rpartial(isinstance, rdflib.term.URIRef)).any()
            ):
                tags = kwargs.pop('tags', None)
                columns = kwargs.pop('columns', None)
                columns_preprocess = kwargs.pop('columns_preprocess', _element_or_tuple_)
                node_columns = kwargs.pop('node_columns', None)
                edf = (
                    pd.DataFrame(list(map(list,other)), columns=['source', 'tag', 'target'])
                    if isinstance(other, rdflib.graph.Graph)
                    else other.reset_index(drop=True).rename(columns={'predicate': 'tag'})[['source', 'tag', 'target']]
                )
                vertices = list(set(pd.concat([edf['source'], edf['target']])))
                vdf = pd.DataFrame({'vertex':vertices})
                node_columns = set(node_columns) if node_columns is not None else set()
                columns = dict(columns) if columns is not None else dict()
                if not node_columns <= set(columns.values()):
                    raise ValueError
                if node_columns:
                    node_columns = set(node_columns)
                    for predicate in node_columns:
                        bridge_nodes = edf.loc[edf['tag'] == predicate, 'target']
                        if bridge_nodes.duplicated().any():
                            raise ValueError(predicate)
                        bridge_nodes = edf.loc[edf['source'].apply(set(bridge_nodes).__contains__), ['source', 'target']]
                        if bridge_nodes['source'].duplicated().any():
                            raise ValueError(predicate)
                        bridge_nodes = dict(bridge_nodes.values)
                        edf['target'] = edf['target'].apply(lambda x: bridge_nodes.get(x, x))
                        vdf = vdf.loc[~vdf['vertex'].apply(set(bridge_nodes).__contains__)]
                if columns is not None:
                    if not isinstance(columns_preprocess, dict):
                        columns_preprocess = {col:columns_preprocess for col in columns}
                    for col, predicate in columns.items():
                        attribute_df = edf.loc[edf['tag'] == predicate, ['source', 'target']]
                        attribute_set = set(attribute_df['target'].unique())
                        if edf['source'].apply(attribute_set.__contains__).any():
                            raise ValueError(predicate)
                        vdf = vdf.loc[~vdf['vertex'].apply(set(attribute_set).__contains__)]
                        target_dic = defaultdict(list)
                        target_dic.update(
                            attribute_df.set_index('source', drop=True)['target']
                            .groupby('source').apply(list).to_dict()
                        )
                        vdf[col] = vdf['vertex'].map(target_dic).apply(columns_preprocess[col])
                if tags is not None:
                    edf = edf[edf['tag'].apply(set(tags).__contains__)]
                vdf.set_index('vertex', drop=True, inplace=True)
                edf.set_index(['source', 'target', 'tag'], drop=True, inplace=True)
            else:
                raise NotImplementedError
        elif len(args) == 2:
            vdf, edf = map(pd.DataFrame, args)
            if 'vertex' in vdf.keys():
                vdf.set_index('vertex', drop=True, inplace=True)
            if set(edf.keys()) >= {'source', 'target', 'tag'}:
                edf.set_index(['source', 'target', 'tag'], drop=True, inplace=True)
            if vdf.index.nlevels != 1 or vdf.index.name != 'vertex':
                raise ValueError
            if edf.index.nlevels != 3 or set(edf.index.names) != {'source', 'target', 'tag'}:
                raise ValueError
        else:
            raise NotImplementedError
        self.v, self.e = vdf, edf
        self.vdtype, self.edtype = kwargs.get('vdtype'), kwargs.get('edtype')
    @property
    def vdtype(self):
        vdtype, vdf = self._vdtype, self.v
        for col in [col for col in vdf.keys() if col not in vdtype]:
            vdtype[col] = get_dtype(vdf[col])
        return vdtype
    @vdtype.setter
    def vdtype(self, value):
        self._vdtype = value if value is not None else {}
    @property
    def edtype(self):
        edtype, edf = self._edtype, self.e
        for col in [col for col in edf.keys() if col not in edtype]:
            edtype[col] = get_dtype(edf[col])
        return edtype
    @edtype.setter
    def edtype(self, value):
        self._edtype = value if value is not None else {}
    def to_rdf(self):
        G = rdflib.Graph()
        for triple in map(list, self.e.index):
            for i in range(3):
                if not isinstance(triple[i], rdflib.term.Node):
                    triple[i] = rdflib.Literal(triple[i])
            G.add((triple[0], triple[2], triple[1]))
        for col in self.v.keys():
            predicate = (
                col if isinstance(col, rdflib.term.Node) 
                else rdflib.Literal(col)
            )
            for vertex in self.v.index:
                x = self.v.loc[vertex, col]
                if not isinstance(vertex, rdflib.term.Node):
                    vertex = rdflib.Literal(vertex)
                if not isinstance(x, rdflib.term.Node):
                    x = rdflib.Literal(x)
                G.add((vertex, predicate, x))
        return G
    @property
    def vertex(self):
        return self.v.index
    @property
    def source(self):
        return self.e.index.get_level_values('source')
    @property
    def target(self):
        return self.e.index.get_level_values('target')
    @property
    def tag(self):
        return self.e.index.get_level_values('tag')
    @property
    def vindex(self):
        try:
            return self._vindex
        except AttributeError:
            self._vindex = vindex = dict(map(reversed, enumerate(self.v.index)))
            return vindex
    @property
    def eindex(self):
        try:
            return self._eindex
        except AttributeError:
            self._eindex = eindex = dict(map(reversed, enumerate(self.e.index)))
            return eindex
    def nodes(self):
        return self.v.index
    def node_set(self):
        try:
            return self._node_set
        except AttributeError:
            self._node_set = node_set = set(self.nodes())
            return node_set
    def edges(self, tag=False):
        return self.e.index if tag else self.e.index.droplevel('tag')
    def edge_set(self, tag=False):
        attr = '_edge_set_' + ('tag' if tag else 'notag')
        try:
            return getattr(self, attr)
        except AttributeError:
            setattr(self, attr, (edge_set := set(self.edges(tag))))
            return edge_set
    def num_nodes(self):
        return len(self.v)
    def num_edges(self):
        return len(self.e)
    def __getstate__(self):
        return self.v, self.e
    def __setstate__(self, state):
        v, e = state[:2]
        self.__init__(v,e)
    def __iter__(self):
        return iter((self.v, self.e))
    def __str__(self):
        width, height = 25, 20
        vheader, eheader = ('vertex',), ('source', 'target', 'tag')
        vend, eend = '%d vertices' % len(self.v), '%d edges' % len(self.e)
        v, e = self.v.index.map(lambda v: (v,)), self.e.index
        if not len(v): v = [[' ' * len(name) for name in vheader]]
        if not len(e): e = [[' ' * len(name) for name in eheader]]
        vstr = _str_format(v, vheader, vend, width, height)
        estr = _str_format(e, eheader, eend, width, height)
        return '\n'.join(' │ '.join(row) for row in zip(vstr.split('\n'), estr.split('\n'), strict=True))
    def __repr__(self):
        return "<%s object with %d vertices and %d edges at %s>" % (
            self.__class__.__name__,
            len(self.v),
            len(self.e),
            hex(id(self))
        )
    def _repr_html_(self):
        return (
            "<div><table border=\"1\">\n<tr>\n<th><center>vertices</center></th>\n"
            "<th><center>edges</center></th>\n</tr>\n<tr>\n<th>%s</th>\n<th>%s</th>"
            "\n</tr>\n</table></div>"
        ) % (self.v[[]]._repr_html_(), self.e[[]]._repr_html_())
    from .util import vsummary, esummary
    from .util import ontology_filter as _filter_, dataframe_filter as _df_filter_
    _df_filter_ = staticmethod(_df_filter_)
    def vfilter(self, *args, **kwargs):
        return self._df_filter_(self.v, *args, **kwargs)
    def efilter(self, *args, **kwargs):
        return self._df_filter_(self.e, *args, **kwargs)
    def filter(self, vinfo=None, einfo=None, v=None, e=None, **kwargs):
        vdf, edf = self.v, self.e
        if v is not None:
            vdf = vdf[self.vfilter(v)]
        if e is not None:
            edf = edf[self.efilter(e)]
        if vinfo is not None:
            vdf = vdf.filter(items=vinfo)
        if einfo is not None:
            edf = edf.filter(items=einfo)
        return type(self)(vdf, edf, **kwargs)
    def assign(self, vinfo=None, einfo=None, v=None, e=None, **kwargs):
        vdf, edf = self.v, self.e
        vdf = vdf.copy() if vinfo is None else vdf.assign(**vinfo)
        edf = edf.copy() if einfo is None else edf.assign(**einfo)
        if v is not None:
            vdf.index = (
                v if isinstance(v, pd.Index) 
                else pd.Index(v.loc[vdf.index].values, name='vertex') if isinstance(v, pd.Series)
                else vdf.index.map(v) if callable(v)
                else pd.Index(v, name='vertex')
            )
        if e is not None:
            edf.index = (
                e if isinstance(e, pd.Index) 
                else pd.MultiIndex.from_tuples(e.tolist(), names=['source', 'target', 'tag']) 
                if isinstance(e, np.ndarray)
                else pd.MultiIndex.from_tuples(e.loc[edf.index].tolist(), names=['source', 'target', 'tag']) 
                if isinstance(e, pd.Series)
                else pd.MultiIndex.from_frame(e.loc[edf.index, ['souce', 'target', 'tag']]) 
                if isinstance(e, pd.DataFrame)
                else pd.MultiIndex.from_arrays([e[k] for k in ('source', 'target', 'tag')], names=['source', 'target', 'tag'])
                if isinstance(e, dict)
                else edf.index.map(e) if callable(e)
                else pd.MultiIndex.from_tuples(e, names=['source', 'target', 'tag']) 
            )
        return type(self)(vdf, edf, **kwargs)
    def __getitem__(self, item):
        if isinstance(item, pd.Series):
            return self.__getitem__((item,))
        elif isinstance(item, tuple) and all(isinstance(arg, (pd.Series, dict)) for arg in item):
            v, e, kwargs = self._filter_(item)
            return self.__class__(v, e, **kwargs)
        else:
            raise KeyError(repr(item))
    def __setitem__(self, item, value):
        if isinstance(item, str) and item in ('v', 'e'):
            getattr(self, item).index = value
            return
        if not isinstance(item, tuple):
            raise TypeError
        match len(item):
            case 2:
                t, key = item
                if t not in ('v', 'e'):
                    raise ValueError
                if isinstance(key, slice):
                    if key == slice(None, None, None):
                        key = getattr(self, t).columns
                    else:
                        raise ValueError
                getattr(self, t)[key] = value
                if isinstance(key, (list, np.ndarray, pd.Index)):
                    for k in key:
                        getattr(self, t + 'dtype')[k] = get_dtype(value[k])
                elif isinstance(value, (list, np.ndarray, pd.Series, pd.Index)):
                    getattr(self, t + 'dtype')[key] = get_dtype(value)
                else:
                    getattr(self, t + 'dtype')[key] = get_dtype([value])
            case 3:
                t, i, key = item
                if t not in ('v', 'e'):
                    raise ValueError
                if isinstance(key, slice):
                    if key == slice(None, None, None):
                        key = getattr(self, t).columns
                    else:
                        raise ValueError
                getattr(self, t).loc[i, key] = value
                if isinstance(key, (list, np.ndarray, pd.Index)):
                    for k in key:
                        getattr(self, t + 'dtype')[k] = get_dtype(getattr(self, t)[k])
                else:
                    getattr(self, t + 'dtype')[key] = get_dtype(getattr(self, t)[key])
            case _:
                raise ValueError
    def __or__(self, other):
        if not isinstance(other, BaseOntology):
            raise TypeError
        v, vdtype = _outer_merge_(self.v, other.v, self.vdtype, other.vdtype)
        e, edtype = _outer_merge_(self.e, other.e, self.edtype, other.edtype)
        return self.__class__(v, e, vdtype=vdtype, edtype=edtype)
    def __and__(self, other):
        if not isinstance(other, BaseOntology):
            raise TypeError
        v, vdtype = _inner_merge_(self.v, other.v, self.vdtype, other.vdtype)
        e, edtype = _inner_merge_(self.e, other.e, self.edtype, other.edtype)
        vertices = set(v.index)
        correct = (
            e.index.get_level_values(0).map(vertices.__contains__).values
        &   e.index.get_level_values(1).map(vertices.__contains__).values
        )
        if not correct.all():
            e = e[correct]
        return self.__class__(v, e, vdtype=vdtype, edtype=edtype)
    def __neg__(self):
        other = self.copy()
        other.e = (
            other.e.reset_index()
            .rename(columns={'source': 'target', 'target': 'source'})
            .set_index(['source', 'target', 'tag'])
        )
        if 'level' in other.e.keys():
            other.e['level'] = other.e['level'].apply(reversed_tuple)
        return other
    def __abs__(self):
        return self | (-self)
    def copy(self):
        return self.__class__(self)
    def drop_partial_edges(self):
        vset = set(self.v.index)
        test0 = self.e.index.get_level_values(0).map(vset.__contains__).values
        test1 = self.e.index.get_level_values(1).map(vset.__contains__).values
        e = self.e.copy()
        if not test0.all() or not test1.all():
            e = e[test0 & test1]
        return self.__class__(self.v.copy(), e)
    def drop_isolated_vertices(self, v=None, e=None):
        if e is None:
            e = self.e.index
        elif hasattr(e, 'dtype') and e.dtype.kind == 'b':
            e = self.e.index[e]
        else:
            if not isinstance(e, set):
                e = set(e)
            e = self.e.index[self.e.index.get_level_values('tag').map(e.__contains__).values]
        vset = set()
        vset.update(
            e.get_level_values(0).unique(), 
            e.get_level_values(1).unique()
        )
        vfilt = self.v.index.map(vset.__contains__).values
        if v is not None:
            if hasattr(v, 'dtype') and v.dtype.kind == 'b':
                vfilt |= ~v
            else:
                if not isinstance(v, set):
                    v = set(v)
                vfilt |= ~self.v.index.map(v.__contains__).values
        efilt = None
        if len(e) != len(self.e):
            rm = set(self.v.index[~vfilt])
            efilt = (
                ~self.e.index.get_level_values('source').map(rm.__contains__).values
            &   ~self.e.index.get_level_values('target').map(rm.__contains__).values
            )
        return self.__class__(self.v[vfilt], self.e[eflit] if efilt is not None else self.e)
    def degree(self, dir='out', weight=None):
        match dir:
            case 'out':
                name = 'source'
            case 'in':
                name = 'target'
            case 'total':
                degree = (
                    self.degree(dir='out', weight=weight) 
                +   self.degree(dir='in', weight=weight)
                )
                return degree.rename('total_degree')
            case _:
                raise ValueError
        if weight is None:
            degree = self.e.index.get_level_values(name).value_counts()
        else:
            if hashable(weight) and weight in self.e.keys():
                weight = self.e[weight]
            elif isinstance(weight, (int, float, np.number)):
                weight = pd.Series(np.full((len(self.e),), weight), index=self.e.index)
            elif isinstance(weight, (np.ndarray, list)):
                weight = pd.Series(weight, index=self.e.index)
            else:
                weight = pd.Series(list(weight), index=self.e.index)
            degree = weight.groupby('source').sum()
        degree_0_set = self.node_set() - set(degree.index)
        degree = pd.concat([degree, pd.Series(np.zeros((len(degree_0_set),)), index=list(degree_0_set))])
        if weight is None:
            degree = degree.astype('int')
        return degree.rename(dir + '_degree').rename_axis(index='vertex')

class PartialOntology(BaseOntology):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if not self.v.index.is_unique:
            raise ValueError
        if not self.e.index.is_unique:
            raise ValueError

class Ontology(PartialOntology):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        vset = set(self.v.index.unique())
        if not set(self.e.index.get_level_values(0).unique()) <= vset:
            raise ValueError
        if not set(self.e.index.get_level_values(1).unique()) <= vset:
            raise ValueError
    def __getitem__(self, item):
        if isinstance(item, pd.Series):
            return self.__getitem__((item,))
        elif isinstance(item, tuple) and set(map(type,item))<={pd.Series, dict}:
            v, e, kwargs = self._filter_(item)
            vset = set(v.index.unique())
            test0 = e.index.get_level_values(0).map(vset.__contains__).values
            test1 = e.index.get_level_values(1).map(vset.__contains__).values
            match (bool(test0.all()), bool(test1.all())):
                case (False, False):
                    e = e[test0 & test1]
                case (False, True):
                    e = e[test0]
                case (True, False):
                    e = e[test1]
            return self.__class__(v, e, **kwargs)
        else:
            raise KeyError(item)
    def filter(self, vinfo=None, einfo=None, v=None, e=None, **kwargs):
        vdf, edf = self.v, self.e
        if v is not None:
            vdf = vdf[self.vfilter(v)]
        if e is not None:
            edf = edf[self.efilter(e)]
            if v is not None:
                vset = set(vdf.index.unique())
                test0 = edf.index.get_level_values(0).map(vset.__contains__).values
                test1 = edf.index.get_level_values(1).map(vset.__contains__).values
                match (bool(test0.all()), bool(test1.all())):
                    case (False, False):
                        edf = edf[test0 & test1]
                    case (False, True):
                        edf = edf[test0]
                    case (True, False):
                        edf = edf[test1]
        if vinfo is not None:
            vdf = vdf.filter(items=vinfo)
        if einfo is not None:
            edf = edf.filter(items=einfo)
        return type(self)(vdf, edf, **kwargs)
    def degree(self, dir='out', weight=None):
        if hasattr(self, '_gt'):
            return self._gt_degree(dir=dir, weight=weight)
        else:
            return super().degree(dir=dir, weight=weight)
    def compile_gt(self):
        import graph_tool.all as gt
        self._gt = gt.Graph(directed=True)
        self._gt.add_vertex(len(self.v))
        if len(self.e):
            self._gt.add_edge_list(
                self.e.reset_index()[['source', 'target']]
                .map(self.vindex.__getitem__).values
            )
    @property
    def gt(self):
        if not hasattr(self, '_gt'):
            self.compile_gt()
        return self._gt
    @property
    def gt_vp(self):
        try:
            return self._gt_vp
        except AttributeError:
            from ._graph_.gt import PropertyManager
            _gt_vp = self._gt_vp = PropertyManager(self, self.gt, 'v')
            return _gt_vp
    @property
    def gt_ep(self):
        try:
            return self._gt_ep
        except AttributeError:
            from ._graph_.gt import PropertyManager
            _gt_ep = self._gt_ep = PropertyManager(self, self.gt, 'e')
            return _gt_ep
    from ._graph_.pygraph import adj_property as adj, recursive_neighborhood
    from ._graph_.gt import dijkstra_distance, dijkstra_distance_row_iterator, degree as _gt_degree, centrality as centrality, shortest_paths, shortest_paths_view
    from ._graph_.neighborhood import neighborhood, neighborhood_similarity
    def compile_nk(self, directed=True, weight=None):
        import networkit as nk
        node_dic = dict(map(reversed, enumerate(self.v.index)))
        self._nk = nk.Graph(len(self.v), directed=directed, weighted=weight is not None)
        if weight is None:
            for s,t,_ in self.e.index:
                self._nk.addEdge(node_dic[s], node_dic[t])
        else:
            for (s,t,_),w in self.e[weight].iteritems():
                self._nk.addEdge(node_dic[s], node_dic[t], w)
    @property
    def nk(self):
        if not hasattr(self, '_nk'):
            self.compile_nk()
        return self._nk
    def compile_skn(self):
        from sknetwork.data import from_edge_list
        self._skn = from_edge_list(self.e.reset_index()[['source', 'target']].values)
    @property
    def skn(self):
        if not hasattr(self, '_skn'):
            self.compile_skn()
        return self._skn
    def compile_tf(self, v=None, e=None):
        kind_to_dtype = dict(U='string', f='float32', i='int32', b='bool')
        if v is None:
            v = {name: kind_to_dtype[kind] for name, kind in self.vdtype.items() if kind in kind_to_dtype}
        if e is None:
            e = (
                {tag: 'fuzzy32' for tag in self.tag.unique()} 
            |   {name: kind_to_dtype[kind] for name, kind in self.edtype.items() if kind in kind_to_dtype}
            )
        from ..logic.tf.description_logic import Ontology
        self._tf = Ontology.from_py(self, v=v, e=e)
    @property
    def tf(self):
        if not hasattr(self, '_tf'):
            self.compile_tf()
        return self._tf
    def display_tree(self, root=None, max_depth=float('inf'), columns=None, **kwargs):
        if columns is None:
            columns = self.v.keys()
        columns = list(columns)
        if not isinstance(root, (list, pd.Index, np.ndarray)) and root is not None:
            root = [root]
        result = ''
        from graph_tool.search import bfs_iterator, dfs_iterator
        mp_kwargs = {
            key: kwargs.pop(key) for key in (
                'processes', 'pchild_method', 'verbose', 'chunksize'
            ) 
            if key in kwargs
        }
        distance = defaultdict(dict)
        for (s,t), d in self.dijkstra_distance(
            source=root, max_dist=max_depth, filter_inf=True, **mp_kwargs
        ).astype('int').items():
            distance[s][t] = d
        from itertools import chain
        self = self[self.vfilter(vertex=set(chain(distance, chain.from_iterable(distance.values()))))]
        predicate, adj = defaultdict(set), defaultdict(set)
        for s, t, x in self.e.index:
            predicate[s, t].add(x)
            adj[s].add(t)
        for r in root:
            if _row_filt_((row := self.v.loc[r]), **kwargs):
                row = pd.concat([pd.Series([r], index=['vertex']), row.loc[columns]])
                result += _tab_(_underline_(str(row).rsplit('\n',1)[0]), 0) + '\n'
            prev = {r}
            for e in dfs_iterator(self.gt, source=self.vindex[r], array=False):
                s, t = self.v.index[int(e.source())], self.v.index[int(e.target())]
                if s not in distance[r] or t not in distance[r]:
                    continue
                if s not in prev and _row_filt_((row := self.v.loc[s]), **kwargs):
                    row = pd.concat([pd.Series([s], index=['vertex']), row.loc[columns]])
                    result += _tab_(_underline_(str(row).rsplit('\n',1)[0]), distance[r][s]) + '\n'
                    prev.add(s)
                if t not in prev and _row_filt_((row := self.v.loc[t]), **kwargs):
                    row = pd.concat([pd.Series([t], index=['vertex']), row.loc[columns]])
                    if (cycle := prev & adj[t]):
                        row.loc['cycle'] = ', '.join(
                            '%s (%s)' % (u, ', '.join(map(str, predicate[t, u]))) 
                            for u in cycle
                        )
                    node = '-> %s\n' % ', '.join(map(str, predicate[s, t])) + str(row).rsplit('\n',1)[0]
                    result += _tab_(_underline_(node), distance[r][t]) + '\n'
                    prev.add(t)
        return result
    @staticmethod
    def random(v, e, d, max_dist=None, abs=False):
        if callable(v):
            v = v()
        e = np.asarray(e(size=v**2)).reshape((v,v))
        if max_dist is not None:
            e[e > max_dist] = np.infty
        if True:
            e[np.triu_indices(v)] = np.infty
            e = np.minimum(e, e.T)
        else:
            e[np.diag_indices(v)] = np.infty
        edges = np.where(np.isfinite(e))
        v = pd.DataFrame({
            'vertex': np.arange(v)
        })
        if abs:
            assert len(edges[0]) % 2 == 0
            d = dict(zip(set(map(sorted_tuple, zip(edges[0], edges[1]))), d(size=len(edges[0])//2)))
            d.update([(reversed_tuple(edge), value) for edge,value in d.items()])
            d = list(map(d.__getitem__, zip(edges[0], edges[1])))
        else:
            d = d(size=len(edges[0]))
        e = pd.DataFrame({
            'source': edges[0], 
            'target':edges[1], 
            'tag':['']*len(edges[0]), 
#             'distance':(e[edges] if d is None else d(size=len(edges[0])))
            'distance': d
        })
        return Ontology(v,e)
    
