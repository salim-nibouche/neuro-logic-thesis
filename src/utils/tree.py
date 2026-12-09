
from itertools import islice, product
from functools import cached_property
from heapq import nsmallest 
from collections import deque
from ._small_functions_ import join_sorted, none

def dic_str(dic):
    if isinstance(dic, dict):
        return str(dict(islice(dic.items(),5)))[:-1]+(',...}' if len(dic)>5 else '}')
    else:
        return '<%s | shape=%r>' % (type(dic).__name__, dic.shape,)

def _depth_first_post_order_(tree, root):
    if root in tree:
        for child in tree[root]:
            yield from _depth_first_post_order_(tree,child)
    yield root

def _depth_first_pre_order_(tree, root):
    yield root
    if root in tree:
        for child in tree[root]:
            yield from _depth_first_pre_order_(tree,child)

def _depth_first_post_order_(tree, root):
    queue = deque()
    queue.append((root, iter(tree[root] if root in tree else ())))
    while len(queue):
        node, childs = queue[-1]
        try:
            child = next(childs)
        except StopIteration:
            queue.pop()
            yield node
        else:
            queue.append((child, iter(tree[child] if child in tree else ())))

def _depth_first_pre_order_(tree, root):
    queue = deque()
    queue.append((root, iter(tree[root] if root in tree else ())))
    yield root
    while len(queue):
        node, childs = queue[-1]
        try:
            child = next(childs)
        except StopIteration:
            queue.pop()
        else:
            queue.append((child, iter(tree[child] if child in tree else ())))
            yield child

class _agglomerative_iterator_:
    
    def __init__(self, tree, loss, chunksize=1000):
        self.tree = tree._tree
        self.root = tree._root
        self.get_loss = loss if callable(loss) else loss.__getitem__
        self.chunksize = chunksize
        self.nodes = tree.outer_nodes().copy()
        self.parent = {child:parent for parent in self.tree for child in self.tree[parent]}
        self.parents = {
            node 
            for node in map(self.parent.__getitem__, filter(self.parent.__contains__, self.nodes))
            if all(child in self.nodes for child in self.tree[node])
        }
        self.best_parents = []
    
    def __iter__(self):
        return self
    
    def __next__(self):
        if len(self.nodes) <= 1:
            assert self.nodes == {self.root}
            raise StopIteration
        else:
            if not self.best_parents:
                self.best_parents = nsmallest(self.chunksize, self.parents, key=self.get_loss)
            min_node = self.best_parents.pop(0)
            
            self.nodes.add(min_node)
            self.nodes.difference_update(self.tree[min_node])
            
            self.parents.remove(min_node)
            if min_node != self.root:
                min_node_parent = self.parent[min_node]
                if all(child in self.nodes for child in self.tree[min_node_parent]):
                    self.parents.add(min_node_parent)
                    if (    self.best_parents 
                            and self.get_loss(min_node_parent) 
                                <= max(map(self.get_loss, self.best_parents))):
                        self.best_parents = list(
                            join_sorted(self.best_parents, (min_node_parent,), key=self.get_loss)
                        )
            else:
                assert len(self.nodes) == 1
            return min_node

class _DivideWorker_:
    def __init__(self, func):
        self.func = func
    def __call__(self, node, *args, **kwargs):
        return node, tuple(self.func(node, *args, **kwargs))

def divisive_tree(func, root, hashable=True, args=(), ncpu=1, pchild=None):
    
    if ncpu == 1:
        T = Tree()
        tree = {}
        remaining = [root]

        if hashable:
            while(len(remaining)>0):
                node = remaining.pop()
                childs = tuple(func(node, *args))
                if len(childs) > 0:
                    tree[node] = childs
                    remaining.extend(childs)
            T.tree = tree
            T.root = root
        else:
            value = {}
            while(len(remaining)>0):
                node = remaining.pop()
                value[id(node)] = node
                childs = tuple(func(node, *args))
                if len(childs) > 0:
                    tree[id(node)] = tuple(map(id,childs))
                    remaining.extend(childs)
            T.tree = tree
            T.root = id(root)
            T.p['node'] = T.new_property(value)
    else:
        from .multiprocessing import get_context
        from .threading import generator_from_queue
        context = get_context(pchild)
        T = Tree()
        tree = {}
        func = _DivideWorker_(func)
        if hashable:
            with mp_qmap(func, const_args=args, out_queue=True, processes=ncpu, method=pchild) as task:
                remaining, out_queue = task.input, task.output
                remaining.put(root)
                remaining_size = 1
                for node, childs in generator_from_queue(out_queue, stop_event=task.stop_event):
                    if len(childs) > 0:
                        tree[node] = childs
                        for child in childs:
                            remaining.put(child)
                    remaining_size += len(childs) - 1
                    if remaining_size == 0:
                        break
            T.tree = tree
            T.root = root
        else:
            raise NotImplementedError
    
    return T

def agglomerative_tree(func, leafs, finalize=None, verbose=0, **kwargs):
    
    T = Tree()
    tree = {}
    
    if len(leafs) == 0:
        raise ValueError

    if isinstance(verbose, int):
        if verbose:
            from .tqdm import tqdm
            kwargs.setdefault('total', len(leafs) - 1)
            _t_ = tqdm(**kwargs)
            update, close = _t_.update, _t_.close
    else:
        from functools import partial
        _t_, verbose = verbose, 1
        if hasattr(_t_, 'open'):
            kwargs.setdefault('total', len(leafs) - 1)
            _i_ = _t_.open(**kwargs)
            update, close = partial(_t_.update, _i_), partial(_t_.close, _i_)
        else:
            update, close = _t_.update, none
    try:
        if len(leafs) == 1:
            T.tree = {}
            T.root = 0
            T.p['agg_idx'] = T.new_property({0:0})
            T.p['agg'] = T.new_property({0:tuple(leafs)})
        else:
            agglomeration = {i:(leaf,) for i,leaf in enumerate(leafs)}
            remaining = agglomeration.copy()
            while(len(remaining)>1):
                i = len(agglomeration)
                childs = tuple(func(remaining, agglomeration, tree))
                if verbose:
                    update()
                if not childs:
                    agglomeration[None] = tuple(leafs)
                    tree[None] = tuple(remaining)
                    T.tree = tree
                    T.root = None
                    T.p['agg_idx'] = T.apply(None)
                    T.p['agg'] = T.new_property(agglomeration)
                    if finalize is not None:
                        finalize(T)
                    return T
                agg = sum(map(remaining.pop, childs), ())
                tree[i] = childs
                agglomeration[i] = agg
                remaining[i] = agg
            assert len(remaining)==1
            T.tree = tree
            T.root = set(remaining).pop()
            T.p['agg_idx'] = T.apply(None)
            T.p['agg'] = T.new_property(agglomeration)
            if finalize is not None:
                finalize(T)
    finally:
        if verbose:
            close()
    return T

class Tree:
    
    def __init__(self, /, *args, **kwargs):
        if args:
            tree, = args
            if not isinstance(tree, dict):
                raise TypeError
        else:
            tree = {}
        self._tree = tree
        self._root = kwargs.pop('root', None)
        self.p = kwargs
        self._reset_()
    
    def __str__(self):
        return ('Tree : ' + dic_str(self.tree) 
                + '\n' + 'Root : ' + str(self.root)
                + '\n' + 'Properties : ' + str(self.p))
    def __repr__(self):
        return str(self)
    
    def __getitem__(self, item):
        return self.tree[item]
    
    def __setitem__(self, item, value):
        self.tree[item] = value
    
    def __getattr__(self, attr):
        if attr in {'tree', 'root'}:
            return getattr(self, '_'+attr)
        elif attr in dict.__dict__:
            return getattr(self._tree, attr)
        else:
            return object.__getattribute__(self, attr)
    
    def __setattr__(self, attr, value):
        if attr in {'tree', 'root'}:
            super().__setattr__('_'+attr, value)
            self._reset_()
        else:
            super().__setattr__(attr, value)
    
    def __delitem__(self, node):
        del self.tree[node]
        for prop in self.p.values():
            del prop[node]
    
    def depth_first_iterator(self, how='post-order'):
        if how.lower() in {'post', 'postorder', 'post-order', 'post order', 'post_order'}:
            return _depth_first_post_order_(self.tree, self.root)
        elif how.lower() in {'pre', 'preorder', 'pre-order', 'pre order', 'pre_order'}:
            return _depth_first_pre_order_(self.tree, self.root)
        else:
            raise NotImplementedError
    
    def agglomerative_iterator(self, loss, chunksize=1000):
        return _agglomerative_iterator_(self, loss, chunksize=chunksize)
    
    def __iter__(self):
        return _depth_first_post_order_(self.tree, self.root)
    
    def __len__(self):
        return len(self.tree) + len(self.outer_nodes())
    
    def update(self, x):
        if isinstance(x, Tree):
            self.tree.update(x.tree)
            for key in self.p:
                self.p[key].update(x.p[key])
        elif isinstance(x, dict):
            self.tree.update(x)
        else:
            raise NotImplementedError
        self._reset_()
    
    def _reset_(self):
        self._parent = self._inner = self._outer = self._all = None
    
    def copy(self, *, p=None):
        if p is None:
            p = self.p.keys()
        obj = Tree()
        obj.tree = self.tree.copy()
        obj.root = self.root
        _p = self.p
        obj.p = {key: _p[key].copy() for key in p}
        return obj
    
    def to_json(self, keys=None, root=...):
        from collections import defaultdict
        if root is ...:
            root = self.root
        keys = keys if keys is not None else self.p.keys()
        cache = defaultdict(dict)
        for node in _depth_first_post_order_(self.tree, root):
            cache[node] = {key: self.p[key][node] for key in keys} | dict(child={child: cache[child] for child in self.tree.get(node, ())})
        return {root: cache[root]}
    
    def rename_nodes(self, f):
        if isinstance(f,dict):
            f = f.get
        self.tree = {f(node):tuple(map(f,childs)) for node,childs in self.tree.items()}
        self.root = f(self.root)
        for p in self.p.values():
            p.rename_nodes(f)
    
    def sub_tree(self, root):
        subtree = Tree()
        new_inner_nodes = filter(self.is_inner, _depth_first_pre_order_(self.tree, root))
        subtree.tree = {node:self[node] for node in new_inner_nodes}
        subtree.root = root
        subtree.p = self.p
        return subtree
    
    def new_property(self, dic=None, value=None):
        p = TreeProperty(self)
        if dic is not None:
            p.prop = dic
        elif value is not None:
            p.prop = {node:value for node in self.nodes()}
        return p
    
    def index(self):
        p = TreeProperty(self)
        p.prop[self.root] = ()
        for node in self.depth_first_iterator('pre-order'):
            if self.is_inner(node):
                for i,child in enumerate(self[node]):
                    p.prop[child] = p.prop[node] + (i,)
        return p
    
    def apply(self, func=None):
        p = TreeProperty(self)
        if func is not None:
            p.prop = {node:func(node) for node in self.nodes()}
        else:
            p.prop = {node:node for node in self.nodes()}
        return p
    
    def is_inner(self, item):
        return item in self.tree
    
    def inner_nodes(self):
        if self._inner is None:
            self._inner = set(self.tree)
        return self._inner
    
    def outer_nodes(self):
        if self._outer is None:
            if len(self.tree) == 0:
                self._outer = {self.root}
            else:
                self._outer = {node for chunk in self.tree.values() for node in chunk
                               if node not in self.tree}
        return self._outer
    
    def nodes(self):
        if self._all is None:
            self._all = self.inner_nodes() | self.outer_nodes()
        return self._all
    
    def childs(self, node):
        return set(_depth_first_post_order_(self.tree, node))-{node}
    
    def is_child(self, node, child):
        return node in self.parents_iterator(child)
    
    def is_parent(self, node, parent):
        return parent in self.parents_iterator(node)
    
    @property
    def parent(self):
        if self._parent is None:
            tree = self.tree
            self._parent = {child: parent for parent in tree for child in tree[parent]}
        return self._parent
    
    def parents(self, node):
        return set(self.parents_iterator(node))
    
    def parents_iterator(self, node):
        parent = self.parent
        while True:
            try:
                yield (node := parent[node])
            except KeyError:
                return
    
    def minimal(self, x, /):
        result = set(x)
        remaining = result.copy()
        while remaining:
            result.difference_update(discard := list(self.parents_iterator(remaining.pop())))
            remaining.difference_update(discard)
        return result
    
    def maximal(self, x, /):
        result = set(x)
        for item in list(result):
            if any(parent in result for parent in self.parents_iterator(item)):
                result.remove(item)
        return result
    
    def infimum(self, x, /):
        result = self.maximal(set.intersection(*map(self.childs, x)))
        if len(result) != 1:
            return result
        return result.pop()
    
    def supremum(self, x, /):
        result = self.minimal(set.intersection(*map(self.parents, x)))
        if len(result) != 1:
            return result
        return result.pop()

class TreeProperty:
    
    def __init__(self, tree):
        self.prop = {}
        self.tree = tree
    
    @property
    def prop(self):
        return self._prop
    
    @prop.setter
    def prop(self, value):
        if not isinstance(value, dict):
            from pandas import DataFrame, Series
            if not isinstance(value, (DataFrame, Series)):
                raise TypeError
        self._prop = value
    
    def __getitem__(self, item):
        return self.prop[item]
    
    def __setitem__(self, item, value):
        try:
            self.prop[item]
        except KeyError:
            raise ValueError from None
        self.prop[item] = value
    
    def __getattr__(self, attr):
        if attr[:1] != '_' and attr in type(prop := self._prop).__dict__:
            return getattr(prop, attr)
        else:
            return object.__getattribute__(self, attr)
    
    def __delitem__(self, node):
        del self.prop[node]
    
    def __str__(self):
        return str(dic_str(self.prop))
    
    def __repr__(self):
        return str(self)
    
    def _repr_html_(self):
        import pandas as pd
        if isinstance(self.prop, pd.DataFrame):
            return self.prop._repr_html_()
        elif isinstance(self.prop, pd.Series):
            return pd.DataFrame(self.prop.rename(''))._repr_html_()
        else:
            return pd.DataFrame(pd.Series(self.prop).rename(''))._repr_html_()
    
    def update(self, *args, **kwargs):
        return self.prop.update(*args, **kwargs)
    
    def copy(self):
        obj = TreeProperty(self.tree)
        obj.prop = self.prop.copy()
        return obj
    
    def rename_nodes(self, f):
        if isinstance(f,dict):
            f = f.get
        if isinstance(self.prop, dict):
            self.prop = type(self.prop)({f(node):value for node,value in self.prop.items()})
        else:
            self.prop = self.prop.copy()
            if hasattr(self.prop, 'columns'):
                self.prop.columns = self.prop.columns.map(f)
            else:
                self.prop.index = self.prop.index.map(f)
    
    def apply(self, func):
        p = TreeProperty(self.tree)
        if isinstance(self.prop, dict):
            p.prop = type(self.prop)({key:func(val) for key,val in self.prop.items()})
        else:
            p.prop = self.prop.apply(func)
        return p
    
    def cumul(self, func):
        p = TreeProperty(self.tree)
        prop = {}
        for node in self.tree:
            if not self.tree.is_inner(node):
                prop[node] = func(self.prop[node])
            else:
                prop[node] = func(self.prop[node], *map(prop.get, self.tree[node]))
        p.prop = type(self.prop)(prop)
        return p
    
    
    
