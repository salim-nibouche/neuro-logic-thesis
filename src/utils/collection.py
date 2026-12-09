
import pandas as pd, numpy as np
from weakref import proxy
from types import MappingProxyType
from collections import defaultdict, abc as _abc_
from bisect import bisect_left
from itertools import product, combinations, chain
from functools import wraps, cached_property
from ._small_functions_ import reversed_tuple

class Mapping(_abc_.Mapping):
    def __init__(self, *args, **kwargs):
        object.__setattr__(self, '_data', MappingProxyType(dict(*args, **kwargs)))
    def __getattr__(self, attr):
        raise AttributeError
    def __setattr__(self, attr):
        raise AttributeError
    @cached_property
    def _hash(self):
        return hash(frozenset(self._data.items()))
    def __hash__(self):
        return self._hash
    def _wrap(method):
        @wraps(getattr(MappingProxyType, method))
        def method_(self, *args, **kwargs):
            return getattr(self._data, method)(*args, **kwargs)
        method_.__name__ = method
        method_.__qualname__ = 'Mapping.' + method
        return method_
    for method in (
        '__getitem__', '__iter__', '__len__', 'items', 'keys', 'values', 'get', 
        '__eq__', '__ne__', '__le__', '__ge__', '__lt__', '__gt__'
    ):
        locals()[method] = _wrap(method)
    del _wrap
    def __setitem__(self, item, value):
        raise TypeError('%r object does not support item assignment' % type(self).__name__)
    def __delitem__(self, item):
        raise TypeError('%r object does not support item deletion' % type(self).__name__)
    def __ior__(self, other):
        raise TypeError("'|=' is not supported by %s; use '|' instead" % type(self).__name__)
    def __or__(self, other):
        if isinstance(other, Mapping):
            other = other._data
        return type(self)(self._data | other)
    def __repr__(self):
        return '%s(%s)' % (type(self).__name__, self._data)
    def __str__(self):
        return str(self._data)

class Link(object):
    __slots__ = 'prev', 'next', 'key', '__weakref__'

#
# Adapted from the OrderedSet recipe by Raymond Hettinger (ActiveState Recipe 576696)
# (https://github.com/ActiveState/code/blob/master/recipes/Python/576696_OrderedSet_with_Weakrefs/recipe-576696.py)
# Copyright (c) 2009 Raymond Hettinger
# Licensed under the MIT License
#
# The method `__eq__` was modified.
class OrderedSet(_abc_.MutableSet):
    'Set the remembers the order elements were added'
    # Big-O running times for all methods are the same as for regular sets.
    # The internal self.__map dictionary maps keys to links in a doubly linked list.
    # The circular doubly linked list starts and ends with a sentinel element.
    # The sentinel element never gets deleted (this simplifies the algorithm).
    # The prev/next links are weakref proxies (to prevent circular references).
    # Individual links are kept alive by the hard reference in self.__map.
    # Those hard references disappear when a key is deleted from an OrderedSet.
    
    def __init__(self, iterable=None):
        self.__root = root = Link()         # sentinel node for doubly linked list
        root.prev = root.next = root
        self.__map = {}                     # key --> link
        if iterable is not None:
            self |= iterable
    
    def __len__(self):
        return len(self.__map)
    
    def __contains__(self, key):
        return key in self.__map
    
    def add(self, key):
        # Store new key in a new link at the end of the linked list
        if key not in self.__map:
            self.__map[key] = link = Link()            
            root = self.__root
            last = root.prev
            link.prev, link.next, link.key = last, root, key
            last.next = root.prev = proxy(link)

    def discard(self, key):
        # Remove an existing item using self.__map to find the link which is
        # then removed by updating the links in the predecessor and successors.        
        if key in self.__map:        
            link = self.__map.pop(key)
            link.prev.next = link.next
            link.next.prev = link.prev
    
    def __iter__(self):
        # Traverse the linked list in order.
        root = self.__root
        curr = root.next
        while curr is not root:
            yield curr.key
            curr = curr.next
    
    def __reversed__(self):
        # Traverse the linked list in reverse order.
        root = self.__root
        curr = root.prev
        while curr is not root:
            yield curr.key
            curr = curr.prev

    def pop(self, last=True):
        if not self:
            raise KeyError('set is empty')
        key = next(reversed(self)) if last else next(iter(self))
        self.discard(key)
        return key

    def __repr__(self):
        if not self:
            return '%s()' % (self.__class__.__name__,)
        return '%s(%r)' % (self.__class__.__name__, list(self))

    def __eq__(self, other):
        return len(self) == len(other) and list(self) == list(other)

class SortedSet(_abc_.MutableSet):

    def __init__(self, iterable=None):
        self._list = (
            [] if iterable is None 
            else list(iterable._list) if isinstance(iterable, SortedSet)
            else np.unique(iterable).tolist() if isinstance(iterable, (np.ndarray, pd.Series, pd.Index))
            else sorted(set(iterable))
        )
    
    def __len__(self):
        return len(self._list)
    
    def __contains__(self, key):
        _list = self._list
        if not _list or key < _list[0] or key > _list[-1]:
            return False
        i = bisect_left(_list, key)
        return i < len(_list) and _list[i] == key
    
    def add(self, key):
        i = bisect_left(self._list, key)
        if i == len(self._list) or self._list[i] != key:
            self._list.insert(i, key)
    
    def discard(self, key):
        i = bisect_left(self._list, key)
        if i < len(self._list):
            del self._list[i]
    
    def clear(self):
        self._list.clear()
    
    def __getitem__(self, key):
        return self._list[key]
    
    def __iter__(self):
        return iter(self._list)
    
    def __reversed__(self):
        return reversed(self._list)
    
    def pop(self, last=True):
        if not self:
            raise KeyError('set is empty')
        return self._list.pop(-1 if last else 0)
    
    def __le__(self, other):
        if isinstance(other, SortedSet):
            if len(self) > len(other):
                return False
            if len(self) == len(other):
                return self._list == other._list
            i = 0
            lst = other._list
            for x in self:
                if x < lst[i] or x > lst[-1]:
                    return False
                i = bisect_left(lst, x, i)
                if i == len(lst) or lst[i] != x:
                    return False
            return True
        else:
            if not isinstance(other, set):
                other = set(other)
            return all(x in other for x in self)
    
    def __repr__(self):
        if len(self._list):
            return '<%s at 0x%x | len=%d, min=%r, max=%r>' % (
                type(self).__name__, id(self), len(self._list), self._list[0], self._list[-1]
            )
        else:
            return '<%s at 0x%x | len=%d>' % (
                type(self).__name__, id(self), len(self._list)
            )
    
    def __str__(self):
        if not self._list:
            return '%s([])' % type(self).__name__
        s1, s2 = '[', ']'
        i, j = 0, 0
        while i + j < len(self._list):
            if i <= j:
                x = self._list[i]
                s = str(x)
                if len(s1) + len(s2) + len(s) > 100:
                    if i == 0:
                        s1 += s[:100 - len(s1) - len(s2)] + '...'
                    elif j == 0:
                        s1 += ', ...'
                    else:
                        s1 += ', ..., '
                    break
                elif i == 0:
                    s1 += s
                else:
                    s1 += ', ' + s
                i += 1
            else:
                x = self._list[-j-1]
                s = str(x)
                if len(s1) + len(s2) + len(s) > 100:
                    if j == 0:
                        s2 = ', ...' + s[-100 + len(s1) + len(s2):] + s2
                    else:
                        s2 = ', ..., ' + s2
                    break
                elif j == 0:
                    s2 = s + s2
                else:
                    s2 = s + ', ' + s2
                j += 1
        else:
            if i + j > 1:
                s1 += ', '
        return '%s(%s)' % (type(self).__name__, s1 + s2)
    
    def __eq__(self, other):
        if isinstance(other, SortedSet):
            return len(self) == len(other) and self._list == other._list
        else:
            return self._list == sorted(other)


def _as_set(item):
    return item if isinstance(item, (set, frozenset)) else set(item)

def _union(sets):
    match len(sets):
        case 0:
            return set()
        case 1:
            return sets[0]
        case _:
            return set.union(*sets)

def _intersection(sets, default):
    match len(sets):
        case 0:
            return default
        case 1:
            return sets[0]
        case _:
            return set.intersection(*sets)

class SetCollection:
    @classmethod
    def __fromstate__(cls, sets, space):
        self = object.__new__(cls)
        self._sets = sets
        self._space = space
        self._supset_cache = {}
        self._non_disjoint_cache = {}
        self._indices = frozenset(range(len(sets)))
        return self
    def __new__(cls, *args, space=None):
        sets = tuple(map(_as_set, args))
        if space is None:
            space = _union(sets)
        return cls.__fromstate__(sets, space)
    @property
    def fiber(self):
        try:
            return self._fiber
        except AttributeError:
            sets, space = self._sets, self._space
            fiber = defaultdict(list)
            for x in space:
                fiber[frozenset(i for i,s in enumerate(sets) if x in s)].append(x)
            self._fiber = fiber = {f: set(part) for f, part in fiber.items()}
            return fiber
    def index(self, s):
        try:
            index = self._index
        except AttributeError:
            index = self._index = {id(t): i for i, t in enumerate(self._sets)}
        return index[id(s)]
    def _get(self, item):
        if isinstance(item, int):
            return item, self._sets[item]
        else:
            return self.index(item), item
    @staticmethod
    def _wrap_method(method):
        @wraps(method)
        def method_(self, *args):
            args = [self._get(arg)[0] for arg in args]
            return method(self, *args)
        return method_
    @property
    def _fibers(self):
        try:
            return self._fiber_cache
        except AttributeError:
            fibers = defaultdict(list)
            for f in self.fiber:
                for i in f:
                    fibers[i].append(f)
            self._fiber_cache = fibers
            return fibers
    def sub_fibers(self, i):
        i, _ = self._get(i)
        return list(map(self.fiber.__getitem__, self._fibers[i]))
    def _supsets(self, i):
        try:
            return self._supset_cache[i]
        except KeyError:
            supsets = self._supset_cache[i] = _intersection(self._fibers[i], self._indices)
            return supsets
    def _populate_supset_cache(self):
        _supset_cache = self._supset_cache
        _indices = self._indices
        _fibers = self._fibers
        for i in _indices:
            if i not in _supset_cache:
                _supset_cache[i] = _intersection(_fibers[i], _indices)
    def _non_disjoints(self, i):
        try:
            return self._non_disjoint_cache[i]
        except KeyError:
            fibers = self._fibers[i]
            non_disjoints = self._non_disjoint_cache[i] = _union(fibers)
            return non_disjoints
    def supsets(self, i):
        i, s = self._get(i)
        return list(map(self._sets.__getitem__, self._supsets(i)))
    def non_disjoints(self, i):
        i, s = self._get(i)
        return list(map(self._sets.__getitem__, self._non_disjoints(i)))
    def disjoints(self, i):
        i, s = self._get(i)
        non_disjoints = self._non_disjoints(i)
        return [t for j, t in enumerate(self._sets) if j not in non_disjoints]
    def subsets(self, i):
        i, s = self._get(i)
        return (
            [t for j, t in enumerate(self._sets) if i in self._supsets(j)] if s
            else [s]
        )
    def _is_supset(self, i, j):
        return i in self._supsets(j)
    is_supset = _wrap_method(_is_supset)
    def _is_subset(self, i, j):
        return j in self._supsets(i)
    is_subset = _wrap_method(_is_subset)
    def _is_equal(self, i, j):
        return i in self._supsets(j) and j in self._supsets(i)
    is_equal = _wrap_method(_is_equal)
    def _is_maximal(self, i):
        return all(i in self._supsets(j) for j in self._supsets(i))
    is_maximal = _wrap_method(_is_maximal)
    def _is_minimal(self, i):
        supsets = self._supsets(i)
        return all(j in supsets or i not in self._supsets(j) for j in self._indices)
    is_minimal = _wrap_method(_is_minimal)
    def _is_disjoint(self, i, j):
        return i not in self._non_disjoints(j)
    is_disjoint = _wrap_method(_is_disjoint)
    def is_covering(self):
        return len(self._space) == len(self.union)
    def is_empty(self):
        return len(self.fiber) == 0
    @property
    def partition(self):
        return type(self).__fromstate__(tuple(self.fiber.values()), self._space)
    @property
    def unique(self):
        try:
            unique = self._unique
        except AttributeError:
            if len(_supset_cache := self._supset_cache) < len(self._indices):
                self._populate_supset_cache()
            unique = self._unique = list(
                {frozenset(supersets): i for i, supersets in _supset_cache.items()}.values()
            )
        return type(self).__fromstate__(tuple(map(self._sets.__getitem__, unique)), self._space)
    @property
    def union(self):
        try:
            return self._union
        except AttributeError:
            self._union = union = type(self).Union(self)
            return union
    @property
    def intersection(self):
        try:
            return self._intersection
        except AttributeError:
            self._intersection = intersection = type(self).Intersection(self)
            return intersection
    class Union:
        def __init__(self, collection):
            self._fiber = fiber = collection.fiber
            self._sets = (
                collection._sets if len(collection._sets) <= len(fiber) 
                else fiber.values()
            )
        def __len__(self):
            try:
                return self._len
            except AttributeError:
                self._len = _len = sum(map(len, self._fiber.values()))
                return _len
        def __iter__(self):
            return iter(chain.from_iterable(self._fiber.values()))
        def __contains__(self, item):
            return any(item in s for s in self._sets)
    class Intersection:
        def __init__(self, collection):
            self._set = collection.fiber.get(collection._indices, set())
        def __len__(self):
            return len(self._set)
        def __iter__(self):
            return iter(self._set)
        def __contains__(self, item):
            return item in self._set
    def __len__(self):
        return len(self._sets)
    def __iter__(self):
        return iter(self._sets)
    def __add__(self, other):
        if isinstance(other, (set, frozenset)):
            return self + SetCollection(other, space=other)
        if not isinstance(other, SetCollection):
            raise TypeError
        sets = self._sets + other._sets
        space = self._space | other._space
        return SetCollection.__fromstate__(sets, space)

class SetProduct:
    def __init__(self, source, target):
        self._source, self._target = _as_set(source), _as_set(target)
        self._len = len(source) * len(target)
    def __len__(self):
        return self._len
    def __iter__(self):
        return iter(product(self._source, self._target))
    def __contains__(self, item):
        source, target = item
        return source in self._source and target in self._target
    def __and__(self, other):
        if other is self:
            return self
        if isinstance(other, SetProduct):
            return SetProduct(self._source & other._source, self._target & other._target)
        if isinstance(other, SetProductCollection.Union):
            return SetProductCollection.Union(*(self & SetProduct(*item) for item in other._products))
        raise TypeError
    def __or__(self, other):
        if other is self:
            return self
        if isinstance(other, SetProduct):
            return SetProductCollection.Union(self, other)
        if isinstance(other, SetProductCollection.Union):
            return SetProductCollection.Union(self, other.collection)
        raise TypeError
    def __le__(self, other):
        if other is self:
            return True
        if isinstance(other, SetProduct):
            return self._source <= other._source and self._target <= other._target
        if isinstance(other, SetProductCollection.Union):
            source, target = self._source, self._target
            expanded = other.expanded
            if (axis := expanded._expand_axis) is None:
                axis = 0
            if axis == 0:
                return (
                    source <= _union(expanded._source._sets) 
                and all(not(source & s) or target <= t for s, t in expanded._products)
                )
            else:
                return (
                    target <= _union(expanded._target._sets) 
                and all(not(target & t) or source <= s for s, t in expanded._products)
                )
        raise TypeError
    def __eq__(self, other):
        if other is self:
            return True
        if isinstance(other, SetProduct):
            return (
                (self._source is other._source or self._source == other._source) 
            and (self._target is other._target or self._target == other._target)
            )
        if isinstance(other, SetProductCollection.Union):
            return other <= self and self <= other
        raise TypeError
    @property
    def T(self):
        return SetProduct(self._target, self._source)
    dual = T

class SetProductCollection:
    @classmethod
    def __fromstate__(cls, products, source, target, expanded=False, collapsed_products=None, expand_axis=None):
        self = object.__new__(cls)
        self._source = source
        self._target = target
        self._products = products
        self._expanded = expanded
        self._collapsed_products = collapsed_products
        self._expand_axis = expand_axis
        return self
    def __new__(cls, *products, source_space=None, target_space=None):
        products = tuple(tuple(map(_as_set, item)) for item in products)
        source = SetCollection(*(s for s,_ in products), source_space)
        target = SetCollection(*(t for _,t in products), target_space)
        return cls.__fromstate__(products, source, target, expanded=len(products)<=1)
    @property
    def T(self):
        dual = type(self).__fromstate__(
            tuple(map(reversed_tuple, self._products)), 
            self._target, self._source, expanded=self._expanded, 
            expand_axis=1-self._expand_axis if self._expand_axis is not None else None,
            collapsed_products=(
                tuple(map(reversed_tuple, self._collapsed_products)) 
                if self._collapsed_products is not None else None
            )
        )
        try:
            dual._expanded_None = self._expanded_None.T
        except AttributeError:
            pass
        try:
            dual._expanded_0 = self._expanded_0.T
        except AttributeError:
            pass
        try:
            dual._expanded_1 = self._expanded_1.T
        except AttributeError:
            pass
        return dual
    dual = T
    @classmethod
    def _expanded_products(cls, products, source, target, axis=None):
        sfiber, tfiber = source.fiber, target.fiber
        ssets, tsets = source._sets, target._sets
        sreg, treg = source._fibers, target._fibers
        groups = defaultdict(list)
        if (axis is None and len(sfiber) <= len(tfiber)) or axis == 0:
            for i in range(len(products)):
                for i1 in sreg[i]:
                    for i2 in treg[i]:
                        groups[i1].extend(tfiber[i2])
            return tuple((sfiber[i1], set(t)) for i1, t in groups.items()), 0, len(sfiber) <= len(tfiber)
        else:
            for i in range(len(products)):
                for i1 in sreg[i]:
                    for i2 in treg[i]:
                        groups[i2].extend(sfiber[i1])
            return tuple((set(s), tfiber[i2]) for i2, s in groups.items()), 1, len(sfiber) >= len(tfiber)
    def expand(self, axis=None):
        if axis not in {0, 1, None}:
            raise ValueError
        if self._expanded and (axis is None or axis == self._expand_axis):
            return self
        try:
            return getattr(self, '_expanded_%s' % str(axis))
        except AttributeError:
            source, target, products = self._source, self._target, self._products
            products, i, optimal = type(self)._expanded_products(products, source, target, axis=axis)
            source = SetCollection(*(s for s,_ in products), source._space)
            target = SetCollection(*(t for _,t in products), target._space)
            expanded = type(self).__fromstate__(
                products, source, target, expanded=True, expand_axis=i,
                collapsed_products=self._products if len(self._products) <= len(products) else None
            )
            setattr(self, '_expanded_%s' % str(i), expanded)
            if optimal and not self._expanded and not hasattr(self, '_expanded_%s' % str(None)):
                setattr(self, '_expanded_%s' % str(None), expanded)
            return expanded
    @property
    def expanded(self):
        return self.expand()
    @property
    def is_expanded(self):
        return self._expanded
    @property
    def expand_axis(self):
        if not self._expanded:
            raise AttributeError
        return self._expand_axis
    @property
    def union(self):
        if not self._expanded:
            try:
                return self._expanded_None.union
            except AttributeError:
                pass
            try:
                return self._expanded_0.union
            except AttributeError:
                pass
            try:
                return self._expanded_1.union
            except AttributeError:
                pass
        try:
            return self._union
        except AttributeError:
            self._union = union = type(self).Union(self)
            return union
    @property
    def intersection(self):
        try:
            return self._intersection
        except AttributeError:
            self._intersection = intersection = type(self).Intersection(self)
            return intersection
    class Union:
        def __new__(cls, *args):
            if len(args) == 1:
                collection, = args
                if isinstance(collection, SetProduct):
                    return collection
                elif not isinstance(collection, SetProductCollection):
                    raise TypeError
                self = object.__new__(cls)
                self._len_hint = sum(len(s) * len(t) for s, t in collection._products)
                self._expanded = collection._expanded
                self._expand_axis = collection._expand_axis
                self._products = collection._products
                self._collapsed_products = collection._collapsed_products or collection._products
                self._source, self._target = collection._source, collection._target
                return self
            else:
                products = []
                source_sets = []
                target_sets = []
                source_space = []
                target_space = []
                for arg in args:
                    if isinstance(arg, SetProduct):
                        products.append((arg._source, arg._target))
                        source_sets.append(arg._source)
                        target_sets.append(arg._target)
                        source_space.append(arg._source)
                        target_space.append(arg._target)
                    elif isinstance(arg, SetProductCollection):
                        products.extend(arg._products)
                        source_sets.extend(arg._source._sets)
                        target_sets.extend(arg._target._sets)
                        source_space.append(arg._source._space)
                        target_space.append(arg._target._space)
                    else:
                        raise TypeError
                products = tuple(products)
                source_sets = tuple(source_sets)
                target_sets = tuple(target_sets)
                source_space = _union(source_space)
                target_space = _union(target_space)
                self = object.__new__(cls)
                self._len_hint = sum(len(s) * len(t) for s, t in products)
                self._expanded = len(products) <= 1
                self._expand_axis = None
                self._products = products
                self._collapsed_products = products
                self._source = SetCollection.__fromstate__(source_sets, source_space)
                self._target = SetCollection.__fromstate__(target_sets, target_space)
                return self
        @property
        def collection(self):
            try:
                return self._collection
            except AttributeError:
                self._collection = collection = SetProductCollection.__fromstate__(
                    self._products, self._source, self._target, expanded=self._expanded, 
                    expand_axis=self._expand_axis, collapsed_products=self._collapsed_products
                )
                return collection
        def expand(self, axis=None):
            if axis not in {0, 1, None}:
                raise ValueError
            if self._expanded and (axis is None or axis == self._expand_axis):
                return self
            return self.collection.expand(axis).union
        @property
        def expanded(self):
            return self.expand()
        @property
        def is_expanded(self):
            return self._expanded
        @property
        def expand_axis(self):
            if not self._expanded:
                raise AttributeError
            return self._expand_axis
        @property
        def T(self):
            return self.collection.T.union
        dual = T
        def iterlines(self, axis=None):
            if axis not in {0, 1, None}:
                raise ValueError
            if axis is None:
                axis = self._expand_axis
            if self._expanded and axis == self._expand_axis:
                if axis == 0:
                    for s, t in self._products:
                        for x in s:
                            yield (x, t)
                else:
                    for s, t in self._products:
                        for x in t:
                            yield (s, x)
            else:
                yield from self.expand(axis).iterlines(axis)
        def iterrows(self):
            return self.iterlines(axis=0)
        def itercolumns(self):
            return self.iterlines(axis=1)
        def __length_hint__(self):
            return self._len_hint
        def __len__(self):
            if self._expanded:
                return self._len_hint
            raise TypeError
        def __iter__(self):
            products = self._products
            if self._expanded:
                for s, t in products:
                    yield from product(s, t)
            else:
                source, target = self._source._space, self._target._space
                if len(source) <= len(target):
                    for x in source:
                        if union := _union([t for s, t in products if x in s]):
                            yield from product((x,), union)
                else:
                    for x in target:
                        if union := _union([s for s, t in products if x in t]):
                            yield from product(union, (x,))
        def __contains__(self, item):
            source, target = item
            return any(source in s and target in t for s, t in self._collapsed_products)
        def __and__(self, other):
            if other is self:
                return self
            if isinstance(other, SetProduct):
                return SetProductCollection.Union(*(other & SetProduct(*item) for item in self._products))
            if isinstance(other, SetProductCollection.Union):
                return SetProductCollection.Union(*(
                    SetProduct(*item1) & SetProduct(*item2) for item1 in self._products for item2 in other._products
                ))
            raise TypeError
        def __or__(self, other):
            if other is self:
                return self
            if isinstance(other, SetProduct):
                return SetProductCollection.Union(self.collection, other)
            if isinstance(other, SetProductCollection.Union):
                return SetProductCollection.Union(self.collection, other.collection)
            raise TypeError
        def __le__(self, other):
            return all(SetProduct(*item) <= other for item in self._products)
        def __eq__(self, other):
            return self is other or (self <= other and other <= self)
    class Intersection(SetProduct):
        def __init__(self, collection):
            source, target = collection._source, collection._target
            try:
                s = source._fiber.get(source._indices, set())
            except AttributeError:
                s = _intersection(source._sets, source._space)
            try:
                t = target._fiber.get(target._indices, set())
            except AttributeError:
                t = _intersection(target._sets, target._space)
            super().__init__(s, t)
    def __add__(self, other):
        if isinstance(other, SetProduct):
            return self + SetProductCollection(other, source_space=other._source, target_space=other._target)
        if not isinstance(other, SetProductCollection):
            raise TypeError
        products = self._products + other._products
        source = self._source + other._source
        target = self._target + other._target
        return SetProductCollection.__fromstate__(products, source, target)
    def __len__(self):
        return len(self._products)
    def __iter__(self):
        for s, t in self._products:
            yield SetProduct(s, t)
    def __contains__(self, item):
        if isinstance(item, tuple):
            source, target = item
        elif isinstance(item, SetProduct):
            source, target = item._source, item._target
        else:
            raise TypeError
        return any((source is s or source == s) and (target is t or target == t) for s, t in self._products)

