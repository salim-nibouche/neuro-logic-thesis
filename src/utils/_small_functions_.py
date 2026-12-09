
def hashable(x):
    """
    Determine whether ``x`` is hashable.
    
    :param x: input
    :return: True if ``x`` is hashable ; False otherwise
    :rtype: bool
    """
    try:
        hash(x)
    except TypeError:
        return False
    return True

def iterable(x):
    """
    Determine whether ``x`` is iterable.
    
    :param x: input
    :return: True if ``x`` is iterable ; False otherwise
    :rtype: bool
    """
    try:
        iter(x)
    except TypeError:
        return False
    return True

def descriptor(x):
    return not callable(x) and (hasattr(x, '__get__') or hasattr(x, '__set__') or hasattr(x, '__delete__'))

class NameSpace:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)

class Event:
    def __init__(self):
        self.value = False
    def set(self):
        self.value = True
    def clear(self):
        self.value = False
    def is_set(self):
        return self.value
    def __bool__(self):
        return self.value

def sorted_tuple(x):
    return tuple(sorted(x))

def reversed_tuple(x):
    return tuple(reversed(x))

def get_ctype(t):
    
    if issubclass(t, str):
        return 'string'
    elif issubclass(t, bool):
        return 'bool'
    elif issubclass(t, int):
        return 'int'
    elif issubclass(t, float):
        return 'double'
    else:
        return 'object'

def get_list(x, size = None, ignore = (str, tuple)):
    
    if size is None:
        if isinstance(x, list):
            return x
        elif len(set(type(x).mro()) & set(ignore))==0 and iterable(x):
            return list(x)
        else:
            return [x]
    else:
        if isinstance(x, list):
            if len(x) != size:
                raise ValueError
            return x
        elif len(set(type(x).mro()) & set(ignore))==0 and iterable(x):
            if len(x) != size:
                raise ValueError
            return list(x)
        else:
            return [x]*size

    
def list_unique(lst):
    
    # Create an empty list to store unique elements
    new_lst = []
    
    # Iterate over the original list and for each element
    # add it to new_lst, if its not already there.
    for elem in lst:
        if elem not in new_lst:
            new_lst.append(elem)
    
    # Return the list of unique elements        
    return new_lst

def filter_list(lst, st):
    
    if not isinstance(st, (set, dict)):
        st = set(st)
    
    return list(filter(st.__contains__, lst))

from functools import recursive_repr

#
# `partial` function adapted from CPython 3.12 (https://github.com/python/cpython/blob/3.12/Lib/functools.py)
# Written by Nick Coghlan <ncoghlan at gmail.com>,
# Raymond Hettinger <python at rcn.com>,
# and Łukasz Langa <lukasz at langa.pl>.
# See C source code for _functools credits/copyright
# Copyright (c) 2001-2023 Python Software Foundation; All Rights Reserved
# Licensed under the PSF License Version 2 (see LICENSE-PSF).
#
# Modifications Copyright (c) 2026 Salim Nibouche
# Licensed under the MIT License
#
# Summary of changes:
# -------------------
# `partial` is modified from https://github.com/python/cpython/blob/3.12/Lib/functools.py
# The code was copied as is, with `__new__` modified.
#
class partial:
    __slots__ = "func", "args", "keywords", "__dict__", "__weakref__"
    def __new__(cls, func, /, *args, **keywords):
        if not callable(func):
            raise TypeError("the first argument must be callable")
        # if hasattr(func, "func"):
        #     args = func.args + args
        #     keywords = {**func.keywords, **keywords}
        #     func = func.func
        # self = super(partial, cls).__new__(cls)
        self = object.__new__(cls)
        self.func = func
        self.args = args
        self.keywords = keywords
        return self
    def __call__(self, /, *args, **keywords):
        keywords = {**self.keywords, **keywords}
        return self.func(*self.args, *args, **keywords)
    @recursive_repr()
    def __repr__(self):
        qualname = type(self).__qualname__
        args = [repr(self.func)]
        args.extend(repr(x) for x in self.args)
        args.extend(f"{k}={v!r}" for (k, v) in self.keywords.items())
        if type(self).__module__ == "functools":
            return f"functools.{qualname}({', '.join(args)})"
        return f"{qualname}({', '.join(args)})"
    def __reduce__(self):
        return type(self), (self.func,), (self.func, self.args,
               self.keywords or None, self.__dict__ or None)
    def __setstate__(self, state):
        if not isinstance(state, tuple):
            raise TypeError("argument to __setstate__ must be a tuple")
        if len(state) != 4:
            raise TypeError(f"expected 4 items in state, got {len(state)}")
        func, args, kwds, namespace = state
        if (not callable(func) or not isinstance(args, tuple) or
           (kwds is not None and not isinstance(kwds, dict)) or
           (namespace is not None and not isinstance(namespace, dict))):
            raise TypeError("invalid partial state")
        args = tuple(args) # just in case it's a subclass
        if kwds is None:
            kwds = {}
        elif type(kwds) is not dict: # XXX does it need to be *exactly* dict?
            kwds = dict(kwds)
        if namespace is None:
            namespace = {}
        self.__dict__ = namespace
        self.func = func
        self.args = args
        self.keywords = kwds

class rpartial(partial):
    def __call__(*args, **keywords):
        if not args:
            raise TypeError("descriptor '__call__' of rpartial needs an argument")
        self, *args = args
        newkeywords = self.keywords.copy()
        newkeywords.update(keywords)
        return self.func(*args, *self.args, **newkeywords)

class ipartial(partial):
    def __call__(*args, **keywords):
        if not args:
            raise TypeError("descriptor '__call__' of ipartial needs an argument")
        self, *args = args
        i, *newargs = self.args
        if i < 0:
            i = max(len(args) + i + 1, 0)
        newkeywords = self.keywords.copy()
        newkeywords.update(keywords)
        return self.func(*args[:i], *newargs, *args[i:], **newkeywords)

def rename_method(name, *dargs):
    from functools import wraps
    def wrapper(fun):
        @wraps(fun)
        def fun_(*args, **kwargs):
            return fun(*args, **kwargs)
        assert fun_.__qualname__.endswith(fun_.__name__)
        fun_.__qualname__ = fun_.__qualname__[:-len(fun_.__name__)] + name
        fun_.__name__ = name
        return fun_
    return wrapper if not dargs else wrapper(*dargs)

def cached_method(arg):
    from functools import cache, wraps
    from weakref import ref
    from inspect import signature
    if callable(arg):
        fun = arg
        @wraps(fun)
        def fun__(self_ref, *args, **kwargs):
            if (self := self_ref()) is None:
                raise RuntimeError
            return fun(self, *args, **kwargs)
        @wraps(fun)
        def fun_(self, *args, **kwargs):
            try:
                f = getattr(self, '_cached_' + fun.__name__)
            except AttributeError:
                setattr(self, '_cached_' + fun.__name__, f := cache(partial(fun__, ref(self))))
            return f(*args, **kwargs)
        fun_.clear_cache = rpartial(delattr, '_cached_' + fun.__name__)
        return fun_
    else:
        attr = arg
        def wrapper(fun):
            @wraps(fun)
            def fun_(self, *args, **kwargs):
                bound = signature(fun).bind(self, *args, **kwargs)
                bound.apply_defaults()
                args, kwargs = bound.args, bound.kwargs
                key = (tuple(args[1:]), tuple(sorted(kwargs.items(), key=lambda x: x[0])))
                try:
                    c = getattr(self, attr)
                except AttributeError:
                    setattr(self, attr, (c := {}))
                if key in c:
                    return c[key]
                c[key] = result = fun(*args, **kwargs)
                return result
            fun_.clear_cache = rpartial(delattr, attr)
            return fun_
        return wrapper

from itertools import islice

def batch_generator(iterable, batchsize):
    sourceiter = iter(iterable)
    while True:
        batchiter = islice(sourceiter, batchsize)
        try:
            yield [next(batchiter), *batchiter]
        except StopIteration:
            break

def none(*args, **kwargs):
    pass

def identity(x):
    return x

class ignoredict(dict):
    __missing__ = staticmethod(identity)

def _constant(x, *args, **kwargs):
    return x

def constant(x):
    return partial(_constant, x)

def _compose_apply(fargs, *args):
    for f in reversed(fargs):
        if isinstance(f, (tuple, list)):
            result = args = tuple(f_(*args) for f_ in f)
        else:
            (result,) = args = f(*args),
    return result

def compose(*args):
    if not args:
        return identity
    if len(args) == 1:
        return args[0]
    return partial(_compose_apply, args)

def _meta_function(f, metaargs, metakwargs, *args, **kwargs):
    return f(*metaargs, **metakwargs)(*args, **kwargs)

def meta_function(f, *args, **kwargs):
    return partial(_meta_function, f, args, kwargs)

import types

def method_getter(mthd, self, cls=None):
    if self is None:
        return mthd
    return types.MethodType(mthd, self)

def join_sorted(*iterables, key=None):
    
    if len(iterables) == 1:
        yield from iterables[0]
    elif len(iterables) == 2:
        yield from join_2sorted(*iterables, key=key)
    else:
        
        iterables = list(map(iter, iterables))
        current_items = {}
        
        if key is None:
            key_ = current_items.__getitem__
        else:
            def key_(i):
                return key(current_items[i])
        
        for i in range(len(iterables)):
            try:
                current_items[i] = next(iterables[i])
            except StopIteration:
                pass

        while True:
            if len(current_items) > 1:
                i = min(current_items, key=key_)
                item = current_items.pop(i)
                yield item
                try:
                    current_items[i] = next(iterables[i])
                except StopIteration:
                    pass
            elif len(current_items) == 1:
                i,item = current_items.popitem()
                yield item
                yield from iterables[i]
                break
            else:
                break

def join_2sorted(iterable1, iterable2, key=None):
    
    iterable1 = iter(iterable1)
    iterable2 = iter(iterable2)
    
    done1 = False
    done2 = False
    
    try:
        x = next(iterable1)
        xk = x if key is None else key(x)
    except StopIteration:
        done1 = True
    
    try:
        y = next(iterable2)
        yk = y if key is None else key(y)
    except StopIteration:
        done2 = True
    
    while not (done1 or done2):
        
        if min(xk,yk) is xk:
            yield x
            try:
                x = next(iterable1)
                xk = x if key is None else key(x)
            except StopIteration:
                done1 = True
        else:
            yield y
            try:
                y = next(iterable2)
                yk = y if key is None else key(y)
            except StopIteration:
                done2 = True
    
    if done1 and not done2:
        yield y
        yield from iterable2
    elif not done1:
        yield x
        yield from iterable1
    

class Counter:
    def __init__(self, start=0):
        self.value = start
    def increment(self, step=1):
        self.value = (value := self.value) + step
        return value
    def decrement(self, step=1):
        self.value = value = self.value - step
        return value
    def __repr__(self):
        return '%s(%r)'%(type(self).__name__, self.value)

class CountDict(dict):
    
    def add(self, key, value):
        if key in self:
            self[key] += value
        else:
            self[key] = value
    
    def __iadd__(self, dic):
        for key,value in dic.items():
            if key in self:
                self[key] += value
            else:
                self[key] = value
        return self
    
    def __add__(self, dic):
        result = self.copy()
        for key,value in dic.items():
            if key in result:
                result[key] += value
            else:
                result[key] = value
        return result

def _childs_(x):
    if isinstance(x, (tuple, list, set)):
        return iter(x)
    elif isinstance(x, dict):
        return iter(x.items())
    else:
        return iter(())

def recursive_search(x, _childs_=_childs_, _types_=(list, tuple, set, dict), /, *, fail=False, cache=None):
    from collections import deque
    queue = deque()
    queue.append((x, _childs_(x)))
    if cache is None:
        cache = {}
    cache[id(x)] = x
    if fail == 'if_cycle':
        yielded = set()
    while len(queue):
        node, childs = queue[-1]
        try:
            child = next(childs)
        except StopIteration:
            queue.pop()
            yield node
            if fail == 'if_cycle':
                yielded.add(id(node))
        else:
            if id(child) not in cache:
                cache[id(child)] = child
                queue.append((child, _childs_(child)))
            elif fail and isinstance(child, _types_):
                if fail != 'if_cycle' or id(child) not in yielded:
                    raise ValueError(str(x) + '\n\n' + str(child))

def deep_copy(x):
    if isinstance(x, (tuple, list, set)):
        return x.__class__(map(deep_copy, x))
    elif isinstance(x, dict):
        return x.__class__(map(deep_copy, x.items()))
    else:
        return x

def all_referents(x, cls=None):
    from gc import get_referents
    old = set()
    new = {id(x): x}
    while new:
        if cls:
            new_ = {}
            for y in new.values():
                if isinstance(y, cls):
                    yield y
                else:
                    new_[id(y)] = y
            new = new_
            del new_
        else:
            yield from new.values()
        old.update(new)
        new = {id(z): z for y in new.values() for z in get_referents(y) if id(z) not in old}

def all_referrers(x, cls=None):
    from gc import get_referrers
    old = set()
    new = {id(x): x}
    while new:
        if cls:
            new_ = {}
            for y in new.values():
                if isinstance(y, cls):
                    yield y
                else:
                    new_[id(y)] = y
            new = new_
            del new_
        else:
            yield from new.values()
        old.update(new)
        new = {id(z): z for y in new.values() for z in get_referrers(y) if id(z) not in old}


