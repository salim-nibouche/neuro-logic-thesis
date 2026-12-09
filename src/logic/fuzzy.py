

import os

import numpy as np, pandas as pd, scipy, warnings

from scipy import integrate
from functools import reduce, wraps
from ..utils import rpartial

def _identity_(x):
    return x

def _asarray_(x):
    if isinstance(x, (np.ndarray, np.ma.MaskedArray, pd.core.arrays.ExtensionArray, pd.Series, pd.DataFrame)):
        return x
    return np.asarray(x)

def _is_sparse_(x):
    return (
        (isinstance(x, (pd.Series, pd.core.arrays.ExtensionArray)) and isinstance(x.dtype, pd.SparseDtype))
    or  (isinstance(x, pd.DataFrame) and x.dtypes.apply(rpartial(isinstance, pd.SparseDtype)).all())
    )

def _as_sparse_float_(x):
    if isinstance(x, pd.DataFrame):
        dtype = x.dtypes.apply(lambda t: pd.SparseDtype('float', float(t.fill_value)))
    else:
        dtype = pd.SparseDtype('float', float(x.dtype.fill_value))
    return x.astype(dtype)


def _minimum_(x, y):
    if len(x.shape) < len(y.shape):
        x, y = y, x
    if not _is_sparse_(x) or (y.shape and not _is_sparse_(y)):
        return np.minimum(x, y)
    test = _as_sparse_float_(x <= y)
    return test * x + (1 - test) * y

def _maximum_(x, y):
    if len(x.shape) < len(y.shape):
        x, y = y, x
    if not _is_sparse_(x) or (y.shape and not _is_sparse_(y)):
        return np.maximum(x, y)
    test = _as_sparse_float_(x <= y)
    return test * y + (1 - test) * x

def _clip_(x, min, max):
    if not _is_sparse_(x):
        return np.clip(x, min, max)
    test1 = _as_sparse_float_(x >= min)
    test2 = _as_sparse_float_(x >= max)
    if min == 0:
        if max == 1:
            return (test1 - test2) * x + test2
        return (test1 - test2) * x + test2 * max
    return (1 - test1) * min + (test1 - test2) * x + test2 * max

def _inf_clip_(x, min, max):
    if not _is_sparse_(x):
        return np.clip(x, min, max)
    if max == np.infty and min == -np.infty:
        return x
    if max == np.infty:
        test = _as_sparse_float_(x >= min)
        if min == 0:
            return _fill_na_(test * x)
        return (1 - test) * min + _fill_na_(test * x)
    if min == -np.infty:
        test = _as_sparse_float_(x <= max)
        return (1 - test) * max + _fill_na_(test * x)
    test1 = _as_sparse_float_(x >= min)
    test2 = _as_sparse_float_(x >= max)
    if min == 0:
        if max == 1:
            return _fill_na_((test1 - test2) * x) + test2
        return _fill_na_((test1 - test2) * x) + test2 * max
    return (1 - test1) * min + _fill_na_((test1 - test2) * x) + test2 * max

def _abs_(x):
    return _maximum_(x, -x) if _is_sparse_(x) else np.abs(x)

def _numpy_(x):
    x = _asarray_(x)
    return x if x.shape else x[()]

def _fill_na_(x, fill=0.):
    if isinstance(x, (pd.core.arrays.ExtensionArray, pd.Series, pd.DataFrame)):
        if _is_sparse_(x):
            if isinstance(x, pd.DataFrame) and x.dtypes.apply(lambda t: t.fill_value).isna().any():
                return pd.DataFrame({key: pd.Series(x[key].values.fillna(fill), index=x.index) for key in x.keys()})
            if isinstance(x, pd.Series) and pd.isna(x.dtype.fill_value):
                return pd.Series(x.values.fillna(fill), index=x.index, name=x.name)
        return x.fillna(fill)
    if x.shape:
        na = np.isnan(x)
        if na.any():
            x = x.copy()
            x[na] = fill
        return x
    else:
        return fill if np.isnan(x) else x

class Expression:
    pass

class Function(Expression):
    
    def __mul__(self, other):
        return Mul(self, other)
    
    def __truediv__(self, other):
        return Div(self, other)
    
    def __le__(self, other):
        return Leq(self, other)
    
    def __ge__(self, other):
        return Leq(other, self)
    
    def __eq__(self, other):
        return And(Leq(self, other), Leq(other, self))
    
    def __ne__(self, other):
        return Or(Not(Leq(self, other)), Not(Leq(other, self)))
    
    def __lt__(self, other):
        return And(Leq(self, other), Not(Leq(other, self)))
    
    def __gt__(self, other):
        return And(Not(Leq(self, other)), Leq(other, self))

class Mul(Function):
    
    def __init__(self, *args):
        if not all(isinstance(arg, Function) for arg in args):
            raise TypeError
        self.args = args

class Div(Function):
    
    def __init__(self, x, y):
        if not isinstance(x, Function) or not isinstance(y, Function):
            raise TypeError
        self.args = (x,y)

class Var(Function):
    
    def __init__(self, value):
        self.value = value

class Sup(Function):
    
    def __init__(self, *args):
        self.args = args

class Inf(Function):
    
    def __init__(self, *args):
        self.args = args

class Relation(Expression):
    
    def __invert__(self):
        return Not(self)
    
    def __and__(self, other):
        return And(self, other)
    
    def __or__(self, other):
        return Or(self, other)

class Leq(Relation):
    
    def __init__(self, x, y):
        if not isinstance(x, Function) or not isinstance(y, Function):
            raise TypeError
        self.args = (x,y)

class Not(Relation):
    
    def __init__(self, x):
        if not isinstance(x, Relation):
            raise TypeError
        self.arg = x

class And(Relation):
    
    def __init__(self, *args):
        if not all(isinstance(arg, Relation) for arg in args):
            raise TypeError
        self.args = args

class Or(Relation):
    
    def __init__(self, *args):
        if not all(isinstance(arg, Relation) for arg in args):
            raise TypeError
        self.args = args

def _domain(function):
    @wraps(function)
    def f(self, *args, **kwargs):
        args = tuple(map(self.type, args))
        args = tuple(map(self.cast, args))
        result = self.type(function(self, *args, **kwargs))
        result = self.cast(result)
        return result
    return f

def _domain_2(function):
    @wraps(function)
    def f(self, args):
        if not isinstance(args, tuple) or len(args) != 2:
            raise TypeError
        args = tuple(map(self.type, args))
        args = tuple(map(self.cast, args))
        result = self.type(function(self, args))
        result = self.cast(result)
        return result
    return f

def _domain_3(function):
    @wraps(function)
    def f(self, arg, **kwargs):
        arg = self.type(arg)
        if isinstance(arg, pd.Series) and not isinstance(arg.dtype, pd.SparseDtype):
            return pd.Series(function(self, arg.values, **kwargs), index=arg.index, name=arg.name)
        if isinstance(arg, pd.DataFrame) and not arg.dtypes.apply(rpartial(isinstance, pd.SparseDtype)).any():
            return pd.DataFrame(function(self, arg.values, **kwargs), index=arg.index, columns=arg.columns)
        if isinstance(arg, np.ma.MaskedArray):
            raise TypeError
            # return np.ma.array(function(self, arg.data, **kwargs), mask=arg.mask, fill_value=-1)
        return function(self, arg, **kwargs)
    return f


def _broadcast_measure(f, mu, axis):
    if mu is not None:
        mu = _numpy_(mu)
        if len(f.shape) != len(mu.shape):
            if axis is None or len(mu.shape) != (1 if isinstance(axis, (int, np.integer)) else len(axis)):
                raise ValueError
            axis = (axis,) if isinstance(axis, (int, np.integer)) else tuple(axis)
            mu = np.expand_dims(mu, axis=tuple(i for i in range(len(f.shape)) if i not in axis))
            if axis != (axis_ := tuple(sorted(axis))):
                mu = np.moveaxis(mu, axis_, axis)
    return mu

class ResiduatedLattice:
    
    def __init__(self, type=_identity_):
        self.type = type
        self.top = self.inf()
        self.bot = self.sup()
    
    @property
    def dual(self):
        return CoResiduatedLattice(self)
    
    @_domain
    def operation(self, x, y, /):
        raise NotImplementedError
    
    @_domain
    def residuum(self, x, y, /):
        raise NotImplementedError
    
    def equivalence(self, x, y, /):
        raise self.infimum(self.residuum(x, y), self.residuum(y, x))
    
    @_domain_3
    def negator(self, x, /):
        raise NotImplementedError
    
    @_domain
    def compare(self, x, y, /):
        raise NotImplementedError
    
    @_domain
    def inf(self, *args, **kwargs):
        raise NotImplementedError
    
    @_domain
    def sup(self, *args, **kwargs):
        raise NotImplementedError
    
    def infimum(self, *args):
        raise NotImplementedError
    
    def supremum(self, *args):
        raise NotImplementedError
    
    @_domain_3
    def cast(self, x, /):
        raise NotImplementedError
    
    def __contains__(self, element):
        raise NotImplementedError
    
    @_domain
    def __call__(self, *args):
        if not args:
            return self.top
        if len(args) == 1:
            return args[0]
        return reduce(self.operation, args)
    
    @_domain_2
    def __getitem__(self, item):
        return self.residuum(*item)
    
    def eval(self, exp):
        if isinstance(exp, Var):
            return exp.value
        elif isinstance(exp, Mul):
            return self(*map(self.eval, exp.args))
        elif isinstance(exp, Div):
            return self.residuum(*map(self.eval, exp.args))
        elif isinstance(exp, Sup):
            return self.sup(*map(self.eval, exp.args))
        elif isinstance(exp, Inf):
            return self.inf(*map(self.eval, exp.args))
        elif isinstance(exp, Leq):
            return self.compare(*map(self.eval, exp.args))
        elif isinstance(exp, Not):
            return ~_asarray_(self.eval(exp.arg))
        elif isinstance(exp, And):
            return all(map(self.eval, exp.args))
        elif isinstance(exp, Or):
            return any(map(self.eval, exp.args))
        else:
            raise TypeError

class CoResiduatedLattice(ResiduatedLattice):
    def __init__(self, lattice):
        self._dual = lattice
        super().__init__(type=lattice.type)
    @property
    def dual(self): # TODO only when negator is idempotent
        return self._dual
    def negator(self, x):
        return self._dual.negator(x)
    def __call__(self, *args):
        if not args:
            return self.bot
        if len(args) == 1:
            return args[0]
        return self.negator(self._dual(*map(self.negator, args)))
    def operation(self, x, y):
        return self.negator(self._dual.operation(self.negator(x), self.negator(y)))
    def equivalence(self, x, y, /):
        raise self.infimum(self.residuum(x, y), self.residuum(y, x))
    def residuum(self, x, y):
        return self.negator(self._dual.residuum(self.negator(x), self.negator(y)))
    def compare(self, x, y):
        return self._dual.compare(x, y)
    def inf(self, *args, **kwargs):
        return self._dual.inf(*args, **kwargs)
    def sup(self, *args, **kwargs):
        return self._dual.sup(*args, **kwargs)
    def infimum(self, *args):
        return self._dual.infimum(*args)
    def supremum(self, *args):
        return self._dual.supremum(*args)
    def cast(self, x):
        return self._dual.cast(x)
    def __contains__(self, element):
        return self._dual.__contains__(element)
    def __eq__(self, other):
        return type(self) == type(other) and self._dual == other._dual

class CoTNorm(CoResiduatedLattice):
    def equivalence(self, x, y, /):
        raise self._dual.equivalence(self.negator(x), self.negator(y))
    def int(self, f, *, mu=None, axis=None, probabilize=False):
        return self.negator(self._dual.int(self.negator(f), mu=mu, axis=axis, probabilize=probabilize))
    def combine(self, f, *, alpha=0., beta=0., weight=None, axis=None):
        return self._dual.combine(f, alpha=-alpha, beta=beta, weight=weight, axis=axis)
    def mean(self, f, *, axis=None):
        return self.negator(self._dual.mean(self.negator(f), axis=axis))
    def cumul_mean(self, f, *, axis=0):
        return self.negator(self._dual.cumul_mean(self.negator(f), axis=axis))
    def cumul(self, f, *, axis=0):
        return self.negator(self._dual.cumul(self.negator(f), axis=axis))
    def cumul_int(self, f, *, mu=None, probabilize=False, axis=0):
        return self.negator(self._dual.cumul_int(self.negator(f), mu=mu, axis=axis, probabilize=probabilize))

class AdditiveCoTNorm(CoTNorm):
    def g(self, x):
        return self._dual.g(self.negator(x))
    def ginv(self, x):
        return self.negator(self._dual.ginv(x))

class TNorm(ResiduatedLattice):
    
    def __init__(self):
        super().__init__(type=_numpy_)
    
    @property
    def dual(self):
        return CoTNorm(self)
    
    def negator(self, x, /):
        return 1 - x
    
    @_domain
    def equivalence(self, x, y, /):
        return _minimum_(self.residuum(x, y), self.residuum(y, x))
    
    @_domain
    def compare(self, x, y, /):
        return np.all(x <= y)
    
    @_domain
    def inf(self, *args, axis=None):
        return np.min(list(args), axis=axis, initial=1)
    
    @_domain
    def sup(self, *args, axis=None):
        return np.max(list(args), axis=axis, initial=0)
    
    @_domain
    def infimum(self, *args):
        if not args:
            return self.top
        if len(args) == 1:
            return args[0]
        return reduce(_minimum_, args)
    
    @_domain
    def supremum(self, *args):
        if not args:
            return self.bot
        if len(args) == 1:
            return args[0]
        return reduce(_maximum_, args)
    
    @_domain
    def combine(self, f, /, *, alpha=0., beta=0., weight=None, axis=None):
        if not(-1 <= alpha <= 1 and 0 <= beta <= 1):
            raise ValueError
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if np.array(1.) / np.array(alpha) < 0:
                self = self.dual
        if hasattr(self.dual if isinstance(self, CoTNorm) else self, 'int'):
            return self.int(f, axis=axis, mu=weight, probabilize=True)
        if axis is None:
            f = f.flatten()
        else:
            axis = (axis,) if isinstance(axis, (int, np.integer)) else tuple(axis)
            f = np.move_axis(f, axis, tuple(range(len(axis))))
            f = f.reshape((-1, f.shape[len(axis):]))
        return self(*f)
    
    def __contains__(self, element, /):
        if isinstance(element, (float, int, np.number, np.ndarray)):
            return np.all(element <= 1) and np.all(element >= 0)
        else:
            return False
    
    def cast(self, x, /):
        return _clip_(x, 0, 1)
    
    def __eq__(self, other, /):
        return type(self) == type(other) and self.__dict__ == other.__dict__

class AdditiveTNorm(TNorm):
    
    def __init__(self, *, scale=1, ceil=np.infty, **kwargs):
        self.kwargs = kwargs
        self.scale = scale
        self.ceil = ceil
        super().__init__()
        self._g_top = self._g(self.bot, **self.kwargs)
        self.floor = self._ginv(np.minimum(self.ceil / self.scale, self._g_top), **self.kwargs)
    
    @property
    def dual(self):
        return AdditiveCoTNorm(self)
    
    def __eq__(self, other, /):
        return (
            type(self) == type(other) 
        and self.ceil == other.ceil 
        and self.scale == other.scale 
        and self.kwargs == other.kwargs
        )
    
    @staticmethod
    def _g(x, /, **kwargs):
        raise NotImplementedError
    
    @staticmethod
    def _ginv(x, /, **kwargs):
        raise NotImplementedError
    
    def _floor_(self, x, /):
        if self.floor > self.bot:
            if _is_sparse_(x):
                if isinstance(x, pd.DataFrame):
                    fill = (x.dtypes.apply(lambda t: t.fill_value) > self.floor).astype('float')
                    dtype = fill.apply(lambda f: pd.SparseDtype('float', f))
                else:
                    dtype = pd.SparseDtype('float', float(x.dtype.fill_value > self.floor))
                return (x > self.floor).astype(dtype) * x
            if x.shape:
                x = x.copy()
                x[x <= self.floor] = self.bot
            elif x <= self.floor:
                x = self.bot
        return x
    
    @_domain_3
    def g(self, x, /):
        return _inf_clip_(self._g(self.cast(x), **self.kwargs) * self.scale, 0, self.ceil)
    
    @_domain_3
    def ginv(self, x, /):
        return self.cast(self._floor_(self._ginv(_inf_clip_(x / self.scale, 0, self._g_top), **self.kwargs)))
    
    @_domain
    def operation(self, x, y, /):
        return self.ginv(self.g(x) + self.g(y))
    
    @_domain
    def residuum(self, x, y, /):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return self.ginv(_fill_na_(self.g(y) - self.g(x)))
    
    @_domain
    def equivalence(self, x, y, /):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return self.ginv(_abs_(_fill_na_(self.g(y) - self.g(x))))
    
    @_domain
    def __call__(self, *args):
        if not args:
            return self.top
        if len(args) == 1:
            return args[0]
        return self.ginv(reduce(lambda x, y: x + y, map(self.g, args)))
    
    @_domain
    def int(self, f, /, *, mu=None, axis=None, probabilize=False):
        mu = _broadcast_measure(f, mu, axis)
        if isinstance(f, np.ma.MaskedArray):
            if f.mask.shape != f.shape:
                f.mask = np.broadcast_to(f.mask, f.shape)
            if f.mask.all(axis=axis).any():
                raise ValueError
            mu = np.where(f.mask, 0, np.broadcast_to(mu, f.shape)) if mu is not None else (~f.mask).astype(f.data.dtype)
            f = np.where(f.mask, 0.5, f.data)
        if mu is None:
            if probabilize:
                return self.ginv(np.mean(self.g(f), axis=axis))
            else:
                return self.ginv(np.sum(self.g(f), axis=axis))
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                i = np.sum(_fill_na_(self.g(f) * mu), axis=axis)
            if probabilize:
                s = np.sum(np.broadcast_to(mu, f.shape), axis=axis)
                i /= np.where(s > 0, s, 1)
            return self.ginv(i)
    
    @_domain
    def combine(self, f, /, *, alpha=0., beta=0., weight=None, axis=None):
        if not(-1 <= alpha <= 1 and 0 <= beta <= 1):
            raise ValueError
        weight = _broadcast_measure(f, weight, axis)
        if weight is not None:
            weight = np.broadcast_to(weight, f.shape)
        mask = None
        if isinstance(f, np.ma.MaskedArray):
            if f.mask.shape != f.shape:
                f.mask = np.broadcast_to(f.mask, f.shape)
            if f.mask.all(axis=axis).any():
                raise ValueError
            f, mask = f.data, f.mask
            weight = np.where(mask, 0, weight) if weight is not None else (~mask).astype(f.dtype)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if dual := (np.array(1.) / np.array(alpha) < 0):
                f = 1 - f
        f = self.g(f)
        if mask is not None:
            f = np.where(mask, 0, f)
        if (mu := weight) is None:
            i = np.mean(f, axis=axis)
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                i = np.sum(_fill_na_(f * mu), axis=axis)
            if ((s := np.sum(mu, axis=axis)) <= 0).any():
                raise ValueError
            i /= s
        if alpha != 0:
            i *= (1 - abs(alpha))
            i += abs(alpha) * np.max(f, axis=axis)
        if beta != 0:
            if weight is None:
                n = f.shape[axis] if isinstance(axis, (int, np.integer)) else pd.Series(list(f.shape)).loc[slice(None) if axis is None else list(axis)].prod()
            else:
                n = np.broadcast_to((weight > 0).astype(f.dtype), f.shape).sum(axis=axis)
            i *= n ** abs(beta)
        return self.ginv(i) if not dual else 1 - self.ginv(i)
    
    @_domain
    def mean(self, f, /, *, axis=None):
        return self.ginv(np.mean(self.g(f), axis=axis))
    
    @_domain
    def cumul_mean(self, f, /, *, axis=0):
        return self.ginv(np.add.accumulate(self.g(f), axis=axis) / np.arange(1, len(f)+1))
    
    @_domain
    def cumul(self, f, /, *, axis=0):
        return self.ginv(np.add.accumulate(self.g(f), axis=axis))
    
    @_domain
    def cumul_int(self, f, /, *, mu=None, probabilize=False, axis=0):
        mu = _broadcast_measure(f, mu, axis)
        if mu is None:
            if probabilize:
                return self.cumul_mean(f, axis=axis)
            else:
                return self.cumul(f, axis=axis)
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                i = np.add.accumulate(_fill_na_(self.g(f)*mu), axis=axis)
            if probabilize:
                s = np.add.accumulate(mu, axis=axis)
                s_bool = s > 0
                i[~s_bool] = float('inf')
                i[s_bool] = i[s_bool] / s[s_bool] 
            return self.ginv(i)

class GodelTNorm(TNorm):
    
    def __init__(self):
        super().__init__()
    
    @_domain
    def operation(self, x, y, /):
        return _minimum_(x, y)
    
    @_domain
    def residuum(self, x, y, /):
        compare = _asarray_(y < x)
        if _is_sparse_(compare):
            compare = _as_sparse_float_(compare)
            return compare * (y - 1) + 1
        return compare * y + ~compare
    
    @_domain
    def int(self, f, /, *, mu=None, axis=None, probabilize=False):
        if mu is None:
            return np.min(f, axis=axis)
        atom = _broadcast_measure(f, mu, axis)
        if isinstance(f, np.ma.MaskedArray):
            if f.mask.shape != f.shape:
                f.mask = np.broadcast_to(f.mask, f.shape)
            if f.mask.all(axis=axis).any():
                raise ValueError
            atom = np.where(f.mask, 0, np.broadcast_to(atom, f.shape)) if mu is not None else (~f.mask).astype(f.data.dtype)
            f = np.where(f.mask, 0, f.data)
        if probabilize:
            atom_max = np.max(atom, axis=axis, keepdims=True)
            atom_max[atom_max == 0] = 1
            atom = atom / atom_max
            del atom_max
        I = np.argsort(f, axis=axis)
        atom, f_i = (np.take_along_axis(x, I, axis=axis) for x in (atom, f))
        mu = np.maximum.accumulate(atom, axis=axis)
        return np.min(np.maximum(f_i, 1 - mu), axis=axis)
    
    @_domain
    def cumul(self, f, /, *, axis=0):
        return np.minimum.accumulate(f, axis=axis)

MinimumTNorm = GodelTNorm

class NilpotentMinimumTNorm(TNorm):
    
    def __init__(self):
        super().__init__()
    
    @_domain
    def operation(self, x, y, /):
        test = x + y > 1
        if _is_sparse_(test):
            test = _as_sparse_float_(test)
        return _minimum_(x, y) * test
    
    @_domain
    def residuum(self, x, y, /):
        compare = _asarray_(y < x)
        if _is_sparse_(compare):
            compare = _as_sparse_float_(compare)
            return compare * _maximum_(-x, y - 1) + 1
        return compare * _maximum_(1 - x, y) + ~compare

class ProductTNorm(AdditiveTNorm):
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
    
    @staticmethod
    def _g(x, /):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return -np.log(x)
    
    @staticmethod
    def _ginv(x, /):
        return np.exp(-x)
    
    def deviation(self):
        return np.sqrt(2)
    
    @_domain
    def operation(self, x, y, /):
        return self._floor_(x * y)
    
    @_domain
    def residuum(self, x, y, /):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return self._floor_(_fill_na_(_minimum_(y / x, _numpy_(1)), 1.))
    
    @_domain
    def equivalence(self, x, y, /):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return self._floor_(_fill_na_(_minimum_(y / x, x / y), 1.))
    
    @_domain
    def __call__(self, *args):
        if not args:
            return self.top
        if len(args) == 1:
            return args[0]
        return reduce(lambda x, y: x * y, args)

class LukasiewiczTNorm(AdditiveTNorm):
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
    
    @staticmethod
    def _g(x, /):
        return 1-x
    
    @staticmethod
    def _ginv(x, /):
        return 1-x
    
    def deviation(self):
        return 1/np.sqrt(6)
    
    @_domain
    def operation(self, x, y, /):
        return self._floor_(_maximum_(x + y - 1, _numpy_(0)))
    
    @_domain
    def __call__(self, *args):
        if not args:
            return self.top
        if len(args) == 1:
            return args[0]
        return self._floor_(_maximum_(reduce(lambda x, y: x + y, args) - len(args) + 1, _numpy_(0)))
    
    @_domain
    def residuum(self, x, y, /):
        return self._floor_(_minimum_(y - x + 1, _numpy_(1)))
    
    @_domain
    def equivalence(self, x, y, /):
        return self._floor_(_minimum_(y - x + 1, x - y + 1))


class SchweizerSklarTNorm(AdditiveTNorm):
    
    def __init__(self, *, p=0, **kwargs):
        p = float(p)
        if not np.isfinite(p):
            raise ValueError
        super().__init__(p=p, **kwargs)
    
    @staticmethod
    def _g(x, /, *, p=0):
        if p == 0:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return -np.log(x)
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return (1 - np.power(x, p)) / p
    
    @staticmethod
    def _ginv(x, /, *, p=0):
        if p == 0:
            return np.exp(-x)
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return np.power(1 - p * x, 1 / p)

class HamacherTNorm(AdditiveTNorm):
    
    def __init__(self, *, p=0, **kwargs):
        p = float(p)
        if p < 0 or p == np.infty:
            raise ValueError
        super().__init__(p=p, **kwargs)
    
    @staticmethod
    def _g(x, /, *, p=0):
        if p == 0:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return (1-x)/x
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                # return np.log((p + (1 - p) * x) / x)
                return np.log(p / x + (1 - p)) / p
    
    @staticmethod
    def _ginv(x, /, *, p=0):
        if p == 0:
            return 1 / (x + 1)
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return p / (p + np.exp(x * p) - 1)
    

class FrankTNorm(AdditiveTNorm):
    
    def __init__(self, /, *, p=1, **kwargs):
        p = float(p)
        if p <= 0:
            raise ValueError
        super().__init__(p=p, **kwargs)
    
    @staticmethod
    def _g(x, /, *, p=1):
        if p == 1:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return -np.log(x)
        elif p == np.infty:
            return 1 - x
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                result = np.log((p - 1) / (np.power(p, x) - 1))
            if result.shape:
                if _is_sparse_(result):
                    return _fill_na_(result, np.infty)
                result[np.isnan(result)] = np.infty
                return result
            else:
                return np.infty if np.isnan(result) else result
    
    @staticmethod
    def _ginv(x, /, *, p=1):
        if p == 1:
            return np.exp(-x)
        elif p == np.infty:
            return 1-x
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return np.log((p - 1) * np.exp(-x) + 1) / np.log(p)
    
class YagerTNorm(AdditiveTNorm):
    
    def __init__(self, /, *, p=1, **kwargs):
        p = float(p)
        if p <= 0 or p == np.infty:
            raise ValueError
        super().__init__(p=p, **kwargs)
    
    @staticmethod
    def _g(x, /, *, p=1):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return np.power(1 - x, p)
    
    @staticmethod
    def _ginv(x, /, *, p=1):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return 1 - np.power(x, 1 / p)

class AczelAlsinaTNorm(AdditiveTNorm):
    
    def __init__(self, /, *, p=1, **kwargs):
        p = float(p)
        if p <= 0 or p == np.infty:
            raise ValueError
        super().__init__(p=p, **kwargs)
    
    @staticmethod
    def _g(x, /, *, p=1):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return np.power(-np.log(x), p)
    
    @staticmethod 
    def _ginv(x, /, *, p=1):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return np.exp(-np.power(x, 1/p))

class DombiTNorm(AdditiveTNorm):
    
    def __init__(self, /, *, p=1, **kwargs):
        p = float(p)
        if p <= 0 or p == np.infty:
            raise ValueError
        super().__init__(p=p, **kwargs)
    
    @staticmethod
    def _g(x, /, *, p=1):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return np.power((1 - x) / x, p)
    
    @staticmethod
    def _ginv(x, /, *, p=1):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return 1 / (np.power(x, 1/p) + 1)

class SugenoWeberTNorm(AdditiveTNorm):
    
    def __init__(self, /, *, p=0, **kwargs):
        p = float(p)
        if p <= -1:
            raise ValueError
        super().__init__(p=p, **kwargs)
    
    @staticmethod
    def _g(x, /, *, p=0):
        if p == 0:
            return 1-x
        elif p == np.infty:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return -np.log(x)
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return 1 - np.log(1 + p * x) / np.log(1 + p)
    
    @staticmethod
    def _ginv(x, /, *, p=0):
        if p == 0:
            return 1 - x
        elif p == np.infty:
            return np.exp(-x)
        else:
            return (np.power(p + 1, 1 - x) - 1) / p

class SoftProductTNorm(SugenoWeberTNorm):
    def __init__(self, **kwargs):
        kwargs['scale'] = 10. * kwargs.pop('scale', 1.)
        super().__init__(p=np.exp(10)-1, **kwargs)

class SigmoidTNorm(DombiTNorm):
    def __init__(self, **kwargs):
        super().__init__(p=1, **kwargs)


_dict_ = {
    'minimum': MinimumTNorm,
    'godel': GodelTNorm,
    'nilpotent_minimum' : NilpotentMinimumTNorm,
    'product': ProductTNorm,
    'linear': LukasiewiczTNorm,
    'lukasiewicz': LukasiewiczTNorm,
    'schweizer-sklar' : SchweizerSklarTNorm,
    'hamacher' : HamacherTNorm,
    'frank' : FrankTNorm,
    'yager' : YagerTNorm,
    'aczel-alsina' : AczelAlsinaTNorm,
    'dombi' : DombiTNorm,
    'sugeno-weber' : SugenoWeberTNorm,
    'soft_product' : SoftProductTNorm,
    'sigmoid' : SigmoidTNorm
}

def _as_decorator(base, *, input=(str, type(None))):
    _type_ = type
    def decorator(constructor):
        @wraps(constructor, assigned=('__module__', '__name__', '__qualname__', '__doc__'))
        def as_(*arg, type=base, **kwargs):
            type = (type,) if isinstance(type, _type_) else tuple(type)
            if len(arg) != 1:
                result = constructor(*arg, **kwargs)
            else:
                arg = arg[0]
                if input is None or isinstance(arg, input):
                    result = constructor(arg, **kwargs)
                elif isinstance(arg, dict):
                    result = constructor(**arg, **kwargs)
                elif isinstance(arg, tuple) and all(isinstance(x, tuple) for x in arg):
                    result = constructor(**dict(arg), **kwargs)
                elif isinstance(arg, tuple):
                    result = constructor(*arg, **kwargs)
                elif isinstance(arg, base):
                    # if kwargs:
                    #     raise ValueError
                    result = arg
                else:
                    raise TypeError(arg)
            if not isinstance(result, type):
                raise TypeError(arg)
            return result
        return as_
    return decorator

@_as_decorator(TNorm)
def as_tnorm(name='godel', **kwargs):
    if name in ('minimum', 'godel', 'nilpotent_minimum', 'product', 'lukasiewicz', 'linear', 'soft_product', 'sigmoid'):
        if not set(kwargs) <= {'scale', 'ceil'}:
            raise ValueError("`%s` t-norm does not depend on any parameter ; `%s` were given."%
                (name,repr(kwargs)))
        return _dict_[name](**kwargs)
    elif name in ('schweizer-sklar', 'hamacher', 'frank', 'yager', 'aczel-alsina', 'dombi', 'sugeno-weber'):
        if not (set(kwargs) <= {'p', 'scale', 'ceil'}) and not (set(kwargs) <= {'u', 'scale', 'ceil'}):
            raise ValueError('Invalid parameters.')
        if 'u' in kwargs:
            kwargs['p'] = (
                kwargs.pop('u')
                if name == 'schweizer-sklar'
                else np.exp(kwargs.pop('u'))
                if name in ('hamacher', 'frank', 'yager', 'aczel-alsina', 'dombi')
                else np.exp(kwargs.pop('u'))-1
                if name == 'sugeno-weber'
                else None
            )
        return _dict_[name](**kwargs)
    else:
        raise NotImplementedError

@_as_decorator(CoTNorm)
def as_cotnorm(name='godel', **kwargs):
    return as_tnorm(name=name, **kwargs).dual

