
import numpy as np, pandas as pd, warnings, copyreg
from functools import wraps, cache, cached_property

from .fuzzy import _numpy_, _fill_na_, _as_decorator, as_tnorm, as_cotnorm, TNorm, AdditiveTNorm, AdditiveCoTNorm, LukasiewiczTNorm, ProductTNorm, MinimumTNorm
from ..utils import identity, rpartial, partial, cached_method
from ..utils.pandas import align_frames, pandas_domain

def _rdomain_(fun):
    @wraps(fun)
    def fun_(self, x, y):
        x, y, index, columns = align_frames(x, y, broadcast=True, return_frame=False)
        match fun(self, x, y), index, columns:
            case z, None, None:
                return z
            case z, index, None:
                return pd.Series(z, index=index)
            case z, index, columns:
                return pd.DataFrame(z, index=index, columns=columns)
        raise RuntimeError
    return fun_

class Restriction:
    def _call(self, x, y):
        raise NotImplementedError
    @_rdomain_
    def __call__(self, x, y):
        x = np.clip(x, 0, 1)
        y = np.clip(y, -1, 1)
        return self._call(x, y)
    @_rdomain_
    def power(self, x, n):
        x = np.clip(x, 0, 1)
        return self._call(x, np.tanh(n))
    @_rdomain_
    def multiply(self, x, n):
        x = np.clip(x, 0, 1)
        return self._call(x, np.tanh(np.log(n)))
    @_rdomain_
    def restrict(self, x, y):
        x = np.clip(x, 0, 1)
        y = np.clip(y, 0, 1)
        return self._call(x, y - 1)
    @_rdomain_
    def corestrict(self, x, y):
        x = np.clip(x, 0, 1)
        y = np.clip(y, 0, 1)
        return self._call(x, 1 - y)

class TNormRestriction(Restriction):
    def __init__(self, tnorm, dual=False):
        self._tnorm = as_tnorm(tnorm)
        self._dual = bool(dual)
    def _call(self, x, y):
        x, y = np.broadcast_arrays(x, y)
        a = 1 - np.abs(y)
        z = np.empty_like(x)
        yneg = y <= 0
        ypos = ~yneg
        if yneg.any():
            z[yneg] = self._tnorm(a[yneg], x[yneg])
        if ypos.any():
            if self._dual:
                z[ypos] = 1 - self._tnorm(a[ypos], 1 - x[ypos])
            else:
                z[ypos] = self._tnorm[a[ypos], x[ypos]]
        return _numpy_(z)
    def transform(self, x):
        return 1 - np.abs(x)

class ProductRestriction(TNormRestriction):
    def __init__(self, dual=False):
        super().__init__(ProductTNorm(), dual=dual)

class MinimumRestriction(TNormRestriction):
    def __init__(self, dual=False):
        super().__init__(MinimumTNorm(), dual=dual)

class MultiplicativeRestriction(Restriction):
    def __init__(self, tnorm, alpha=None, dual=False):
        self._tnorm = as_tnorm(tnorm, type=AdditiveTNorm)
        self._alpha = alpha if alpha is not None else self._default_a
        self._dual = bool(dual)
    def _default_a(self, y):
        a = np.empty_like(y)
        yneg = y <= 0
        ypos = ~yneg
        if yneg.any():
            a[yneg] = 1 + y[yneg]
        if ypos.any():
            a[ypos] = 1 / (1 - y[ypos])
        return _numpy_(a)
    def _a(self, y):
        return self._alpha(y)
    def _call_(self, x, a):
        if not self._dual:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return 1 - self._tnorm.ginv(_fill_na_(self._tnorm.g(1-x) * a))
        x, a = np.broadcast_arrays(x, a)
        z = np.empty_like(x)
        yneg = a <= 1
        ypos = ~yneg
        if yneg.any():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                z[yneg] = 1 - self._tnorm.ginv(_fill_na_(self._tnorm.g(1-x[yneg]) * a[yneg]))
        if ypos.any():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                z[ypos] = self._tnorm.ginv(_fill_na_(self._tnorm.g(x[ypos]) / a[ypos]))
        return _numpy_(z)
    def _call(self, x, y):
        a = self._a(y)
        if np.any(a < 0):
            raise RuntimeError
        return self._call_(x, a)
    @_rdomain_
    def multiply(self, x, n):
        x = np.clip(x, 0, 1)
        if np.any(n < 0):
            raise ValueError
        return self._call_(x, n)
    @_rdomain_
    def power(self, x, n):
        x = np.clip(x, 0, 1)
        return self._call_(x, np.exp(n))
    def transform(self, x):
        return self._a(x)

class AdditiveRestriction(MultiplicativeRestriction):
    def __init__(self, tnorm, dual=False):
        super().__init__(tnorm, alpha=None, dual=dual)
        if self._tnorm.g(0) == np.infty:
            raise ValueError
    def _default_a(self, y):
        a = np.empty_like(y)
        yneg = y <= 0
        ypos = ~yneg
        M = self._tnorm.g(0)
        if yneg.any():
            if M == np.infty:
                a[yneg] = np.minimum(self._tnorm.g(-y[yneg]) / self._tnorm.g(0.01), 1)
            else:
                a[yneg] = self._tnorm.g(-y[yneg]) / M
        if ypos.any():
            if M == np.infty:
                a[ypos] = np.minimum(self._tnorm.g(y[ypos]) / self._tnorm.g(0.01), 1)
            else:
                a[ypos] = self._tnorm.g(y[ypos]) / M
        return _numpy_(a)

class ExponentialRestriction(MultiplicativeRestriction):
    def __init__(self, tnorm, dual=False):
        super().__init__(tnorm, alpha=None, dual=dual)
    def _default_a(self, y):
        a = np.empty_like(y)
        yneg = y <= 0
        ypos = ~yneg
        M = self._tnorm.g(0)
        if yneg.any():
            if M == np.infty:
                a[yneg] = np.exp(-self._tnorm.g(1 + y[yneg]))
            else:
                a[yneg] = np.power(10., -self._tnorm.g(1 + y[yneg]) / M)
        if ypos.any():
            if M == np.infty:
                a[ypos] = np.exp(self._tnorm.g(1 - y[ypos]))
            else:
                a[ypos] = np.power(10., self._tnorm.g(1 - y[ypos]) / M)
        return _numpy_(a)

def _apply_(fun, arg):
    if isinstance(arg, (np.ndarray, pd.core.arrays.ExtensionArray)):
        return np.vectorize(fun, signature='()->()')(arg)
    if isinstance(arg, pd.Series):
        return arg.apply(fun)
    if isinstance(arg, pd.Index):
        return arg.map(fun)
    if isinstance(arg, pd.DataFrame):
        return arg.applymap(fun)
    raise TypeError

def _process_axis(shape, dim, axis):
    if axis is None:
        return None
    if axis is ...:
        axis = 0
    if isinstance(axis, (int, np.integer)):
        if axis < 0:
            axis, _shape, reverse = -axis - 1, tuple(reversed(shape)), True
        else:
            _shape, reverse = shape, False
        cumul_shape = pd.Series(_shape[axis:]).cumprod()
        axis_len = cumul_shape[cumul_shape >= np.prod(dim)].idxmin() + 1
        while axis_len < len(dim) and _shape[axis + axis_len] == 1:
            axis_len += 1
        axis = tuple(range(axis, axis + axis_len))
        if reverse:
            axis = tuple(len(shape) - i - 1 for i in reversed(axis))
    if not isinstance(axis, pd.Series):
        axis = pd.Series(axis).explode()
    if not axis.index.is_monotonic_increasing or tuple(axis.index.unique()) != tuple(range(len(dim))):
        raise ValueError(repr(axis))
    if axis.hasnans or not axis.is_unique or not axis.apply(rpartial(isinstance, (int, np.integer))).all():
        raise ValueError(repr(axis))
    if tuple(axis.apply(shape.__getitem__).groupby(level=0).prod()) != dim:
        raise ValueError(repr(axis) + '\ngot dim = %r' % (dim,))
    return axis

def _sformat(arg, dim, axis):
    axis = _process_axis(arg.shape, dim, axis)
    if axis is None:
        arg = arg.reshape(dim) if arg.shape != dim else arg
        return arg, 0
    axis = tuple(axis)
    if axis != (axis_ := tuple(np.arange(len(axis)) + min(axis))):
        arg = np.moveaxis(arg, axis, axis_)
    if arg.shape != (shape := (*arg.shape[:axis_[0]], *dim, *arg.shape[axis_[-1] + 1:])):
        arg = arg.reshape(shape)
    return arg, axis_[0]

def _udomain_(fun):
    @pandas_domain(exc=(pd.Index, set), method=True)
    def fun_(self, arg, /, *, axis=..., saxis=None):
        if isinstance(arg, (pd.Index, set)):
            return fun(self, arg, axis=axis, saxis=saxis)
        if arg.dtype.kind == 'O':
            return _apply_(partial(fun, self, axis=axis, saxis=saxis), arg) # TODO do better
        arg, axis = _sformat(arg, self.dim, axis)
        return fun(self, arg, axis=axis, saxis=saxis)
    return fun_

def _domain_(fun):
    @wraps(fun)
    def fun_(self, arg, axis=..., saxis=None):
        if isinstance(arg, set):
            arg = (
                pd.MultiIndex.from_tuples(arg) 
                if arg and isinstance(next(iter(arg)), tuple)
                else pd.Index(arg)
            )
        if isinstance(arg, pd.Index):
            if axis is not ...:
                raise ValueError
            if saxis is not None:
                raise ValueError
        else:
            if arg.dtype.kind != 'b' and not np.all((arg == 0) | (arg == 1)):
                raise ValueError
            if axis is ...:
                axis = 0
            if not isinstance(axis, (int, float, np.number)):
                raise ValueError
        return fun(self, arg, axis=axis, saxis=saxis)
    return fun_

def _domain_fuzzy_(fun):
    @wraps(fun)
    def fun_(self, arg, **kwargs):
        arg = np.asarray(arg)
        if arg.shape != self.dim:
            raise ValueError('Incorrect dimension.')
        return fun(self, arg, **kwargs)
    return fun_

def _collapse_axis_(array, axis=None):
    if axis is None:
        return (array if len(array.shape) <= 1 else array.flatten()), None
    if axis != (axis_ := tuple(np.arange(len(axis)) + min(axis))):
        array = np.moveaxis(array, axis, axis_)
    if len(axis) > 1:
        array = array.reshape((*array.shape[:axis_[0]], -1, *array.shape[axis_[-1] + 1:]))
    return array, axis_[0]

class Estimation:
    pass

class Integral(Estimation):
    def __init__(self, measure):
        self._measure = measure
    @property
    def dual(self):
        return DualIntegral(self)
    @property
    def measure(self):
        return self._measure
    @property
    def atom(self):
        return self._measure.atom
    @property
    def dim(self):
        return self._measure.dim
    @classmethod
    def is_universal(cls):
        return False
    @classmethod
    def is_existantial(cls):
        return True

class CoIntegral(Integral):
    @classmethod
    def is_universal(cls):
        return True
    @classmethod
    def is_existantial(cls):
        return False

class DualIntegral(Integral):
    def __init__(self, integral):
        self._dual = integral
        self._negator = integral.measure.dual._negator
        super().__init__(integral.measure)
    @property
    def dual(self): # TODO depends on negator
        return self._dual
    @_udomain_
    def __call__(self, f, /, *, axis=0):
        return self._negator(self._dual(self._negator(f), axis=axis))
    def is_universal(self):
        return not self._dual.is_universal()
    def is_existantial(self):
        return not self._dual.is_existantial()
    

class Measure:
    @staticmethod
    def _default_restriction(**kwargs):
        return ProductRestriction()
    def __init__(self, dtype='float32', restriction=None):
        if not isinstance(restriction, Restriction):
            restriction = as_restriction(restriction, default=type(self)._default_restriction())
        self._dtype = dtype
        self._restriction = restriction
    @classmethod
    def _ravel_multi_index(cls, I, dim, axis, saxis):
        if saxis is not None:
            dim = (dim[saxis],) if isinstance(saxis, (int, np.integer)) else tuple(dim[i] for i in saxis)
        if isinstance(I, pd.MultiIndex):
            if axis not in (0, (1, 0)):
                raise ValueError
            I = np.stack([I.get_level_values(i) for i in range(I.nlevels)])
            axis = (1, 0)
        else:
            I = np.asarray(I)
        if not isinstance(axis, (int, float, np.number)):
            axis = tuple(axis)
            axis_ = axis[-1]
            if len(axis) < 2 or any(i == axis_ for i in axis[:-1]):
                raise ValueError
            if I.shape[axis_] != len(dim):
                raise ValueError
            if axis_ != 0:
                I = np.moveaxis(I, axis_, 0)
            I = np.ravel_multi_index(I, dim)
            axis = tuple(i if i < axis_ else i - 1 for i in axis[:-1])
            if len(axis) == 1:
                axis, = axis
        return I, axis
    def _atom_along_axis(self, I, axis=0, saxis=None, ravel=False):
        if saxis is not None:
            saxis = (saxis,) if isinstance(saxis, (int, np.integer)) else tuple(saxis)
        if ravel:
            I, axis = type(self)._ravel_multi_index(I, self.dim, axis, saxis)
        if isinstance(axis, (int, np.integer)):
            axis = axis,
        atom = self.spatial_atom(saxis)
        if len(atom.shape) != len(axis):
            raise ValueError
        if (expand := len(I.shape) - len(axis)) > 0:
            atom = np.expand_dims(atom, axis=tuple(np.arange(expand) + len(axis)))
        if axis != (axis_ := tuple(range(len(axis)))):
            atom = np.moveaxis(atom, axis_, axis)
        if saxis is None:
            axis, = axis
        else:
            axis = axis[min(saxis)]
        return np.take_along_axis(atom, I, axis=axis), axis
    def _accumulate(self, atom, axis=0):
        raise NotImplementedError
    def _accumulate_(self, atom, axis=0, reversed=False):
        if reversed:
            return np.flip(self._accumulate(np.flip(atom, axis=axis), axis=axis), axis=axis)
        else:
            return self._accumulate(atom, axis=axis)
    def accumulate(self, I, /, *, axis=0, saxis=None, reversed=False, ravel=False):
        atom, axis = self._atom_along_axis(I, axis, saxis)
        return self._accumulate_(atom, axis=axis, reversed=reversed)
    @property
    def dual(self):
        return DualMeasure(self)
    @property
    def restriction(self):
        return self._restriction
    @property
    def atom(self):
        raise AttributeError
    @cached_method
    def spatial_atom(self, /, axis=None):
        if axis is ...:
            return self.atom
        atom, _ = _collapse_axis_(self.atom, axis)
        return atom
    @property
    def flat_atom(self):
        return self.spatial_atom(None)
    @cached_property
    def dim(self):
        return self.atom.shape
    def broadcast(self, A, axis=0, saxis=None):
        if A.shape[axis: axis + len(dim := self.dim)] != dim:
            raise ValueError
        if saxis is not None:
            saxis = (saxis,) if isinstance(saxis, (int, np.integer)) else tuple(saxis)
        collapse_axis = tuple(range(axis, axis + len(dim))) if saxis is None else tuple(axis + i for i in saxis)
        A, axis_ = _collapse_axis_(A, collapse_axis)
        atom = self.spatial_atom(saxis)
        if (expand_axis := tuple(range(axis)) + tuple(range(axis + len(atom.shape), len(A.shape)))):
            atom = np.expand_dims(atom, axis=expand_axis)
        return atom, A, axis_

class DualMeasure(Measure):
    @staticmethod
    def _default_negator(x):
        return 1 - x
    def __init__(self, measure, negator=None):
        self._dual = measure
        self._negator = negator if negator is not None else type(self)._default_negator
        super().__init__(measure._dtype, measure._restriction)
    def accumulate(self, I, /, *, axis=0, reversed=False):
        shift = _shift if reversed else _shift_reversed
        return self._negator(shift(self._dual.accumulate(I, axis=axis, reversed=not reversed), axis=axis))
    @_udomain_
    @_domain_
    def __call__(self, A, /, *, axis=..., saxis=None):
        if isinstance(A, pd.Index):
            I, _ = type(self)._ravel_multi_index(A, self.dim, 0, None)
            A_ = np.ones(len(self.flat_atom))
            A_[I] = 0
            return self._negator(self._dual(A_))
        return self._negator(self._dual(1 - A, axis=axis, saxis=saxis))
    def __getitem__(self, chi):
        return DualMeasure(self._dual[chi], self._negator)
    @property
    def dual(self): # TODO depends on negator
        return self._dual
    @property
    def restriction(self):
        return self._dual.restriction
    @property
    def atom(self):
        return self._dual.atom
    def spatial_atom(self, /, axis=None):
        return self._dual.spatial_atom(axis=axis)
    @property
    def dim(self):
        return self._dual.dim

class MetaMeasure(type):
    def __new__(meta, cls, **kwargs):
        if not issubclass(cls, Measure):
            raise TypeError
        name = 'Meta_' + cls.__name__
        dual = kwargs.pop('dual', False)
        dic = {
            '__module__': meta.__module__, 
            '__qualname__': name,
            '_kwargs': kwargs,
            '_dual': dual,
            '_cls': cls,
            '_restriction': as_restriction(
                kwargs.get('restriction'), 
                default=cls._default_restriction(**kwargs)
            )
        }
        return type.__new__(meta, name, (cls,), dic)
    def __init__(cls, *args, **kwargs):
        pass
    @property
    def restriction(cls):
        return cls._restriction
    @property
    def dual(cls):
        kwargs = dict(restriction=cls._restriction) | cls._kwargs
        return type(cls)(cls._cls, **kwargs, dual=not cls._dual)
    def __call__(cls, atom, *args):
        for chi in args:
            atom = cls.restriction.restrict(atom, chi)
        measure = cls._cls(atom, **cls._kwargs)
        return measure.dual if cls._dual else measure
    def __reduce_ex__(cls, protocol=None):
        return partial(type(cls), dual=cls._dual, **cls._kwargs), (cls._cls,)

class MetaIntegral(type):
    def __new__(meta, cls, measure_cls, *args, dual=False):
        if not issubclass(cls, Integral):
            raise TypeError
        if not isinstance(measure_cls, MetaMeasure):
            raise TypeError
        name = 'Meta_' + cls.__name__
        dic = {
            '__module__': meta.__module__, 
            '__qualname__': name,
            '_args': args,
            '_dual': dual,
            '_cls': cls,
            '_measure_cls': measure_cls
        }
        return type.__new__(meta, name, (cls,), dic)
    def __init__(cls, *args, **kwargs):
        pass
    @property
    def restriction(cls):
        return cls._measure_cls.restriction
    @property
    def dual(cls):
        return type(cls)(cls._cls, cls._measure_cls, *cls._args, dual=not cls._dual)
    @property
    def is_extremum(cls):
        try:
            return cls._is_extremum
        except AttributeError:
            cls._is_extremum = is_extremum = (
                cls._cls in (Sugeno, SugenoDual, SugenoLike, SugenoLikeDual) 
            and cls._measure_cls._cls is PossibilityMeasure
            )
            return is_extremum
    @property
    def is_supremum(cls):
        return cls.is_extremum and bool(cls._measure_cls._dual) == (cls._cls in (SugenoDual, SugenoLikeDual))
    @property
    def is_infimum(cls):
        return cls.is_extremum and bool(cls._measure_cls._dual) != (cls._cls in (SugenoDual, SugenoLikeDual))
    def __call__(cls, atom, *args):
        if cls.is_extremum and not args and (atom is None or np.all(atom == 1)):
            integral = Inf() if cls.is_infimum else Sup()
        else:
            if atom is None:
                raise ValueError
            if np.all(atom == 0):
                integral = DegenerateInf() if cls._cls.is_universal() else DegenerateSup()
            else:
                integral = cls._cls(cls._measure_cls(atom, *args), *cls._args)
        return integral.dual if cls._dual else integral
    def __reduce_ex__(cls, protocol=None):
        return partial(type(cls), dual=cls._dual), (cls._cls, cls._measure_cls, *cls._args)

copyreg.pickle(MetaMeasure, MetaMeasure.__reduce_ex__)
copyreg.pickle(MetaIntegral, MetaIntegral.__reduce_ex__)

class AbstractDecomposableMeasure(Measure):
    def __init__(self, atom, restriction=None, dtype='float32'):
        super().__init__(dtype=dtype, restriction=restriction)
        self._atom = np.asarray(atom, dtype=dtype)
        if not self._atom.shape or not all(tuple(self._atom.shape)):
            raise ValueError('Empty space.')
    @property
    def atom(self):
        return self._atom

class PossibilityMeasure(AbstractDecomposableMeasure):
    @staticmethod
    def _default_restriction(**kwargs):
        return MinimumRestriction()
    def __init__(self, atom, restriction=None, dtype='float32'):
        super().__init__(atom, restriction=restriction, dtype=dtype)
    @cached_method
    def total(self, /, axis=None):
        return np.max(self.atom, axis=axis)
    @_udomain_
    @_domain_
    def __call__(self, A, /, *, axis=..., saxis=None):
        if isinstance(A, pd.Index):
            return np.max(self.spatial_atom(...)[tuple(A.get_level_values(i) for i in range(A.nlevels))])
        atom, A, axis = self.broadcast(A, axis=axis, saxis=saxis)
        return np.max(np.minimum(atom, A), axis=axis)
    def _accumulate(self, atom, axis=0):
        return np.maximum.accumulate(atom, axis=axis)
    @_domain_fuzzy_
    def __getitem__(self, chi):
        atom = self._restriction.restrict(self._atom, chi)
        return type(self)(
            atom, restriction=self._restriction, dtype=self._dtype
        )

class AdditiveMeasure(AbstractDecomposableMeasure):
    def __init__(self, atom, total=None, restriction=None, dtype='float32'):
        super().__init__(atom, restriction=restriction, dtype=dtype)
        self._total = total
    @cached_method
    def total(self, /, axis=None):
        return np.sum(self.spatial_atom(axis), axis=axis if axis is None else min(axis))
    @cached_method
    def spatial_atom(self, /, axis=None):
        atom, axis = (
            (self.atom, None) if axis is ...
            else _collapse_axis_(self.atom, axis)
        )
        if self._total is not None:
            total = np.sum(atom, axis=axis, keepdims=True)
            if self._total == 'max':
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    atom = _fill_na_(atom / total * np.max(atom, axis=axis, keepdims=True))
            else:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    atom = _fill_na_(atom / total * self._total)
        return atom
    @_udomain_
    @_domain_
    def __call__(self, A, /, *, axis=..., saxis=None):
        if isinstance(A, pd.Index):
            return np.sum(self.spatial_atom(...)[tuple(A.get_level_values(i) for i in range(A.nlevels))])
        atom, A, axis = self.broadcast(A, axis=axis, saxis=saxis)
        return np.sum(atom * A, axis=axis)
    def _accumulate(self, atom, axis=0):
        return np.cumsum(atom, axis=axis)
    @_domain_fuzzy_
    def __getitem__(self, chi):
        if self._total == 0. or (total := np.max(chi)) == 0.:
            return AdditiveMeasure(np.zeros(self._atom.shape, dtype=self._dtype), dtype=self._dtype)
        atom = self._atom * chi
        if (norm := np.sum(atom)) == 0.:
            return AdditiveMeasure(np.zeros(self._atom.shape, dtype=self._dtype), dtype=self._dtype)
        atom = atom / norm * self._total * total
        return AdditiveMeasure(atom, dtype=self._dtype)
    @property
    def dual(self): # TODO depends on negator
        return self

class ProbabilityMeasure(AdditiveMeasure):
    def __init__(self, atom, restriction=None, dtype='float32'):
        super().__init__(atom, total=1., restriction=restriction, dtype=dtype)

class DecomposableMeasure(AbstractDecomposableMeasure):
    @staticmethod
    def _default_restriction(tnorm, **kwargs):
        tnorm = as_tnorm(tnorm)
        return MultiplicativeRestriction(tnorm) if isinstance(tnorm, AdditiveTNorm) else TNormRestriction(tnorm)
    def __init__(self, atom, tnorm, total=None, restriction=None, dtype='float32'):
        restriction = as_restriction(restriction, default=type(self)._default_restriction(tnorm:=as_tnorm(tnorm)))
        super().__init__(atom, restriction=restriction, dtype=dtype)
        self._tnorm = tnorm
        self._total = total
    @cached_method
    def total(self, /, axis=None):
        return 1 - self._tnorm.int(1 - self.spatial_atom(axis), axis=axis if axis is None else min(axis))
    @cached_method
    def spatial_atom(self, /, axis=None):
        atom, axis = (
            (self.atom, None) if axis is ...
            else _collapse_axis_(self.atom, axis)
        )
        if self._total is not None:
            if not isinstance(self._tnorm, AdditiveTNorm):
                raise ValueError
            if self._total == 0.:
                return np.zeros(atom.shape, dtype=self._dtype)
            g = self._tnorm.g
            if (M := g(0)) == np.inf or self._total < 0:
                raise ValueError
            total_g = g(1 - self._total) if self._total <= 1 else M * self._total
            atom_g = g(1 - atom)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                atom_g = _fill_na_(atom_g / np.sum(atom_g, axis=axis, keepdims=True) * total_g)
            atom = 1 - self._tnorm.ginv(atom_g)
        return atom
    @_udomain_
    @_domain_
    def __call__(self, A, /, *, axis=..., saxis=None):
        if isinstance(A, pd.Index):
            return 1 - self._tnorm.int(1 - self.spatial_atom(...)[tuple(A.get_level_values(i) for i in range(A.nlevels))])
        atom, A, axis = self.broadcast(A, axis=axis, saxis=saxis)
        return 1 - self._tnorm.int(1 - atom * A, axis=axis)
    def _accumulate(self, atom, axis=0):
        return 1 - self._tnorm.cumul(1 - atom, axis=axis)
    @_domain_fuzzy_
    def __getitem__(self, chi):
        atom = self._restriction.restrict(self._atom, chi)
        return type(self)(
            atom, self._tnorm, total=None, 
            restriction=self._restriction, dtype=self._dtype
        )

def _shift(f, axis, fill=0):
    f_1 = np.roll(f, 1, axis=axis)
    slc = [slice(None)] * len(f_1.shape)
    slc[axis] = 0
    f_1[tuple(slc)] = fill
    return f_1

def _shift_reversed(f, axis, fill=0):
    f_1 = np.roll(f, -1, axis=axis)
    slc = [slice(None)] * len(f_1.shape)
    slc[axis] = -1
    f_1[tuple(slc)] = fill
    return f_1

class Inf(Estimation):
    @pandas_domain(method=True)
    def __call__(self, f, /, *, axis=0, saxis=None):
        if axis is ...:
            axis = 0
        if isinstance(axis, (int, np.integer)) and saxis is not None:
            saxis = (saxis,) if isinstance(saxis, (int, np.integer)) else tuple(saxis)
            axis = tuple(axis + i for i in saxis)
        else:
            axis = (axis,) if isinstance(axis, (int, np.integer)) else tuple(axis)
            if saxis is not None:
                saxis = (saxis,) if isinstance(saxis, (int, np.integer)) else tuple(saxis)
                axis = tuple(axis[i] for i in saxis)
        return np.min(f, axis=axis)
    @property
    def dual(self):
        return Sup()

class Sup(Estimation):
    @pandas_domain(method=True)
    def __call__(self, f, /, *, axis=0, saxis=None):
        if axis is ...:
            axis = 0
        if isinstance(axis, (int, np.integer)) and saxis is not None:
            saxis = (saxis,) if isinstance(saxis, (int, np.integer)) else tuple(saxis)
            axis = tuple(axis + i for i in saxis)
        else:
            axis = (axis,) if isinstance(axis, (int, np.integer)) else tuple(axis)
            if saxis is not None:
                saxis = (saxis,) if isinstance(saxis, (int, np.integer)) else tuple(saxis)
                axis = tuple(axis[i] for i in saxis)
        return np.max(f, axis=axis)
    @property
    def dual(self):
        return Inf()

class DegenerateInf(Estimation):
    @pandas_domain(method=True)
    def __call__(self, f, /, *, axis=0, saxis=None):
        if axis is ...:
            axis = 0
        if isinstance(axis, (int, np.integer)) and saxis is not None:
            saxis = (saxis,) if isinstance(saxis, (int, np.integer)) else tuple(saxis)
            axis = tuple(axis + i for i in saxis)
        else:
            axis = (axis,) if isinstance(axis, (int, np.integer)) else tuple(axis)
            if saxis is not None:
                saxis = (saxis,) if isinstance(saxis, (int, np.integer)) else tuple(saxis)
                axis = tuple(axis[i] for i in saxis)
        return np.ones(tuple(f.shape[i] for i in range(len(f.shape)) if i not in axis))
    @property
    def dual(self):
        return DegenerateSup()

class DegenerateSup(Estimation):
    @pandas_domain(method=True)
    def __call__(self, f, /, *, axis=0, saxis=None):
        if axis is ...:
            axis = 0
        if isinstance(axis, (int, np.integer)) and saxis is not None:
            saxis = (saxis,) if isinstance(saxis, (int, np.integer)) else tuple(saxis)
            axis = tuple(axis + i for i in saxis)
        else:
            axis = (axis,) if isinstance(axis, (int, np.integer)) else tuple(axis)
            if saxis is not None:
                saxis = (saxis,) if isinstance(saxis, (int, np.integer)) else tuple(saxis)
                axis = tuple(axis[i] for i in saxis)
        return np.zeros(tuple(f.shape[i] for i in range(len(f.shape)) if i not in axis))
    @property
    def dual(self):
        return DegenerateInf()

class Sugeno(Integral):
    @_udomain_
    def __call__(self, f, /, *, axis=0, saxis=None):
        atom, f, axis = self.measure.broadcast(f, axis=axis, saxis=saxis)
        I = np.argsort(f, axis=axis)
        atom, f_i = (np.take_along_axis(x, I, axis=axis) for x in (atom, f))
        mu = self.measure._accumulate_(atom, reversed=True, axis=axis)
        return np.max(np.minimum(f_i, mu), axis=axis)
    @property
    def dual(self):
        return SugenoDual(self._measure)

class SugenoDual(CoIntegral): #TODO add negators on cointegrals
    @_udomain_
    def __call__(self, f, /, *, axis=0, saxis=None):
        atom, f, axis = self.measure.broadcast(f, axis=axis, saxis=saxis)
        I = np.argsort(f, axis=axis)
        atom, f_i = (np.take_along_axis(x, I, axis=axis) for x in (atom, f))
        mu = self.measure._accumulate_(atom, axis=axis)
        return np.min(np.maximum(f_i, 1 - mu), axis=axis)
    @property
    def dual(self):
        return Sugeno(self._measure)

class Choquet(Integral):
    @_udomain_
    def __call__(self, f, /, *, axis=0, saxis=None):
        atom, f, axis = self.measure.broadcast(f, axis=axis, saxis=saxis)
        I = np.argsort(f, axis=axis)
        atom, f_i = (np.take_along_axis(x, I, axis=axis) for x in (atom, f))
        mu = self.measure._accumulate_(atom, reversed=True, axis=axis)
        f_i_1 = _shift(f_i, axis)
        return np.sum((f_i - f_i_1) * mu, axis=axis)
    @property
    def dual(self):
        return ChoquetDual(self.measure)

class ChoquetDual(CoIntegral):
    @_udomain_
    def __call__(self, f, /, *, axis=0, saxis=None):
        atom, f, axis = self.measure.broadcast(f, axis=axis, saxis=saxis)
        I = np.argsort(f, axis=axis)
        atom, f_i = (np.take_along_axis(x, I, axis=axis) for x in (atom, f))
        mu = self.measure._accumulate_(atom, axis=axis)
        f_i_1 = _shift_reversed(f_i, axis, 1)
        return 1 - np.sum((f_i_1 - f_i) * mu, axis=axis)
    @property
    def dual(self):
        return Choquet(self.measure)

class SugenoLike(Integral):
    def __init__(self, measure, diamond):
        super().__init__(measure)
        self._diamond = as_tnorm(diamond)
    @_udomain_
    def __call__(self, f, /, *, axis=0, saxis=None):
        atom, f, axis = self.measure.broadcast(f, axis=axis, saxis=saxis)
        I = np.argsort(f, axis=axis)
        atom, f_i = (np.take_along_axis(x, I, axis=axis) for x in (atom, f))
        mu = self.measure._accumulate_(atom, reversed=True, axis=axis)
        return np.max(self._diamond(f_i, mu), axis=axis)
    @property
    def dual(self):
        return SugenoLikeDual(self._measure, self._diamond.dual)

class SugenoLikeDual(CoIntegral):
    def __init__(self, measure, diamond):
        super().__init__(measure)
        self._diamond = as_cotnorm(diamond)
    @_udomain_
    def __call__(self, f, /, *, axis=0, saxis=None):
        atom, f, axis = self.measure.broadcast(f, axis=axis, saxis=saxis)
        I = np.argsort(f, axis=axis)
        atom, f_i = (np.take_along_axis(x, I, axis=axis) for x in (atom, f))
        mu = self.measure._accumulate_(atom, axis=axis)
        return np.min(self._diamond(f_i, 1 - mu), axis=axis)
    @property
    def dual(self):
        return SugenoLike(self._measure, self._diamond.dual)

class ArchimedianSystem:
    def __init__(self, delta, bot, bbot, *, dual=False):
        self._bot = as_cotnorm(bot, type=AdditiveCoTNorm)
        if not dual:
            self._delta = as_cotnorm(delta, type=AdditiveCoTNorm)
            self._bbot = as_cotnorm(bbot, type=AdditiveCoTNorm)
        else:
            self._delta = as_tnorm(delta, type=AdditiveTNorm)
            self._bbot = as_tnorm(bbot, type=AdditiveTNorm)
    def _k(self, x):
        return self._delta.g(x)
    def _kinv(self, x):
        return self._delta.ginv(x)
    def _g(self, x):
        return self._bot.g(x)
    def _ginv(self, x):
        return self._bot.ginv(x)
    def _h(self, x):
        return self._bbot.g(x)
    def _hinv(self, x):
        return self._bbot.ginv(x)
    def _diamond(self, x, y):
        return self._hinv(self._k(x) * self._g(y))

class ArchimedianSystemIntegral(Integral, ArchimedianSystem):
    def __init__(self, measure, delta, bot, bbot):
        super().__init__(measure)
        ArchimedianSystem.__init__(self, delta, bot, bbot)
    @_udomain_
    def __call__(self, f, /, *, axis=0, saxis=None):
        atom, f, axis = self.measure.broadcast(f, axis=axis, saxis=saxis)
        I = np.argsort(f, axis=axis)
        atom, f_i = (np.take_along_axis(x, I, axis=axis) for x in (atom, f))
        mu = self.measure._accumulate_(atom, reversed=True, axis=axis)
        f_i_1 = _shift(f_i, axis)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return self._hinv(np.sum((self._k(f_i) - self._k(f_i_1)) * self._g(mu), axis=axis))
    @property
    def dual(self):
        return ArchimedianSystemCoIntegral(self.measure, self._delta.dual, self._bot, self._bbot.dual)

class ArchimedianSystemCoIntegral(CoIntegral, ArchimedianSystem):
    def __init__(self, measure, delta, bot, bbot):
        super().__init__(measure)
        ArchimedianSystem.__init__(self, delta, bot, bbot, dual=True)
    @_udomain_
    def __call__(self, f, /, *, axis=0, saxis=None):
        atom, f, axis = self.measure.broadcast(f, axis=axis, saxis=saxis)
        I = np.argsort(f, axis=axis)
        atom, f_i = (np.take_along_axis(x, I, axis=axis) for x in (atom, f))
        mu = self.measure._accumulate_(atom, axis=axis)
        f_i_1 = _shift_reversed(f_i, axis, 1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return self._hinv(np.sum((self._k(f_i) - self._k(f_i_1)) * self._g(mu), axis=axis))
    @property
    def dual(self):
        return ArchimedianSystemIntegral(self.measure, self._delta.dual, self._bot, self._bbot.dual)

class ChoquetLike(ArchimedianSystemIntegral):
    def __init__(self, measure, delta, bot):
        super().__init__(measure, delta, bot, bot)
        if self._delta.g(1) == np.infty or self._bot.g(1) == np.infty:
            raise TypeError
    def _k(self, x):
        return self._delta.g(x) / self._delta.g(1)
    def _kinv(self, x):
        return self._delta.ginv(x * self._delta.g(1))
    @property
    def dual(self):
        return ChoquetLikeDual(self.measure, self._delta.dual, self._bot.dual)

class ArchimedianChoquet(ArchimedianSystemIntegral):
    def __init__(self, measure, delta):
        super().__init__(measure, delta, LukasiewiczTNorm().dual, delta)
    def _g(self, x):
        return x
    def _ginv(self, x):
        return x
    @property
    def dual(self):
        return ArchimedianChoquetDual(self.measure, self._delta.dual)

class ChoquetLikeDual(ArchimedianSystemCoIntegral):
    def __init__(self, measure, delta, bot):
        super().__init__(measure, delta, bot.dual, bot)
        if self._delta.g(0) == np.infty or self._bbot.g(0) == np.infty:
            raise TypeError
    def _k(self, x):
        return self._delta.g(x) / self._delta.g(0)
    def _kinv(self, x):
        return self._delta.ginv(x * self._delta.g(0))
    @property
    def dual(self):
        return ChoquetLike(self.measure, self._delta.dual, self._bot)

class ArchimedianChoquetDual(ArchimedianSystemCoIntegral):
    def __init__(self, measure, delta):
        super().__init__(measure, delta, LukasiewiczTNorm().dual, delta)
    def _g(self, x):
        return x
    def _ginv(self, x):
        return x
    @property
    def dual(self):
        return ArchimedianChoquet(self.measure, self._delta.dual)

_measure_dict_ = {
    'probability': ProbabilityMeasure,
    'possibility': PossibilityMeasure,
    'additive': AdditiveMeasure,
    'decomposable' : DecomposableMeasure
}
_integral_dict_ = {
    'sugeno': Sugeno,
    'choquet': Choquet,
    'sugeno_like': SugenoLike,
    'choquet_like': ChoquetLike,
    'archimedian_choquet': ArchimedianChoquet,
    'archimedian_system': ArchimedianSystemIntegral,
    'sugeno_dual': SugenoDual,
    'choquet_dual': ChoquetDual,
    'sugeno_like_dual': SugenoLikeDual,
    'choquet_like_dual': ChoquetLikeDual,
    'archimedian_choquet_dual': ArchimedianChoquetDual,
    'archimedian_system_dual': ArchimedianSystemCoIntegral
}

@_as_decorator(Restriction)
def as_restriction(name='product', *, default=None, **kwargs):
    match name:
        case 'product':
            return ProductRestriction(**kwargs)
        case 'minimum':
            return MinimumRestriction(**kwargs)
        case 'multiplicative':
            return MultiplicativeRestriction(**kwargs)
        case 'additive':
            return AdditiveRestriction(**kwargs)
        case 'exponential':
            return ExponentialRestriction(**kwargs)
        case None:
            return default
    raise TypeError

@_as_decorator(MetaMeasure)
def as_meta_measure(name='probability', **kwargs):
    if not isinstance(name, Measure):
        name = _measure_dict_[name]
    if 'tnorm' in kwargs:
        kwargs['tnorm'] = as_tnorm(kwargs['tnorm'])
    if 'restriction' in kwargs and not isinstance(kwargs['restriction'], Restriction):
        if isinstance(kwargs['restriction'], str):
            kwargs['restriction'] = {'name': kwargs['restriction']}
        if isinstance(kwargs['restriction'], dict):
            kwargs['restriction'] = kwargs['restriction'].copy()
            if (
                kwargs['restriction']['name'] in ('multiplicative', 'additive', 'exponential') 
                and not kwargs['restriction'].get('tnorm')
            ):
                try:
                    kwargs['restriction']['tnorm'] = kwargs['tnorm']
                except KeyError:
                    kwargs['restriction'] = {'name': 'product'}
            kwargs['restriction'] = as_restriction(**kwargs['restriction'])
    return MetaMeasure(name, **kwargs)

@_as_decorator(MetaIntegral)
def as_meta_integral(name='choquet', measure=(('name','probability'),), *args, dual=False):
    if not isinstance(measure, MetaMeasure):
        if not isinstance(measure, dict):
            measure = dict(measure)
        measure = as_meta_measure(**measure)
    if not isinstance(name, Integral):
        name = _integral_dict_[name]
    if name is ChoquetLike or name is ChoquetLikeDual:
        args = list(args)
        if len(args) != 2:
            raise ValueError
        if args[1] is None:
            args[1] = measure._kwargs.get('tnorm', 'lukasiewicz')
            if name is ChoquetLike and isinstance(args[1], TNorm):
                args[1] = args[1].dual
    return MetaIntegral(name, measure, *args, dual=dual)
    
