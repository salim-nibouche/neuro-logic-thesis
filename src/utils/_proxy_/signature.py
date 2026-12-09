
from .proxyclass import BaseProxy, Temp

_WRPS_ASSIGN_=('__module__', '__name__', '__qualname__', '__doc__', '__annotations__')
_WRPS_UPDATE_=()#('__dict__',)
_ALLOWED_MAGIC_={
    '__abs__', '__add__', '__aenter__', '__aexit__', '__aiter__',
    '__alloc__', '__and__', '__anext__', '__array__',
    '__array_interface__', '__array_priority__',
    '__array_struct__', '__array_wrap__', '__await__', '__bool__',
    '__bytes__', '__call__', '__ceil__', '__class_getitem__',
    '__closure__', '__cmp__', '__code__', '__coerce__', '__complex__',
    '__contains__', '__copy__', '__deepcopy__', '__defaults__',
    '__delete__', '__delitem__', '__delslice__', '__div__', '__divmod__',
    '__enter__', '__eq__', '__exit__', '__float__', '__floor__',
    '__floordiv__', '__format__', '__fspath__', '__func__', '__ge__',
    '__get__', '__getformat__', '__getitem__', '__getslice__', '__gt__',
    '__hash__', '__hex__', '__iadd__', '__iand__', '__idiv__',
    '__ifloordiv__', '__ilshift__', '__imatmul__', '__imod__',
    '__imul__', '__index__', '__int__', '__invert__',
    '__ior__', '__ipow__', '__irshift__', '__isabstractmethod__',
    '__isub__', '__iter__', '__itruediv__', '__ixor__', '__kwdefaults__',
    '__le__', '__len__', '__length_hint__', '__long__', '__lshift__',
    '__lt__', '__matmul__', '__missing__', '__mod__',
    '__mul__', '__ne__', '__neg__', '__next__', '__nonzero__', '__oct__',
    '__or__', '__pos__', '__pow__', '__radd__', '__rand__', '__rcmp__',
    '__rdiv__', '__rdivmod__', '__reversed__', '__rfloordiv__',
    '__rlshift__', '__rmatmul__', '__rmod__', '__rmul__', '__ror__',
    '__round__', '__rpow__', '__rrshift__', '__rshift__', '__rsub__',
    '__rtruediv__', '__rxor__', '__set__',
    '__set_format__', '__setitem__', '__setslice__', '__str__',
    '__sub__', '__truediv__',
}

class ProxySignature:
    def __init__(self, id, attr=(), mthd=(), wrps=()):
        assert isinstance(id, (type, str))
        self.id, self.attr, self.mthd, self.wrps = id, dict(attr), dict(mthd), dict(wrps)
    @classmethod
    def _inspect_dir(cls, item):
        return filter(cls._autorized, dir(item))
    @classmethod
    def _autorized(cls, attr):
        return attr.isidentifier() and (attr[:1] != '_' or attr in _ALLOWED_MAGIC_)
    @classmethod
    def _verify(cls, item):
        assert isinstance(item, type), repr(item)
    @classmethod
    def inspect(cls, item):
        cls._verify(item)
        attr, mthd, wrps = {}, {}, {}
        for name in cls._inspect_dir(item):
            try:
                obj = getattr(item, name)
            except AttributeError:
                continue
            if callable(obj):
                mthd[name] = True
                wrps[name] = tuple(
                    (info, getattr(obj, info))
                    for info in _WRPS_ASSIGN_
                    if hasattr(obj, info)
                ) + tuple(
                    (info, dict(getattr(obj, info)))
                    for info in _WRPS_UPDATE_
                    if hasattr(obj, info)
                )
            elif isinstance(obj, property):
                info = (
                    obj.fget is not None, obj.fset is not None, 
                    obj.fdel is not None, obj.__doc__
                )
                attr[name], wrps[name] = info[:3], info[3]
            else:
                info = (
                    hasattr(obj, '__get__'), hasattr(obj, '__set__'), 
                    hasattr(obj, '__delete__'), getattr(obj, '__doc__', None)
                )
                if not any(info[:3]):
                    info = True, True, True, None
                attr[name], wrps[name] = info[:3], info[3]
        return cls(item, attr=attr, mthd=mthd, wrps=wrps)
    def __contains__(self, name):
        return name in self.attr or name in self.mthd
    def __iter__(self):
        yield from self.attr
        yield from self.mthd
    def __hash__(self):
        return hash(self.id)
    def __eq__(self, other):
        return self.__class__ == other.__class__ and all(getattr(self, attr) == getattr(other, attr) for attr in ('id', 'attr', 'mthd'))
    def __repr__(self):
        return "%s(%s)" % (self.__class__.__name__, repr(self.id))
    @property
    def cls_attr(self):
        if isinstance(self.id, type) and self.id is not Temp:
            return filter(self.id.__dict__.__contains__, self.attr)
        else:
            return iter(self.attr)
    @property
    def cls_mthd(self):
        if isinstance(self.id, type) and self.id is not Temp:
            return filter(self.id.__dict__.__contains__, self.mthd)
        else:
            return iter(self.mthd)
