
class LocalSignature(ProxySignature):
    @classmethod
    def _autorized(cls, attr):
        return attr not in _LOCAL_ATTR_ and attr.isidentifier()
    @classmethod
    def _verify(cls, item):
        assert isinstance(item, type) and not issubclass(item, LocalMeta.BaseLocal)

_LOCAL_ATTR_={
    # '__localspace__', '__localargs__', '__localkwargs__', '__baseclass__', '__local__', 
    # '__localattr__', '__localmthd__', '__unique_base__',
    '__localspace__', '__localargs__', '__localkwargs__', '__localclass__', '__local__', 
    '__localattr__', '__localmthd__', '__uniquelocalbase__',
    '__class__', '__dict__', '__dir__', '__module__', '__name__', '__slots__',
    '__qualname__', '__doc__', '__annotations__', '__weakref__', 
    '__new__', '__init__', '__del__', '__init_subclass__', '__set_name__', 
    '__subclasscheck__ ', '__subclasshook__', '__instancecheck__',
    '__base__', '__bases__', '__subclasses__', '__abstractmethods__', '__globals__',
    '__prepare__', '__text_signature__', '__signature__', '__flags__', 
    '__basicsize__', '__itemsize__', '__sizeof__', '__dictoffset__', '__weakrefoffset__',
    '__reduce__', '__reduce_ex__', '__getnewargs__', '__getnewargs_ex__', '__setstate__', '__getstate__',
    '__getattribute__', '__getattr__', '__setattr__', '__delattr__', '__repr__', '__str__',
    '__mro__', 'mro'
}
class LocalScope:
    def __init__(self, *bases):
        locals = inspect.currentframe().f_back.f_locals
        self.locals = locals
        self.bases = bases
    def __enter__(self):
        self.locals['__localbases__'] = self.bases
        self.locals.setdefault('__localscope__', {})
        self.frozen = dict(self.locals)
        self.locals.clear()
    def __exit__(self, type, value, traceback):
        self.frozen['__localscope__'].update(self.locals)
        self.locals.clear()
        self.locals.update(self.frozen)

class LocalMeta(type):
    @classmethod
    def _localbases(meta, bases, localbases):
        for localbase in localbases:
            if localbase == ...:
                for base in bases:
                    yield base.__localclass__
            else:
                yield localbase
    def __new__(meta, name, bases, dic):
        dic = dict(dic)
        localscope = dic.pop('__localscope__', {})
        if '__localclass__' in dic:
            assert '__localbases__' not in dic and not localscope
            localbases = (dic.pop('__localclass__'),)
        else:
            localbases = tuple(meta._localbases(bases, dic.pop('__localbases__', ())))
        if '__qualname__' in dic:
            for item in localscope.values():
                if getattr(item, '__qualname__', '').startswith(dic['__qualname__']+'.'):
                    item.__qualname__ = dic['__qualname__'] + '.__localclass__.' + item.__name__
        if len(localbases) == 1 and not localscope:
            cls, = localbases
            dic['__uniquelocalbase__'] = True
        else:
            localscope.update({
                '__module__': dic.get('__module__'),
                '__qualname__': dic.get('__qualname__', name) + '.__localclass__'
            })
            cls = type.__new__(type, '__localclass__', localbases, localscope)
            dic['__uniquelocalbase__'] = False
        sgn = LocalSignature.inspect(cls)
        for base in bases:
            try:
                attr = base.__localattr__
            except AttributeError:
                continue
            break
        else:
            attr = ()
        for base in bases:
            try:
                mthd = base.__localmthd__
            except AttributeError:
                continue
            break
        else:
            mthd = ()
        attr += tuple(sgn.attr)
        mthd += tuple(sgn.mthd)
        dic.update((a, meta.LocalAttrWrap(a, sgn.wrps.get(a))) for a in attr if a not in dic)
        dic.update((m, meta.LocalMethodWrap(m, sgn.wrps.get(m,()))) for m in mthd if m not in dic)
        dic['__localclass__'] = cls
        return type.__new__(meta, name, bases if bases else (meta.BaseLocal,), dic)
    class LocalAttr:
        def __get__(attr, self, cls):
            if self is None:
                return attr
            try:
                return self.__localspace__.value
            except AttributeError:
                self.__localspace__.value = local_self = self.__baseclass__(*self.__localargs__, **self.__localkwargs__)
                return local_self
    class LocalMethodWrap:
        def __init__(mthd, name, wrps):
            mthd._name = name
            for info, value in wrps:
                if info in _WRPS_ASSIGN_:
                    setattr(mthd, info, value)
                elif info in _WRPS_UPDATE_:
                    getattr(mthd, info).update(value)
        def __call__(mthd, self, *args, **kwargs):
            if isinstance(self, LocalMeta.BaseLocal):
                self = self.__local__
            elif issubclass(self, LocalMeta.BaseLocal):
                self = self.__baseclass__
            return getattr(self, mthd._name)(*args, **kwargs)
        def __get__(mthd, self, cls):
            return types.MethodType(mthd, (cls if self is None else self))
    class LocalAttrWrap:
        def __init__(attr, name, wrps):
            attr.__doc__ = wrps
            attr.__name__ = name
        def __get__(attr, self, cls):
            if self is None:
                return getattr(cls.__baseclass__, attr.__name__)
            return getattr(self.__local__, attr.__name__)
        def __set__(attr, self, value):
            setattr(self.__local__, attr.__name__, value)
        def __delete__(attr, self):
            delattr(self.__local__, attr.__name__)
    class BaseLocal:
        def __init__(self, *args, **kwargs):
            self.__localargs__ = args
            self.__localkwargs__ = kwargs
            self.__localspace__ = threading.local()
        @classmethod
        def __reduce_func__(cls, args, kwargs):
            self = cls.__new__(cls)
            self.__init__(*args, **kwargs)
            return self
        def __reduce_ex__(self, protocol):
            return (type(self).__reduce_func__, (self.__localargs__, self.__localkwargs__))
        def __repr__(self):
            return 'Local(%s)'%repr(self.__local__)
        def __str__(self):
            return 'Local(%s)'%str(self.__local__)
    BaseLocal.__local__ = LocalAttr()

class LocalDictionary(metaclass=LocalMeta):
    __localclass__=dict
class LocalWeakValueDictionary(metaclass=LocalMeta):
    __localclass__=WeakValueDictionary
