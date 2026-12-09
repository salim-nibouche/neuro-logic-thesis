
import tensorflow as tf, types, inspect

from .util import partial, switch_case
from .abstract import LogicalTensor

class GenericLogicalTensor(LogicalTensor):
    method: tf.Tensor
    def decode(self, method):
        raise NotImplementedError
    @classmethod
    def _process_generic_args(cls, method, /, *args, **kwargs):
        raise NotImplementedError
    def __init__(self, /, method, *args, **kwargs):
        cls = type(self)
        if not tf.is_tensor(method):
            method = tf.convert_to_tensor(method)
        if method.dtype != 'string':
            raise TypeError
        self.method = switch_case(
            method, {m: partial(tf.constant, a) for m, a in cls._alias.items()}, 
            default=partial(tf.identity, method)
        )
        args, kwargs = cls._process_generic_args(self.method, *args, **kwargs)
        super().__raw_init__(*args, **kwargs)

class _GenericAttribute:
    def __init__(attr, name):
        attr.name = name
        attr.__name__ = name
    @tf.function(reduce_retracing=True)
    def __call__(attr, self, *args, **kwargs):
        reg = type(self)._register
        config = self._generic_method[attr.name]
        if config is ...:
            config = dict()
        if not isinstance(config, dict):
            raise TypeError
        if not(set(config) <= {'type', 'case', 'default', 'decode'}):
            raise ValueError
        method_type = config.get('type', 'method')
        if method_type not in ('method', 'property'):
            raise ValueError
        if method_type == 'property' and (args or kwargs):
            raise TypeError
        decode = bool(config.get('decode', True))
        case = config.get('case')
        if case is None:
            case = list(reg)
        def _encoded(method, self, *args, **kwargs):
            cls = reg[method]
            fun = getattr(cls, attr.__name__)
            if isinstance(inspect.getattr_static(cls, attr.__name__), (staticmethod, classmethod)):
                return fun(*args, **kwargs)
            else:
                if decode:
                    self = self.decode(method)
                    if not isinstance(self, cls):
                        raise RuntimeError
                return fun(self, *args, **kwargs)
        case = {m: partial(_encoded, m, self, *args, **kwargs) for m in case}
        default = config.get('default')
        if default == 'super':
            if method_type == 'property':
                def _default(self):
                    return getattr(self, attr.name)
            else:
                def _default(self, *args, **kwargs):
                    return getattr(self, attr.name)(*args, **kwargs)
            default = partial(_default, super(type(self), self), *args, **kwargs)
        return switch_case(self.method, case, default=default)
    def __get__(attr, self, cls=None):
        if self is None:
            return attr
        _method_reg = cls._generic_method
        if attr.name not in _method_reg:
            raise AttributeError
        if _method_reg[attr.name] is not ... and _method_reg[attr.name].get('type', 'method') == 'property':
            return attr(self)
        return types.MethodType(attr, self)
    __signature__ = inspect.Signature(parameters=list(inspect.signature(__call__).parameters.values())[1:])

class GenericLogicalType(type(LogicalTensor)):
    def __new__(meta, name, bases, attrs):
        if any(isinstance(base, meta) for base in bases):
            raise NotImplementedError
        attrs = dict(attrs)
        attrs['_generic_method'] = _generic_method = attrs.pop('_generic_method', {})
        if isinstance(_generic_method, staticmethod):
            _generic_method = _generic_method.__wrapped__
        else:
            attrs['_generic_method'] = staticmethod(_generic_method)
        if not isinstance(_generic_method, dict):
            raise TypeError
        if '_register' not in attrs:
            raise TypeError
        attrs['_register'] = _register = attrs.pop('_register')
        if isinstance(_register, staticmethod):
            _register = _register.__wrapped__
        else:
            attrs['_register'] = staticmethod(_register)
        if not isinstance(_register, dict):
            raise TypeError
        if not all(
            isinstance(key, str) and isinstance(c, type) 
            for key, c in _register.items()
        ):
            raise ValueError
        attrs['_alias'] = _alias = attrs.pop('_alias', {})
        if isinstance(_alias, staticmethod):
            _alias = _alias.__wrapped__
        else:
            attrs['_alias'] = staticmethod(_alias)
        if not isinstance(_alias, dict):
            raise TypeError
        if len(set(_alias) & set(_register)) or not all(
            isinstance(key, str) and isinstance(a, str) and a in _register
            for key, a in _alias.items()
        ):
            raise ValueError
        attrs = {
            attr: _GenericAttribute(attr)
            for attr in _generic_method
        } | attrs
        if not any(issubclass(_, GenericLogicalTensor) for _ in bases):
            bases = (GenericLogicalTensor, *bases)
        return super().__new__(meta, name, bases, attrs)

