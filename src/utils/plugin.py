
import sys, importlib, threading, re, builtins, warnings, logging
from logging import getLogger
from collections import defaultdict
from functools import partial

from ._small_functions_ import iterable, Event, none
from .idmanager import RegexRegister
from ._multiprocessing_.util import register_after_spawn, ForkAwareRLock

class NameRegister(dict):
    _PROCESS_PATTERN_ = re.compile(r'(?<!\))\*\??')
    def __init__(self):
        super().__init__()
        self._regex_register = RegexRegister()
        self._convert = {}
    def _get_state(self):
        return (list(self.items()), [self._convert[id] for id in self._regex_register._regex])
    def _from_state(self, state):
        items, regex_order = state
        self.clear()
        self._regex_register = RegexRegister()
        self._convert = {}
        dict.update(self, items)
        for regex in regex_order:
            id = self._regex_register.register(self._process(regex))
            self._convert[id], self._convert[regex] = regex, id
    @classmethod
    def _reconstruct(cls, items, regex_order):
        if items:
            _init()
            _REGISTER_._from_state((items, regex_order))
        return _REGISTER_
    def __reduce_ex__(self, protocol):
        return self.__class__._reconstruct, (list(self.items()), [self._convert[id] for id in self._regex_register._regex])
    def _process(self, regex):
        return "^" + self._PROCESS_PATTERN_.sub('.*?', regex.replace('.', r'\.')) + "$"
    def ismoduleidentifier(self, item):
        return isinstance(item, str) and all(name.isidentifier() for name in item.split('.'))
    def __setitem__(self, item, value):
        if not self.ismoduleidentifier(item):
            id = self._regex_register.register(self._process(item))
            pattern = self._regex_register._regex[id]
            self._convert[id], self._convert[item] = item, id
            for name in list(self):
                if self.ismoduleidentifier(name) and pattern.match(name):
                    super().__getitem__(name).update(value)
        self.setdefault(item, {}).update(value)
    def _setdefault(self, item, value):
        for id, pattern in list(self._regex_register._regex.items()):
            if pattern.match(item):
                value.update(super().__getitem__(self._convert[id]))
        super().__setitem__(item, value)
        return value
    def setdefault(self, item, value):
        if not self.ismoduleidentifier(item):
            return super().setdefault(item, value)
        if super().__contains__(item):
            return super().__getitem__(item)
        return self._setdefault(item, value)
    def __contains__(self, item):
        if not self.ismoduleidentifier(item):
            raise ValueError
        return super().__contains__(item) or self._regex_register.match(item)
    def __getitem__(self, item):
        try:
            return super().__getitem__(item)
        except KeyError:
            if self.ismoduleidentifier(item) and self._regex_register.match(item):
                return self._setdefault(item, {})
            else:
                raise KeyError
    def __delitem__(self, item):
        if super().__contains__(item):
            super().__delitem__(item)
        if not self.ismoduleidentifier(item):
            if item in self._regex_register._dict:
                id = self._convert[item]
                pattern = self._regex_register._regex[id]
                del self._regex_register[id], self._convert[id], self._convert[item]
            else:
                pattern = re.compile(self._process(item))
            for name in list(self):
                if self.ismoduleidentifier(name) and pattern.match(name):
                    super().__delitem__(name)

_LOCK_=ForkAwareRLock()
_INITIALIZED_=Event()
_REGISTER_=NameRegister()
_SOURCE_={}
_IMPORTS_={}
_CODE_={}
_MODULE_ATTRIBUTES_ = [
    '__builtins__', '__cached__', '__doc__', '__file__', '__path__',
    '__loader__', '__name__', '__package__', '__spec__'
]
logger = getLogger('plugin')

handler = logging.StreamHandler(sys.stderr)
handler.setLevel(logging.DEBUG)
formatter = logging.Formatter('%(levelname)s: %(message)s')
handler.setFormatter(formatter)
logger.addHandler(handler)

def register(*args, **kwargs):
    assert __name__ not in args
    if not _INITIALIZED_:
        _init()
    for name in args:
        if (
            _REGISTER_.ismoduleidentifier(name) and name in sys.modules and name != '__main__' 
        and (name not in _REGISTER_ or _REGISTER_[name] != kwargs)
        ):
            warnings.warn('registering module `%s` with `%r` : module has already been imported' % (name, kwargs))
        _REGISTER_[name] = kwargs
        _SOURCE_.pop(name, None)
        _CODE_.pop(name, None)

def clear(*args):
    raise NotImplementedError
    for name in args:
        del _REGISTER_[name]
        _SOURCE_.pop(name, None)
        _CODE_.pop(name, None)

def _process_source_(source, **kwargs):
    imports = ''
    if kwargs.get('logging') is not None or kwargs.get('mode') is not None:
        from .debug import _PLUGIN_IMPORTS_, _PLUGIN_PATTERN_, _PLUGIN_REPL_
        kwargs.setdefault('verbose', False)
        source = _PLUGIN_PATTERN_.sub(partial(_PLUGIN_REPL_, **kwargs), source)
        imports += '\n' + _PLUGIN_IMPORTS_.format(**kwargs) + '\n'
    return source, imports

def _load(name, pkg):
    spec = importlib.util.find_spec(name, pkg)
    if spec.loader is None:
        if name in sys.modules:
            return sys.modules[name]
        sys.modules[name] = module = importlib.util.module_from_spec(spec)
        return module
    source = spec.loader.get_source(name)
    source, imports = _process_source_(source, **_REGISTER_[name])
    if name in sys.modules:
        module = sys.modules[name]
        module.__dict__.clear()
        module.__dict__.update(importlib.util.module_from_spec(spec).__dict__)
    else:
        module = importlib.util.module_from_spec(spec)
    code = compile(source, module.__spec__.origin, 'exec')
    exec(imports, module.__dict__)
    exec(code, module.__dict__)
    sys.modules[name] = module
    _SOURCE_[name] = source
    _IMPORTS_[name] = imports
    _CODE_[name] = code
    return module

__original_import__= builtins.__import__
_GRAPH_ = defaultdict(set)
import json
def __plugin_import__(name, globals=None, locals=None, fromlist=(), level=0, cache=None):
    if cache:
        absolute_name, pkg, pkg_names, sub_names = cache
    else:
        if level:
            pkg = globals.get('__package__', '')
            if not pkg or pkg.count('.') < level - 1:
                raise ImportError('attempted relative import with no known parent package')
            pkg = pkg.rsplit('.', level-1)[0]
            absolute_name = pkg + '.' + name if name else pkg
            pkg = absolute_name.rsplit('.', 1)[0]
        else:
            pkg = name.rsplit('.', 1)[0] if name.count('.') else ''
            absolute_name = name
        pkg_names = absolute_name.split('.')
        pkg_names = ['.'.join(pkg_names[:i+1]) for i in range(len(pkg_names))]
        sub_names = [
            absolute_name + '.' + item for item in (fromlist if iterable(fromlist) else ())
            if isinstance(item, str) and item.isidentifier()
        ]
        cache = absolute_name, pkg, pkg_names, sub_names
    if not(
            all(item.isidentifier() for item in absolute_name.split('.'))
        and any(item in _REGISTER_ for item in pkg_names + sub_names)
        ):
        return __original_import__(name, globals, locals, fromlist, level)
    name = absolute_name
    root_pkg = name.split('.', 1)[0]
    if fromlist:
        if name not in sys.modules:
             __plugin_import__(name, globals, locals, cache=(name, pkg, pkg_names, []))
        module = sys.modules[name]
        try:
            iter(fromlist)
        except:
            return module
        for item in fromlist:
            if isinstance(item, str) and item.isidentifier() and not hasattr(module, item):
                subname = name + '.' + item
                subcache = (subname, name, pkg_names + [subname], [])
                __plugin_import__(subname, globals, locals, cache=subcache)
                assert getattr(module, item) is sys.modules[subname]
        return module
    if name in sys.modules:
        return sys.modules[root_pkg]
    if pkg:
        if pkg not in sys.modules:
            suppkg = pkg.rsplit('.', 1)[0] if pkg.count('.') else ''
            __plugin_import__(pkg, globals, locals, cache=(pkg, suppkg, pkg_names[:-1], []))
        package = sys.modules[pkg]
    with _LOCK_:
        if name in sys.modules:
            return sys.modules[root_pkg]
        logger.info(' importing module `%s` with %s' % (name, repr(_REGISTER_[name])))
        module = _load(name, pkg)
        if pkg:
            setattr(package, name.rsplit('.', 1)[-1], module)
    return sys.modules[root_pkg]

def reload(*args, **kwargs):
    if '__main__' not in args:
        args = ['__main__', *args]
    import os
    from inspect import currentframe, getframeinfo
    frame = currentframe()
    while frame.f_globals['__name__'] != '__main__':
        frame = frame.f_back
    assert frame.f_globals is frame.f_locals
    
    main_module = sys.modules['__main__']
    main_path = os.path.normpath(main_module.__file__)
    __dict__ = main_module.__dict__
    for path in sys.path:
        path = os.path.normpath(path) + os.sep
        if main_path.startswith(path):
            break
    else:
        raise RuntimeError('could not find module `%s`' % main_path)
    name = main_path[len(path):].split(os.sep)
    assert name[-1][-3:] == '.py'
    name[-1] = name[-1][:-3]
    name = '.'.join(name)
    pkg = name.rsplit('.', 1)[0] if name.count('.') else ''
    
    python_path = os.path.normpath(os.path.dirname(os.path.dirname(importlib.__file__))) + os.sep
    for key, module in list(sys.modules.items()):
        try:
            path = module.__file__
        except AttributeError:
            continue
        if path and key != '__main__' and not os.path.normpath(path).startswith(python_path):
            del sys.modules[key]
    
    spec = importlib.util.find_spec(__name__, __package__)
    source = spec.loader.get_source(__name__)
    module = importlib.util.module_from_spec(spec)
    exec(source, module.__dict__)
    sys.modules[__name__] = module
    __dict__ = module.__dict__
    __dict__['register'](*args, **kwargs)
    
    __dict__['logger'].info(' reloading script %s with %r' % (main_path, kwargs))
    
    spec = __dict__['importlib'].util.find_spec(name, pkg)
    source = spec.loader.get_source(name)
    source, imports = __dict__['_process_source_'](source, **__dict__['_REGISTER_']['__main__'])
    __dict_init__ = {
        key: main_module.__dict__[key] for key in __dict__['_MODULE_ATTRIBUTES_'] 
        if key in main_module.__dict__
    }
    exec(imports, __dict_init__)
    main_module.__dict__.clear()
    main_module.__dict__.update(__dict_init__)
    exec('\n'.join(source.split('\n')[:frame.f_lineno-1]), main_module.__dict__)

def _init():
    with _LOCK_:
        if not _INITIALIZED_:
            _INITIALIZED_.set()
            builtins.__import__ = __plugin_import__
            from logging import DEBUG
            logger.setLevel(DEBUG)
            register_after_spawn(_REGISTER_, none)
