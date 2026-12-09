#!/usr/bin/env conda run -n base python3
# -*- coding: utf-8 -*-

import re, sys, logging

from time import perf_counter, monotonic
from collections import deque, defaultdict, OrderedDict
from textwrap import wrap, shorten
from types import SimpleNamespace
from functools import wraps

from ._small_functions_ import Event
from .timer import BaseTimer, LocalTimer, GlobalTimer, ProcessTimer
from ._multiprocessing_.util import register_at_start
from os import getpid

class BaseLogTimer(BaseTimer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._message = self._new_deque(str)
    def begin(self, message=''):
        self._append_deque(self._message, message)
        self._append_deque(self._t, perf_counter())
    def end(self):
        return perf_counter() - self._pop_deque(self._t), self._pop_deque(self._message)
    def checkpoint(self, message=''):
        t = perf_counter() - self._peek_deque(self._t)
        old_message = self._peek_deque(self._message)
        self._assign_deque(self._message, message)
        self._assign_deque(self._t, perf_counter())
        return t, old_message
    def current():
        return perf_counter() - self._peek_deque(self._t), self._peek_deque(self._message)

class BaseLogger(BaseLogTimer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._modified = self._new_deque(Event)
        if self._recursive:
            self._bias = []
    def begin(self, message):
        t0 = perf_counter()
        self._append_deque(self._message, message)
        if _VERBOSE_ and self._verbose_compatible():
            modified = Event()
            self._append_deque(self._modified, modified)
            _STDOUT_.acquire(self._ajust_message(message, self._len_deque(self._message)-1), modified)
        if message not in _LOG_FORMAT_:
            _LOG_FORMAT_[message] = self._ajust_message_split(message, self._len_deque(self._message)-1)
        if self._recursive():
            append = self._bias.append
            append(perf_counter()-t0)
        self._append_deque(self._t, perf_counter())
    def end(self):
        t0 = perf_counter()
        t = t0 - self._pop_deque(self._t)
        if _VERBOSE_ and self._verbose_compatible():
            itemize_endline = self._final_item_indent(self._len_deque(self._message))
            format_time = self._format_time_(t) + '\n'
            _STDOUT_.release(format_time, itemize_endline + format_time, self._pop_deque(self._modified))
        message = self._pop_deque(self._message)
        _LOG_[message].append(t)
        if self._recursive():
            t = self._bias.pop() - t0
            t += perf_counter()
            self._t = [x + t for x in self._t]
    def checkpoint(self, message):
        self.end()
        self.begin(message)
    def _indent_generator(self, indent):
        yield _ITEM_INDENT_ * indent
        indent = _PARAGRAPH_INDENT_ * indent
        while True:
            yield indent
    def _final_item_indent(self, indent):
        itemize_endline = ' ' * (_LINE_WIDTH_ - len(_FINAL_ITEM_INDENT_) * indent)
        return _FINAL_ITEM_INDENT_* indent + itemize_endline + _FINAL_ITEM_INDENT_* indent
    def _ajust_message_split(self, message, indent):
        line_with = _LINE_WIDTH_ - len(_PARAGRAPH_INDENT_) * indent
        indents = self._indent_generator(indent)
        lines = (
            indent + line.ljust(line_with) 
            for indent, line in zip(indents, wrap(message, line_with))
        )
        return '\n'.join(lines), indent+1
    def _ajust_message(self, message, indent):
        return self._ajust_message_split(message, indent)[0] + _ITEM_INDENT_ * (indent+1)
    def _format_time_(self, dt, precision=2, depth=0):
        scales = iter(_TIME_SCALES_)
        for unit, scale in scales:
            if dt >= scale:
                break
        result = "%.*f %s" % (precision, dt / scale, unit)
        if precision:
            return result
        for _ in range(depth):
            try:
                dt %= scale
                unit, scale = next(scales)
                result += " %.*f %s" % (precision, dt / scale, unit)
            except:
                break
        return result
    def _format_log_(self, message, mean, std, size):
        return (
            message
        +   self._format_time_(mean).rjust(10) 
        +   '    ±' 
        +   self._format_time_(std).rjust(10)
        +   ('    (x %d)' % size).ljust(10)
        )
    def _log_line_generator_(self, compact):
        import numpy as np
        for key, (message, indent) in _LOG_FORMAT_.items():
            if compact:
                message = shorten(message, _LINE_WIDTH_).ljust(_LINE_WIDTH_)
            message += ('.' * indent).ljust(5)
            t = _LOG_[key]
            if t:
                yield self._format_log_(message, np.mean(t), np.std(t), len(t))
            else:
                yield self._format_log_(message, np.nan, np.nan, len(t))
    def summary(self, compact=True):
        return '\n'.join(self._log_line_generator_(compact))
    def show(self):
        print(self.summary(), flush=True)
    def clear(self):
        _LOG_.clear()
        _LOG_FORMAT_.clear()

class LocalLogTimer(BaseLogTimer, LocalTimer):
    pass

class GlobalLogTimer(BaseLogTimer, GlobalTimer):
    pass

class ProcessLogTimer(BaseLogTimer, ProcessTimer):
    pass

class LocalLogger(BaseLogger, LocalLogTimer):
    pass

class GlobalLogger(BaseLogger, GlobalLogTimer):
    pass

class ProcessLogger(BaseLogger, ProcessLogTimer):
    pass

class Context:
    def __init__(self, ctx):
        from .timer import _context_register
        self._name = ctx
        if ctx in ('local',):
            self.timer = _context_register.local.timer
            self.logtimer = LocalLogTimer()
            self.logger = LocalLogger()
        elif ctx in ('global',):
            self.timer = getattr(_context_register, 'global').timer
            self.logtimer = GlobalLogTimer()
            self.logger = GlobalLogger()
        elif ctx in ('process', 'spawn', 'fork', 'forkserver'):
            self.timer = getattr(_context_register, ctx).timer
            if ctx == 'process':
                ctx = None
            self.logtimer = ProcessLogTimer(ctx=ctx)
            self.logger = ProcessLogger(ctx=ctx)
        else:
            raise
class ContextRegister:
    def __getattribute__(self, attr):
        if attr in ('local', 'global', 'process', 'spawn', 'fork', 'forkserver'):
            try:
                return _context_register_dict_[attr]
            except KeyError:
                pass
            try:
                _context_register_dict_[attr] = ctx = Context(attr)
                return ctx
            except:
                raise AttributeError(attr)
        else:
            return object.__getattribute__(self, attr)
_context_register_dict_ = {}
_context_register = ContextRegister()

def get_context(ctx):
    return getattr(_context_register, ctx)

def get_item(ctx, name):
    return getattr(getattr(_context_register, ctx), name)

class StdoutWrap:
    def __init__(self):
        import sys, threading
        self.sys = sys
        self.lock = threading.Lock()
    def _unlocked_write(self, s):
        try:
            self.modified.set()
            s = '\n' + s
        except AttributeError:
            pass
        try:
            self.stdout.write(s)
        except AttributeError:
            self.sys.stdout.write(s)
    def acquire(self, s, modified):
        with self.lock:
            if not hasattr(self, 'stdout'):
                self.stdout = self.sys.stdout
                self.sys.stdout = self
            self._unlocked_write(s)
            self.modified = modified
    def release(self, s1, s2, modified):
        with self.lock:
            if modified:
                self._unlocked_write(s2)
            else:
                self.stdout.write(s1)
                del self.modified
                self.sys.stdout = self.stdout
                del self.stdout
    def write(self, s):
        if not s:
            return
        if not hasattr(self, 'stdout'):
            self.sys.stdout.write(s)
            return
        with self.lock:
            self._unlocked_write(s)
            del self.modified
            self.sys.stdout = self.stdout
            del self.stdout
    def flush(self):
        if hasattr(self, 'stdout'):
            with self.lock:
                self.stdout.flush()
        else:
            self.sys.stdout.flush()

class Debug:
    def __init__(self, verbose=True):
        self._verbose = bool(verbose)
        self._active = False
        self._pid = getpid()
    @property
    def indent(self):
        return Debug(self)
    def __bool__(self):
        return self._verbose
    def __int__(self):
        return int(self._verbose)
    def __reduce_ex__(self, protocol):
        return bool, (self._verbose,)
    def __le__(self, other):
        return self._verbose.__le__(other)
    def __ge__(self, other):
        return self._verbose.__ge__(other)
    def __eq__(self, other):
        return self._verbose.__eq__(other)
    def __lt__(self, other):
        return self._verbose.__lt__(other)
    def __gt__(self, other):
        return self._verbose.__gt__(other)
    def __ne__(self, other):
        return self._verbose.__ne__(other)
    def __hash__(self):
        return hash(self._verbose)
    def __call__(self, message):
        if self._verbose:
            if not self._active:
                self._active = True
                logger_begin(message)
            else:
                logger_end()
                logger_begin(message)
    def print(self, *args, **kwargs):
        if self._verbose:
            print(*args, **kwargs)
    def debug(self, *args, **kwargs):
        if self._verbose:
            _LOGGER_.debug(*args, **kwargs)
    def info(self, *args, **kwargs):
        if self._verbose:
            _LOGGER_.info(*args, **kwargs)
    def warning(self, *args, **kwargs):
        if self._verbose:
            _LOGGER_.warning(*args, **kwargs)
    def error(self, *args, **kwargs):
        if self._verbose:
            _LOGGER_.error(*args, **kwargs)
    def critical(self, *args, **kwargs):
        if self._verbose:
            _LOGGER_.critical(*args, **kwargs)
    def log(self, *args, **kwargs):
        if self._verbose:
            _LOGGER_.log(*args, **kwargs)
    def exception(self, *args, **kwargs):
        if self._verbose:
            _LOGGER_.exception(*args, **kwargs)
    def setLevel(self, level):
        _LOGGER_.setLevel(level)
    def close(self):
        if self._active and self._pid == getpid():
            self._active = False
            logger_end()
    def __enter__(self):
        return self
    def __exit__ (self, type, value, tb):
        self.close()
    def __del__(self):
        self.close()

def verbose_wrap(*args, key='verbose', attribute=None):
    if isinstance(key, str):
        if not attribute:
            def preprocess(args, kwargs):
                verbose = kwargs.pop(key, 0)
                if not isinstance(verbose, Debug):
                    verbose = Debug(verbose)
                kwargs[key] = verbose
                return args, verbose
        else:
            def preprocess(args, kwargs):
                verbose = getattr(kwargs[key], attribute, 0)
                if not isinstance(verbose, Debug):
                    verbose = Debug(verbose)
                kwargs[attribute] = verbose
                return args, verbose
    elif isinstance(key, int) and key >= 0:
        if not attribute:
            def preprocess(args, kwargs):
                verbose = args[key]
                if not isinstance(verbose, Debug):
                    verbose = Debug(verbose)
                args = list(args)
                args[key] = verbose
                return args, verbose
        else:
            def preprocess(args, kwargs):
                verbose = getattr(args[key], attribute, 0)
                if not isinstance(verbose, Debug):
                    verbose = Debug(verbose)
                kwargs[attribute] = verbose
                return args, verbose
    else:
        raise KeyError
    def wrapper(f):
        @wraps(f)
        def f_(*args, **kwargs):
            args, verbose = preprocess(args, kwargs)
            try:
                return f(*args, **kwargs)
            finally:
                verbose.close()
        return f_
    return wrapper(*args) if args else wrapper

def __RESET_LOCK__(process, start_method):
    if start_method != 'spawn':
        _STDOUT_.__init__()

register_at_start(__RESET_LOCK__)

_TIME_SCALES_ = {"ns": 1e-9, "µs": 1e-6, "ms": 1e-3, "s": 1.0, "min": 60, "h": 3600, 'd': 3600*24}
_TIME_SCALES_ = sorted(_TIME_SCALES_.items(), key=lambda item: -item[1])
_LINE_WIDTH_ = 70
_PARAGRAPH_INDENT_ = '    '
_ITEM_INDENT_ = '... '
_FINAL_ITEM_INDENT_ = '<<< '
_VERBOSE_ = Event()
_VERBOSE_.set()
_STDOUT_ = StdoutWrap()
_LOG_= defaultdict(list)
_LOG_FORMAT_ = OrderedDict()

_LOGGER_ = logging.getLogger('src.utils.debug')
_handler_ = logging.StreamHandler(sys.stderr)
_formatter_ = logging.Formatter('%(asctime)s %(levelname)s: %(message)s', '%Y-%m-%d %H:%M:%S')
_handler_.setFormatter(_formatter_)
_LOGGER_.addHandler(_handler_)
_LOGGER_.setLevel(logging.DEBUG)

globals().update((name, getattr(_context_register.local, name)) for name in ('timer', 'logtimer', 'logger'))
globals().update((mthd, getattr(_context_register.local.timer, mthd)) for mthd in ('begin', 'end', 'checkpoint', 'current'))
globals().update(('log_'+mthd, getattr(_context_register.local.logtimer, mthd)) for mthd in ('begin', 'end', 'checkpoint', 'current'))
globals().update(('logger_'+mthd, getattr(_context_register.local.logger, mthd)) for mthd in ('begin', 'end', 'checkpoint', 'current', 'show', 'summary', 'clear'))

globals().update((context + '_' + name, getattr(getattr(_context_register, context), name)) for context, namespace in _context_register.__dict__.items() for name in ('timer', 'logtimer', 'logger'))

_PLUGIN_COMMAND_ = [
    [
        r'#>>(?P<L1bis>\d*)>>', 
        'not {L1bis} or OPTIONS["logging"] >= int({L1bis})', 
        '_PLUGIN_DEBUG_GLOBAL_LOGGER_.begin({LINE!r}.format(**{{**globals(), **locals()}}))',
        '#'
    ],
    [
        r'#<<(?P<L2bis>\d*)<<', 
        'not {L2bis} or OPTIONS["logging"] >= int({L2bis})', 
        '_PLUGIN_DEBUG_GLOBAL_LOGGER_.end()',
        '#'
    ],
    [
        r'#<<(?P<L3bis>\d*)>>', 
        'not {L3bis} or OPTIONS["logging"] >= int({L3bis})', 
        # '_PLUGIN_DEBUG_LOGGER_.end() ; _PLUGIN_DEBUG_LOGGER_.begin({LINE!r})',
        '_PLUGIN_DEBUG_GLOBAL_LOGGER_.end() ; _PLUGIN_DEBUG_LOGGER_.begin({LINE!r}.format(**{{**globals(), **locals()}}))',
        '#'
    ],
    [
        r'#>(?P<L1>\d*)>', 
        'not {L1} or OPTIONS["logging"] >= int({L1})', 
        '_PLUGIN_DEBUG_LOGGER_.begin({LINE!r}.format(**{{**globals(), **locals()}}))',
        '#'
    ],
    [
        r'#<(?P<L2>\d*)<', 
        'not {L2} or OPTIONS["logging"] >= int({L2})', 
        '_PLUGIN_DEBUG_LOGGER_.end()',
        '#'
    ],
    [
        r'#<(?P<L3>\d*)>', 
        'not {L3} or OPTIONS["logging"] >= int({L3})', 
        # '_PLUGIN_DEBUG_LOGGER_.end() ; _PLUGIN_DEBUG_LOGGER_.begin({LINE!r})',
        '_PLUGIN_DEBUG_LOGGER_.end() ; _PLUGIN_DEBUG_LOGGER_.begin({LINE!r}.format(**{{**globals(), **locals()}}))',
        '#'
    ],
    [
        r'#v(?P<L4>\d*)>', 
        'not {L4} or OPTIONS["logging"] >= int({L4})', 
        '_PLUGIN_DEBUG_VERBOSE_.set()',
        '#'
    ],
    [
        r'#v(?P<L5>\d*)<', 
        'not {L5} or OPTIONS["logging"] >= int({L5})', 
        '_PLUGIN_DEBUG_VERBOSE_.clear()',
        '#'
    ],
    [
        r'#v(?P<L6>\d*)!', 
        'not {L6} or OPTIONS["logging"] >= int({L6})', 
        'if _PLUGIN_DEBUG_VERBOSE_: print({LINE!r}.format(**{{**globals(), **locals()}}), flush=True)',
        '#'
    ],
    [
        r'#s(?P<L7>\d*)!', 
        'not {L7} or OPTIONS["logging"] >= int({L7})', 
        'if _PLUGIN_DEBUG_VERBOSE_: _PLUGIN_DEBUG_LOGGER_.show()',
        '#'
    ],
    [
        r'#d(?P<L8>\d*)!', 
        'not {L8} or OPTIONS["logging"] >= int({L8})', 
        'if _PLUGIN_DEBUG_VERBOSE_: _PLUGIN_DEBUG_LOGGING_.debug(" " + {LINE!r}.format(**{{**globals(), **locals()}}))',
        '#'
    ],
    [
        r'#i(?P<L9>\d*)!', 
        'not {L9} or OPTIONS["logging"] >= int({L9})', 
        'if _PLUGIN_DEBUG_VERBOSE_: _PLUGIN_DEBUG_LOGGING_.info(" " + {LINE!r}.format(**{{**globals(), **locals()}}))',
        '#'
    ],
    [
        r'#w(?P<L10>\d*)!', 
        'not {L10} or OPTIONS["logging"] >= int({L10})', 
        'if _PLUGIN_DEBUG_VERBOSE_: _PLUGIN_DEBUG_LOGGING_.warning(" " + {LINE!r}.format(**{{**globals(), **locals()}}))',
        '#'
    ],
    [
        r'#e(?P<L11>\d*)!', 
        'not {L11} or OPTIONS["logging"] >= int({L11})', 
        '{LINE}',
        '#'
    ],
    [
        r'#(?P<MODE_>-)!', 
        'OPTIONS["mode"] is not None',
        '{LINE}',
        '#'
    ],
    [
        r'#(?P<MODE>-|\d+(,\d+)*)!',
        '(any(OPTIONS["mode"] == int(m) for m in {MODE}.split(",")) if not isinstance(OPTIONS["mode"], (set,tuple,list)) else any(int(m) in OPTIONS["mode"] for m in {MODE}.split(",")))', 
        '{LINE}',
        '#'
    ],
]
_PLUGIN_PATTERN_ = r'(?P<COMMAND>%s) ?(?P<LINE>.*)' % '|'.join(regex for regex,_,_,_ in _PLUGIN_COMMAND_)
_PLUGIN_PATTERN_ = re.compile(_PLUGIN_PATTERN_)

_PLUGIN_REPL_CODE_ = """
def _PLUGIN_REPL_(match, **OPTIONS):
    GROUPDICT = match.groupdict()
"""
for regex, cond, iftrue, iffalse in _PLUGIN_COMMAND_:
    keys = re.findall(r'\(?P<(.*?)>.*?\)', regex)
    cond = cond.format(**{key:'GROUPDICT[%s]'%repr(key) for key in keys})
    assert keys
    if len(keys) > 1:
        _PLUGIN_REPL_CODE_ += """
    if any(GROUPDICT.get(key) is not None for key in {keys!r}):
        return ({iftrue!r} if {cond} else {iffalse!r}).format(**GROUPDICT, OPTIONS=OPTIONS)
        """.format(regex=regex, cond=cond, iftrue=iftrue, iffalse=iffalse, keys=keys)
    else:
        _PLUGIN_REPL_CODE_ += """
    if GROUPDICT.get({keys[0]!r}) is not None:
        return ({iftrue!r} if {cond} else {iffalse!r}).format(**GROUPDICT, OPTIONS=OPTIONS)
        """.format(regex=regex, cond=cond, iftrue=iftrue, iffalse=iffalse, keys=keys)

exec(_PLUGIN_REPL_CODE_)

_PLUGIN_IMPORTS_ = """
from src.utils.debug import get_context as _PLUGIN_DEBUG_CONTEXT_, _VERBOSE_ as _PLUGIN_DEBUG_VERBOSE_
from src.utils.plugin import _REGISTER_ as _PLUGIN_REGISTER_, logger as _PLUGIN_DEBUG_LOGGING_
if {verbose}:
    _PLUGIN_DEBUG_VERBOSE_.set()
else:
    _PLUGIN_DEBUG_VERBOSE_.clear()
__PLUGING_KWARGS__ = _PLUGIN_REGISTER_[__name__]
_PLUGIN_DEBUG_GLOBAL_LOGGER_ = _PLUGIN_DEBUG_CONTEXT_(__PLUGING_KWARGS__.get('context', 'local')).logger
_PLUGIN_DEBUG_LOGGER_ = _PLUGIN_DEBUG_CONTEXT_('local').logger
"""

