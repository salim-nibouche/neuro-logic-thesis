
import os, warnings, weakref
import re, json, types, threading, pickle, time

import numpy as np
import pandas as pd

from base64 import b64encode, b64decode
from functools import partial, wraps
from itertools import chain
from contextlib import nullcontext
from tornado import gen
from inspect import signature

import bokeh
from bokeh.layouts import column, row, layout, grid
from bokeh.models import (
    AutocompleteInput, Button, ButtonGroup, CheckboxButtonGroup, CheckboxGroup, 
    ColorPicker, DataCube, DataTable, DatePicker, DateRangeSlider, DateSlider, 
    Div, Dropdown, FileInput, InputWidget, Markup, MultiChoice, MultiSelect, 
    NumericInput, Paragraph, PasswordInput, PreText, RadioButtonGroup, RadioGroup, 
    RangeSlider, Select, Slider, Spinner, TableWidget, TextAreaInput, TextInput, 
    Toggle, Spacer, Panel, Tabs
)
from bokeh.models import CustomJS, FuncTickFormatter
from bokeh.palettes import RdYlBu3
from bokeh.plotting import figure, curdoc
from bokeh.themes import built_in_themes, Theme
from bokeh.io import output_notebook, output_file, show
from bokeh.io.doc import set_curdoc
from bokeh.core.property.descriptors import PropertyDescriptor

from .parse import aeval, atomic_eval, Interpreter
from .plot import DataFramePlot
from ._small_functions_ import hashable, method_getter, none
from collections import defaultdict
from src.utils.parse import aeval, atomic_eval, Interpreter
from src.utils.plot import DataFramePlot
from src.utils import hashable
from src.utils._proxy_.default import Rigid
from src.utils.plugin import logger as _LOGGER_

from multiprocessing.util import ForkAwareThreadLock as ForkAwareLock, ForkAwareLocal
_tls = ForkAwareLocal()
_global_lock = ForkAwareLock()

class BokehWidgetWrapper(Rigid):
    @property
    def doc(self):
        return self._doc()
    @classmethod
    def _process_args(cls, args):
        if isinstance(args, BokehWidgetWrapper):
            return args.__widget__
        if isinstance(args, (list, tuple, set)):
            return args.__class__(map(cls._process_args, args))
        if isinstance(args, dict):
            return {key: cls._process_args(arg) for key,arg in args.items()}
        return args
    def __init__(self, *args, doc=None, cache=None, **kwargs):
        args, kwargs = self._process_args(args), self._process_args(kwargs)
        self.__widget__ = self.__widgetclass__(*args, **kwargs)
        self._doc = weakref.ref(doc) if doc is not None else none
        self._cache = cache
    @classmethod
    def __from_instance__(cls, widget, doc=None, cache=None):
        self = object.__new__(cls)
        self.__widget__ = widget
        self._doc = weakref.ref(doc) if doc is not None else none
        self._cache = cache
        return self
    def iadd(self, attr, value):
        getattr(type(self), attr).iadd(self, value)
class BokehWidgetMeta(type):
    class BokehProperty:
        def __init__(attr, name):
            attr._name = name
        def __get__(attr, self, cls=None):
            if self is None:
                return attr
            return getattr(self.__widget__, attr._name)
        @gen.coroutine
        def _set(attr, self, value):
                setattr(self.__widget__, attr._name, value)
        def __set__(attr, self, value):
            value = BokehWidgetWrapper._process_args(value)
            doc = self._doc()
            if doc is None or getattr(_tls, 'executing_callback', None) is doc:
                setattr(self.__widget__, attr._name, value)
            else:
                doc.add_next_tick_callback(partial(attr._set, self, value))
        @gen.coroutine
        def _iadd(attr, self, value):
                if hasattr(self, 'start'):
                    value = max(self.start, value)
                if hasattr(self, 'end'):
                    value = min(self.end, value)
                setattr(self.__widget__, attr._name, getattr(self.__widget__, attr._name) + value)
        def iadd(attr, self, value):
            value = BokehWidgetWrapper._process_args(value)
            doc = self._doc()
            if doc is None or getattr(_tls, 'executing_callback', None) is doc:
                attr._iadd(self, value)
            else:
                doc.add_next_tick_callback(partial(attr._iadd, self, value))
    class BokehMethod(Rigid):
        def __init__(mthd, name):
            mthd._name = name
        def __get__(mthd, self, cls):
            return types.MethodType(mthd, (cls if self is None else self))
        def __call__(mthd, self, *args, **kwargs):
            args, kwargs = BokehWidgetWrapper._process_args(args), BokehWidgetWrapper._process_args(kwargs)
            return getattr(getattr(self, '__widget__', self.__widgetclass__), mthd._name)(*args, **kwargs)
    class BokehCallbackMethod(Rigid):
        @staticmethod
        def _wrap(doc, callback):
            @wraps(callback)
            def callback_(*args):
                _tls.executing_callback = doc
                try:
                    return callback(*args)
                finally:
                    _tls.executing_callback = None
            return callback_
        def __init__(mthd, name):
            mthd._name = name
        def __get__(mthd, self, cls):
            if self is None:
                return mthd
            return types.MethodType(mthd, self)
        def __call__(mthd, self, *args):
            wrapper = partial(mthd._wrap, self._doc())
            match mthd._name:
                case 'on_change' | 'on_event':
                    arg, *callbacks = args
                    return getattr(self.__widget__, mthd._name)(arg, *map(wrapper, callbacks))
                case 'on_click':
                    return getattr(self.__widget__, mthd._name)(*map(wrapper, args))
                case _:
                    raise NotImplementedError
    _ALIAS_='WidgetWrap_'
    def __new__(meta, cls):
        __dict__ = {
            '__name__': cls.__name__,
            '__module__': __name__,
            '__qualname__': cls.__name__,
            '__widgetclass__': cls
        }
        __dict__.update(
            (name, meta.BokehProperty(name)) for name in dir(cls) 
            if isinstance(getattr(cls, name), PropertyDescriptor)
        )
        __dict__.update(
            (name, wraps(getattr(cls, name))(meta.BokehMethod(name))) for name in dir(cls) 
            if callable(getattr(cls, name)) and name[:1] != '_' and name[:3] != 'on_'
        )
        __dict__.update(
            (name, wraps(getattr(cls, name))(meta.BokehCallbackMethod(name))) for name in dir(cls) 
            if callable(getattr(cls, name)) and name[:3] == 'on_'
        )
        return type.__new__(meta, cls.__name__, (BokehWidgetWrapper,), __dict__)
    class BokehFunction(Rigid):
        def __init__(self, f):
            self._f = f
        def __call__(self, *args, doc=None, cache=None, **kwargs):
            args, kwargs = BokehWidgetWrapper._process_args(args), BokehWidgetWrapper._process_args(kwargs)
            result = self._f(*args, **kwargs)
            if result is not None:
                result = globals()[result.__class__.__name__].__from_instance__(result, doc=doc, cache=cache)
            return result

globals().update([
    (name, BokehWidgetMeta(globals()[name])) for name in (
        'AutocompleteInput', 'Button', 'ButtonGroup', 'CheckboxButtonGroup', 'CheckboxGroup', 
        'ColorPicker', 'DataCube', 'DataTable', 'DatePicker', 'DateRangeSlider', 'DateSlider', 
        'Div', 'Dropdown', 'FileInput', 'InputWidget', 'Markup', 'MultiChoice', 'MultiSelect', 
        'NumericInput', 'Paragraph', 'PasswordInput', 'PreText', 'RadioButtonGroup', 'RadioGroup', 
        'RangeSlider', 'Select', 'Slider', 'Spinner', 'TableWidget', 'TextAreaInput', 'TextInput', 
        'Toggle', 'Spacer', 'Panel', 'Tabs'
    )
])
globals().update([
    (globals()[name]().__class__.__name__, BokehWidgetMeta(globals()[name]().__class__)) for name in (
        'column', 'row', 'layout', 'grid'
    )
])
globals().update([
    (name, BokehWidgetMeta.BokehFunction(globals()[name])) for name in (
        'column', 'row', 'layout', 'grid', 'show'
    )
])

from textwrap import wrap, fill

class StdoutWidget(Rigid):
    @property
    def buffer(self):
        return self._buffer
    def __init__(self, width=70, height=10, period=0.1, doc=None, cache=None):
        self._width = width
        self._height = height
        self._period = period
        self._div = PreText(text='-' * width + '\n' * height, doc=doc, cache=cache)
        self._slider = Slider(
            start=0, end=0.01, value=0, step=1, 
            height=(height-2)*20, orientation="vertical", height_policy='fixed', width_policy='min', align='center',
            show_value=False, doc=doc, cache=cache
        )
        self._spinner = Spinner(
            low=0, high=0, step=5, value=0, placeholder='0', mode='int', page_step_multiplier=10,
            width=60, height_policy='min', width_policy='fixed', doc=doc, cache=cache
        )
        self._widget = column(row(self._div, column(self._spinner, self._slider, doc=doc, cache=cache), sizing_mode='stretch_both', doc=doc, cache=cache), doc=doc, cache=cache)
        self._lock = threading.Lock()
        self._buffer = ''
        self._header_lines = ['-' * self._width]
        self._inner_lines = []
        self._buffer_lines = []
        self._state = (0, [])
        self._write_semaphore = threading.Semaphore()
        self._update = threading.Semaphore()
        self._flush_time = time.perf_counter()
        self._linking = threading.Semaphore()
        self._slider.on_change('value', self._slide)
        self._char_filter = re.compile('[%s]' % re.escape(''.join(map(chr, {*range(0x00,0x20), *range(0x7f,0xa0)}-{ord('\n')}))))
        self._slider.on_change('value', self._update_spinner)
        self._spinner.on_change('value', self._update_slider)
    def _update_slider(self, attr, old, new):
        if self._linking.acquire(blocking=False):
            try:
                setattr(self._slider.__widget__, attr, new)
            finally:
                self._linking.release()
    def _update_spinner(self, attr, old, new):
        if self._linking.acquire(blocking=False):
            try:
                setattr(self._spinner.__widget__, attr, new)
            finally:
                self._linking.release()
    def _slide(self, attr, old, new):
        self._div.__widget__.text = self._window(*self._state, int(new))
    def _window(self, inner_size, buffer_lines, i):
        if i + self._height <= inner_size:
            return '\n'.join(chain(
                self._header_lines,
                self._inner_lines[i : i + self._height]
            ))
        elif i < inner_size:
            return '\n'.join(chain(
                self._header_lines,
                self._inner_lines[i:inner_size],
                buffer_lines[:self._height - inner_size + i]
            ))
        else:
            return '\n'.join(chain(
                self._header_lines,
                buffer_lines[:self._height]
            ))
    def _flush(self):
        if not (s := self._buffer):
            return
        width = self._width
        if '\r' in s:
            s = '\n'.join(line.rsplit('\r', 1)[-1] for line in s.split('\n'))
        s = self._char_filter.sub('', s)
        *lines, buffer = s.split('\n')
        lines = [line[i:i+width] for line in lines for i in range(0, len(line), width)]
        buffer_lines = [buffer[i:i+width] for i in range(0, len(buffer), width)]
        self._buffer = buffer
        self._inner_lines.extend(lines)
        self._buffer_lines = buffer_lines
        self._state = (len(self._inner_lines), buffer_lines)
        self._flush_time = time.perf_counter()
    @gen.coroutine
    def _flush_callback(self):
        query = (slider := self._slider.__widget__).query_properties_with_values(lambda p: p.name in ('value', 'end'))
        i, end = int(query['value']), int(query['end'])
        inner_size, buffer_lines = self._state
        spinner = self._spinner.__widget__
        new_end = max(inner_size + len(buffer_lines) - self._height, 0.01)
        if i == end:
            spinner.high = new_end
            slider.update(end=new_end, value=new_end)
            i = int(new_end)
            self._div.__widget__.text = self._window(inner_size, buffer_lines, i)
        else:
            spinner.high = new_end
            slider.end = new_end
    def _flush_thread(self):
        try:
            if (sleep := self._period - time.perf_counter() + self._flush_time) > 0:
                time.sleep(sleep)
            self._flush()
            if (doc := self._div._doc()) is None:
                self._flush_callback()
            else:
                doc.add_next_tick_callback(self._flush_callback)
        finally:
            self._update.release()
    def _write_thread(self, s):
        with self._lock:
            self._write(s)
            self._flush()
    def write(self, s):
        with self._lock:
            self._buffer += s
        self.flush()
    def flush(self):
        if self._update.acquire(blocking=False):
            threading.Thread(target=self._flush_thread, daemon=True).start()
    def _clear(self):
        with self._lock:
            self._buffer = self._div.__widget__.text = ''
            self._inner_lines = []
            self._buffer_lines = []
            self._state = 0, []
            self._slider.__widget__.end = self._slider.__widget__.value = 0.01
            self._spinner.__widget__.high = 0

class IncompatibleError(Exception):
    pass

class Space(Rigid):
    _slider_num_points=10
    _slider_num_digits=3
    _json_area_num_rows=5
    _json_area_num_cols=20
    _dict_always_compact=False
    _choice_compact=True
    _choice_style='select'
    _backend='bokeh_java_script'
    @property
    def doc(self):
        return self._doc()
    @property
    def cache(self):
        return self._cache
    @property
    def value(self):
        return self._value
    @value.setter
    def value(self, value):
        has_macro = self.parent is None
        if has_macro:
            doc = self.doc
            _tls._set_value_cache = {}
            with _global_lock:
                Macro._macro_updating[doc] += 1
        try:
            self._set_value(value)
            if has_macro:
                for macro in self._macro_subspaces(_tls._set_value_cache.keys()):
                    macro._set_macro_value()
        finally:
            if has_macro:
                del _tls._set_value_cache
                with _global_lock:
                    Macro._macro_updating[doc] -= 1
                    if not Macro._macro_updating[doc]:
                        del Macro._macro_updating[doc]
    def IncompatibleError(self, value, message=''):
        message = ': ' * bool(message) + message
        return IncompatibleError('could not set value %r to %r%s' % (value, self, message))
    @property
    def parent(self):
        return self._parent()
    @property
    def parents(self):
        while True:
            if (parent := self.parent) is None:
                break
            yield parent
            self = parent
    @property
    def subspaces(self):
        for child in self.childs:
            yield from child.subspaces
        yield self
    @property
    def macro_subspaces(self):
        yield from self._macro_subspaces(self.subspaces)
    @staticmethod
    def _macro_subspaces(subspaces):
        remaining = set(subspace for subspace in subspaces if isinstance(subspace, Macro))
        while remaining:
            size = len(remaining)
            leafs = [macro for macro in remaining if not any(map(remaining.__contains__, macro._childs))]
            remaining.difference_update(leafs)
            if size == len(remaining):
                raise RuntimeError('Macro Loop')
            yield from leafs
    def macro_update(self, force=True):
        #i! iterating over macro subspaces
        for macro in self.macro_subspaces:
            #i! --- {macro!r} ---
            macro._macro_update(force=force)
            macro._callback_execute(force=force)
    def _set_value(self, value):
        raise self.IncompatibleError(value)
    def __init__(self, name, childs=(), doc=None, cache=None):
        self.name = name
        self._doc = weakref.ref(doc) if doc is not None else none
        self._cache = cache
        self._parent = none
        self.childs = []
        self._callbacks = []
        self.append_childs(*childs)
        self.depth = (
            1 + max(child.depth for child in self.childs)
            if self.childs
            else 0
        )
        self._update_python_value()
        self._set_callbacks()
    def append_childs(self, *childs, update_parent=True):
        if update_parent:
            for child in childs:
                child._parent = weakref.ref(self)
        self.childs.extend(childs)
        for callback in self._callbacks:
            for child in childs:
                child.on_change(callback)
    def remove_childs(self, *childs):
        old_childs = list(self.childs)
        self.childs.clear()
        self.childs.extend(child for child in old_childs if child not in childs)
    def _set_callbacks(self):
        if self._backend == 'bokeh_java_script' or self._backend == 'bokeh_js':
            self._set_js_callbacks()
        elif self._backend == 'bokeh_python':
            self._set_python_callbacks()
        else:
            raise NotImplementedError
    def _set_js_callbacks(self):
        pass
    def _update_python_value(self, *args):
        raise NotImplementedError
    def _set_python_callbacks(self):
        self.on_change(self._update_python_value)
    def __hash__(self):
        return hash((type(self), id(self)))
    def __str__(self):
        return "%s(name=%s, value=%r)" % (
            self.__class__.__name__, 
            '->'.join(space.name for space in (*self.parents, self)), 
            self._value
        )
    def __repr__(self):
        return str(self)
    def on_change(self, callback):
        self._callbacks.append(callback)
        for child in self.childs:
            child.on_change(callback)
    def js_on_change(self, callback):
        for child in self.childs:
            child.js_on_change(callback)
    def _default_tf_dtype(self):
        return "float32"
    def _update_tf(self, var):
        def callback(*args):
            var.assign(self._value)
        return callback
    def to_tf(self, dtype=None, **kwargs):
        if dtype is None:
            dtype = self._default_tf_dtype()
        import tensorflow as tf
        var = tf.Variable(initial_value=self._value, dtype=dtype, **kwargs)
        if self._backend == 'bokeh_python':
            self.on_change(self._update_tf(var))
        else:
            raise NotImplementedError
    def _update_proxy(self, namespace):
        def callback(*args):
            namespace._value = self._value
        return callback
    def to_proxy(self, manager):
        namespace = manager.Namespace(value=self._value)
        if self._backend == 'bokeh_python':
            self.on_change(self._update_proxy(namespace))
        else:
            raise NotImplementedError
        return namespace
    def _update_dict(self, dic):
        def callback(*args):
            dic[self.name] = self._value
        return callback
    def to_dict(self, dic):
        if self._backend == 'bokeh_python':
            self.on_change(self._update_dict(dic))
        else:
            raise NotImplementedError
    @classmethod
    def from_json(cls, x, width=None, doc=None, cache=None):
        if cache is None:
            cache = {}
            root = True
        else:
            root = False
        if isinstance(x, list):
            childs = [
                cls.from_json(value, width=width, doc=doc, cache=cache) 
                for value in x
            ]
            result = DictSpace(
                childs, 
                compact=(
                    cls._dict_always_compact 
                or  max((child.depth for child in childs), default=0) > 0
                ), 
                doc=doc, cache=cache
            )
        elif isinstance(x, dict) and 'space' not in x:
            childs = {
                key: cls.from_json(value, width=width, doc=doc, cache=cache) 
                for key,value in x.items()
            }
            result = DictSpace(
                childs, 
                compact=(
                    cls._dict_always_compact 
                or  max((child.depth for child in childs.values()), default=0) > 0
                ),
                name=str(x.get('name', x.get('method', x.get('model', '')))), 
                doc=doc, cache=cache
            )
        elif isinstance(x, dict):
            x = dict(x)
            space = x.pop('space')
            if space in ('uniform', 'quniform'):
                result = UniformSpace(**x, doc=doc, cache=cache)
            elif space in ('loguniform', 'qloguniform'):
                result = LogUniformSpace(**x, doc=doc, cache=cache)
            elif space == 'choice':
                result = (
                    BoolSpace(name=x['name'], doc=doc, cache=cache)
                    if all(map(hashable, x['choices']))
                        and set(x['choices']) == {True, False}
                    else
                    ChoiceSpace(
                        [cls.from_json(choice, width=width, doc=doc, cache=cache) for choice in x['choices']],
                        name=x['name'],
                        compact=cls._choice_compact,
                        style=cls._choice_style if len(x['choices']) != 2 or x['choices'][0] else 'toggle', 
                        doc=doc, cache=cache
                    )
                )
            elif space == 'activation':
                kwargs = {
                    key: cls.from_json(value, width=width, doc=doc, cache=cache) 
                    for key,value in x.items() 
                    if key not in ('name', 'reverse')
                }
                compact = (
                    cls._dict_always_compact 
                or  max((child.depth for child in kwargs.values()), default=0) > 0
                )
                result = ActivationSpace(
                    name=x['name'], compact=compact, reverse=x.get('reverse'),
                    doc=doc, cache=cache, **kwargs
                )
            elif space == 'subset':
                result = SubsetSpace(**x, doc=doc, cache=cache)
            elif space == 'pattern':
                type = x.pop('type')
                x['compact']=(
                    cls._dict_always_compact 
                or Space.from_json(x['pattern'], doc=doc, cache=cache).depth > 0
                )
                if type == 'list':
                    result = PatternListSpace(**x, doc=doc, cache=cache)
                elif type == 'dict':
                    result = PatternDictSpace(**x, doc=doc, cache=cache)
                else:
                    raise NotImplementedError
            elif space == 'string':
                result = StringSpace(name=x['name'], doc=doc, cache=cache)
            elif space == 'json':
                result = JsonSpace(name=x['name'], doc=doc, cache=cache)
            elif space == 'python':
                result = PythonSpace(name=x['name'], doc=doc, cache=cache)
            elif space == 'macro_choice':
                result = MacroChoiceSpace(**x, doc=doc, cache=cache)
            elif space == 'macro_subset':
                result = MacroSubsetSpace(**x, doc=doc, cache=cache)
            else:
                raise NotImplementedError
        else:
            result = LitteralSpace(x, width=width, doc=doc, cache=cache)
        if root:
            cache['root'] = result
            for subspace in result.subspaces:
                if isinstance(subspace, Macro):
                    subspace._macro_init()
        return result

class LitteralSpace(Space):
    def _set_value(self, value):
        if self._value != value:
            raise self.IncompatibleError(value)
    def __init__(self, value, width=None, name='', doc=None, cache=None):
        self._value = value
        self.widget = PreText(
            text=str(value), 
            doc=doc, cache=cache, 
            # width=width
        )
        super().__init__(name, doc=doc, cache=cache)
    def _update_python_value(self, *args):
        pass

class DictSpace(Space):
    def _set_value(self, value):
        if self.type != type(value):
            raise self.IncompatibleError(value, 'incompatible type: %s vs %s' % (type(self._dic).__name__, type(value).__name__))
        if self.type == list:
            if len(self._dic) != len(value):
                raise self.IncompatibleError(value, 'incompatible size: %d vs %d' % (len(self._dic), len(value)))
            for child, v in zip(self._dic, value):
                child._set_value(v)
        elif self.type == dict:
            if not (set(self._dic) <= set(value)):
                raise self.IncompatibleError(value, 'incompatible keys: %r vs %r' % (sorted(self._dic), sorted(value)))
            for key in self._dic:
                self._dic[key]._set_value(value[key])
        else:
            raise TypeError
    def items(self):
        return [(key, self._dic[key]) for key in self.keys()] if isinstance(self._dic, dict) else list(enumerate(self._dic))
    def values(self):
        return [self._dic[key] for key in self.keys()] if isinstance(self._dic, dict) else self._dic
    def keys(self):
        return sorted(self._dic.keys(), key=self._index.__getitem__) if isinstance(self._dic, dict) else range(len(self._dic))
    def __init__(self, dic, name='', compact=True, doc=None, cache=None):
        self.type = type(dic)
        if not self.type in (list, dict):
            raise TypeError
        self.dic = dict(dic) if isinstance(dic, dict) else dict(enumerate(dic))
        self._dic = dic
        self._index = dict(map(reversed, enumerate(dic.keys() if isinstance(dic, dict) else range(len(dic)))))
        self._compact = compact
        if compact:
            self.panels = [
                Panel(title=str(key), child=value.widget, doc=doc, cache=cache)
                for key, value in self.items()
            ]
            self.widget = Tabs(tabs=self.panels, doc=doc, cache=cache)
        else:
            self.widget = grid(
                [
                    [
                        Div(
                            text='<b>'+str(key)+':'+'</b>',
                            width_policy='min', 
                            doc=doc, cache=cache
                        ),
                        value.widget
                    ]
                    for key,value in self.items()
                ], 
                doc=doc, cache=cache
            )
            self.children = list(self.widget.children)
        super().__init__(name, childs=list(self.values()), doc=doc, cache=cache)
    def _update_python_value(self, *args):
        self._value = (
            [child._value for child in self._dic]
            if self.type == list
            else {key: child._value for key, child in self._dic.items()}
        )
    def _update_python_item_value(self, key):
        def callback(*args):
            if self.type == list:
                i = self._index[key]
                self._value[i] = self._dic[i]._value
            else:
                self._value[key] = self._dic[key]._value
        return callback
    def _set_python_callbacks(self):
        for key, child in self.dic.items():
            child.on_change(self._update_python_item_value(key))
        if self._compact:
            self.widget.on_change('tabs', AtomicSpace._bokeh_python_callback(self._update_python_value))
        else:
            self.widget.on_change('children', AtomicSpace._bokeh_python_callback(self._update_python_value))
    def on_change(self, callback):
        if self._compact:
            self.widget.on_change('tabs', AtomicSpace._bokeh_python_callback(callback))
        else:
            self.widget.on_change('children', AtomicSpace._bokeh_python_callback(callback))
        super().on_change(callback)
    def __getitem__(self, item):
        return (
            self._dic[item] 
            if not isinstance(item, list)
            else [self._dic[x] for x in item]
        )
    def append(self, *args):
        if not isinstance(args[-1], Space):
            raise TypeError
        if self._compact:
            if isinstance(self._dic, list):
                child, = args
                key = max(self.dic.keys(), default=-1) + 1
                title = str(len(self._dic))
                self._dic.append(child)
            else:
                key, child = args
                title = key
                if key in self.dic:
                    raise KeyError
                self._dic[key] = child
            self._index[key] = len(self._dic) - 1
            self.dic[key] = child
            panel = Panel(title=title, child=child.widget, doc=self._doc(), cache=self._cache)
            self.panels.append(panel)
            self.widget.tabs = self.panels
            child.on_change(self._update_python_item_value(key))
            self.append_childs(child)
        else:
            if isinstance(self._dic, list):
                child, = args
                key = max(self.dic.keys(), default=-1) + 1
                title = str(len(self._dic))
                self._dic.append(child)
            else:
                key, child = args
                title = key
                if key in self.dic:
                    raise KeyError
                self._dic[key] = child
            self._index[key] = len(self._dic) - 1
            self.dic[key] = child
            div = Div(
                text='<b>'+str(title)+':</b>',
                width_policy='min', 
                doc=self._doc(), cache=self._cache
            )
            self.children += [
                (div.__widget__, len(self._dic)-1, 0, 1, 1), 
                (child.widget, len(self._dic)-1, 1, 1, 1)
            ]
            self.widget.children = self.children
            child.on_change(self._update_python_item_value(key))
            self.append_childs(child)
    def __delitem__(self, item):
        if self._compact:
            child = self[item]
            if isinstance(self._dic, list):
                for key, i in self._index.items():
                    if i == item:
                        break
                else:
                    raise KeyError
            else:
                i = self._index[item]
                key = item
            assert self.panels[i].title == str(item), self._index
            del self.panels[i]
            del self._dic[item]
            del self._index[key]
            del self.dic[key]
            for k, index in self._index.items():
                if index > i:
                    self._index[k] = index - 1
            if isinstance(self._dic, list):
                for panel in self.panels:
                    if int(panel.title) > i:
                        panel.title = str(int(panel.title)-1)
            self.widget.tabs = self.panels
            self.remove_childs(child)
        else:
            child = self[item]
            for div, r, c, _, _ in self.children:
                if c == 0 and div.text == '<b>'+str(item)+':</b>':
                    break
            else:
                raise KeyError
            if isinstance(self._dic, list):
                for key, i in self._index.items():
                    if i == item:
                        break
                else:
                    raise KeyError
            else:
                i = self._index[item]
                key = item
            assert r == i
            del self._dic[item]
            del self._index[key]
            del self.dic[key]
            for k, index in self._index.items():
                if index > i:
                    self._index[k] = index - 1
            self.children = [
                cell[:1] + (cell[1] if cell[1] < r else cell[1] - 1,) + cell[2:] 
                for cell in self.children if cell[1] != r
            ]
            self.widget.children = self.children
            if isinstance(self._dic, list):
                for div, j, c, _, _ in self.children:
                    if c == 0:
                        div.text = '<b>'+str(j)+':</b>'
            self.remove_childs(child)
    def clear(self):
        for key in reversed(self.keys()):
            del self[key]

class AtomicSpace(Space):
    def _set_value(self, value):
        setattr(self.value_widget, self._bokeh_value_attr_name(), value)
    def __init__(self, name, childs=(), value_widget=None, doc=None, cache=None):
        if value_widget is None:
            value_widget = self.widget
        self.value_widget = value_widget
        super().__init__(name, childs=childs, doc=doc, cache=cache)
    def _process(self, x):
        return x
    def _process_js_script(self):
        return "result = this.%s" % self._bokeh_value_attr_name()
    def on_atomic_change(self, callback):
        if self._bokeh_action_name() != "on_click":
            getattr(self.value_widget, self._bokeh_action_name())(
                self._bokeh_value_attr_name(), 
                self._bokeh_python_callback(callback)
            )
        else:
            getattr(self.value_widget, self._bokeh_action_name())(
                self._bokeh_python_callback(callback)
            )
    def js_on_atomic_change(self, script):
        if self._bokeh_action_name() != "on_click":
            getattr(self.value_widget, 'js_' + self._bokeh_action_name())(
                self._bokeh_value_attr_name(), 
                script
            )
        else:
            getattr(self.value_widget, 'js_' + self._bokeh_action_name())(
                script
            )
    def on_change(self, callback):
        self.on_atomic_change(callback)
        super().on_change(callback)
    def js_on_change(self, script):
        self.js_on_atomic_change(script)
        super().js_on_change(script)
    def _update_python_value(self, *args):
        self._value = self._process(getattr(self.value_widget, self._bokeh_value_attr_name()))
    def _bokeh_value_attr_name(self):
        return "value"
    @classmethod
    def _bokeh_action_name(cls):
        return "on_change"
    @classmethod
    def _bokeh_action_num_args(cls):
        return 3
    @classmethod
    def _bokeh_python_callback(cls, callback):
        num_args = cls._bokeh_action_num_args()
        if num_args == 3:
            def callback_(attr, old, new):
                if old != new:
                    callback(attr, old, new)
                else:
                    warnings.warn('skipping callback %r: no change in attribute %s: %r -> %r'%(callback, attr, old, new))
        elif num_args == 2:
            def callback_(x, y):
                callback(x, y)
        elif num_args == 1:
            def callback_(active):
                callback(active)
        elif num_args == 0:
            def callback_():
                callback()
        return callback_
    def _update_cds_js_kwargs(self):
        return dict()
    def _update_cds_js(self, source):
        return CustomJS(
            args=dict(source=source, **self._update_cds_js_kwargs()),
            code='\n'.join((
                self._process_js_script(),
                "source.data[%s][0] = result" % repr(self.name),
                "source.change.emit()"
            ))
        )
    def _set_cds(self, source):
        source.data[self.name] = [self._value]
    def _update_cds_python(self, source, handle=None):
        def callback(*args):
            self._set_cds(source)
            if handle is not None:
                push_notebook(handle=handle)
        return callback
    def to_cds(self, source):
        self._set_cds(source)
        if self._backend == 'bokeh_java_script' or self._backend == 'bokeh_js':
            self.js_on_atomic_change(self._update_cds_js(source))
        elif self._backend == 'bokeh_python':
            self.on_atomic_change(self._update_cds_python(source))
        else:
            raise NotImplementedError

class UniformSpace(AtomicSpace):
    def _get_step(self, range):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return (10 ** int(np.ceil(max(np.log10(abs(range[0])), np.log10(abs(range[1]))))))/self._slider_num_points
    def __init__(self, range, value=None, dtype="float", name='', doc=None, cache=None):
        if isinstance(dtype, str):
            dtype = aeval(dtype) if isinstance(dtype, str) else dtype
        if len(range) not in {2,3}:
            raise ValueError
        range = list(map(atomic_eval, range))
        if len(range) == 2:
            range = [*range, self._get_step(range)]
            if value is None:
                value = sum(range)/2
        elif value is None:
            value = range[0]
        value = value - (value-range[0]) % range[2]
        self.range = range
        self.dtype = dtype
        self.slider = Slider(
            start=range[0], end=range[1], value=value, step=range[2], 
            title="", format=self.format(), 
            doc=doc, cache=cache
        )
        self.spinner = Spinner(
            low=range[0], high=range[1], value=value, step=range[2], 
            title="", format=self.format(), syncable=False, width_policy='auto', width=100,
            doc=doc, cache=cache
        )
        self.spinner.js_link('value', self.slider, 'value')
        self.slider.js_link('value', self.spinner, 'value')
        self.widget = row(self.slider, self.spinner, doc=doc, cache=cache)
        super().__init__(name, value_widget=self.slider, doc=doc, cache=cache)
    def _js_dtype(self, x):
        return ("%s" if 'int' not in self.dtype.__name__ else "Math.round(%s)") % x
    def _dtype(self, x):
        return self.dtype(x) if 'int' not in self.dtype.__name__ else self.dtype(round(x))
    def _default_tf_dtype(self):
        return self.dtype if self.dtype != 'int' else 'int32'
    def _format_input(self):
        return "tick"
    def format(self):
        tick = (
            (
                "({tick} == 0) ? 0 : "
                "(Math.log10({tick}) >= 5 || Math.log10({tick}) < -3) "
                "? {tick}.toExponential({digits}).replace(/\.?0+e/,'e') "
                ": parseFloat({tick}.toPrecision({digits}))"
            ).format(tick=self._format_input(), digits=self._slider_num_digits)
            if 'int' not in self.dtype.__name__
            else self._format_input()
        )
        return FuncTickFormatter(code="return %s" % self._js_dtype(tick))
    def _process(self, x):
        return self._dtype(x)

class LogUniformSpace(UniformSpace):
    def _set_value(self, value):
        setattr(self.value_widget, self._bokeh_value_attr_name(), np.log(value))
    def _get_step(self, range):
        return np.log(10)/self._slider_num_points
    def _format_input(self):
        return "Math.exp(tick)"
    def _process(self, x):
        return self._dtype(np.exp(x))
    def _process_js_script(self):
        return "result = %s" % self._js_dtype("Math.exp(this.%s)" % self._bokeh_value_attr_name())

class BoolSpace(AtomicSpace):
    def __init__(self, value=False, name='', doc=None, cache=None):
        self.toggle = Toggle(active=value, label='set', button_type="success", doc=doc, cache=cache)
        self.widget = row(self.toggle, Spacer(doc=doc, cache=cache), doc=doc, cache=cache)
        super().__init__(name, value_widget=self.toggle, doc=doc, cache=cache)
    def _bokeh_value_attr_name(self):
        return "active"
    @classmethod
    def _bokeh_action_name(cls):
        return "on_click"
    @classmethod
    def _bokeh_action_num_args(cls):
        return 1
    def _default_tf_dtype(self):
        return 'bool'

class StringSpace(AtomicSpace):
    def __init__(self, value='', name='', doc=None, cache=None):
        self.widget = TextInput(value=str(value), title='', doc=doc, cache=cache)
        super().__init__(name, doc=doc, cache=cache)
    def _default_tf_dtype(self):
        return 'string'

class PythonSpace(AtomicSpace):
    class NotReprSerializable(Exception):
        pass
    @property
    def _aeval(self):
        return Interpreter(usersyms={'parent':self.parent, 'os':os, 'pickle':pickle, **self._cache})
    @classmethod
    def _repr_serialize(cls, item): 
        if item is None: 
            return ''
        if type(item) in (bool, int, float, str) or isinstance(item, np.number): 
            return repr(item)
        if type(item) == tuple:
            return '(%s)' % (
                ', '.join(cls._repr_serialize(x) for x in item) 
                if len(item) != 1 else cls._repr_serialize(item[0]) + ','
            )
        if type(item) == list:
            return '[%s]' % ', '.join(cls._repr_serialize(x) for x in item)
        if type(item) == set:
            return 'set(%s)' % cls._repr_serialize(list(item))
        if isinstance(item, np.ndarray) and item.size:
            if item.dtype.name != 'object':
                return repr(item)
            from numpy.core.arrayprint import dtype_short_repr
            lst_str = cls._repr_serialize(list(item))
            if item.size == 0 and item.shape != (0,):
                raise cls.NotReprSerializable
            dtype_str = ", dtype=%r" % dtype_short_repr(item.dtype)
            return "array(%s)" % (lst_str + dtype_str)
        if type(item) == dict:
            return '{%s}' % ', '.join(': '.join(map(cls._repr_serialize, i)) for i in item.items())
        raise cls.NotReprSerializable
    @classmethod
    def _serialize(cls, value):
        try:
            return cls._repr_serialize(value)
        except cls.NotReprSerializable:
            return 'pickle.loads(%r)' % pickle.dumps(value)
    def _set_value(self, value):
        super()._set_value(self._serialize(value))
    def __init__(self, value=None, name='', doc=None, cache=None):
        value_widget = TextInput(value='' if value is None else value, title='', doc=doc, cache=cache)
        self.display_widget = PreText(text=repr(value), doc=doc, cache=cache)
        self.widget = column(value_widget, self.display_widget, doc=doc, cache=cache)
        super().__init__(name, value_widget=value_widget, doc=doc, cache=cache)
    def _update_display(self, *args):
        r = repr(self._value)
        self.display_widget.text = r if len(r) <= 100 else r[:100] + '...'
    def _process(self, x):
        return self._aeval(x)
    def _set_python_callbacks(self):
        super()._set_python_callbacks()
        self.on_change(self._update_display)

class JsonSpace(AtomicSpace):
    def _set_value(self, value):
        super()._set_value(json.dumps(value))
    def __init__(self, value='', name='', doc=None, cache=None):
        self.widget = TextAreaInput(
            value=str(value), title='', 
            rows=self._json_area_num_rows, cols=self._json_area_num_cols, 
            doc=doc, cache=cache
        )
        super().__init__(name, doc=doc, cache=cache)
    def _process(self, x):
        return json.loads(x)

class TypeSpace(AtomicSpace):
    def _set_value(self, value):
        super()._set_value(self._inv_type(value))
    def __init__(self, type, inv_type=str, value=None, name='', doc=None, cache=None):
        if value is None:
            value = type()
        self._type = type
        self._inv_type = inv_type
        self.widget = TextInput(
            value=inv_type(value), title='',
            doc=doc, cache=cache
        )
        super().__init__(name, doc=doc, cache=cache)
    def _process(self, x):
        return self._type(x)

class SubsetSpace(AtomicSpace):
    def _set_value(self, value):
        value = list(value)
        if not set(value) <= set(self.names):
            raise ValueError
        super()._set_value(value)
    def __init__(self, values, names=None, value=None, name='', doc=None, cache=None):
        if value is None:
            value = []
        if names is None:
            names = list(map(str, range(len(values))))
        self.names = names
        self.index_dic = dict(map(reversed,enumerate(self.names)))
        self.values = values
        self.widget = MultiSelect(value=value, options=names, doc=doc, cache=cache)
        super().__init__(name, doc=doc, cache=cache)
    def _process(self, x):
        return [self.values[self.index_dic[value]] for value in x]
    def _update_cds_js_kwargs(self):
        return dict(index_dic=self.index_dic)
    def _process_js_script(self):
        attr = self._bokeh_value_attr_name()
        return '\n'.join((
            "var result = []",
            "for (let i = 0; i < this.%s.length; i++) {" % attr,
            "    result.push(index_dic[this.%s[i]]);" % attr,
            "}"
        ))
    def _set_cds(self, source):
        source.data[self.name] = list(map(
            self.index_dic.__getitem__, 
            getattr(self.value_widget, self._bokeh_value_attr_name())
        ))

class ChoiceSpace(AtomicSpace):
    def _set_value(self, value):
        errors = []
        for i, choice in enumerate(self.choices):
            try:
                choice._set_value(value)
                break
            except IncompatibleError as e:
                errors.append(e)
        else:
            raise self.IncompatibleError(value, ''.join('\n- ' + str(e) for e in errors))
        if self.style == 'select':
            super()._set_value(self.names[i])
        elif self.style in ('radio_button', 'radio', 'tabs'):
            super()._set_value(i)
        elif self.style == 'toggle':
            super()._set_value(bool(i))
        else:
            raise NotImplementedError
    def __init__(self, choices, names=None, value=0, name='', compact=True, style='select', doc=None, cache=None):
        choices = list(choices)
        if names is None:
            names = [
                str(choices[i]._value)
                if isinstance(choices[i], LitteralSpace)
                else
                str(choices[i].name)
                for i in range(len(choices))
            ]
            if len(set(names)) != len(names):
                names = list(map(str, range(len(choices))))
        if len(choices) != len(names):
            raise ValueError
        if style not in ('select', 'radio_button', 'radio', 'toggle', 'tabs'):
            raise NotImplementedError
        if style in ('toggle',) and len(choices) != 2:
            raise ValueError
        self.names = names
        self.choices = choices
        self.index_dic = dict(map(reversed,enumerate(self.names)))
        self.style = style
        self.compact = bool(compact)
        self.has_tabs = (
            style == 'toggle' 
        or  (
                style != 'tabs'
                and not all(
                    isinstance(choice, LitteralSpace)
                    for choice in self.choices
                )
            )
        )
        if self.has_tabs or style == 'tabs':
            self.panels = [
                Panel(child=child.widget, title=name, doc=doc, cache=cache) 
                for child, name in zip(self.choices, self.names)
            ]
        self.select_widget = (
            Select(title=name+':'*bool(name), value=names[value], options=names, doc=doc, cache=cache)
            if style == 'select'
            else
            RadioButtonGroup(labels=names, active=value, doc=doc, cache=cache)
            if style == 'radio_button'
            else
            RadioGroup(labels=names, active=value, doc=doc, cache=cache)
            if style == 'radio'
            else 
            Toggle(label='set', active=bool(value), doc=doc, cache=cache)
            if style == 'toggle'
            else 
            Tabs(tabs=self.panels, active=value, doc=doc, cache=cache)
            if style == 'tabs'
            else 
            None
        )
        if self.has_tabs:
            self.tabs_widget = (
                Tabs(tabs=self.panels, active=value, doc=doc, cache=cache)
                if not self.compact
                else Tabs(tabs=[self.panels[value]], active=0, doc=doc, cache=cache)
            )
            self.widget = column(self.select_widget, self.tabs_widget, doc=doc, cache=cache)
        else:
            self.widget = self.select_widget
        super().__init__(name, childs=self.choices, value_widget=self.select_widget, doc=doc, cache=cache)
    def _process(self, x):
        if self.style == 'select':
            return self.choices[self.index_dic[x]]._value
        elif self.style in ('radio_button', 'radio', 'toggle', 'tabs'):
            return self.choices[x]._value
        else:
            raise NotImplementedError
    def _bokeh_value_attr_name(self):
        if self.style == 'select':
            return "value"
        elif self.style in ('radio_button', 'radio', 'toggle', 'tabs'):
            return "active"
        else:
            raise NotImplementedError
    def _update_cds_js_kwargs(self):
        return dict(index_dic=self.index_dic)
    def _process_js_script(self):
        if self.style == 'select':
            return 'result = index_dic[this.%s]' % self._bokeh_value_attr_name()
        elif self.style in ('radio_button', 'radio', 'tabs'):
            return 'result = this.%s' % self._bokeh_value_attr_name()
        elif self.style in ('toggle',):
            return 'result = this.%s ? 1 : 0' % self._bokeh_value_attr_name()
        else:
            raise NotImplementedError
    def _set_cds(self, source):
        source.data[self.name] = [self.index_dic[
            getattr(self.value_widget, self._bokeh_value_attr_name())
        ]]
    def _set_js_callbacks(self):
        super()._set_js_callbacks()
        if self.has_tabs:
            if not self.compact:
                if self.style == 'select':
                    self.js_on_atomic_change(CustomJS(
                        args=dict(index_dic=self.index_dic, tabs=self.tabs_widget), 
                        code="tabs.active = index_dic[this.%s]" % self._bokeh_value_attr_name()
                    ))
                elif self.style in ('radio_button', 'radio', 'tabs'):
                    self.js_on_atomic_change(CustomJS(
                        args=dict(index_dic=self.index_dic, tabs=self.tabs_widget), 
                        code="tabs.active = this.%s" % self._bokeh_value_attr_name()
                    ))
                elif self.style in ('toggle',):
                    self.js_on_atomic_change(CustomJS(
                        args=dict(index_dic=self.index_dic, tabs=self.tabs_widget), 
                        code="tabs.active = this.%s ? 1 : 0" % self._bokeh_value_attr_name()
                    ))
                else:
                    raise NotImplementedError
            else:
                if self.style == 'select':
                    self.js_on_atomic_change(CustomJS(
                        args=dict(index_dic=self.index_dic, tabs=self.tabs_widget, panels=self.panels), 
                        code="tabs.tabs = [panels[index_dic[this.%s]]]" % self._bokeh_value_attr_name()
                    ))
                elif self.style in ('radio_button', 'radio', 'tabs'):
                    self.js_on_atomic_change(CustomJS(
                        args=dict(index_dic=self.index_dic, tabs=self.tabs_widget, panels=self.panels), 
                        code="tabs.tabs = [panels[this.%s]]" % self._bokeh_value_attr_name()
                    ))
                elif self.style in ('toggle',):
                    self.js_on_atomic_change(CustomJS(
                        args=dict(index_dic=self.index_dic, tabs=self.tabs_widget, panels=self.panels), 
                        code="tabs.tabs = [panels[this.%s ? 1 : 0]]" % self._bokeh_value_attr_name()
                    ))
                else:
                    raise NotImplementedError
    def _set_python_callbacks(self):
        super()._set_python_callbacks()
        if self.has_tabs:
            if not self.compact:
                if self.style == 'select':
                    def callback(*args):
                        self.tabs_widget.active = self.index_dic[args[-1]]
                elif self.style in ('radio_button', 'radio', 'toggle', 'tabs'):
                    def callback(*args):
                        self.tabs_widget.active = int(args[-1])
                else:
                    raise NotImplementedError
            else:
                if self.style == 'select':
                    def callback(*args):
                        self.tabs_widget.tabs = [self.panels[self.index_dic[args[-1]]]]
                elif self.style in ('radio_button', 'radio', 'toggle', 'tabs'):
                    def callback(*args):
                        self.tabs_widget.tabs = [self.panels[args[-1]]]
                else:
                    raise NotImplementedError
            self.on_atomic_change(callback)

class ActivationSpace(AtomicSpace):
    @property
    def _aeval(self):
        usersyms = {
            key: child._value
            for key,child in self.dic.items()
            if key != 'exp'
        }
        import rdflib
        usersyms['rdflib'] = rdflib
        return Interpreter(usersyms=usersyms)
    @property
    def exp(self):
        exp = self.dic['exp']._value
        exp = re.sub(r'#(\d+)', lambda group: 'args[%d]'%(int(group[1])-1), exp)
        exp = re.sub(r'#(\w+)', lambda group: 'kwargs["%s"]'%group[1], exp)
        return exp
    def _set_value(self, value):
        if self.reverse is None:
            raise self.IncompatibleError(value, 'undefined reverse activation')
        aeval = Interpreter(usersyms={'re': re, '_value': value})
        dic = aeval(self.reverse.replace('#', '_value'))
        if 'exp' not in dic:
            dic['exp'] = self.dic['exp']._value
        self.dic._set_value(dic)
    def __init__(self, exp, args=None, kwargs=None, reverse=None, name='', compact=True, width=None, doc=None, cache=None):
        dic = {'exp':exp}
        if args is not None:
            dic['args'] = args
        if kwargs is not None:
            dic['kwargs'] = kwargs
        self.reverse = reverse
        self.dic = dic
        self.dic_space = DictSpace(dic, name='activation:'+name, compact=compact, doc=doc, cache=cache)
        self.dic_widget = self.dic_space.widget
        value_widget = PreText(text=str(self._process(None)), width=width, doc=doc, cache=cache)
        self.widget = column(value_widget, self.dic_widget, doc=doc, cache=cache)
        super().__init__(name, value_widget=value_widget, childs=(self.dic_space,), doc=doc, cache=cache)
    def on_change(self, callback):
        self.dic_space.on_change(callback)
    def js_on_change(self, callback):
        self.dic_space.js_on_change(callback)
    def _set_python_callbacks(self):
        super()._set_python_callbacks()
        self.dic_space.on_change(self._update_activation_value_callback())
    def _update_activation_value_callback(self):
        def callback(*args):
            setattr(
                self.value_widget, 
                self._bokeh_value_attr_name(),
                str(self._value)
            )
        return callback
    def _bokeh_value_attr_name(self):
        return "text"
    def _process(self, _):
        return self._aeval(self.exp)


class PatternListSpace(Space):
    def _new_child(self):
        return (
            self.pattern(doc=self._doc(), cache=self._cache)
            if callable(self.pattern)
            else Space.from_json(self.pattern, doc=self._doc(), cache=self._cache)
        )
    def _set_value(self, value):
        if not isinstance(value, list):
            raise self.IncompatibleError(value, 'incompatible type')
        self.dic_space.clear()
        for v in value:
            child = self._new_child()
            self.dic_space.append(child)
            for subspace in child.subspaces:
                if isinstance(subspace, Macro):
                    subspace._macro_init()
            child._set_value(v)
    def __init__(self, pattern, name='', compact=True, doc=None, cache=None):
        self.pattern = pattern
        self._compact = compact
        self.dic_space = DictSpace([], name='items:'+name, compact=compact, doc=doc, cache=cache)
        self.dic_widget = self.dic_space.widget
        self.add_button, self.rm_button, self.clear_button = Button(label='+', doc=doc, cache=cache, width_policy='min'), Button(label='-', doc=doc, cache=cache, width_policy='min'), Button(label='⟳', doc=doc, cache=cache, width_policy='min')
        if compact:
            self.widget = column(row(self.add_button, self.rm_button, doc=doc, cache=cache), self.dic_widget, doc=doc, cache=cache)
        else:
            self.input_widget = TextInput(value='', doc=doc, cache=cache)
            self.widget = column(row(self.input_widget, self.add_button, self.rm_button, self.clear_button, doc=doc, cache=cache), self.dic_widget, doc=doc, cache=cache)
        super().__init__(name, childs=(self.dic_space,), doc=doc, cache=cache)
    def _update_python_value(self, *args):
        self._value = self.dic_space._value
    def _append_child_callback(self, *args):
        child = self._new_child()
        self.dic_space.append(child)
        if self._compact:
            self.dic_widget.active = len(self.dic_space.dic)-1
        for subspace in child.subspaces:
            if isinstance(subspace, Macro):
                subspace._macro_init()
    def _remove_child_callback(self, *args):
        if self._compact:
            if 0 <= self.dic_widget.active < len(self.dic_space.panels):
                del self.dic_space[int(self.dic_space.panels[self.dic_widget.active].title)]
            if self.dic_widget.active >= len(self.dic_space.panels) > 0:
                self.dic_widget.active = len(self.dic_space.panels) - 1
        else:
            del self.dic_space[int(self.input_widget.value)]
            self.input_widget.value = ''
    def _clear_callback(self, *args):
        self.dic_space.clear()
    def _set_python_callbacks(self):
        super()._set_python_callbacks()
        self.add_button.on_click(self._append_child_callback)
        self.rm_button.on_click(self._remove_child_callback)
        self.clear_button.on_click(self._clear_callback)

class PatternDictSpace(Space):
    def _new_child(self):
        return (
            self.pattern(doc=self._doc(), cache=self._cache)
            if callable(self.pattern)
            else Space.from_json(self.pattern, doc=self._doc(), cache=self._cache)
        )
    def _set_value(self, value):
        if not isinstance(value, dict):
            raise self.IncompatibleError(value, 'incompatible type')
        self.dic_space.clear()
        for k,v in value.items():
            child = self._new_child()
            self.dic_space.append(k, child)
            for subspace in child.subspaces:
                if isinstance(subspace, Macro):
                    subspace._macro_init()
            child._set_value(v)
    def __init__(self, pattern, name='', compact=True, doc=None, cache=None):
        self.pattern = pattern
        self._compact = compact
        self.dic_space = DictSpace({}, name='items:'+name, compact=compact, doc=doc, cache=cache)
        self.dic_widget = self.dic_space.widget
        self.add_button, self.rm_button, self.clear_button = Button(label='+', doc=doc, cache=cache, width_policy='min'), Button(label='-', doc=doc, cache=cache, width_policy='min'), Button(label='⟳', doc=doc, cache=cache, width_policy='min')
        self.input_widget = TextInput(value='', doc=doc, cache=cache)
        self.widget = column(row(self.input_widget, self.add_button, self.rm_button, self.clear_button, doc=doc, cache=cache), self.dic_widget, doc=doc, cache=cache)
        super().__init__(name, childs=(self.dic_space,), doc=doc, cache=cache)
    def _update_python_value(self, *args):
        self._value = self.dic_space._value
    def _append_child_callback(self, *args):
        child = self._new_child()
        self.dic_space.append(self.input_widget.value, child)
        if self._compact:
            self.dic_widget.active = len(self.dic_space.dic)-1
        self.input_widget.value = ''
        for subspace in child.subspaces:
            if isinstance(subspace, Macro):
                subspace._macro_init()
    def _remove_child_callback(self, *args):
        if self._compact:
            if 0 <= self.dic_widget.active <= len(self.dic_space.panels):
                del self.dic_space[self.dic_space.panels[self.dic_widget.active].title]
            if self.dic_widget.active >= len(self.dic_space.panels) > 0:
                self.dic_widget.active = len(self.dic_space.panels) - 1
        else:
            del self.dic_space[self.input_widget.value]
            self.input_widget.value = ''
    def _clear_callback(self, *args):
        self.dic_space.clear()
    def _set_python_callbacks(self):
        super()._set_python_callbacks()
        self.add_button.on_click(self._append_child_callback)
        self.rm_button.on_click(self._remove_child_callback)
        self.clear_button.on_click(self._clear_callback)

class Macro:
    _macro_updating = defaultdict(int)
    class MacroUpdateWarning(UserWarning):
        pass
    class MacroCallbackWarning(UserWarning):
        pass
    def _set_value(self, value):
        _tls._set_value_cache[self] = value
    def _set_macro_value(self):
        value = _tls._set_value_cache[self]
        #i! setting value {value!r} to {self!r}
        self._macro_update(force=True)
        super()._set_value(value)
        self._value = value
        self._callback_execute(force=True)
        #i! value on {self!r} set
    @property
    def _aeval(self):
        return Interpreter(
            usersyms={
                'self':self, 'root': self._cache['root'], 'print': _LOGGER_.info,
                'cache':self._cache, **self._cache.get('globals', {})
            },
            err_writer=open(os.devnull,'w')
        )
    def __init__(self, exp, default, callback=None, childs=(), name='', doc=None, cache=None):
        self._exp = exp
        self._default = default
        self._callback = callback
        self._childs = childs
        self._initialized = False
        self._updating = False
        super().__init__(name, doc=doc, cache=cache)
    @property
    def _child_values(self):
        return {child : child._value for child in self._childs} if self._initialized else None
    def _macro_value_verify(self, value):
        return True
    def _macro_value(self, *args, warn=True, force=False):
        child_values = self._child_values
        if not force and hasattr(self, '_old_child_values') and self._old_child_values == child_values:
            return self._old_macro_value
        #i! updating {self!r}
        value = (aeval := self._aeval)(self._exp)
        if len(aeval.error) or not self._macro_value_verify(value):
            if warn:
                warnings.warn('while updating macro space %r:\n%s\nresult=%r' % (
                    self, '\n'.join('\n'.join(e.get_error()) for e in aeval.error), value
                ), self.MacroUpdateWarning)
            value = self._default
        else:
            self._old_child_values = child_values
        self._old_macro_value = value
        return value
    def _macro_assign(self, value):
        raise NotImplementedError
    def _macro_update(self, *args, warn=True, force=False):
        if force or self.doc not in Macro._macro_updating:
            self._macro_assign(self._macro_value(force=force, warn=warn))
    def _callback_execute(self, *args, warn=True, force=False):
        if self._callback is not None and (force or self.doc not in Macro._macro_updating):
            if not force and hasattr(self, '_old_value') and self._value == self._old_value:
                return
            #i! executing callback from {self!r}
            (aeval := self._aeval)(self._callback)
            if len(aeval.error):
                if warn:
                    warnings.warn('while executing callback from %r:\n%s' % (
                        self, '\n'.join('\n'.join(e.get_error()) for e in aeval.error)
                    ), self.MacroCallbackWarning)
            else:
                self._old_value = self._value
    def _set_python_callbacks(self):
        super()._set_python_callbacks()
        if self._callback is not None:
            self.on_change(self._callback_execute)
    def _macro_init(self):
        self._macro_update(warn=False)
        self._callback_execute(warn=False)
        aeval = self._aeval
        self._childs = [aeval(child) for child in self._childs]
        for child in self._childs:
            child.on_change(self._macro_update)
        self._initialized = True

class MacroChoiceSpace(Macro, AtomicSpace):
    def __init__(self, exp, default, callback=None, childs=(), name='', doc=None, cache=None):
        self.options = []
        self.values = []
        self.widget = Select(title=name+':'*bool(name), options=[], doc=doc, cache=cache)
        super().__init__(exp, default, callback=callback, childs=childs, name=name, doc=doc, cache=cache)
    def _process(self, x):
        if self.values:
            return self.values[self.options.index(x)]
    def _macro_value_verify(self, values):
        return isinstance(values, list)
    def _macro_assign(self, values):
        self.values = values
        self.options = list(map(str, values))
        self.widget.options = self.options
    def _macro_init(self):
        super()._macro_init()
        if self.options:
            self.widget.value = self.options[0]

class MacroSubsetSpace(Macro, AtomicSpace):
    def __init__(self, exp, default, callback=None, childs=(), name='', doc=None, cache=None):
        self.options = []
        self.values = []
        self.widget = MultiChoice(value=[], options=[], doc=doc, cache=cache)
        super().__init__(exp, default, callback=callback, childs=childs, name=name, doc=doc, cache=cache)
    def _process(self, x):
        return [self.values[self.options.index(value)] for value in x]
    def _macro_value_verify(self, values):
        return isinstance(values, list)
    def _macro_assign(self, values):
        self.values = values
        self.options = list(map(str, values))
        self.widget.options = self.options
    def _macro_init(self):
        super()._macro_init()
        self.widget.value = []
    
class LegendSpace(Space):
    def _set_value(self, value):
        self._space._set_value(value)
    @property
    def _value(self):
        return self._space._value
    @_value.setter
    def _value(self, value):
        self._space._value = value
    def __init__(self, space, legend, doc=None, cache=None):
        self._space = space
        self.legend = PreText(text=legend, doc=doc, cache=cache)
        self.widget = column(space.widget, self.legend, doc=doc, cache=cache)
        super().__init__(space.name, childs=(space,), doc=doc, cache=cache)

class ArgparseArgument(Space):
    def __new__(cls, name, kwds, doc=None, cache=None):
        match kwds:
            case {'help': help, **kwds}:
                return LegendSpace(
                    cls(name, kwds, doc=doc, cache=cache), help,
                    doc=doc, cache=cache
                )
            case {'default': default, **kwds}:
                match kwds:
                    case {'action': 'store_true', **k} | {'action': 'store_false', **k}:
                        return cls(name, kwds, doc=doc, cache=cache)
                    case {'type': type, **k} if isinstance(default, type):
                        return cls(name, {'_default':default} | kwds, doc=doc, cache=cache)
                    case {'choices': choices, **k} if default in choices:
                        return cls(name, {'_default':default} | kwds, doc=doc, cache=cache)
                    case {'nargs': nargs, **k} if nargs in ('+','*') and isinstance(default, list) and (nargs=='*' or default):
                        return cls(name, {'_default':default} | kwds, doc=doc, cache=cache)
                    case {'nargs': N, **k} if isinstance(N, int) and isinstance(default, list) and len(default) == N:
                        return cls(name, {'_default':default} | kwds, doc=doc, cache=cache)
                    case {'action': 'append', **k} | {'action': 'extend', **k} if isinstance(default, list):
                        return cls(name, {'_default':default} | kwds, doc=doc, cache=cache)
                    case _:
                        return ChoiceSpace(
                            [
                                LitteralSpace(default, name=name+':default', doc=doc, cache=cache), 
                                cls(name, kwds, doc=doc, cache=cache)
                            ],
                            name=name, style='toggle', doc=doc, cache=cache
                        )
            case {'choices': choices, **kwds}:
                try:
                    default = choices.index(kwds.pop('_default'))
                except KeyError:
                    default = 0
                return ChoiceSpace(
                    [
                        LitteralSpace(choice, doc=doc, cache=cache)
                        for choice in choices
                    ],
                    value=default,
                    name=name, doc=doc, cache=cache
                )
            case {'action': 'store', **kwds}:
                return cls(name, kwds, doc=doc, cache=cache)
            case {'action': 'store_true', **kwds}:
                return ChoiceSpace(
                    [
                        LitteralSpace(False, name=name+':false', doc=doc, cache=cache), 
                        LitteralSpace(True, name=name+':true', doc=doc, cache=cache), 
                    ],
                    name=name, style='toggle', doc=doc, cache=cache
                )
            case {'action': 'store_false', **kwds}:
                return ChoiceSpace(
                    [
                        LitteralSpace(True, name=name+':false', doc=doc, cache=cache), 
                        LitteralSpace(False, name=name+':true', doc=doc, cache=cache), 
                    ],
                    name=name, style='toggle', doc=doc, cache=cache
                )
            case {'nargs': '?', **kwds} | {'action': 'store_const', **kwds}:
                const = kwds.pop('const')
                return ChoiceSpace(
                    [
                        LitteralSpace(const, name=name+':const', doc=doc, cache=cache), 
                        cls(name, kwds, doc=doc, cache=cache)
                    ],
                    name=name, style='toggle', doc=doc, cache=cache
                )
            case {'nargs': '+', **kwds}:
                self = cls(name, kwds | {'nargs': '*'}, doc=doc, cache=cache)
                if '_default' not in kwds:
                    self._append_child_callback()
                return self
            case {'nargs': '*', **kwds} | {'action': 'append', **kwds} | {'action': 'extend', **kwds}:
                default = kwds.pop('_default', [])
                self = PatternListSpace(
                    partial(cls, name, kwds), 
                    compact=False,
                    name=name+':', doc=doc, cache=cache
                )
                if default:
                    self._set_value(default)
                return self
            case {'nargs': N, **kwds}:
                default = kwds.pop('_default', None)
                self = DictSpace(
                    [cls(name, kwds, doc=doc, cache=cache) for _ in range(N)],
                    compact=False,
                    name=name+':', doc=doc, cache=cache
                )
                if default is not None:
                    self._set_value(default)
                return self
            case {'type': type, **kwds}:
                try:
                    default = kwds.pop('_default')
                except KeyError:
                    default = type()
                if kwds:
                    warnings.warn('unknown key words for argument `%s`: %r' % (name, kwds))
                return TypeSpace(type, value=default, name=name, doc=doc, cache=cache)
            case _:
                raise ValueError('invalid kwds: %r' % _)

class ArgparseSpace(DictSpace):
    def __init__(self, parse_space, name='', doc=None, cache=None):
        parse_space = {
            name: ArgparseArgument(name, {'default':None} | kwds, doc=doc, cache=cache) 
            for name, kwds in parse_space.items()
        }
        super().__init__(parse_space, name=name, compact=True, doc=doc, cache=cache)
