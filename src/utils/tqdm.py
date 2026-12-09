
import sys
import numpy as np
from numbers import Number
from collections import OrderedDict
from tqdm import tqdm as _tqdm_base

#
# Adapted from tqdm v4.66.5 (https://github.com/tqdm/tqdm/blob/v4.66.5/tqdm/std.py)
# Copyright (c) 2013 noamraph
# Licensed under the MIT License
# Copyright (c) 2015-2026 Casper da Costa-Luis
# Licensed under the Mozilla Public Licence (MPL) v. 2.0
#
# This Source Code Form is subject to the terms of the
# Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this project,
# You can obtain one at https://mozilla.org/MPL/2.0/.
# 
# ==============================================================================
#
# Modifications Copyright (c) 2026 Salim Nibouche
# Licensed under the MIT License
#
# The original `tqdm` class was subclassed into `_tqdm_`, 
# with the method `set_postfix` having its code modified.
#
# ==============================================================================
#
# Copyright (c) 2026 Salim Nibouche
# Licensed under the MIT License
#
# The class `Tqdm` encapsulates `_tqdm_` and offers a similar api to the original `tqdm`.
# Additional utilitary classes are implemented.
# 
class _tqdm_(_tqdm_base):
    def __init__(self, *args, postfix_sep=': ', **kwargs):
        self.postfix_sep = postfix_sep
        super().__init__(*args, **kwargs)
    def set_postfix(self, ordered_dict=None, refresh=True, **kwargs):
        postfix = OrderedDict([] if ordered_dict is None else ordered_dict)
        for key in sorted(kwargs.keys()):
            postfix[key] = kwargs[key]
        for key in postfix.keys():
            if isinstance(postfix[key], Number):
                postfix[key] = self.format_num(postfix[key])
            elif not isinstance(postfix[key], str):
                postfix[key] = str(postfix[key])
        self.postfix = ', '.join(key + self.postfix_sep + postfix[key].strip() for key in postfix.keys())
        if refresh:
            self.refresh()
try:
    get_ipython
except NameError:
    _notebook = False
else:
    from tqdm.notebook import tqdm as _tqdm_notebook_base
    assert issubclass(_tqdm_notebook_base, _tqdm_base)
    class _tqdm_notebook_(_tqdm_notebook_base, _tqdm_):
        set_postfix = _tqdm_.set_postfix
    _notebook = True
from threading import Thread, Lock, RLock
from time import sleep

def none(*args, **kwargs):
    pass

class Tqdm:
    @classmethod
    def _process_print_step_(cls, iterable, kwargs):
        try:
            print_step = kwargs.get('print_step', '1%')
            if isinstance(print_step, str):
                print_step = print_step.strip()
                if print_step[-1] == '%':
                    total = kwargs['total'] if 'total' in kwargs else len(iterable)
                    print_step = int(np.ceil(total/100*float(print_step[:-1])))
                else:
                    print_step = int(print_step)
        except Exception as e:
            import warnings
            warnings.warn(repr(e)+' ; occured in `print_step` processing ; `print_step` defaults to 1')
            print_step = 1
        kwargs['print_step'] = print_step
    @classmethod
    def _process_kwargs_(cls, callable, iterable, kwargs, notebook):
        kwargs.setdefault('leave', True)
#         kwargs.setdefault('ncols', 80)
        kwargs.setdefault('ncols', None)
        kwargs.setdefault('ascii', False)
        rate_format = kwargs.pop('rate_format', None)
        rate_format = (
            ', {rate_fmt}' if rate_format == 'unit'
            else ', {rate_inv_fmt}' if rate_format == 'time'
            else ''
        )
        kwargs.setdefault(
            'bar_format', 
            '{l_bar}{bar:20}|' * (not notebook)
        +   ((desc := kwargs.get('desc', '')) + ': ' * bool(desc)) * bool(notebook) 
        +   ' {n_fmt}/{total_fmt} [{elapsed}<{remaining}%s]{postfix}' % rate_format
        )
        kwargs.setdefault('mininterval', 0.3)
        cls._process_print_step_(iterable, kwargs)
        kwargs['miniters'] = kwargs.pop('print_step')
        kwargs['disable'] = not kwargs.pop('verbose', True)
        kwargs.setdefault('unit', 'it')
        kwargs.setdefault('file', sys.stdout)
        return callable, iterable, kwargs
    def __init__(self, callable=None, iterable=None, notebook=..., **kwargs):
        notebook = bool(_notebook and notebook)
        cls = _tqdm_notebook_ if notebook else _tqdm_
        self._adjust = kwargs.pop('adjust', False)
        self.callable, self.iterable, self.kwargs = self._process_kwargs_(callable, iterable, kwargs, notebook)
        self.tqdm = cls(iterable=self.iterable, **self.kwargs)
        if notebook:
            sleep(0.1)
        self.iter = iter(self.tqdm)
    def update(self, n=1):
        tqdm = self.tqdm
        while tqdm.n + n > tqdm.total:
            tqdm.total = max(int(tqdm.total*1.1), tqdm.total + 1)
            self._adjust = True
        return tqdm.update(n=n)
    def set_postfix(self, ordered_dict=None, refresh=True):
        self.tqdm.set_postfix(ordered_dict=ordered_dict, refresh=refresh)
    def update_close(self, n=1):
        tqdm = self.tqdm
        try:
            return tqdm.update(n=n)
        finally:
            if tqdm.n >= tqdm.total:
                tqdm.close()
    def set(self, n):
        tqdm = self.tqdm
        tqdm.n = n
        self._adjust = tqdm.total is None or n > tqdm.total
        return tqdm.update(0)
    def set_close(self, n):
        tqdm = self.tqdm
        tqdm.n = n
        if n > tqdm.total:
            tqdm.total = n
        tqdm.close()
    def __call__(self, *args, **kwargs):
        y = self.callable(*args, **kwargs) if self.callable else None
        self.tqdm.update()
        return y
    def __iter__(self):
        return self
    def __next__(self):
        return next(self.iter)
    def close(self):
        if self._adjust:
            self.tqdm.total = self.tqdm.n
        self.tqdm.close()
    def __enter__(self):
        return self
    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

class LockedTqdm(Tqdm):
    def __init__(self, callable=None, iterable=None, lock=None, **kwargs):
        super().__init__(callable=callable, iterable=iterable, **kwargs)
        self.lock = Lock() if lock is None else lock
    def update(self, n=1):
        tqdm = self.tqdm
        while tqdm.n + n > tqdm.total:
            tqdm.total = max(int(tqdm.total*1.1), tqdm.total + 1)
        with self.lock:
            return tqdm.update(n=n)
    def update_close(self, n=1):
        tqdm = self.tqdm
        with self.lock:
            try:
                return tqdm.update(n=n)
            finally:
                if tqdm.n >= tqdm.total:
                    tqdm.close()
    def set(self, n):
        tqdm = self.tqdm
        with self.lock:
            tqdm.n = n
            self._adjust = n > tqdm.total
            return tqdm.refresh()
    def set_close(self, n):
        tqdm = self.tqdm
        with self.lock:
            tqdm.n = n
            if n > tqdm.total:
                tqdm.total = n
            tqdm.close()
    def __call__(self, *args, **kwargs):
        y = self.callable(*args, **kwargs) if self.callable else None
        with self.lock:
            self.tqdm.update()
        return y
    def __next__(self):
        with self.lock:
            return next(self.iter)
    def close(self):
        with self.lock:
            self.tqdm.close()


class EmptyTqdm(Tqdm):
    def __init__(self, *args, **kwargs):
        self.iterable, self.callable = kwargs.get('iterable'), kwargs.get('callable')
        try:
            self.iter = iter(self.iterable)
        except TypeError:
            self.iter = None
    def update(self, n=1):
        pass
    def set_postfix(self, ordered_dict=None, refresh=True):
        pass
    def update_close(self, n=1):
        pass
    def set(self, n):
        pass
    def set_close(self, n):
        pass
    def __call__(self, *args, **kwargs):
        if self.callable is not None:
            return self.callable(*args, **kwargs)
    def close(self):
        pass

def tqdm(*args, **kwargs):
    if kwargs.get('verbose', True):
        return Tqdm(*args, **kwargs)
    else:
        return EmptyTqdm(*args, **kwargs)


class TqdmThread(Thread):
    @classmethod
    def _init_tqdm_(cls, kwargs):
        return LockedTqdm(**kwargs) if 'lock' in kwargs else Tqdm(**kwargs)
    def __init__(self, counter=None, verbose=True, **kwargs):
        super().__init__()
        self.verbose = bool(verbose)
        if self.verbose:
            self.tqdm = self._init_tqdm_(kwargs)
            self.counter = counter
            self.mininterval = self.tqdm.kwargs['mininterval']
            self.stop_bool = False
    def run(self):
        if self.verbose:
            n0 = 0
            while True:
                n = self.counter.value
                self.tqdm.update(n-n0)
                n0 = n
                if self.stop_bool:
                    break
                sleep(self.mininterval)
            self.tqdm.close()
    def stop(self):
        self.stop_bool = True
    def __enter__(self):
        if self.verbose:
            self.start()
        return self
    def __exit__(self, exc_type, exc_value, traceback):
        if self.verbose:
            self.stop()
            self.join()

class TqdmManager:
    def __init__(self, lock=None):
        from .idmanager import IdManager
        from collections import OrderedDict
        self._lock = Lock() if lock is None else lock
        self._ids = IdManager(lock=self._lock)
        self._register = OrderedDict()
        self._close = {}
        self._leave = {}
    def open(self, **kwargs):
        with self._lock:
            if 'position' not in kwargs:
                id = self._ids.nextright(lock=False)
            else:
                self._ids.pop(id := kwargs.pop('position'), lock=False)
            self._register[id] = Tqdm(position=id, **kwargs)
            self._close[id] = False
            self._leave[id] = kwargs.get('leave', True)
        return id
    def update(self, id, n=1):
        with self._lock:
            return self._register[id].update(n)
    def set_postfix(self, id, ordered_dict=None, refresh=True):
        with self._lock:
            return self._register[id].set_postfix(ordered_dict=ordered_dict, refresh=refresh)
    def update_close(self, id, n=1):
        with self._lock:
            return self._register[id].update_close(n)
    def set(self, id, n):
        with self._lock:
            return self._register[id].set(n)
    def set_close(self, id, n):
        with self._lock:
            return self._register[id].set_close(n)
    def close(self, id):
        with self._lock:
            self._register[id].tqdm.refresh(nolock=True)
            self._close[id] = True
            if not self._leave[id]:
                self._register[id].close()
                del self._register[id], self._close[id], self._leave[id], self._ids[id]
            if all(self._close.values()):
                for tqdm in self._register.values():
                    tqdm.close()
                from .idmanager import IdManager
                self._ids = IdManager(lock=self._lock)
                self._register.clear()
                self._close.clear()
                self._leave.clear()
    
