
import numpy as np, pandas as pd, json, time, inspect
from datetime import datetime
from functools import update_wrapper
from collections import OrderedDict

from .._small_functions_ import deep_copy, batch_generator
from ..tqdm import tqdm
from ..file_lock import file_op
from ..multiprocessing import mp_imap, mp_qmap, Queue, Pool, Empty, get_context
from ..resource import resource_time_hash

from .util import locked_method, pop_lock_kwargs
from .space_util import _compile_space_, _space_view_, parse_space, _eval_
from .algo import str_to_algo
from .window import _default_window_callback_

class Space:
    
    from .trials import Trials
    
    def __init__(
            self, json, algo='hyperopt', rstate=None
        ):
        self._json_space = deep_copy(json)
        self._signature = OrderedDict()
        self._dependency = {}
        self._space, _ = _compile_space_(
            self._json_space, signature=self._signature, dependency=self._dependency
        )
        self._algo = str_to_algo(algo)
        self._rstate = np.random.default_rng(rstate)
        self.algo = self._algo._name    
    @property
    def dim(self):
        return len(self._signature)
    
    @property
    def vars(self):
        return list(self._signature)
    
    @staticmethod
    def from_str(str):
        return Space(parse_space(str))
    
    def copy(self):
        return self()
    
    def __call__(self, **kwargs):
        other = object.__new__(type(self))
        other._json_space = deep_copy(self._json_space)
        try:
            other.algo = kwargs.pop('algo')
        except KeyError:
            other.algo = self.algo
        other._algo = str_to_algo(other.algo)
        try:
            other._rstate = kwargs.pop('rstate')
        except KeyError:
            other._rstate, = self._rstate.spawn(1)
        other._signature = self._signature.copy()
        other._dependency = deep_copy(self._dependency)
        if kwargs:
            other._space = _space_view_(
                self._space, signature=other._signature, 
                dependency=other._dependency, **kwargs
            )
        else:
            other._space = deep_copy(self._space)
        return other
    
    def centers(self):
        centers = {}
        for name, (sgn_name, *sgn_args) in self._signature.items():
            match sgn_name:
                case 'uniform' | 'quniform':
                    centers[name] = sum(sgn_args[:2]) / 2
                case 'loguniform' | 'qloguniform':
                    centers[name] = np.exp(sum(sgn_args[:2]) / 2)
                case 'normal' | 'qnormal':
                    centers[name] = sgn_args[0]
                case 'lognormal' | 'qlognormal':
                    centers[name] = np.exp(sgn_args[0])
                case _:
                    pass
        return centers
    
    def __str__(self):
        args = '\n'.join('\t'+line for line in json.dumps(self._signature, indent=4).split('\n'))
        args += ',\n\talgo=(%s)' % self.algo if ',' in self.algo else ',\n\talgo=%s' % self.algo
        return "Space(\n%s\n)" % args
    
    def __repr__(self):
        return "<%s at 0x%x | dim=%d, algo=%s>" % (
            type(self).__name__, id(self), len(self._signature), self.algo
        )
    
    @property
    def hyperopt(self):
        try:
            return self._hyperopt
        except AttributeError:
            from .hyperopt import _compile_hyperopt_
            self._hyperopt = hyperopt = _compile_hyperopt_(self._space)
            return hyperopt
    
    def best(self, trials):
        return trials.best_tid
    
    def suggest(self, trials, running=True):
        if not isinstance(trials, type(self).Trials):
            raise TypeError
        if running:
            suspended = trials.result['status'] == 'suspended'
            if suspended.any():
                tid = suspended[suspended].index[0]
                if running:
                    trials.update(tid, _result={'status' : 'running'})
                return tid, self.eval(trials.vals.loc[tid]), trials[tid]
        x, rows = self._algo.suggest(self, trials, running)
        tid = trials.insert(-1, **rows)
        return tid, x, rows
    
    class _wrap_objective:
        def __init__(self, objective):
            self._objective = objective
            try:
                inspect.signature(objective).bind(None, trial=None)
            except TypeError:
                self._trial_arg = False
            else:
                try:
                    inspect.signature(objective).bind(None)
                except TypeError:
                    raise TypeError('invalid objective function %r' % objective)
                self._trial_arg = True
            update_wrapper(self, objective)
        def __call__(self, x, trial):
            return self._objective(x, trial=trial) if self._trial_arg else self._objective(x)
    
    def train(self, objective, trials, epochs=1, window_callback=None, n_jobs=1, verbose=1, pchild_method=None):
        if not isinstance(trials, type(self).Trials):
            raise TypeError
        if window_callback is None:
            window_callback = _default_window_callback_
        objective = type(self)._wrap_objective(objective)
        if n_jobs == 1:
            with tqdm(total=epochs, verbose=verbose, print_step=1) as _t_:
                for _ in range(epochs):
                    #>1> train: window
                    window = window_callback(trials)
                    #<1> train: suggest
                    x = self(**window).suggest(trials)
                    #<1> train: train step
                    tid, result = _train_step_(x + (window,), objective)
                    #<1> train: update
                    trials.update(tid, **result)
                    #<1<
                    _t_.update()
        else:
            with mp_qmap(
                _train_step_, const_args=(objective,),
                out_queue=True, semaphore=n_jobs, method=pchild_method,
                timeout=0.03, verbose=verbose, print_step=1, total=epochs
            ) as scope:
                semaphore, inqueue, outqueue = scope.semaphore, scope.input, scope.output
                epoch = 0
                while epoch < epochs:
                    semaphore.acquire()
                    if not inqueue.empty():
                        semaphore.release()
                        time.sleep(0.03)
                        continue
                    _update_from_queue_(trials, outqueue)
                    window = window_callback(trials)
                    inqueue.put(self(**window).suggest(trials) + (window,))
                    epoch += 1
                    semaphore.release()
            _update_from_queue_(trials, outqueue)
    
    from .store import suggest_from_file
    
    @locked_method(lock=True)
    def train_on_file(
            self, objective, path, epochs=1, window_callback=None, 
            n_jobs=1, chunksize=1, pchild_method=None, initialize=None, verbose=1, seed=None, **kwargs
        ):
        if seed is None:
            seed = abs(resource_time_hash())
        lock_kwargs = pop_lock_kwargs(kwargs)
        objective = type(self)._wrap_objective(objective)
        _t_ = (
            get_context(pchild_method).Server().tqdm(total=epochs) 
            if verbose and n_jobs > 1 
            else tqdm(total=epochs, verbose=verbose)
        )
        try:
            try:
                cache = {'trials': type(self).Trials.load(path, tables=[], **(lock_kwargs | {'id': 'read'}))}
            except Exception:
                type(self).Trials().save(path, if_exists='abort', **lock_kwargs)
                cache = {'trials': type(self).Trials.load(path, tables=[], **(lock_kwargs | {'id': 'read'}))}
            list(mp_imap(
                _train_on_file_, list(batch_generator(range(epochs), chunksize)),
                const_args=(self, objective, path, window_callback, cache, _t_, kwargs, lock_kwargs),
                initializer=_init_space_, initargs=(self, window_callback, seed, initialize),
                processes=n_jobs, chunksize=1, method=pchild_method
            ))
        finally:
            _t_.close()
            if hasattr(_t_, '_manager'):
                _t_._manager.close()
    
    def _eval(self, vals, activation_vals=None):
        return _eval_(self._space, vals, activation_vals=activation_vals)
    
    def eval(self, item):
        if isinstance(item, type(self).Trials):
            _eval, _vals = self._eval, item.vals
            return {tid: _eval(_vals.loc[tid].to_dict()) for tid in item.tid}
        elif isinstance(item, dict):
            return self._eval(item)
        elif isinstance(item, pd.Series):
            return self._eval(item.to_dict())
        raise TypeError(
            'cannot evaluate item of type %s' % type(item).__name__
        +   ' ; allowed types: Trials, dict, Series'
        )

def _is_valid_table_name_(name):
    return name == '_result' or (
        isinstance(name, str) and name.isidentifier() and name[:1] != '_'
    )

def _process_result_(result):
    if not isinstance(result, dict):
        result = {'loss': result, 'status': 'ok'}
    if isinstance(result, dict) and '_result' not in result:
        result.setdefault('status', 'ok')
        result = {'_result': result}
    valid_names = set(filter(_is_valid_table_name_, result))
    if len(valid_names) < len(result):
        from ..debug import _LOGGER_
        _LOGGER_.warning(
            'only public identifier names are allowed for user tables\n'
            'invalid names ignored: %r' % (set(result)-valid_names,)
        )
        result = {name: row for name, row in result.items() if name in valid_names}
    return result

def _train_step_(item, objective):
    tid, x, trial, window = item
    time_begin = time.perf_counter()
    try:
        result = objective(x, trial)
    except Exception as e:
        import traceback
        from ..debug import _LOGGER_
        from textwrap import shorten
        tr = traceback.format_exc()
        _LOGGER_.warning('%s: %s\n%s' % (e.__class__.__name__, e, tr))
        msg = [str(e.__class__.__name__), str(e), str(tr)]
        for i, s in zip(range(3), (30,30,-300)):
            msg[i] = shorten(msg[i], s) if s > 0 else shorten(msg[i][::-1], -s)[::-1]
        result = {'_result': {'status': 'fail', 'raise': '%s: %s\n%s' % tuple(msg)}}
    else:
        result = _process_result_(result)
    result['_result']['time'] = (
        time.perf_counter() - time_begin 
    +   (0 if trial is None else trial['_result'].get('time', 0))
    )
    if window:
        result['_result']['window'] = json.dumps(window)
    return tid, result

def _update_from_queue_(trials, queue):
    while True:
        try:
            tid, result = queue.get(False)
        except Empty:
            break
        trials.update(tid, **result)
        del tid, result

def _init_space_(space, callback, seed, initialize):
    from ..globals import get_global_key
    try:
        process_num = get_global_key('process_num')
    except KeyError:
        process_num = 0
    seed = (seed * (1 + process_num)) % (2**32)
    space._rstate = np.random.default_rng(seed)
    if hasattr(callback, 'rstate'):
        callback.rstate, = space._rstate.spawn(1)
    if initialize is not None:
        initialize()

def _train_on_file_(chunk, self, objective, path, window_callback, cache, _t_, kwargs, lock_kwargs):
    results = []
    for x in self.suggest_from_file(path, window_callback=window_callback, size=len(chunk), cache=cache, **lock_kwargs):
        if len(x) == 3:
            x = x + (None,)
        results.append(_train_step_(x, objective))
        _t_.update()
    type(self).Trials.update_on_file(path, *results, **kwargs, **lock_kwargs)

