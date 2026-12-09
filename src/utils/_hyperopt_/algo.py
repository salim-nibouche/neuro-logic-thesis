
import numpy as np, re

from .util import _rows_, _nan_

def str_to_algo(name):
    if not isinstance(name, str):
        raise TypeError
    if name == 'rand':
        return RandomAlgo()
    elif name == 'hyperopt':
        return HyperoptAlgo('tpe')
    elif (match := re.match(r'^hyperopt\((.*?)\)$', name)):
        return HyperoptAlgo(match.group(1))
    else:
        raise ValueError

class Algo:
    def __init__(self, name):
        self._name = name
    def __call__(self, space, trials, running=True):
        raise NotImplementedError
    def suggest(self, space, trials, running=True):
        vals = self(space, trials, running=running)
        rows = _rows_(vals, running)
        activation_vals = {}
        x = space._eval(vals, activation_vals=activation_vals)
        if activation_vals:
            rows['_activation'] = activation_vals
        return x, rows

class HyperoptAlgo(Algo):
    def __init__(self, algo):
        from .hyperopt import get_algo, AllTrialsFailed, fmin
        self._algo = get_algo(algo)
        self._fmin = fmin
        self._AllTrialsFailed = AllTrialsFailed
        super().__init__('hyperopt(%s)' % (
            algo if isinstance(algo, str) 
            else ','.join('='.join(item) for item in algo.items())
        ))
    def _set_prediction_new_(self, x):
        return {'status': 'new'}
    def _set_prediction_running_(self, x):
        return {'status': 'running'}
    def __call__(self, space, trials, running=True):
        hyperopt_trials = trials.hyperopt
        try:
            self._fmin(
                self._set_prediction_running_ if running else self._set_prediction_new_, 
                space.hyperopt, algo=self._algo, max_evals=len(hyperopt_trials)+1,
                trials=hyperopt_trials, rstate=space._rstate, show_progressbar=False,
                return_argmin=False
            )
        except self._AllTrialsFailed:
            pass
        trial = hyperopt_trials._trials[-1]
        vals = {
            key: val[0] if len(val) else _nan_
            for key, val in trial['misc']['vals'].items()
        }
        for name, sgn in space._signature.items():
            if sgn[0] == 'constant':
                if name in vals:
                    raise RuntimeError
                vals[name] = sgn[1]
            elif sgn[0] == 'NaN':
                if name in vals:
                    raise RuntimeError
                vals[name] = _nan_
            elif name not in vals:
                raise RuntimeError
        return vals

class RandomAlgo(Algo):
    def __init__(self):
        super().__init__('rand')
    def __call__(self, space, trials, running=True):
        vals = {}
        nan = set()
        dep = space._dependency
        for name, sgn in space._signature.items():
            if name in nan:
                vals[name] = _nan_
                continue
            sgn_name, *sgn_args = sgn
            match sgn_name:
                case 'constant':
                    value, = sgn_args
                    vals[name] = value
                case 'NaN':
                    assert not sgn_args
                    vals[name] = _nan_
                case 'uniform':
                    min, max = sgn_args
                    vals[name] = space._rstate.uniform(min, max)
                case 'quniform':
                    min, max, step = sgn_args
                    vals[name] = np.round(space._rstate.uniform(min, max) / step) * step
                case 'loguniform':
                    min, max = sgn_args
                    vals[name] = np.exp(space._rstate.uniform(min, max))
                case 'qloguniform':
                    min, max, step = sgn_args
                    vals[name] = np.round(np.exp(space._rstate.uniform(min, max)) / step) * step
                case 'normal':
                    mean, std = sgn_args
                    vals[name] = space._rstate.normal(mean, std)
                case 'qnormal':
                    mean, std, step = sgn_args
                    vals[name] = np.round(space._rstate.normal(mean, std) / step) * step
                case 'lognormal':
                    mean, std = sgn_args
                    vals[name] = np.exp(space._rstate.normal(mean, std))
                case 'qlognormal':
                    mean, std, step = sgn_args
                    vals[name] = np.round(np.exp(space._rstate.normal(mean, std)) / step) * step
                case 'categorical':
                    if len(sgn_args) == 1:
                        n, = sgn_args
                        vals[name] = space._rstate.integers(n)
                    elif len(sgn_args) == 2:
                        n, p = sgn_args
                        vals[name] = space._rstate.choice(n, p=p)
                    else:
                        raise ValueError
                case _:
                    raise ValueError(sgn_name)
            if name in dep:
                value = vals[name]
                nan.update(name_ for name_, i in dep[name].items() if i != value)
        return vals
    
