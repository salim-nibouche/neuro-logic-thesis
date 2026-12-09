
from hyperopt import (
    tpe, anneal, rand, mix,
    hp, fmin, space_eval, trials_from_docs, STATUS_OK, pyll
)
from hyperopt import Trials as Trials_
from hyperopt.exceptions import AllTrialsFailed

from functools import partial

_algo_dic_ = {'tpe':tpe, 'rand': rand, 'anneal':anneal, 'mix':mix}

def get_algo(algo):
    if algo in {'tpe', 'rand', 'anneal'}:
        return _algo_dic_[algo].suggest
    else:
        if isinstance(algo, str):
            algo = dict(item.split('=') for item in algo.split(','))
        if not isinstance(algo, dict):
            raise TypeError
        if not set(algo) <= {'tpe', 'rand', 'anneal'}:
            raise KeyError
        return partial(
            _algo_dic_['mix'].suggest,
            p_suggest=[
                (float(item[1]), _algo_dic_[item[0]].suggest)
                for item in algo.items()
            ]
        )

def _compile_hyperopt_(space):
    if isinstance(space, dict) and 'name' in space and 'space' in space:
        match space['space']:
            case 'uniform' | 'quniform' | 'loguniform' | 'qloguniform':
                args = (space[key] for key in ('min', 'max', 'step') if key in space)
                return getattr(hp, space['space'])(space['name'], *args)
            case 'normal' | 'qnormal' | 'lognormal' | 'qlognormal':
                args = (space[key] for key in ('mean', 'std', 'step') if key in space)
                return getattr(hp, space['space'])(space['name'], *args)
            case 'choice':
                return hp.choice(space['name'], list(map(_compile_hyperopt_, space['choices'])))
            case 'pchoice':
                return hp.pchoice(space['name'], list(zip(space['p'], map(_compile_hyperopt_, space['choices']))))
            case 'activation':
                return space | {
                    key: _compile_hyperopt_(space[key])
                    for key in ('exp', 'args', 'kwargs')
                    if key in space
                }
            case _:
                raise ValueError
    elif isinstance(space, (list, tuple)):
        return space.__class__(map(_compile_hyperopt_, space))
    elif isinstance(space, dict):
        return {key: _compile_hyperopt_(space[key]) for key in space}
    else:
        return space

