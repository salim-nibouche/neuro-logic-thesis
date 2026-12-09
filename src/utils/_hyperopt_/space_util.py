
import numpy as np, re, pickle

from functools import partial
from itertools import chain
from collections import OrderedDict

from ..parse import aeval, atomic_eval, ParenthesisParse, Interpreter, remove_comments

def _compile_space_(space, signature=None, dependency=None):
    kwargs = {'signature': signature, 'dependency': dependency}
    if isinstance(space, dict) and 'name' in space and 'space' in space:
        match space['space']:
            case 'uniform' | 'quniform' | 'loguniform' | 'qloguniform':
                if ('min' not in space or 'max' not in space) and 'range' not in space:
                    raise ValueError
                if 'range' in space and ('min' in space or 'max' in space or 'step' in space):
                    raise ValueError
                match space['space']:
                    case 'uniform' | 'loguniform':
                        if 'range' in space and len(space['range']) != 2:
                            raise ValueError
                        args = space['range'] if 'range' in space else (space['min'], space['max'])
                    case 'quniform' | 'qloguniform':
                        if 'range' in space and len(space['range']) != 3:
                            raise ValueError
                        args = space['range'] if 'range' in space else (space['min'], space['max'], space['step'])
                    case _:
                        raise ValueError
                args = tuple(map(atomic_eval, args))
                if args[0] > args[1]:
                    raise ValueError(space['name'], space['space'], *args)
                if space['name'] in signature:
                    raise ValueError
                signature[space['name']] = (space['space'], *args)
                return {'space': space['space'], 'name': space['name'], **dict(zip(('min', 'max', 'step'), args))}, [space['name']]
            case 'normal' | 'qnormal' | 'lognormal' | 'qlognormal':
                match space['space']:
                    case 'normal' | 'lognormal':
                        if not('mean' in space and 'std' in space):
                            raise ValueError
                        args = (space['mean'], space['std'])
                    case 'qnormal' | 'qlognormal':
                        if not('mean' in space and 'std' in space and 'step' in space):
                            raise ValueError
                        args = (space['mean'], space['std'], space['step'])
                    case _:
                        raise ValueError
                args = tuple(map(atomic_eval, args))
                if space['name'] in signature:
                    raise ValueError
                signature[space['name']] = (space['space'], *args)
                return {'space': space['space'], 'name': space['name'], **dict(zip(('mean', 'std', 'step'), args))}, [space['name']]
            case 'choice':
                if 'choices' not in space:
                    raise ValueError
                choices = space['choices']
                if space['name'] in signature:
                    raise ValueError
                signature[space['name']] = ('categorical', len(choices))
                choices, dep = zip(*map(partial(_compile_space_, **kwargs), choices))
                dependency[space['name']] = dep = OrderedDict((name, index) for index, dep_ in enumerate(dep) for name in dep_)
                return {'space': 'choice', 'name': space['name'], 'choices': list(choices)}, {space['name']: None} | dep 
            case 'pchoice':
                if not('choices' in space and 'p' in space):
                    raise ValueError
                n = len(choices := space['choices'])
                if len(p) != n:
                    raise ValueError
                p = np.asarray(list(map(atomic_eval, space['p'])))
                p = p / np.sum(p)
                if space['name'] in signature:
                    raise ValueError
                signature[space['name']] = ('categorical', n, tuple(p))
                choices, dep = zip(*map(partial(_compile_space_, **kwargs), choices))
                dependency[space['name']] = dep = OrderedDict((name, index) for index, dep_ in enumerate(dep) for name in dep_)
                return {'space': 'pchoice', 'name': space['name'], 'choices': list(choices), 'p': p}, {space['name']: None} | dep 
            case 'activation':
                if 'exp' not in space:
                    raise ValueError
                if 'args' in space and not isinstance(space['args'], list):
                    raise TypeError
                if 'kwargs' in space and not(
                    isinstance(space['kwargs'], dict) and all(
                        isinstance(key, str) and str.isidentifier(key)
                        for key in space['kwargs']
                    )
                ):
                    raise TypeError
                dic = {}
                dep = []
                if key in ('exp', 'args', 'kwargs'):
                    if key in space:
                        subspace, dep_ = _compile_space_(space[key], **kwargs)
                        dic[key] = subspace
                        dep.extend(dep_)
                return {'space': 'activation', 'name': space['name'], **dic}, dep
            case _:
                raise ValueError
    elif isinstance(space, (list, tuple)):
        subspaces, dep = zip(*map(partial(_compile_space_, **kwargs), space))
        return space.__class__(subspaces), list(chain.from_iterable(dep))
    elif isinstance(space, dict):
        dic = {}
        dep = []
        try:
            keys = sorted(space)
        except TypeError:
            keys = sorted(space, key=lambda x: pickle.dumps(x, protocol=3))
        for key in keys:
            subspace, dep_ = _compile_space_(space[key], **kwargs)
            dic[key] = subspace
            dep.extend(dep_)
        return dic, dep
    else:
        return atomic_eval(space), []

def _space_view_(space, centers=None, scale=None, normal=False, fix=None, signature=None, dependency=None):
    fix = () if fix is None else set(centers) if fix is True or fix == 'all' else fix
    kwargs = {'centers': centers, 'scale': scale, 'normal': normal, 'fix': fix, 'signature': signature, 'dependency': dependency}
    if isinstance(space, dict) and 'name' in space and 'space' in space:
        match space['space']:
            case 'uniform' | 'quniform' | 'loguniform' | 'qloguniform':
                if space['name'] in fix:
                    if centers is None:
                        raise ValueError
                    signature[space['name']] = ('constant', centers[space['name']])
                    return centers[space['name']]
                if scale is not None and centers is not None and space['name'] in centers:
                    min_, max_ = space['min'], space['max']
                    rng = (max_ - min_) * scale / 2
                    center = centers[space['name']]
                    if 'log' in space['space']:
                        center = np.log(center)
                    if center < min_ or center > max_:
                        print('center out of range :', [min_, center, max_])
                        center = max(min(center, max_), min_)
                    if normal:
                        space = space.copy()
                        del space['min'], space['max']
                        space['space'] = space['space'].replace('uniform', 'normal')
                        space['mean'], space['std'] = center, rng
                        signature[space['name']] = (space['space'], center, rng) + ((space['step'],) if 'step' in space else ())
                        return space
                    min_, max_ = (max(center-rng, min_), min(center+rng, max_))
                    signature[space['name']] = (space['space'], min_, max_) + ((space['step'],) if 'step' in space else ())
                    return space | {'min': min_, 'max': max_}
                return space
            case 'normal' | 'qnormal' | 'lognormal' | 'qlognormal':
                if space['name'] in fix:
                    if centers is None:
                        raise ValueError
                    signature[space['name']] = ('constant', centers[space['name']])
                    return centers[space['name']]
                return space
            case 'choice' | 'pchoice':
                if 'choices' not in space:
                    raise ValueError
                if centers is not None and space['name'] in fix:
                    i = int(centers[space['name']])
                    signature[space['name']] = ('constant', i)
                    for name, j in dependency[space['name']].items():
                        if j != i:
                            signature[name] = ('NaN',)
                    return _space_view_(space['choices'][i], **kwargs)
                return space | {'choices' : list(map(partial(_space_view_, **kwargs), space['choices']))}
            case 'activation':
                return space | {
                    key: _space_view_(space[key], **kwargs) 
                    for key in ('exp', 'args', 'kwargs') if key in space
                }
            case _:
                raise ValueError
    elif isinstance(space, (list, tuple, set)):
        return space.__class__(map(partial(_space_view_, **kwargs), space))
    elif isinstance(space, dict):
        return {key: _space_view_(space[key], **kwargs) for key in space}
    else:
        return space

def parse_space(args, i=''):
    if isinstance(args, list) and any(isinstance(arg,str) for arg in args):
        return parse_space(list(map(ParenthesisParse,args)), i)
    elif isinstance(args, list) and all(re.match(r'\s*\w+\s*=',arg.x) for arg in args):
        args = (arg.split('=',1) for arg in args)
        return {key.x.strip(): parse_space(val.strip(), i+str(j)) for j,(key,val) in enumerate(args)}
    elif isinstance(args, list):
        return [parse_space(arg.strip(), i+str(j)) for j,arg in enumerate(args)]
    elif isinstance(args, str):
        return parse_space(ParenthesisParse(remove_comments(args)), i)
    elif isinstance(args, ParenthesisParse):
        if '|' in args.x:
            return {'space':'choice', 'name':i, 'choices':[parse_space(arg.strip(), i+str(j)) for j,arg in enumerate(args.split('|'))]}
        elif args.x.strip() == '':
            return []
        elif ',' in args.x:
            args = args.split(',')
            if args[-1].x.strip() == '':
                args = args[:-1]
            return parse_space(args, i)
        elif re.match(r'\s*\w+\s*=',args.x):
            return parse_space([args], i)
        elif ':' in args.x:
            space, *params = map(ParenthesisParse.expand_all, args.split(':'))
            return {'space':space, 'name':i, 'range': list(map(aeval, params))}
        elif args.is_parenthesis():
            return parse_space(args.expand().strip(), i)
        else:
            return atomic_eval(args.expand_all().strip())
    else:
        raise ValueError(args)

def _eval_(space, vals, activation_vals=None):
    cache = dict(vals=vals, activation_vals=activation_vals)
    if isinstance(space, dict) and 'name' in space and 'space' in space:
        match space['space']:
            case (
                'uniform' | 'quniform' | 'loguniform' | 'qloguniform' 
            |   'normal' | 'qnormal' | 'lognormal' | 'qlognormal'
            ):
                return vals[space['name']]
            case 'choice' | 'pchoice':
                return _eval_(space['choices'][int(vals[space['name']])], **cache)
            case 'activation':
                exp = _eval_(space['exp'], **cache)
                args = _eval_(space.get('args', []), **cache)
                kwargs = _eval_(space.get('kwargs', {}), **cache)
                aeval = Interpreter(
                    usersyms={'args':args, 'kwargs':kwargs}
                )
                exp = re.sub(r'#(\d+)', lambda group: 'args[%d]'%(int(group[1])-1), exp)
                exp = re.sub(r'#(\w+)', lambda group: 'kwargs["%s"]'%group[1], exp)
                result = aeval(exp)
                if activation_vals is not None:
                    activation_vals[space['name']] = result
                return result
            case _:
                raise ValueError
    elif isinstance(space, (list, tuple)):
        return space.__class__(map(partial(_eval_, **cache), space))
    elif isinstance(space, dict):
        return {key: _eval_(subspace, **cache) for key, subspace in space.items()}
    else:
        return space

