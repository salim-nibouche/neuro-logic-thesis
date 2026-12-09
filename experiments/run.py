
# sys.path[0] = os.path.normpath(os.path.join(os.path.dirname(__file__), '..', '..'))
from util import *
import util
import os, sys, argparse, gc
from src.utils.parse import parse_args
from src.logic.tf.tools import _model_register, multi_run
from src.logic.tf.description_logic.dijkstra import _cache

def run(args):
    print('ncpu = %d' % ncpu)
    global_params = getattr(args, 'global')
    if global_params is not None:
        global_params = parse_args(global_params)
    for config in args.config:
        config = parse_args(config) if '=' in config else load(config)
        if not isinstance(config, dict):
            raise TypeError
        if config.get('dir') and args.dir:
            raise ValueError
        if not config.get('dir'):
            config['dir'] = args.dir if args.dir is not None else 'model'
        if args.task is not None and args.task not in ('train', 'eval', 'post_eval'):
            raise ValueError
        config['task'], config['extend'] = args.task, args.extend
        verbose, config['verbose'] = (
            (1, 0) if args.verbose == 1
            else (0, 1) if args.verbose > 1
            else (0, 0)
        )
        multi_run(config, n_runs=args.n_runs, global_params=global_params, verbose=verbose)
    if 'pool' in _cache:
        _cache['pool'].close()
        _cache['pool'].join()
    _cache.clear()

if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=str, nargs='+')
    parser.add_argument("-dir", type=str)
    parser.add_argument("-n_runs", type=int, default=1)
    parser.add_argument("-task", type=str)
    parser.add_argument("-extend", type=int)
    parser.add_argument("-global", type=str)
    parser.add_argument("-verbose", type=int, default=1)
    
    run(parser.parse_args())
    gc.collect()
