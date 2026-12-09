
# sys.path[0] = os.path.normpath(os.path.join(os.path.dirname(__file__), '..', '..'))
from util import *
import os, shutil, argparse
from src.utils.parse import parse_args
from src.logic.tf import tools

def run(args):
    dir = args.dir or 'model'
    global_params = getattr(args, 'global')
    if global_params is not None:
        global_params = parse_args(global_params)
    runs = args.runs
    if runs is not None:
        runs_ = []
        for r in runs.split(','):
            if '-' in r:
                runs_.extend(range(*map(int, r.split('-'))))
            else:
                runs_.append(int(r))
        runs = runs_
    else:
        runs = [0]
    with tools.RLock(os.path.join(dir, 'register.lock')):
        register = tools.load(os.path.join(dir, 'register.pkl'))
        for config in args.config:
            try:
                config = int(config)
            except:
                config = parse_args(config) if '=' in config else load(config)
                if not isinstance(config, dict):
                    raise TypeError
                config = tools._merge_model_params(global_params, config)
                for attr in ('task', 'extend', 'checkpoint_freq', 'verbose', 'tqdm', 'eager', 'fail'):
                    config.pop(attr, None)
                for i in runs:
                    config_i = tools.Config(**tools._populate_seed(config, i))
                    config_i_hash = config_i.serialize()
                    if config_i_hash in register:
                        id_i = register.pop(config_i_hash)
                        with tools.RLock(os.path.join(dir, '%d.lock' % id_i)):
                            try:
                                shutil.rmtree(os.path.join(dir, '%d.checkpoint' % id_i))
                            except FileNotFoundError:
                                pass
                            for file in ('model', 'data', 'config.json', 'history.csv', 'status.json'):
                                try:
                                    os.remove(os.path.join(dir, '%d.%s' % (id_i, file)))
                                except FileNotFoundError:
                                    pass
                        register_df = tools.load(os.path.join(dir, 'register.csv'))
                        tools.save(register_df[register_df['id'] != id_i], os.path.join(dir, 'register.csv'))
            else:
                for c, i in list(register.items()):
                    if i == config:
                        register.pop(c, None)
                with tools.RLock(os.path.join(dir, '%d.lock' % config)):
                    try:
                        shutil.rmtree(os.path.join(dir, '%d.checkpoint' % config))
                    except FileNotFoundError:
                        pass
                    for file in ('model', 'data', 'config.json', 'history.csv', 'status.json'):
                        try:
                            os.remove(os.path.join(dir, '%d.%s' % (config, file)))
                        except FileNotFoundError:
                            pass
                register_df = tools.load(os.path.join(dir, 'register.csv'))
                tools.save(register_df[register_df['id'] != config], os.path.join(dir, 'register.csv'))
        tools.save(register, os.path.join(dir, 'register.pkl'))

if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=str, nargs='+')
    parser.add_argument("-dir", type=str)
    parser.add_argument("-runs", type=str)
    parser.add_argument("-global", type=str)
    
    run(parser.parse_args())
