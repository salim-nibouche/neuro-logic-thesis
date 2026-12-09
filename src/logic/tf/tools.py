
import os, tensorflow as tf, numpy as np, pandas as pd, types, threading, warnings, traceback
from tensorflow import keras

from .util import partial, rpartial, identity, hashable, get_context, save, load, RLock, tqdm as _tqdm_
from .util.dataset import Dataset
from .model import Nest, VARIABLE, optimizer as optimizers, loss as losses

_model_register = dict()
_data_register = dict()

def register_model(name=None, constructor=None):
    if constructor is None:
        if callable(name):
            return register_model()(name)
        def decorator(fun):
            register_model(name if name is not None else fun.__name__, fun)
            return fun
        return decorator
    if not (isinstance(name, str) and callable(constructor)):
        raise TypeError
    if name in _model_register:
        warnings.warn('model `%s` already registered' % name)
    _model_register[name] = constructor

def register_data(name=None, constructor=None):
    if constructor is None:
        if callable(name):
            return register_data()(name)
        def decorator(fun):
            register_data(name if name is not None else fun.__name__, fun)
            return fun
        return decorator
    if not (isinstance(name, str) and callable(constructor)):
        raise TypeError
    if name in _data_register:
        warnings.warn('data `%s` already registered' % name)
    _data_register[name] = constructor

class Config:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)
    @classmethod
    def _serialize(cls, obj):
        if isinstance(obj, (list, tuple)):
            return tuple(map(cls._serialize, obj))
        if isinstance(obj, dict):
            return frozenset(map(cls._serialize, obj.items()))
        if hashable(obj):
            return obj
        raise TypeError
    def serialize(self):
        return type(self)._serialize(dict(self.__dict__))
    @classmethod
    def _populate_row(cls, obj, path, cache):
        if isinstance(obj, dict):
            for key, val in obj.items():
                cls._populate_row(val, '/'.join([path, str(key)]), cache)
        else:
            cache[path] = obj
    def pandas(self):
        row = {}
        type(self)._populate_row(dict(self.__dict__), '', row)
        return pd.Series(row)
    @classmethod
    def _json(cls, obj):
        if isinstance(obj, (list, tuple)):
            return tuple(map(cls._json, obj))
        if isinstance(obj, dict):
            return {str(key): cls._json(val) for key, val in obj.items()}
        if isinstance(obj, (set, frozenset)):
            return (tuple if isinstance(obj, frozenset) else list)(sorted(obj))
        if isinstance(obj, (np.number, np.str_, np.bool_, np.ndarray)):
            return obj.tolist()
        if isinstance(obj, (bool, int, float, str)):
            return obj
        return repr(obj)
    def json(self):
        return type(self)._json(dict(self.__dict__))

def _initialize_dir(dir, config, extend):
    config_hash = config.serialize()
    status = None
    epochs = config.epochs
    try:
        os.mkdir(dir)
    except FileExistsError:
        pass
    with RLock(os.path.join(dir, 'register.lock')):
        try:
            register = load(os.path.join(dir, 'register.pkl'))
        except FileNotFoundError:
            register = {}
        if extend and Config(**(config.__dict__ | dict(epochs=config.epochs + extend))).serialize() in register:
            config = Config(**(config.__dict__ | dict(epochs=config.epochs + extend)))
            config_hash = config.serialize()
            epochs = config.epochs
            extend = None
        if config_hash in register:
            config_id = register[config_hash]
        else:
            if extend is not None:
                raise ValueError
            register[config_hash] = config_id = max(register.values(), default=-1) + 1
            save(register, os.path.join(dir, 'register.pkl'), safe=True)
        if extend is not None:
            del register[config_hash]
            config = Config(**(config.__dict__ | dict(epochs=config.epochs + extend)))
            config_hash = config.serialize()
            register[config_hash] = config_id
            save(register, os.path.join(dir, 'register.pkl'), safe=True)
        with RLock(os.path.join(dir, '%d.lock' % config_id)):
            try:
                status = load(os.path.join(dir, '%s.status.json' % config_id))
            except FileNotFoundError:
                if extend is not None:
                    raise ValueError
                status = {'build': False, 'train': False, 'eval': False, 'post_eval': False, 'checkpoint': None}
                save(status, os.path.join(dir, '%s.status.json' % config_id))
            if not os.path.isfile(os.path.join(dir, '%s.config.json' % config_id)) or extend is not None:
                save(config.json(), os.path.join(dir, '%s.config.json' % config_id), safe=True)
            try:
                config_register = load(os.path.join(dir, 'register.csv'))
            except FileNotFoundError:
                if extend is not None:
                    raise ValueError
                config_register = pd.DataFrame()
            if not len(config_register) or not (config_register['id'] == config_id).any() or extend is not None:
                config_register = pd.concat([config_register, config.pandas().to_frame(name=config_id).T.reset_index(names=['id'])], axis=0)
                save(config_register[~config_register['id'].duplicated(keep='last')], os.path.join(dir, 'register.csv'), safe=True)
            if extend is not None:
                if not status['train']:
                    raise ValueError
                status['train'] = False
                status['checkpoint'] = -1
                save(status, os.path.join(dir, '%s.status.json' % config_id))
    return config, config_id, status, extend, epochs

def _process_dataset(data, epochs, steps_per_epoch, batch_size, shuffle, repeat, seed):
    if data is None:
        return
    if not isinstance(data, tf.data.Dataset):
        size = next(map(len, tf.nest.flatten(data)))
        data = tf.data.Dataset.from_tensor_slices(data)
        if shuffle:
            data = data.shuffle(size, seed=seed)
        if batch_size is not None:
            data = data.batch(batch_size)
        data.steps_per_epoch = (
            steps_per_epoch if steps_per_epoch is not None 
            else 1 if batch_size is None 
            else int(np.ceil(size / batch_size))
        )
    elif steps_per_epoch is not None:
        data.steps_per_epoch = steps_per_epoch
    if repeat is not None:
        data = Dataset.repeat(data, repeat)
    return Dataset.populate(data, epochs=epochs)

def _build_data(
    m, data_type, data_kwargs, 
    build, epochs, steps_per_epoch, batch_size, shuffle, repeat, seed
):
    data_dev = data_test = None
    if data_type is None:
        data_type = (
            'file' if set(data_kwargs) == {'path'} 
            else 'dataset' if hasattr(type(m), 'dataset') 
            else 'raw'
        )
    if isinstance(data_type, str) and data_type not in ('raw', 'dataset'):
        data_type = _data_register[data_type]
    if callable(data_type):
        data = data_type(**data_kwargs)
    elif data_type == 'raw':
        data = m.generate_data(**data_kwargs)
    elif data_type == 'dataset':
        data = m.dataset(**data_kwargs)
    elif data_type == 'file':
        data = Nest.load(data_kwargs['path'])
    else:
        raise NotImplementedError
    if isinstance(data, (list, tuple)) and all(
        (isinstance(_, (tuple, list)) and len(_) == 2) 
        or isinstance(_, tf.data.Dataset) 
        for _ in data
    ):
        if len(data) == 2:
            data, data_test = data
        elif len(data) == 3:
            data, data_dev, data_test = data
        else:
            raise ValueError
    data = _process_dataset(data, epochs, steps_per_epoch, batch_size, shuffle, repeat, seed)
    data_dev = _process_dataset(data_dev, 1, None, batch_size, False, None, None)
    data_test = _process_dataset(data_test, 1, None, batch_size, False, None, None)
    return data, data_dev, data_test

def _instanciate_model(model, model_kwargs, data_type, data_kwargs):
    if isinstance(model, str):
        model = _model_register[model]
    m = model(**model_kwargs)
    if isinstance(m, (list, tuple)):
        m, _data = m
        if callable(data_type) or data_kwargs:
            raise ValueError
        data_type = partial(identity, _data)
        data_kwargs = dict()
    if not isinstance(m, keras.Model):
        raise TypeError
    return m, data_type, data_kwargs

def _build_model(
    model, model_kwargs, data_type, data_kwargs, 
    build, validate, epochs, steps_per_epoch, batch_size, shuffle, repeat, seed,
    lr, optimizer, loss, metrics, dir, config_id, status, task, extend
):
    force = (status['train'] or status.get('checkpoint')) and task == 'post_eval'
    if dir is not None and status['build'] and not force:
        with RLock(os.path.join(dir, '%d.lock' % config_id)):
            if status.get('checkpoint') in (-1, None):
                m = Nest.load(os.path.join(dir, '%s.model' % config_id))
            elif os.path.isfile(os.path.join(dir, '%s.checkpoint' % config_id, '%d.weight' % status['checkpoint'])):
                weights, history = Nest.load(os.path.join(dir, '%s.checkpoint' % config_id, '%d.weight' % status['checkpoint']))
                m = Nest.load(os.path.join(dir, '%s.model' % config_id))
                for v, v_new in zip(m.nest[VARIABLE], weights, strict=True):
                    assert v.id == v_new.id
                    v.assign(v_new.value)
                m.history.history = pd.DataFrame(history).set_index('epoch')
            else:
                m = Nest.load(os.path.join(dir, '%s.checkpoint' % config_id, '%d.model' % status['checkpoint']))
            if not isinstance(m, keras.Model):
                raise TypeError
            data, data_dev, data_test = Nest.load(os.path.join(dir, '%s.data' % config_id))
        if extend is not None:
            assert status.get('checkpoint') == -1
            if data.cardinality() != m.optimizer.iterations.numpy():
                raise RuntimeError
            Nest.save((data, data_dev, data_test), os.path.join(dir, '%s.checkpoint' % config_id, '%d.data' % data.cardinality()))
            m0, data_type, data_kwargs = _instanciate_model(
                model, model_kwargs, data_type, data_kwargs
            )
            data2, _, _ = _build_data(
                m0, data_type, data_kwargs, 
                build, epochs + extend, steps_per_epoch, batch_size, shuffle, repeat, seed
            )
            data = Dataset.concatenate(data, Dataset.populate(Dataset.slice(data2, start=data.cardinality())))
            data = Dataset.populate(data)
            with RLock(os.path.join(dir, '%d.lock' % config_id)):
                Nest.save((data, data_dev, data_test), os.path.join(dir, '%s.data' % config_id))
        return m, data, data_dev, data_test
    m, data_type, data_kwargs = _instanciate_model(
        model, model_kwargs, data_type, data_kwargs
    )
    data, data_dev, data_test = _build_data(
        m, data_type, data_kwargs, 
        build, epochs, steps_per_epoch, batch_size, shuffle, repeat, seed
    )
    if build:
        m.build(data.build_shape if hasattr(data, 'build_shape') else next(iter(data)).shape)
    if isinstance(lr, (tuple, dict)):
        lr = optimizers.get_schedule(lr)
    if isinstance(optimizer, str):
        optimizer = dict(name=optimizer)
    if isinstance(optimizer, dict):
        optimizer = dict(**optimizer, learning_rate=lr)
    optimizer = optimizers.get_optimizer(optimizer)
    if loss is not None:
        if isinstance(loss, list):
            weights = None
            if all(isinstance(_, list) and len(_) == 2 for _ in loss):
                loss, weights = zip(*loss)
            loss = losses.LossSum(list(map(losses.get_loss, loss)), weights=weights)
        else:
            loss = losses.get_loss(loss)
    if metrics is not None:
        metrics = list(map(losses.get_metric, metrics))
    m.compile(optimizer=optimizer, loss=loss, metrics=metrics if validate else None)
    try:
        history = m.history
    except AttributeError:
        m.history = history = types.SimpleNamespace()
    if not hasattr(history, 'eval'):
        history.eval = dict()
    if not hasattr(history, 'history'):
        history.history = pd.DataFrame(index=pd.Index([], name='epoch'))
    if dir is not None and not force:
        assert not status['build'] and not status['train']
        with RLock(os.path.join(dir, '%d.lock' % config_id)):
            Nest.save(m, os.path.join(dir, '%s.model' % config_id))
            Nest.save((data, data_dev, data_test), os.path.join(dir, '%s.data' % config_id))
            save(
                load(os.path.join(dir, '%s.status.json' % config_id)) | dict(build=True), 
                os.path.join(dir, '%s.status.json' % config_id)
            )
    return m, data, data_dev, data_test

class ModelCheckpoint(keras.callbacks.Callback):
    def __init__(self, dir, id, *, save_freq=1, save_weights_only=True):
        super().__init__()
        self.dir = dir
        self.id = id
        self.save_freq = save_freq
        self.save_weights_only = save_weights_only
        if save_freq and not os.path.isdir(os.path.join(self.dir, '%s.checkpoint' % self.id)):
            os.mkdir(os.path.join(self.dir, '%s.checkpoint' % self.id))
    def _save_model(self):
        step = int(self.model.optimizer.iterations.numpy())
        with RLock(os.path.join(self.dir, '%d.lock' % self.id)):
            if self.save_weights_only:
                history = {key: tf.constant(val) for key, val in self.model.history.history.to_dict('list').items()}
                history['epoch'] = tf.constant(self.model.history.history.index)
                Nest.save(
                    (self.model.nest[VARIABLE], history),
                    os.path.join(self.dir, '%s.checkpoint' % self.id, '%d.weight' % step), 
                    safe=True
                )
            else:
                Nest.save(
                    self.model, 
                    os.path.join(self.dir, '%s.checkpoint' % self.id, '%d.model' % step), 
                    safe=True
                )
            save(
                load(os.path.join(self.dir, '%s.status.json' % self.id)) | dict(checkpoint=step), 
                os.path.join(self.dir, '%s.status.json' % self.id),
                safe=True
            )
    def on_epoch_end(self, epoch, logs=None):
        if self.save_freq and (epoch + 1) % self.save_freq == 0:
            self._save_model()

class History(keras.callbacks.History):
    def __init__(self, *, steps_per_epoch=None, initial_history=None):
        keras.callbacks.Callback.__init__(self)
        self.steps_per_epoch = steps_per_epoch
        self.history = (
            initial_history if initial_history is not None 
            else pd.DataFrame(index=pd.Index([], name='epoch'))
        )
        self._initial = len(self.history)
    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        epoch = (
            self._initial + epoch if self.steps_per_epoch is None
            else int(self.model.optimizer.iterations.numpy()) / self.steps_per_epoch
        )
        self.history = pd.concat([
            self.history, 
            pd.Series(logs).to_frame(epoch).T.rename_axis(index='epoch')
        ], axis=0)
        self.model.history = self

def run(
    model, model_kwargs=None, data_type=None, data_kwargs=None, build=False, 
    lr=0.1, optimizer='rmsprop', metrics=None, loss=None,
    epochs=10, sub_epochs=1, steps_per_epoch=None, batch_size=128, shuffle=True, repeat=None, seed=None,
    validate=frozenset(), validation_freq=1, evaluate=frozenset(), post_evaluate=False,
    task=None, dir=None, extend=None, checkpoint_freq=1, verbose=0, tqdm=None, eager=False, fail=False
):
    if model_kwargs is None: model_kwargs = {}
    if data_kwargs is None: data_kwargs = {}
    if data_type is None: data_type = 'dataset' if not isinstance(model, type) or hasattr(model, 'dataset') else 'raw'
    validate = frozenset(validate)
    evaluate = frozenset(evaluate)
    if not(validate | evaluate <= {'train', 'dev', 'test'}):
        raise ValueError
    if task is not None and dir is None:
        raise ValueError
    if extend is not None and dir is None:
        raise ValueError
    config = locals()
    del config['dir'], config['task'], config['extend'], config['checkpoint_freq'], config['verbose'], config['tqdm'], config['eager'], config['fail']
    config = Config(**config)
    config_id = status = None
    if dir is not None:
        config, config_id, status, extend, epochs = _initialize_dir(dir, config, extend)
        if extend is not None and status is not None and status['train'] and status['eval'] and status['post_eval']:
            with RLock(os.path.join(dir, '%d.lock' % config_id)):
                m = Nest.load(os.path.join(dir, '%s.model' % config_id))
                data, data_dev, data_test = Nest.load(os.path.join(dir, '%s.data' % config_id))
            return (data, data_dev, data_test), m
    if task == 'eval' and not status['train']:
        raise ValueError
    if task is None and dir is not None and not status['train'] and not status['post_eval'] and status.get('checkpoint'):
        raise ValueError
    functions_run_eagerly = tf.config.functions_run_eagerly()
    tf.config.run_functions_eagerly(eager)
    m, data, data_dev, data_test = _build_model(
        model, model_kwargs, data_type, data_kwargs, 
        build, validate, epochs, steps_per_epoch, batch_size, shuffle, repeat, seed,
        lr, optimizer, loss, metrics, dir, config_id, status, task, extend
    )
    fit_kwargs = {}
    if extend is not None:
        epochs += extend
    try:
        steps_per_epoch = getattr(data, 'steps_per_epoch', None)
        if steps_per_epoch is None and sub_epochs != 1:
            raise ValueError
        _steps_per_epoch = None
        if steps_per_epoch is not None and steps_per_epoch != 0:
            if sub_epochs > steps_per_epoch:
                sub_epochs = steps_per_epoch
            _steps_per_epoch = int(np.ceil(steps_per_epoch / sub_epochs))
        if 'dev' in validate and 'test' in validate:
            raise ValueError
        for k, d in (('dev', data_dev), ('test', data_test)):
            if k in validate:
                if d is None:
                    raise ValueError
                fit_kwargs['validation_data'] = d
        eval_0 = None
        if post_evaluate:
            if (task is None or task == 'post_eval') and (dir is None or not status['post_eval']):
                if verbose: print('--- Post-Evaluation: ---')
                history = m.history
                eval_0 = m.evaluate(data, steps=_steps_per_epoch, verbose=verbose, return_dict=True)
                if 'dev' in validate or 'test' in validate:
                    eval_0.update(
                        ('val_%s' % key, val) for key, val in
                        m.evaluate(data_dev if 'dev' in validate else data_test, verbose=verbose, return_dict=True).items()
                    )
                m.history = history
                if dir is not None:
                    with RLock(os.path.join(dir, '%d.lock' % config_id)):
                        try:
                            history = load(os.path.join(dir, '%s.history.csv' % config_id)).set_index('epoch')
                        except FileNotFoundError:
                            history = pd.DataFrame(index=pd.Index([], name='epoch'))
                        history = pd.concat([pd.DataFrame([eval_0], index=pd.Index([0], name='epoch')), history], axis=0)
                        duplicated = history.index.duplicated(keep='first')
                        history = history[~duplicated]
                        save(history.reset_index(), os.path.join(dir, '%s.history.csv' % config_id), safe=True)
                        save(
                            load(os.path.join(dir, '%s.status.json' % config_id)) | dict(post_eval=True), 
                            os.path.join(dir, '%s.status.json' % config_id)
                        )
            else:
                if dir is not None:
                    with RLock(os.path.join(dir, '%d.lock' % config_id)):
                        try:
                            eval_0 = load(os.path.join(dir, '%s.history.csv' % config_id)).set_index('epoch').loc[0].to_dict()
                        except (FileNotFoundError, KeyError):
                            pass
        elif dir is not None and not status['post_eval']:
            with RLock(os.path.join(dir, '%d.lock' % config_id)):
                save(
                    load(os.path.join(dir, '%s.status.json' % config_id)) | dict(post_eval=True), 
                    os.path.join(dir, '%s.status.json' % config_id)
                )
        if (task is None or task == 'train') and (dir is None or not status['train']):
            if verbose: print('--- Training: ---')
            if status.get('checkpoint') is not None:
                if steps_per_epoch is None:
                    raise ValueError
                history_checkpoint = m.history
                if status['checkpoint'] == -1:
                    status['checkpoint'] = int(m.optimizer.iterations.numpy())
                if status['checkpoint'] != m.optimizer.iterations.numpy():
                    raise ValueError
                data = Dataset.populate(Dataset.slice(data, start=status['checkpoint']))
                epochs = int(np.ceil(data.cardinality() / steps_per_epoch))
            initial_history = m.history.history
            if status.get('checkpoint') is None:
                assert not (m.history.history.index == 0).any()
                if eval_0 is None:
                    eval_0 = {}
                eval_0 = pd.Series(eval_0).to_frame(0).T.rename_axis(index='epoch')
                initial_history = pd.concat([eval_0, initial_history], axis=0)
            callbacks = [History( 
                steps_per_epoch=steps_per_epoch,
                initial_history=initial_history
            )]
            if checkpoint_freq is not None:
                callbacks.append(ModelCheckpoint(
                    dir, config_id, save_freq=checkpoint_freq, save_weights_only=True
                ))
            fit_kwargs |= dict(
                epochs=int(np.ceil(data.cardinality() / _steps_per_epoch)) if data.cardinality() != 0 else 0, 
                steps_per_epoch=_steps_per_epoch, 
                validation_freq=validation_freq,
                callbacks=callbacks
            )
            m.fit(data, **fit_kwargs, verbose=verbose, tqdm=tqdm)
            m.history.config = config
            m.history.eval = dict()
            if dir is not None:
                with RLock(os.path.join(dir, '%d.lock' % config_id)):
                    Nest.save(m, os.path.join(dir, '%s.model' % config_id), safe=True)
                    save(m.history.history.reset_index(), os.path.join(dir, '%s.history.csv' % config_id), safe=True)
                    save(
                        load(os.path.join(dir, '%s.status.json' % config_id)) | dict(train=True, checkpoint=None), 
                        os.path.join(dir, '%s.status.json' % config_id)
                    )
        if evaluate and (task is None or task == 'eval'):
            if verbose: print('--- Evaluation: ---')
            history = m.history
            if metrics is not None:
                metrics = list(map(losses.get_metric, metrics))
            m.compile(metrics=metrics)
            if 'train' in evaluate:
                history.eval['train'] = m.evaluate(data, steps=steps_per_epoch, verbose=verbose, return_dict=True)
            if 'dev' in evaluate:
                history.eval['dev'] = m.evaluate(data_dev, verbose=verbose, return_dict=True)
            if 'test' in evaluate:
                history.eval['test'] = m.evaluate(data_test, verbose=verbose, return_dict=True)
            m.history = history
            if dir is not None:
                with RLock(os.path.join(dir, '%d.lock' % config_id)):
                    try:
                        eval = load(os.path.join(dir, '%s.eval.json' % config_id))
                    except FileNotFoundError:
                        eval = {}
                    save(
                        eval | history.eval,
                        os.path.join(dir, '%s.eval.json' % config_id), safe=True
                    )
        if (task is None or task == 'eval') and dir is not None:
            with RLock(os.path.join(dir, '%d.lock' % config_id)):
                save(
                    load(os.path.join(dir, '%s.status.json' % config_id)) | dict(eval=True), 
                    os.path.join(dir, '%s.status.json' % config_id)
                )
        return (data, data_dev, data_test), m
    finally:
        tf.config.run_functions_eagerly(functions_run_eagerly)

def _get_config(
    model, model_kwargs=None, data_type=None, data_kwargs=None, build=False, 
    lr=0.1, optimizer='rmsprop', metrics=None, loss=None,
    epochs=10, sub_epochs=1, steps_per_epoch=None, batch_size=128, shuffle=True, repeat=None, seed=None,
    validate=frozenset(), validation_freq=1, evaluate=frozenset(), post_evaluate=False,
    task=None, dir=None, extend=None, checkpoint_freq=1, verbose=0, tqdm=None, eager=False, fail=False
):
    if model_kwargs is None: model_kwargs = {}
    if data_kwargs is None: data_kwargs = {}
    if data_type is None: data_type = 'dataset' if not isinstance(model, type) or hasattr(model, 'dataset') else 'raw'
    validate = frozenset(validate)
    evaluate = frozenset(evaluate)
    if not(validate | evaluate <= {'train', 'dev', 'test'}):
        raise ValueError
    if task is not None and dir is None:
        raise ValueError
    if extend is not None and dir is None:
        raise ValueError
    config = locals()
    del config['dir'], config['task'], config['extend'], config['checkpoint_freq'], config['verbose'], config['tqdm'], config['eager'], config['fail']
    return Config(**config)

def get_config(config, n_run=0):
    return _get_config(**_populate_seed(config, n_run))

def get_config_id(config, dir='model', n_run=0):
    if isinstance(config, str):
        config = load(os.path.join(dir, 'config', config))
    register = load(os.path.join(dir, 'register.pkl'))
    if n_run is None:
        ids = []
        n_run = 0
        while True:
            try:
                ids.append(register[_get_config(**_populate_seed(config, n_run)).serialize()])
            except KeyError:
                break
            else:
                n_run += 1
        return ids
    return register[_get_config(**_populate_seed(config, n_run)).serialize()]

def _run(*args, **kwargs):
    h = run(*args, **kwargs)[-1].history
    return h.history, h.eval

def _upper_std(data):
    mean = data.mean()
    mask = data >= mean
    data = data[mask]
    return (((data - mean) ** 2).mean()) ** 0.5

def _lower_std(data):
    mean = data.mean()
    mask = data <= mean
    data = data[mask]
    return (((data - mean) ** 2).mean()) ** 0.5

def _process_history(h, std, transform):
    if not h:
        return pd.DataFrame()
    concat = pd.concat(
        list(map(pd.DataFrame, h)), 
        names=['i'], keys=np.arange(len(h))
    )
    data = []
    for name, op in [('', identity), *transform.items()]:
        op_rename = lambda _: _ + ('_%s' % name) * bool(name)
        groupby = op(concat).rename(columns=op_rename).groupby(level=1)
        data.append(
            pd.concat([
                groupby.mean(), 
                groupby.std().rename(columns=lambda _: _ + '#std'), 
                groupby.apply(_upper_std).rename(columns=lambda _: _ + '#std+'), 
                groupby.apply(_lower_std).rename(columns=lambda _: _ + '#std-'), 
            ], axis=1)
            if std else groupby.mean()
        )
    return pd.concat(data, axis=1) if len(data) > 1 else data[0]

def _process_eval(e, std, transform):
    if not e:
        return pd.DataFrame()
    concat = pd.DataFrame([
        {
            (key_1, key_2): val 
            for key_1, vals in eval.items() 
            for key_2, val in vals.items()
        } for eval in e
    ])
    data = []
    for name, op in [('', identity), *transform.items()]:
        op_rename = lambda key: (key[0], key[1] + ('_%s' % name) * bool(name))
        group = op(concat).rename(columns=op_rename)
        data.extend(
            [
                group.mean(), 
                group.std().rename(lambda key: (key[0], key[1] + '#std')), 
                group.apply(_upper_std).rename(lambda key: (key[0], key[1] + '#std+')), 
                group.apply(_lower_std).rename(lambda key: (key[0], key[1] + '#std-')), 
            ]
            if std else [group.mean()]
        )
    return pd.concat(data, axis=0) if len(data) > 1 else data[0]

_transform_register = {
    'log': np.log,
    'log10': np.log10,
    'sqrt': np.sqrt
}

def _populate_seed_(seed, n_run):
    if seed is None:
        return n_run
    if isinstance(seed, (tuple, list)) and None in seed:
        return type(seed)(n_run if _ is None else _ for _ in seed)
    return seed

def _populate_seed(params, n_run):
    params = dict(params)
    if params.get('seed') is None:
        params['seed'] = n_run
    if params.get('data_kwargs') and 'seed' in params['data_kwargs']:
        params['data_kwargs'] = params['data_kwargs'] | dict(
            seed=_populate_seed_(params['data_kwargs']['seed'], n_run)
        )
    if params.get('model_kwargs') and params['model_kwargs'].get('dataset') and 'seed' in params['model_kwargs']['dataset']:
        params['model_kwargs'] = params['model_kwargs'] | dict(dataset=params['model_kwargs']['dataset'] | dict(
            seed=_populate_seed_(params['model_kwargs']['dataset']['seed'], n_run)
        ))
    return params

def _multi_run(
    params, n_runs=1, *, std=False, transform=None,
    model_history=None, history=None, eval=None, data_history=None, 
    manager=None, tqdm=None
):
    params = dict(params)
    if 'fail' in params:
        raise ValueError
    params['fail'] = True
    if transform is None:
        transform = []
    transform = {name: _transform_register[name] for name in transform}
    if manager is not None:
        h = []
        assert model_history is None and data_history is None
        for i in range(n_runs):
            h.append(manager.apply_async(
                _run, kwds=dict(**_populate_seed(params, i), tqdm=tqdm)
            ))
        for i in range(n_runs):
            h[i] = h[i].get()
        h, e = map(list, zip(*h))
        h = _process_history(h, std, transform)
        e = _process_eval(e, std, transform)
        if history is not None:
            history.append(h)
        if eval is not None:
            eval.append(e)
        return h, e
    if model_history is not None:
        model_history.append([])
    if history is not None:
        history.append([])
    else:
        history = [[]]
    if eval is not None:
        eval.append([])
    else:
        eval = [[]]
    if data_history is not None:
        data_history.append([])
    try:
        with _tqdm_(
            verbose=tqdm is not None, total=n_runs, leave=tqdm is True, 
            position=1 if tqdm is not True else 0
        ) as _t2_:
            for i in range(n_runs):
                with _tqdm_(
                    verbose=tqdm is not None, total=params.get('epochs', 10) * params.get('sub_epochs', 1), 
                    leave=False, position=2 if tqdm is not True else 1
                ) as _t3_:
                    data, m = run(**_populate_seed(params, i), tqdm=_t3_)
                if model_history:
                    model_history[-1].append(m)
                if data_history:
                    data_history[-1].append(data)
                history[-1].append(m.history.history)
                eval[-1].append(m.history.eval)
                _t2_.update()
    finally:
        history[-1] = _process_history(history[-1], std, transform)
        eval[-1] = _process_eval(eval[-1], std, transform)
    if tqdm is not None and tqdm is not True:
        tqdm.update()
    return history[-1], eval[-1]

class _async_multi_run(threading.Thread):
    def __init__(self, *args, **kwargs):
        super().__init__()
        self.args = args
        self.kwargs = kwargs
        self._event = threading.Event()
        self.start()
    def run(self):
        self._result = _multi_run(*self.args, **self.kwargs)
        self._event.set()
    @property
    def result(self):
        self._event.wait()
        return self._result

def _merge_model_params(global_params, params):
    params = dict(params)
    model_kwargs = global_params.get('model_kwargs', dict()) | params.pop('model_kwargs', dict())
    if 'namespace' in model_kwargs or 'namespace' in params:
        model_kwargs['namespace'] = model_kwargs.pop('namespace', dict()) | params.pop('namespace', dict())
    if 'operation_config' in model_kwargs or 'operation_config' in params:
        model_kwargs['operation_config'] = model_kwargs.pop('operation_config', dict()) | params.pop('operation_config', dict())
    if 'dataset' in model_kwargs or 'dataset' in params:
        model_kwargs['dataset'] = model_kwargs.pop('dataset', dict()) | params.pop('dataset', dict())
        if 'data_kwargs' in model_kwargs or 'data_kwargs' in params:
            raise ValueError
        data_kwargs = None
    else:
        data_kwargs = global_params.get('data_kwargs', dict()) | params.pop('data_kwargs', dict())
    return (global_params | params) | dict(model_kwargs=model_kwargs, data_kwargs=data_kwargs)

def multi_run(
    params, n_runs=1, *, global_params=None, eager=False, std=False, transform=None,
    labels=None, model_history=None, history=None, eval=None, data_history=None, 
    processes=None, manager=None, verbose=1
):
    if labels is not None:
        if isinstance(params, dict):
            params = [params]
        return dict(zip(labels, multi_run(
            params, n_runs=n_runs, global_params=global_params, eager=eager, std=std, transform=transform,
            model_history=model_history, history=history, eval=eval, data_history=data_history, 
            processes=processes, manager=manager, verbose=verbose
        )))
    if manager is not None and processes is not None:
        raise ValueError
    if manager is None and processes is None:
        processes = 0
    if manager is not None:
        processes = 1
    if not isinstance(processes, (int, np.integer)) or processes < 0:
        raise ValueError
    if ((processes > 0 or not isinstance(params, dict)) 
    and (history is not None or eval is not None or model_history is not None or data_history is not None)
    ):
        raise ValueError
    global_params = dict(eager=eager) | (global_params or dict())
    tqdm_kwargs = dict(verbose=verbose, leave=True, position=0)
    if processes == 0 and isinstance(params, dict):
        params = _merge_model_params(global_params, params)
        return _multi_run(
            params, n_runs, std=std, transform=transform, tqdm=True if verbose else None,
            model_history=model_history, history=history, eval=eval, data_history=data_history
        )
    if processes == 0:
        params = [_merge_model_params(global_params, p) for p in params]
        with _tqdm_(total=len(params), **tqdm_kwargs) as _t1_:
            worker = partial(
                _multi_run, n_runs=n_runs, std=std, transform=transform, 
                tqdm=_t1_ if verbose else None
            )
            return list(map(worker, params))
    single_param = False
    if isinstance(params, dict):
        params = [params]
        single_param = True
    params = [_merge_model_params(global_params, p) for p in params]
    total_epochs = sum(p.get('epochs', 10) * p.get('sub_epochs', 1) for p in params)
    if manager is None:
        manager = get_context('spawn').Pool(processes=processes)
    with manager.server.tqdm(total=n_runs * total_epochs, **tqdm_kwargs) as _t1_:
        worker = partial(
            _async_multi_run, n_runs=n_runs, std=std, transform=transform, 
            manager=manager, tqdm=_t1_ if verbose else None
        )
        return [r.result for r in list(map(worker, params))]

def _plot_history_lines(history, key, std):
    if not std:
        return [records[key] for records in history]
    return [
        np.stack([
            records[key], 
            records[key] - records[key + '#std' + '-' * (std is ...)], 
            records[key] + records[key + '#std' + '+' * (std is ...)]
        ], axis=-1) 
        for records in history
    ]

def plot_history(history, *, std=..., show=True, labels=None, key=None, **kwargs):
    from ...utils.plot import fuzzy_lines_plot, lines_plot, tab_plot
    single_history = False
    if isinstance(history, (pd.DataFrame, pd.Series)):
        if isinstance(history, pd.Series):
            history = history.to_frame()
        history = [history]
        single_history = True
    elif isinstance(history, dict):
        if labels is not None:
            raise ValueError
        labels, history = map(list, zip(*history.items()))
    keys = {_ for records in history for _ in records.columns if '#' not in _}
    if not all(set(records.columns) >= (keys | {_ + '#std' for _ in keys} if std else keys) for records in history):
        raise ValueError
    if key is not None and not(key in keys if isinstance(key, str) else set(key) <= keys):
        raise KeyError
    if key is not None and not isinstance(key, str):
        keys = list(key)
        if len(set(keys)) != len(keys):
            raise ValueError
        key = None
    else:
        keys = [_ for _ in history[0].columns if _ in keys]
    kwargs['labels'] = None if single_history else list(map(str, range(len(history)))) if labels is None else list(labels)
    plot_method = fuzzy_lines_plot if std else lines_plot
    if key is not None:
        return plot_method(*_plot_history_lines(history, key, std), show=show, **kwargs)
    return tab_plot(**{key: plot_method(*_plot_history_lines(history, key, std), **kwargs) for key in keys}, show=show)

def load_checkpoint(dir, id, epoch):
    m = Nest.load(os.path.join(dir, '%s.model' % id))
    d = Nest.load(os.path.join(dir, '%s.data' % id))
    weights, history = Nest.load(os.path.join(dir, '%s.checkpoint' % id, '%d.weight' % (epoch * d[0].steps_per_epoch)))
    for v, v_new in zip(m.nest[VARIABLE], weights, strict=True):
        assert v.id == v_new.id
        v.assign(v_new.value)
    m.history.history = pd.DataFrame(history).set_index('epoch')
    return m

def load_best_checkpoint(dir, id, *, key='val_loss', verbose=0):
    m = Nest.load(os.path.join(dir, '%s.model' % id))
    d = Nest.load(os.path.join(dir, '%s.data' % id))
    h = load(os.path.join(dir, '%s.history.csv' % id))
    e = int(round(h.loc[h[key].idxmin(), 'epoch']))
    if verbose:
        print('best %s at epoch %d' % (key, e))
    weights, history = Nest.load(os.path.join(dir, '%s.checkpoint' % id, '%d.weight' % (e * d[0].steps_per_epoch)))
    for v, v_new in zip(m.nest[VARIABLE], weights, strict=True):
        assert v.id == v_new.id
        v.assign(v_new.value)
    m.history.history = pd.DataFrame(history).set_index('epoch')
    return m


