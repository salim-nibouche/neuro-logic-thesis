
import tensorflow as tf, re, typing, inspect, threading, warnings
from tensorflow import keras
from weakref import ref
from collections.abc import Mapping, Sequence
from collections import defaultdict
from typing import Union

from ..util import partial, keras_backend

from .nest import NestedType, Nested, Nest, _typing, STATE, META, NESTED, INSTANCE
from .typing import TENSOR, FLOATING
from .nest_process import _sort_nest, _mask_variable_constraint, _mask_weight_regularizer, _stateless_nest
from .regularizer import get_regularizer, Regularizer
from .weight import Weight, WEIGHT, BroadcastInitializer
from .loss import Metric

_tls = threading.local()

def _get_dtype(kwargs):
    dtype = kwargs.get('dtype')
    if dtype is None:
        dtype = keras.config.dtype_policy().name
    return dtype

def _namespace_iterator(struct):
    yield ((), struct)
    if isinstance(struct, str) or not isinstance(struct, (Sequence, Mapping)):
        return
    for i, _ in (struct.items() if isinstance(struct, Mapping) else enumerate(struct)):
        for p, v in _namespace_iterator(_):
            yield ((i, *p), v)
    return

def _layer_browse(item, path='/', filter=None, head=None):
    if head is not None and not (path.startswith(head) or head.startswith(path)):
        return
    if isinstance(item, Sequence) and not isinstance(item, str):
        for i, _ in enumerate(item):
            yield from _layer_browse(_, path=path + '%d/' % i, filter=filter, head=head)
        return
    if isinstance(item, Mapping):
        for key, _ in item.items():
            yield from _layer_browse(_, path=path + '%s/' % key, filter=filter, head=head)
        return
    if isinstance(item, (Weight, Layer)) and (filter is None or filter(path)):
        yield path, item
    if isinstance(type(item), NestedType) and not isinstance(item, Weight):
        state = dict(item._state)
        layer_weights = state.pop('layer_weights') if isinstance(item, Layer) else None
        yield from _layer_browse(state, path=path, filter=filter, head=head)
        yield from _layer_browse(layer_weights, path=path + 'layer_weights/', filter=filter, head=head)
        return

PATH = _typing.Regex(
    r'^/?(?:(?:{dir}/)*(?:\w*\*\w*/?)?(?:{dir}/)*)*(?:{dir})?$'
    .format(dir=r'(?:[A-Za-z_]\w*|\d+)')
)

WEIGHT_REG_PATH = _typing.Regex(r'^(?:(?P<type>[Ww]):)?(?P<path>%s)$' % PATH.pattern[1:-1])

REG_PATH = _typing.Regex(r'^(?:(?P<type>[*WwAaLl]):)?(?:(?P<reduction>g?(?:sum|mean|max)):)?(?:(?P<config>\w+):)?(?P<path>%s)$' % PATH.pattern[1:-1])

def _process_search_path(path):
    if not PATH.match(path):
        raise ValueError(path)
    if path[-1:] != '/':
        path = path + '/'
    if path[:1] != '/':
        path = '/' + path
    pattern = path
    if pattern[-2:] == '*/':
        pattern = pattern[:-1]
    pattern = '^%s$' % pattern.replace('*', '(?:.*)')
    filter = re.compile(pattern).match
    return path, filter

def _search_directory_weights(directory, path):
    path, filter = _process_search_path(path)
    cache = set()
    for p, node in directory.items():
        if filter(p) and id(node) not in cache:
            cache.add(id(node))
            if node._built:
                raise ValueError
            if isinstance(node, Weight):
                yield node
            elif isinstance(node, Layer):
                for w in node._state['layer_weights']:
                    if id(w) not in cache:
                        cache.add(id(w))
                        yield w

class LayerProxyNamespace:
    def __init__(self, proxy):
        self._proxy = proxy
    def __getitem__(self, path):
        if isinstance(path, str):
            path, filter = _process_search_path(path)
            if '*' in path:
                return [
                    node for path, node in self.browse()
                    if filter(path)
                ]
            path = tuple(path[1:-1].split('/')) if path != '/' else ()
            path = tuple(int(_) if _.isdigit() else _ for _ in path)
        if not isinstance(path, tuple):
            path = path,
        item = self._proxy
        while path:
            if not isinstance(item, Layer.Proxy):
                raise TypeError
            state = item.namespace
            for i in range(len(path), 0, -1):
                try:
                    item = state[path[:i]]
                except KeyError:
                    continue
                else:
                    path = path[i:]
                    break
            else:
                raise KeyError(path)
        return item
    def __contains__(self, path):
        try:
            self[path]
        except KeyError:
            return False
        else:
            return True
    def iterator(self):
        namespace = self._proxy.namespace
        for key in sorted(namespace, key=lambda k: tuple(map(str, k))):
            node = namespace[key]
            if key and isinstance(node, Layer.Proxy):
                for k, n in node.nested_namespace.iterator():
                    yield key + k, n
            else:
                yield key, node
    def key_iterator(self):
        for key, _ in self.iterator():
            yield key
    def value_iterator(self):
        for _, node in self.iterator():
            yield node
    def browse(self):
        for key, node in self.iterator():
            if not all(isinstance(_, int) or ((isinstance(_, str) and _.isidentifier())) for _ in key):
                continue
            yield ('/%s/' % '/'.join(map(str, key)) if key else '/'), node
    def path_iterator(self):
        for path, _ in self.browse():
            yield path
    def items(self):
        return list(self.iterator())
    def keys(self):
        return list(self.key_iterator())
    def values(self):
        return list(self.value_iterator())
    def directory(self):
        return dict(self.browse())
    def paths(self):
        return list(self.path_iterator())

#
# Adapted from Keras v3.5.0 (https://github.com/keras-team/keras/blob/v3.5.0/keras/src/layers/layer.py)
# Copyright (c) The Keras Authors
# Licensed under the Apache License, Version 2.0;
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# 
#        http://www.apache.org/licenses/LICENSE-2.0
# 
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS,
#    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#    See the License for the specific language governing permissions and
#    limitations under the License.
# ==============================================================================
# 
# Modifications and Additions Copyright (c) 2026 Salim Nibouche
# Licensed under the MIT License
# 
# The class `keras.Layer` was subclassed to inherit from `Nested` and add additional functionalities.
# 
# The following methods were reimplemented from `v3.5.0/keras/src/layers/layer.py`:
# - `dtype`
# - `metrics`
# - `input_dtype`
# - `add_weight`
# - `add_variable`
# - `dtype`
#
# ==============================================================================
# 
# Copyright (c) 2026 Salim Nibouche
# Licensed under the MIT License
# 
# Additional code not following the structure of `v3.5.0/keras/src/layers/layer.py` adds additional functionalities,
# such as layer/weight regularisation, and an alternative framework for activity regularization.
#
class Layer(Nested, keras.Layer):
    nest_signature = Nested.nest_signature | {STATE: {
        'compute_dtype': tf.DType,
        'variable_dtype': tf.DType,
        'variables': list[tf.Variable, ...],
        'weights': list[tf.Variable, ...],
        'layer_weights': list[Weight, ...],
        'metrics': list[Metric, ...],
        '_trainable': bool,
        'activity_regularizer': Union[None, dict[_typing.Identifier, Regularizer]],
        'regularizer': Union[None, dict[_typing.Identifier, tf.Tensor]],
        'regularization_reduction': str,
        '**': dict[_typing.Identifier, _typing.NestNode]
    }}
    _attributes = (
        '_trainable', 'activity_regularizer', 'regularizer', 'regularization_reduction', ...
    )
    _ignore_attributes = Nested._ignore_attributes | frozenset(
        (
            '_build_dtype', 'weight_regularizer', 
            '_layer_weights_cache', '_metrics_cache', '_variables_cache', '_weights_cache'
        )
    ) | frozenset(vars(keras.Layer())) - frozenset((
        '_trainable', 'activity_regularizer'
    ))
    _nest_methods = dict(
        call=dict(
            compile=True, cache=True, scope='tensor_scope',
            exclude_state=('variables', 'weights', 'metrics', '_trainable'),
            process_nest=(_stateless_nest, _mask_weight_regularizer)
        ),
        trainable=dict(compile=False),
        trainable_variables=dict(compile=False),
        non_trainable_variables=dict(compile=False),
        trainable_weights=dict(compile=False),
        non_trainable_weights=dict(compile=False),
        trainable_layer_weights=dict(compile=False),
        non_trainable_layer_weights=dict(compile=False),
        dtype=dict(compile=False),
        input_dtype=dict(compile=False),
        sub_layers=dict(compile=False),
        compute_layer_regularization=dict(compile=False),
        _reset_activity_regularization=dict(compile=False),
        _assert_reseted_activity_regularization=dict(compile=False),
        _assert_populated_activity_regularization=dict(compile=False),
        activity_regularization=dict(compile=False),
        weight_regularization=dict(compile=False),
        layer_regularization=dict(compile=False),
        regularization=dict(compile=False),
        nested_regularization=dict(compile=False),
        _filtered_nested_regularization=dict(compile=False),
        compute_regularization=dict(compile=False),
        _reduce_regularization=dict(compile=False),
        _reduce_nested_regularization=dict(compile=False),
    )
    static_build = False
    call = None
    def __init__(
        self,
        /, 
        *, 
        activity_regularizer: Union[None, Regularizer, dict[_typing.Identifier, Regularizer]] = None,
        weight_regularizer: Union[None, dict[WEIGHT_REG_PATH, Union[None, Regularizer]]] = None,
        regularizer: Union[None, dict[_typing.Identifier, TENSOR | FLOATING]] = None,
        regularization_reduction: frozenset({'sum', 'mean', 'max', 'gsum', 'gmean', 'gmax'}) = 'mean',
        trainable: bool = True,
        dtype = None,
        autocast: bool = True,
        name: Union[None, str] = None
    ):
        self._built = False
        self._build_dtype = dtype
        super().__init__(trainable=trainable, dtype=dtype, autocast=autocast, name=name)
        if isinstance(activity_regularizer, Regularizer):
            activity_regularizer = dict(call=activity_regularizer)
        self._layer_weights_cache = []
        self.weight_regularizer = weight_regularizer
        self.regularizer = regularizer
        self.activity_regularizer = activity_regularizer
        self.regularization_reduction = regularization_reduction
    @property
    def dtype(self):
        return self.dtype_policy.variable_dtype
    @dtype.setter
    def dtype(self, value):
        if self._built or (hasattr(self, '_build_dtype') and (self._build_dtype is not None or value is None)):
            raise AttributeError
        self.dtype_policy = self._build_dtype = value
    def build(self, /, input_shape=None):
        if self.weight_regularizer is not None:
            directory = dict(_layer_browse(self))
            for path, reg in self.weight_regularizer.items():
                if reg is None:
                    continue
                exists = False
                match = WEIGHT_REG_PATH.match(path).groupdict()
                kind, path = match['type'] or 'w', match['path']
                attr = 'activity_' * (kind == 'W') + 'regularizer'
                for w in _search_directory_weights(directory, path):
                    setattr(w, attr, getattr(w, attr) + reg)
                    exists = True
                if not exists and '*' not in path:
                    raise ValueError
        for node in tf.nest.flatten(self.__dict__):
            if (((isinstance(node, Weight) and node.shape != None) 
                 or (isinstance(node, Layer) and type(node).static_build)) 
            and not node._built
            ):
                node.build()
        super().build(input_shape)
        for node in tf.nest.flatten(self.__dict__):
            if isinstance(type(node), NestedType) and not node._built:
                raise RuntimeError(node)
        assert set(id(_) for _ in self.child if isinstance(_, Layer)) == set(id(_) for _ in self._layers if not isinstance(_, Weight))
    @property
    def metrics(self):
        metrics = list(self._metrics)
        for layer in self._layers:
            metrics.extend(layer.metrics)
        ids = set()
        metrics_ = []
        for m in metrics:
            if id(m) not in ids:
                metrics_.append(m)
                ids.add(id(m))
        return metrics_
    @property
    def _state(self):
        state = super()._state
        assert (
            {'_trainable', 'activity_regularizer', 'regularizer', 'regularization_reduction'} <= set(state)
        and not ({'_trainable_variables', '_non_trainable_variables', '_layer_weights_cache', 'weight_regularizer'} & set(state))
        ), state
        for attr in ('compute_dtype', 'variable_dtype'):
            state[attr] = tf.as_dtype(getattr(self, attr))
        for attr in ('variables', 'weights', 'metrics'):
            state[attr] = list(getattr(self, attr))
        layer_weights = list(self._layer_weights_cache)
        layer_weights_ids = set(map(id, layer_weights))
        assert len(layer_weights_ids) == len(layer_weights)
        for w in tf.nest.flatten(_sort_nest(state)):
            if isinstance(w, Weight) and id(w) not in layer_weights_ids:
                layer_weights.append(w)
        state['layer_weights'] = layer_weights
        return state
    def _set_state(self, state):
        super().set_state(state)
    def _set_state_cache(self, state):
        for attr in ('variables', 'weights', 'metrics'):
            setattr(self, '_%s_cache' % attr, state.pop(attr))
    def set_state(self, state):
        state = dict(state)
        variable_dtype, compute_dtype = (state.pop(_) for _ in ('variable_dtype', 'compute_dtype'))
        dtype = variable_dtype
        if variable_dtype != compute_dtype:
            if variable_dtype != 'float32':
                raise ValueError
            dtype = 'mixed_%s' % compute_dtype.name
        keras.Layer.__init__(self, dtype=dtype, trainable=state.pop('_trainable'))
        self._set_state_cache(state)
        self._layer_weights_cache = list(state.pop('layer_weights'))
        self._set_state(state)
        self.built = True
        self._post_build()
        self._lock_state()
    @classmethod
    def _is_state_key(self, attr):
        return attr[:6] != '_self_' and super()._is_state_key(attr)
    @property
    def input_dtype(self):
        return self.compute_dtype
    def _process_nested_arg(self, node, *, dtype, trainable=True, **kwargs):
        if isinstance(node, (Layer, Weight)):
            if not getattr(node, '_built', False):
                try:
                    node.dtype = dtype
                except AttributeError:
                    pass
                if node.trainable and not trainable:
                    node.trainable = False
            return node
        if isinstance(node, (LAYER, WEIGHT)):
            from .logic import LOGIC_LAYER
            if not(isinstance(node, LOGIC_LAYER) and node.__tensor_init__):
                node = node.copy()
                node.setdefault('dtype', dtype)
                node.setdefault('trainable', trainable)
            return node.instanciate() if node.__auto_init__ else node
        return node
    def _process_init_args(self, *args, **kwargs):
        if not type(self)._in_outer_init():
            return args, kwargs
        _kwargs = kwargs | dict(dtype=_get_dtype(kwargs))
        return tf.nest.map_structure(
            partial(self._process_nested_arg, **_kwargs), 
            (args, kwargs)
        )
    def add_weight(
        self, /, shape=None, *, dtype=None, trainable=True,
        initializer=None, default_clip=inspect._void, default_noise=inspect._void,
        activation=inspect._void, constraint=inspect._void,
        regularizer=inspect._void, activity_regularizer=inspect._void,  
        autocast=False, aggregation='mean', name=None
    ):
        if self.built:
            raise ValueError
        weight = Weight(
            shape=shape, dtype=dtype, trainable=trainable, 
            initializer=initializer, default_clip=default_clip, default_noise=default_noise,
            activation=activation, constraint=constraint, 
            regularizer=regularizer, activity_regularizer=activity_regularizer, 
            autocast=autocast, aggregation=aggregation, name=name
        )
        self._layer_weights_cache.append(weight)
        return weight
    def add_variable(
        self, 
        /, 
        shape: tf.TensorShape = None, 
        *, 
        dtype: tf.DType = None, 
        trainable: bool = False,
        initializer: Union[None, callable, str, TENSOR] = None, 
        constraint: None = None, 
        regularizer: None = None, 
        autocast: bool = False, 
        aggregation: frozenset(('mean', 'sum', 'only_first_replica')) = 'mean', 
        name: Union[None, str] = None
    ):
        if trainable or constraint is not None or regularizer is not None:
            raise ValueError
        if tf.is_tensor(initializer):
            if initializer.dtype == 'string':
                raise TypeError
            if not shape:
                shape = initializer.shape
            initializer = BroadcastInitializer(tf.cast(initializer, dtype))
        return super(Nested, self).add_weight(
            shape=shape, dtype=dtype, trainable=trainable, 
            initializer=initializer, regularizer=regularizer, constraint=constraint, 
            autocast=autocast, aggregation=aggregation, name=name
        )
    def __call__(self, /, *args, **kwargs):
        output = super().__call__(*args, **kwargs)
        if self.activity_regularizer is not None:
            cache = Nest.cache(self)
            if 'activity_regularization' not in cache:
                cache['activity_regularization'] = defaultdict(list)
            Nest.cache(self)['activity_regularization']['call'].append(
                self.activity_regularizer['call'](output)
                if not isinstance(output, keras_backend.KerasTensor) else None
            )
        return output
    @property
    def layer_weights(self):
        return self.spawn.layer_weights
    @property
    def trainable_layer_weights(self):
        if not self.trainable:
            return []
        return [v for v in self.layer_weights if v.trainable]
    @property
    def non_trainable_layer_weights(self):
        if not self.trainable:
            return self.layer_weights
        return [v for v in self.layer_weights if not v.trainable]
    @property
    def sub_layers(self):
        layers = []
        for child in self.child:
            if isinstance(child, (Layer, Layer.Proxy)):
                layers.append(child)
                layers.extend(child.sub_layers)
        return layers
    def _reset_activity_regularization(self):
        for layer in (self, *self.sub_layers):
            Nest.cache(layer).pop('activity_regularization', None)
    def _assert_reseted_activity_regularization(self):
        assert all(
            'activity_regularization' not in Nest.cache(layer)
            for layer in (self, *self.sub_layers)
        )
    def _assert_populated_activity_regularization(self):
        assert all(
            set(Nest.cache(layer).get('activity_regularization', ())) == set(layer.activity_regularizer)
            for layer in (self, *self.sub_layers) if layer.activity_regularizer
        )
    @property
    def activity_regularization(self):
        if self.activity_regularizer is None:
            return None
        cache = Nest.cache(self)
        try:
            return cache['activity_regularization']
        except KeyError:
            raise AttributeError
    @property
    def weight_regularization(self):
        reg = [w.regularization for w in self.layer_weights]
        reg = [_ for _ in reg if _ is not None]
        return tf.reduce_mean(reg) if reg else None
    @property
    def layer_regularization(self):
        return self.compute_layer_regularization(**self.regularizer) if self.regularizer is not None else None
    def compute_layer_regularization(self):
        return None
    @property
    def nested_regularization(self):
        return {
            'activity': self.activity_regularization,
            'weight': [w.regularization for w in self.layer_weights],
            'weight_activity': [w.activity_regularization for w in self.layer_weights],
            'layer': [
                self.compute_layer_regularization(**{key: val}) 
                for key, val in self.regularizer.items()
            ] if self.regularizer is not None else None,
            'child': [
                _.nested_regularization for _ in self.child
                if isinstance(_, (Layer, Layer.Proxy))
            ], 
            'reduction': self.regularization_reduction
        }
    @classmethod
    def _reduce_regularization(cls, reduce_fn, losses):
        if losses is None:
            return None
        if tf.is_tensor(losses):
            return reduce_fn(losses)
        if isinstance(losses, dict):
            losses = list(losses.values())
        if not isinstance(losses, (list, tuple)):
            raise TypeError
        losses = map(partial(cls._reduce_regularization, reduce_fn), losses)
        losses = [_ for _ in losses if _ is not None]
        if not all(map(tf.is_tensor, losses)):
            raise TypeError
        return (
            reduce_fn(losses) if len(losses) > 1 
            else reduce_fn(losses[0]) if len(losses) == 1 
            else None
        )
    @classmethod
    def _reduce_nested_regularization(cls, struct):
        struct = dict(struct)
        reduction = struct.pop('reduction')
        reduce_fn = getattr(tf, 'reduce_' + reduction[int(reduction[:1] == 'g'):])
        reduce = partial(cls._reduce_regularization, reduce_fn)
        if reduction[:1] != 'g':
            struct['child'] = list(map(cls._reduce_nested_regularization, struct['child']))
            return reduce(list(map(reduce, struct.values())))
        else:
            mask = str, type(None)
            return reduce([_ for _ in tf.nest.flatten(struct) if not isinstance(_, mask)])
    @property
    def regularization(self):
        result = type(self)._reduce_nested_regularization(self.nested_regularization)
        if result is None:
            result = tf.constant(0., dtype=self.variable_dtype)
        return result
    def _filtered_nested_regularization(self, type, config, reduction, cache):
        nest = {}
        if type not in 'al' and config is not None:
            warnings.warn('invalid regularization configuration')
        if type in '*a':
            nest['activity'] = (
                [
                    val for key, val in self.activity_regularization.items() 
                    if type != 'a' or config is None or key == config
                ]
                if id(self) in cache else [None]
            )
        if type in '*W':
            nest['weight_activity'] = [
                w.activity_regularization for w in self.layer_weights
                if id(w) in cache
            ]
        if type in '*w':
            nest['weight'] = [
                w.regularization for w in self.layer_weights
                if id(w) in cache
            ]
        if type in '*l':
            nest['layer'] = (
                [] if self.regularizer is None 
                else [
                    self.compute_layer_regularization(**{key: val}) 
                    for key, val in self.regularizer.items()
                    if type != 'l' or config is None or key == config
                ]
            )
        nest['child'] = [
            _._filtered_nested_regularization(type, config, reduction, cache) 
            for _ in self.child if isinstance(_, Layer.Proxy) and id(_) in cache
        ]
        nest['reduction'] = self.regularization_reduction if reduction is None else reduction
        return nest
    def compute_regularization(self, /, path: REG_PATH = '/*'):
        group = REG_PATH.match(path).groupdict()
        t, config, reduction, path = (group[_] for _ in ('type', 'config', 'reduction', 'path'))
        t = '*' if t is None else t.lower() if t != 'W' else 'W'
        nodes = self.spawn.nested_namespace[path]
        if '*' not in path:
            nodes = [nodes]
            nodes.extend(_.layer_weights for _ in nodes if isinstance(_, Layer.Proxy))
        cache = frozenset(
            id(_) for _ in nodes
            if isinstance(_, (Layer.Proxy, Weight.Proxy))
        )
        result = type(self)._reduce_nested_regularization(
            self._filtered_nested_regularization(t, config, reduction, cache)
        )
        if result is None:
            result = tf.constant(0., dtype=self.variable_dtype)
        return result
    class Proxy(Nested.Proxy):
        __slots__ = ('_variables', '_weights', '_layer_weights', '_metrics', '_namespace')
        def __init__(self, cls, struct, nest=None):
            struct = struct.copy()
            struct[STATE] = state = struct[STATE].copy()
            object.__setattr__(self, '_variables', state.pop('variables', None))
            object.__setattr__(self, '_weights', state.pop('weights', None))
            object.__setattr__(self, '_layer_weights', state.pop('layer_weights', None))
            object.__setattr__(self, '_metrics', state.pop('metrics', None))
            super().__init__(cls, struct, nest)
        def __call__(self, /, *args, **kwargs):
            output = self.call(*args, **kwargs)
            if self.activity_regularizer is not None:
                cache = Nest.cache(self)
                if 'activity_regularization' not in cache:
                    cache['activity_regularization'] = defaultdict(list)
                Nest.cache(self)['activity_regularization']['call'].append(self.activity_regularizer['call'](output))
            return output
        @property
        def built(self):
            return True
        @property
        def variables(self):
            return list(self._variables)
        @property
        def weights(self):
            return list(self._weights)
        @property
        def layer_weights(self):
            return list(self._layer_weights)
        @property
        def metrics(self):
            return list(self._metrics)
        @property
        def namespace(self):
            try:
                return self._namespace | {(): self}
            except AttributeError:
                cls = type(self)
                properties = {
                    attr: getattr(self, attr) 
                    for attr in ('variables', 'weights', 'layer_weights', 'metrics') 
                    if getattr(self, '_' + attr) is not None
                }
                namespace = dict(_namespace_iterator(self.STATE | properties))
                object.__setattr__(self, '_namespace', namespace)
                return namespace | {(): self}
        @property
        def nested_namespace(self):
            return LayerProxyNamespace(self)
        def add_loss(self, loss):
            if hasattr(_tls, 'losses'):
                _tls.losses.append(loss)
        @property
        def _call_signature(self):
            signature = inspect.signature(self.META.call)
            return signature.replace(parameters=list(signature.parameters.values())[1:])
        @property
        def _call_has_training_arg(self):
            return "training" in [p.name for p in self._call_signature.parameters.values()]
        @property
        def _call_has_mask_arg(self):
            return "mask" in [p.name for p in self._call_signature.parameters.values()]
        @property
        def _supports_masking(self):
            return not getattr(self.META.compute_mask, "_is_default", False)

class LAYER(NESTED):
    __meta_base__ = Layer








