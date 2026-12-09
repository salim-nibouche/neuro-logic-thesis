
import sys, os
from tensorflow import keras
sys.path.insert(0, os.path.join(os.path.split(os.path.split(os.path.split(keras.__file__)[0])[0])[0], 'src'))
import backend as keras_backend
import ops as keras_ops
import trainers.compile_utils as keras_compile_utils
import losses as keras_losses
import models as keras_models
del sys.path[0], sys, os

from .logic import (
    _is_scalar, _numpy_repr, _field_repr, _where_, _ones_like, _zeros_like, 
    _process_estimation_args, _process_dot_args, _process_dot_op, _convert_to_tensor, _process_axis
)

from .sparse import (
    sparse_negator, _indicator, _coindicator, _process_continuous_slice, _groupby, _groupby_str, _groupby_nd, _sparse_broadcast_, _sparse_broadcast, _ragged_to_sparse_2d, 
    _sparse_to_ragged_2d, _sparse_gather_1d, _sparse_gather_2d, sparse_gather, sparse_gather_along_axis, sparse_stack, _sparse_stack_repeat, 
    _sparse_broadcast_to, sparse_broadcast_to, sparse_restrict_to, _sparse_restrict_to, sparse_broadcast, _matmul_expand, 
    _standard_sparse, _py_standard_sparse, _sparse_estimate, sparse_maximum, sparse_minimum
)

from .tf import (
    graph_optimiziation_options, _eager_method, switch_case, switch_case_operation,
    gather_along_axis, cummax, tf_shift, cumulate
)

from .dataset import dataset_merge, _gen_spawn

from .debug import _print, _print_wraps, _tf_trace, tf_timeit, generate_feature_sample

from ....utils import identity, compose, partial, rpartial, Counter, hashable
from ....utils.data import save, load
from ....utils.file_lock import RLock
from ....utils.tqdm import tqdm
from ....utils.multiprocessing import get_context, mp_imap, mp_numpymap
from ....utils.nlp import nlp
from ....utils.idmanager import IdRegister, IdHash
from ....utils.collection import Mapping

from ...fuzzy import _as_decorator

from tensorflow import Variable as _tf_Variable
from types import SimpleNamespace

class VariableNamespace(SimpleNamespace):
    def __init__(self, *, _constant=(), **kwargs):
        if 'update' in kwargs or 'variables' in kwargs:
            raise KeyError
        if any(_[:1] == '_' for _ in kwargs):
            raise ValueError
        if _constant is not ...:
            _constant = frozenset(_constant)
        _test = lambda key, _: not _ if _constant is ... or key in _constant else _
        if not all(_test(key, isinstance(val, (_tf_Variable, keras_backend.Variable))) for key, val in kwargs.items()):
            raise TypeError
        self.__dict__.update(kwargs)
        self.__dict__['_constant'] = _constant
    def __setattr__(self, attr, value):
        if attr[:1] == '_':
            raise ValueError
        if self._constant is ... or attr in self._constant:
            self.__dict__[attr] = value
        else:
            self.__dict__[attr].assign(value)
    @property
    def variables(self):
        _constant = self._constant
        return {key: value for key, value in self.__dict__.items() if key != '_constant' and key not in _constant}
    def update(self, **kwargs):
        for attr, value in kwargs.items():
            if attr[:1] == '_':
                raise ValueError
            if self._constant is ... or attr in self._constant:
                self.__dict__[attr] = value
            else:
                self.__dict__[attr].assign(value)
    def __repr__(self):
        return '%s(%s)' % (type(self).__name__, ', '.join('%s=%r' % _ for _ in self.__dict__.items()))
