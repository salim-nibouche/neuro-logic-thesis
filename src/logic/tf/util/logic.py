
import tensorflow as tf, numpy as np, re
from functools import partial

def _is_scalar(x):
    return (
        not isinstance(x, slice) and x is not None 
    and (isinstance(x, (int, float, np.number)) or (hasattr(x, 'shape') and len(x.shape) == 0))
    )

def _numpy_repr(tensor):
    if isinstance(tensor, tf.SparseTensor):
        return '<sparse | shape=%s, values=%s, indices=%s>' % (str(tensor.shape), _numpy_repr(tensor.values), _numpy_repr(tensor.indices))
    match = re.match(r'^<.*?numpy=(.*)>$', repr(tensor), flags=re.DOTALL)
    if match:
        group = match.group(1)
        if len(tensor.shape) == 0:
            return group
        else:
            match = re.match(r'^.*?(\[.*\]).*?$', group, flags=re.DOTALL)
            group = match.group(1) if match else group
            group = re.sub(r'[\n\s]', '', group).replace(',', ', ')
            group = group[:47] + '...' if len(group) > 50 else group
            if tensor.shape[0] == 0 or (len(tensor.shape) == 1 and tensor.shape[0] is not None and tensor.shape[0] <= 3):
                return group
            return '<shape=%s, numpy=%s>' % (str(tensor.shape), group)
        return group
    else:
        return '<shape=%s>' % str(tensor.shape)

def _field_repr(x):
    if x is None or isinstance(x, (str, int, float, np.number)):
        return repr(x)
    if isinstance(x, (tf.Tensor, tf.SparseTensor, tf.Variable)):
        return _numpy_repr(x)
    if isinstance(x, tuple):
        return '(%s)' % (', '.join(_field_repr(y) for y in x))
    return repr(x)

def _where_(cond, x, y):
    return tf.where(cond, x(), y())

def _ones_like(f, axis, keepdims):
    if keepdims:
        return tf.ones_like(f)
    shape = tf.shape(f)
    shape = tf.concat([shape[:axis], shape[axis+1:]])
    return tf.ones(shape, dtype=f.dtype)

def _zeros_like(f, axis, keepdims):
    if keepdims:
        return tf.ones_like(f)
    shape = tf.shape(f)
    shape = tf.concat([shape[:axis], shape[axis+1:]])
    return tf.ones(shape, dtype=f.dtype)

@tf.function(reduce_retracing=True)
def _reshape_dim_1(where, shape, axis):
    reshape = tf.concat([
        tf.ones([axis], dtype=shape.dtype),
        tf.shape(where, shape.dtype), 
        tf.ones([tf.maximum(tf.size(shape) - axis - 1, 0)], dtype=shape.dtype)
    ], 0)
    tf_ = (tf if not isinstance(where, tf.SparseTensor) else tf.sparse)
    return tf_.reshape(where, reshape)

@tf.function(reduce_retracing=True)
def _process_axis_(axis, rank):
    with tf.control_dependencies([
        tf.Assert((rank > 0) & (-rank <= axis) & (axis < rank), ('',))
    ]):
        return axis % rank

def _process_axis(axis, rank):
    return _process_axis_(_convert_to_tensor(axis), _convert_to_tensor(rank))

@tf.function(reduce_retracing=True)
def _process_where(where, shape, axis):
    where_rank, where_shape = tf.rank(where), tf.shape(where)
    rank = tf.size(shape)
    case1 = (where_rank == 1) & (rank > 1)
    case2 = (where_rank == rank) & tf.reduce_all((where_shape[:rank] == shape[:where_rank]) | (where_shape[:rank] == 1))
    with tf.control_dependencies([
        tf.Assert(case1 ^ case2, ('',))
    ]):
        where = tf.cond(case1, lambda: _reshape_dim_1(where, shape, axis), lambda: where)
        with tf.control_dependencies([
            tf.Assert(tf.shape(where)[axis] == shape[axis], ('',))
        ]):
            return where

def _is_tensor(x):
    return tf.is_tensor(x) or (isinstance(x, tf.experimental.ExtensionType) and hasattr(x, 'shape'))

def _convert_to_tensor(x):
    return x if _is_tensor(x) else tf.convert_to_tensor(x)

def _process_estimation_args(f, where, axis):
    f = _convert_to_tensor(f)
    where = _convert_to_tensor(where) if where is not None else None
    axis = _process_axis(axis, tf.rank(f))
    if where is not None:
        where = _process_where(where, tf.shape(f), axis)
    return f, where, axis

@tf.function(reduce_retracing=True)
def _process_source_target(source, target, axis):
    s, t = tf.rank(source), tf.rank(target)
    n = tf.maximum(s, t)
    axis = _process_axis(axis, n)
    source_shape, target_shape = tf.shape(source), tf.shape(target)
    case1 = (s == 1) & (t > 1)
    case2 = (t == 1) & (s > 1)
    case3 = (s == t) & tf.reduce_all((source_shape[:t] == target_shape[:s]) | (source_shape[:t] == 1) | (target_shape[:s] == 1))
    with tf.control_dependencies([
        tf.Assert(~((s < t) & (s != 1)) & ~((s > t) & (t != 1)) & (case1 ^ case2 ^ case3), ('',))
    ]):
        (source, target) = tf.case(
            [
                (case1, lambda: (_reshape_dim_1(source, target_shape, axis), target)), 
                (case2, lambda: (source, _reshape_dim_1(target, source_shape, axis)))
            ],
            default=lambda: (source, target)
        )
        with tf.control_dependencies([
            tf.Assert(tf.shape(source)[axis] == tf.shape(target)[axis], ('',))
        ]):
            return source, target, axis

def _process_dot_args(source, target, where, axis):
    source = _convert_to_tensor(source)
    target = _convert_to_tensor(target)
    where  = _convert_to_tensor(where) if where is not None else None
    source, target, axis = _process_source_target(source, target, axis)
    if where is not None:
        where = _process_where(where, tf.maximum(tf.shape(source), tf.shape(target)), axis)
    return source, target, where, axis

def _reversed_args(op, x, y):
    return op(y, x)

def _dual_op(op):
    return partial(_reversed_args, op)

def _yprojection(x, y):
    xshape = tf.shape(x)
    return tf.cond(
        tf.reduce_all(xshape == tf.shape(y)), 
        lambda: y, lambda: tf.broadcast_to(y, xshape)
    )

_xprojection = _dual_op(_yprojection)

def _process_dot_op(self, operation):
    if not isinstance(operation, str):
        raise TypeError
    if operation in ('p1', 'p2_'):
        return _xprojection
    elif operation in ('p2', 'p1_'):
        return _yprojection
    elif operation in ('*', '*_'):
        return self.conjonction
    elif operation in ('+', '+_'):
        return self.disjunction
    elif operation in ('&', '&_'):
        return self.infimum
    elif operation in ('|', '|_'):
        return self.supremum
    elif operation in ('/', '\\_'):
        return _dual_op(self.implication)
    elif operation in ('\\', '/_'):
        return self.implication
    elif operation in ('=', '=_'):
        return self.equivalence
    elif operation == '-':
        return self.difference
    elif operation == '-_':
        return _dual_op(self.difference)
    elif operation in ('=\'', '=\'_'):
        return self.coequivalence
    elif operation in ('^', '^_'):
        return self.symmetric_difference
    elif operation in ('^\'', '^\'_'):
        return self.cosymmetric_difference
    elif operation == '<<':
        return self.restrict
    elif operation == '>>':
        return self.corestrict
    elif operation == '<<_':
        return _dual_op(self.restrict)
    elif operation == '>>_':
        return _dual_op(self.corestrict)
    else:
        raise ValueError

