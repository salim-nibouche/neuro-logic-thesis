
import tensorflow as tf
from collections.abc import Mapping, Sequence
from ..util import partial, rpartial

def _stateless_nest(struct):
    struct = dict(struct)
    struct[VARIABLE] = [_.stateless for _ in struct[VARIABLE]]
    return struct

def _mask_variable_constraint(struct):
    struct = dict(struct)
    struct[VARIABLE] = [_.mask_constraint() for _ in struct[VARIABLE]]
    return struct

def _mask_variable_trainable(struct):
    struct = dict(struct)
    struct[VARIABLE] = [_.mask_trainable() for _ in struct[VARIABLE]]
    return struct

def _mask_weight_regularizer(struct):
    if isinstance(struct, Mapping):
        if META in struct and issubclass(struct[META].cls, Weight):
            return struct | {STATE: struct[STATE] | dict(regularizer=None, activity_regularizer=None)}
        return {key: _mask_weight_regularizer(val) for key, val in struct.items()}
    if isinstance(struct, Sequence) and not isinstance(struct, str):
        return (tuple if isinstance(struct, tuple) else list)(
            map(_mask_weight_regularizer, struct)
        )
    return struct

def _descendants(nest, path=()):
    for i, s in nest[CHILD].items():
        j = (*path, i)
        yield (j, s)
        yield from _descendants(s, j)

def _subnests(nest):
    yield nest
    yield from _descendants(nest)

def _sort_nest(nest):
    if isinstance(nest, (dict, Mapping)):
        return {key: _sort_nest(nest[key]) for key in sorted(nest)}
    if isinstance(nest, (list, tuple, Sequence)) and not isinstance(nest, str):
        return (tuple if isinstance(nest, tuple) else list)(map(_sort_nest, nest))
    return nest

def _filter_symlink_index(mapping, symlink):
    if isinstance(mapping, dict):
        mapping = mapping.__getitem__
    filtered = dict()
    for i, j in symlink.items():
        try:
            i = (mapping(i[0]), *i[1:])
        except KeyError:
            continue
        _j = []
        for k in j:
            try:
                _j.append((mapping(k[0]), *k[1:]))
            except KeyError:
                continue
        if _j:
            filtered[i] = tuple(_j)
    return filtered

def _filtered_nest(nest, state=None, exclude_state=None):
    nest = dict(nest)
    meta, child, states, variable, symlink = (nest.pop(_) for _ in (META, CHILD, STATE, VARIABLE, SYMLINK))
    _state = set(states)
    if state is not None:
        _state.intersection_update(state)
    if exclude_state is not None:
        _state.difference_update(exclude_state)
    nest[STATE] = {attr: states[attr] for attr in sorted(_state)}
    ref_mapping = {_.id: _.reindex_nest_id(i) for i, _ in enumerate(tf.nest.flatten(nest)) if isinstance(_, Nest.NestRef)}
    nest = tf.nest.map_structure(
        lambda _: ref_mapping[_.id] if isinstance(_, Nest.NestRef) else _,
        nest
    )
    nest[CHILD] = {_.id: child[i] for i, _ in ref_mapping.items()}
    nest[META] = meta
    id_mapping = {i: _.id for i, _ in ref_mapping.items()}
    nest[SYMLINK] = _filter_symlink_index(id_mapping, symlink)
    var_refs = {_.id for _ in tf.nest.flatten(nest) if isinstance(_, Nest.VariableRef)}
    variable = [v for v in variable if v.id in var_refs]
    ref_mapping = {v.id : Nest.VariableRef(i) for i, v in enumerate(variable)}
    nest = tf.nest.map_structure(
        lambda _: ref_mapping[_.id] if isinstance(_, Nest.VariableRef) else _,
        nest
    )
    nest[VARIABLE] = [v.reindex_nest_id(i) for i, v in enumerate(variable)]
    return _sort_nest(nest), id_mapping



