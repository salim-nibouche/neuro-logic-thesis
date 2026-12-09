
import tensorflow as tf, types, itertools

def _gen_spawn(gen, n, i):
    return lambda: gen().spawn(n)[i]

def _potentially_ragged_stack(rows):
    rows = tf.ragged.stack(rows)
    if all(len(set(lengths.numpy())) == 1 for lengths in rows.nested_row_lengths()):
        rows = rows.to_tensor()
    elif all(len(set(lengths.numpy())) == 1 for lengths in rows.nested_row_lengths()[1:]):
        rows_values = rows.values
        if not isinstance(rows_values, tf.Tensor):
            rows_values = rows_values.to_tensor()
        rows = tf.RaggedTensor.from_row_splits(rows_values, rows.row_splits)
    return rows

class Dataset(tf.data.Dataset):
    def fetch(self, /, *, steps=None, epochs=None):
        if steps is not None and epochs is not None:
            raise ValueError
        if epochs is not None:
            if getattr(self, 'steps_per_epoch', None) is None:
                raise ValueError
            steps = self.steps_per_epoch * epochs
        data = iter(self.take(steps) if steps is not None else self)
        try:
            data_0 = next(data)
        except StopIteration:
            return tf.range(0)
        else:
            return tf.nest.pack_sequence_as(data_0, [
                _potentially_ragged_stack(row) 
                for row in zip(*(tf.nest.flatten(_) for _ in itertools.chain((data_0,), data)))
            ])
    def populate(self, /, *, steps=None, epochs=None):
        dataset = tf.data.Dataset.from_tensor_slices(Dataset.fetch(self, steps=steps, epochs=epochs))
        for attr in ('steps_per_epoch', 'build_shape', 'config'):
            if hasattr(self, attr):
                setattr(dataset, attr, getattr(self, attr))
        return dataset
    def repeat(self, count=None, name=None):
        dataset = tf.data.Dataset.repeat(self, count=count, name=name)
        for attr in ('steps_per_epoch', 'build_shape', 'config'):
            if hasattr(self, attr):
                setattr(dataset, attr, getattr(self, attr))
        return dataset
    def concatenate(self, dataset, name=None):
        dataset2 = tf.data.Dataset.concatenate(self, dataset, name=name)
        for attr in ('steps_per_epoch', 'build_shape', 'config'):
            if hasattr(dataset, attr):
                setattr(dataset2, attr, getattr(dataset, attr))
        return dataset2
    def slice(self, /, *args, **kwargs):
        if args and kwargs:
            raise ValueError
        if kwargs:
            args = tuple(kwargs.pop(_, None) for _ in ('start', 'stop', 'step'))
            if kwargs:
                raise ValueError
        s = slice(*args)
        start, stop, step = (getattr(s, _) for _ in ('start', 'stop', 'step'))
        def filter(i, x):
            b = tf.constant(True)
            if start is not None:
                b = b & (i >= start)
            if stop is not None:
                b = b & (i < stop)
            if step is not None:
                b = b & ((i - (start if start is not None else 0)) % step == 0)
            return b
        def get(i, x):
            return x
        dataset = self.enumerate().filter(filter).map(get)
        for attr in ('steps_per_epoch', 'build_shape', 'config'):
            if hasattr(self, attr):
                setattr(dataset, attr, getattr(self, attr))
        return dataset
    @classmethod
    def merge(cls, *datasets, method='batch'):
        if method == 'batch':
            dataset = cls.zip(*datasets).map(lambda *_: tf.nest.map_structure(lambda *args: tf.concat(args, 0), *_))
            if all(hasattr(_, 'steps_per_epoch') for _ in datasets):
                dataset.steps_per_epoch = max(_.steps_per_epoch for _ in datasets)
            if all(hasattr(_, 'build_shape') for _ in datasets):
                dataset.build_shape = next(_.build_shape for _ in datasets)
            if all(hasattr(_, 'config') for _ in datasets):
                dataset.config = types.SimpleNamespace(merge=method)
                for attr in set.intersection(*(set(_.config.__dict__) for _ in datasets)):
                    setattr(dataset.config, attr, tuple(getattr(_.config, attr) for _ in datasets))
            return dataset
        if method == 'concat':
            dataset = datasets[0]
            for _ in datasets[1:]:
                dataset = dataset.concatenate(_)
            if all(hasattr(_, 'steps_per_epoch') for _ in datasets):
                dataset.steps_per_epoch = sum(_.steps_per_epoch for _ in datasets)
            if all(hasattr(_, 'build_shape') for _ in datasets):
                dataset.build_shape = next(_.build_shape for _ in datasets)
            if all(hasattr(_, 'config') for _ in datasets):
                dataset.config = types.SimpleNamespace(merge=method)
                for attr in set.intersection(*(set(_.config.__dict__) for _ in datasets)):
                    setattr(dataset.config, attr, tuple(getattr(_.config, attr) for _ in datasets))
            return dataset
        if method == 'choice':
            dataset = cls.choose_from_datasets(datasets, cls.range(len(datasets)).repeat(), stop_on_empty_dataset=False)
            if all(hasattr(_, 'steps_per_epoch') for _ in datasets):
                dataset.steps_per_epoch = sum(_.steps_per_epoch for _ in datasets)
            if all(hasattr(_, 'build_shape') for _ in datasets):
                dataset.build_shape = next(_.build_shape for _ in datasets)
            if all(hasattr(_, 'config') for _ in datasets):
                dataset.config = types.SimpleNamespace(merge=method)
                for attr in set.intersection(*(set(_.config.__dict__) for _ in datasets)):
                    setattr(dataset.config, attr, tuple(getattr(_.config, attr) for _ in datasets))
            return dataset
        raise ValueError

dataset_merge = Dataset.merge
