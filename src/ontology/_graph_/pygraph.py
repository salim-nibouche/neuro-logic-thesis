
import numpy as np, pandas as pd, warnings
from itertools import chain, count
from collections import defaultdict

from ...utils import hashable
from ...utils.multiprocessing import mp_imap, ncpu

@property
def adj_property(self):
    try:
        return self._adj
    except AttributeError:
        self._adj = adj = (
            self.e.reset_index()[['source', 'target']].groupby('source', group_keys=False)['target']
            .apply(set).to_dict()
        )
        return adj

def _recursive_neighborhood_(v, adj, max_depth):
    all = {v}
    n = {0: {v}}
    for i in (range(max_depth) if max_depth is not None else count()):
        n[i+1] = new = set(chain.from_iterable(map(adj.__getitem__, n[i]))) - all
        if not new:
            break
        if max_depth is None or i != max_depth - 1:
            all.update(new)
    return pd.DataFrame([[t, d] for d, t in n.items()], columns=['target', 'depth']).explode('target').dropna()

def recursive_neighborhood(self, source=None, max_depth=1, processes=ncpu, chunksize=100, verbose=0, **kwargs):
    kwargs['method'] = kwargs.pop('pchild_method', None)
    source = self.v.index if source is None else [source] if hashable(source) else source
    result = []
    for s, n in zip(source, list(mp_imap(
        _recursive_neighborhood_, source, const_args=(defaultdict(set, self.adj), max_depth),
        processes=processes, verbose=verbose, chunksize=chunksize, **kwargs
    ))):
        n['source'] = s
        result.append(n)
    return pd.concat(result).set_index(['source', 'target'])['depth']

