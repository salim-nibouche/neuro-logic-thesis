
import sys, os, numpy as np, pandas as pd, warnings

from functools import reduce
from googletrans import Translator, client

from ...ontology import Ontology

from ....utils.multiprocessing import mp_imap
from ....utils.resource import ncpu
from ....utils.debug import verbose_wrap
from ....utils import hashable

def _init_():
    global translator
    translator = Translator()

def _detect_(series):
    series = series[series != ''].sample(frac=1)
    series = series[(series.str.len().cumsum() - len(series.iloc[0])) < 15000]
    x = '\n'.join(series)[:10000].rsplit(' ', 1)[0]
    model = translator.detect(x)
    return [model.lang, model.confidence]

def detect_lang(df, column=None, processes=ncpu, verbose=0, **kwargs):
    
    kwargs['method'] = kwargs.pop('pchild_method', None)
    
    if not isinstance(df, pd.DataFrame):
        raise TypeError
    column = (
        [column] if isinstance(column, (int, str)) 
        else list(column) if column is not None 
        else list(df.keys())
    )
    values = list(mp_imap(
        _detect_, list(map(df.__getitem__, column)), 
        initializer=_init_, processes=processes, chunksize=1, verbose=verbose, **kwargs
    ))
    return pd.DataFrame(values, columns=['lang', 'confidence'], index=column)

def _translate_(x, src, dest, sep):
    x_src = x.split(sep, 1)[0].rstrip()
    if not x_src:
        return ''
    for i in range(5):
        try:
            x_dest = translator.translate(x, src=src, dest=dest).text.split(sep, 1)[0].rstrip()
        except (client.httpcore._exceptions.ReadTimeout, client.httpcore._exceptions.WriteError):
            pass
        else:
            if x_dest == x_src and translator.detect(x_dest).lang != dest:
                for i in range(5):
                    try:
                        return translator.translate(x_src, src=src, dest=dest).text.split(sep, 1)[0].rstrip()
                    except (client.httpcore._exceptions.ReadTimeout, client.httpcore._exceptions.WriteError):
                        pass
            return x_dest
    warnings.warn('could not translate %r' % x)
    return ''

@verbose_wrap
def translate_ontology(
        O, column=None, src=None, dest='en', context=1, context_column=None, context_sample=None, sep='¤',
        processes=ncpu, server_processes=None, chunksize=10, verbose=0, **kwargs
    ):
    if server_processes is None: server_processes = processes
    column = list(O.v.keys()) if column is None else [column] if isinstance(column, str) else list(column)
    dest_ = (dest,) if isinstance(dest, str) else tuple(dest)
    if src is None:
        verbose('langugage detection')
        lang = detect_lang(O.v, column=column, processes=processes, verbose=verbose, **kwargs)
    else:
        lang = pd.DataFrame([[src, 1.]] * len(column), columns=['lang', 'confidence'], index=column)
    if context > 0:
        verbose('context computation')
        ctx = O.recursive_neighborhood(max_depth=context, processes=processes, verbose=verbose, **kwargs)
        if context_sample is not None:
            ctx = (
                ctx.groupby('source', group_keys=False)
                .apply(lambda x: 
                    x.sort_values().iloc[1:].sample(min(len(x)-1, context_sample))
                    .index.get_level_values('target')
                )
            )
        else:
            ctx = (
                ctx.groupby('source', group_keys=False)
                .apply(lambda x: 
                    x.sort_values().iloc[1:]
                    .index.get_level_values('target')
                )
            )
        ctx_data = pd.DataFrame(index=O.v.index)
        for col in (column if context_column is None else context_column):
            if O.v[col].apply(lambda x: sep in x).any():
                raise ValueError(col)
            dic = O.v[col].to_dict()
            ctx_data[col] = ctx.apply(lambda x: (' ' + sep + ' ').join(map(dic.__getitem__, x)))
        if context_column is not None:
            ctx_data = ctx_data.agg((' ' + sep + ' ').join, axis=1)
            ctx_data = {col: ctx_data for col in column}
    vdf = pd.DataFrame(index=O.v.index)
    edf = pd.DataFrame({'source': [], 'target':[], 'tag':[]}).set_index(['source', 'target', 'tag'], drop=True)
    kwargs['method'] = kwargs.pop('pchild_method', None)
    for col in column:
        data = (O.v[col] + (' ' + sep + ' ') + ctx_data[col]) if context > 0 else O.v[col]
        data = data.str.slice(None, 15000)
        if (mask := data.str.len() == 15000).any():
            data.loc[mask] = data.loc[mask].str.rsplit(pat=' ', n=1, expand=True)[0]
        for dest in dest_:
            src, conf = lang.loc[col, 'lang'], lang.loc[col, 'confidence']
            verbose('column=%r, src=%s (confidence=%.2f), dest=%s' % (col, src, conf, dest))
            vdf[col + '_' + dest] = list(mp_imap(
                _translate_, data, const_args=(src, dest, sep), initializer=_init_, 
                processes=server_processes, chunksize=chunksize, verbose=verbose, **kwargs
            ))
    return Ontology(vdf, edf)


