
import sys, os
import numpy as np, pandas as pd

from itertools import chain
from functools import reduce
from collections import defaultdict

from ...ontology import PartialOntology

from ....utils.multiprocessing import mp_imap
from ....utils.debug import verbose_wrap
from ....utils.resource import ncpu
from ....utils import reversed_tuple, sorted_tuple

def _compute_ngrams_(x, d):
    x = tuple(x.split())
    return [' '.join(x[i:i+d]) for i in range(len(x)-d+1) if len(set(x[i:i+d])) == d]

def compute_ngrams(
        df, columns, max_size=3, processes=ncpu, chunksize=100, 
        verbose=0, **kwargs
    ):
    kwargs['method'] = kwargs.pop('pchild_method', None)
    for col in columns:
        for d in range(1,max_size+1):
            df[col+'_token_'+str(d)] = list(mp_imap(
                _compute_ngrams_, df[col+'_token'], const_args=(d,),
                processes=processes, chunksize=chunksize,
                verbose=verbose, **kwargs
            ))
        df[col+'_token_n'] = reduce(
            lambda x,y:x+y, 
            (df[col+'_token_'+str(d)] for d in range(1,max_size+1))
        )

def _extract_nlp_attributes(x, keys, merge):
    if not merge:
        dic = [defaultdict(set) for _ in keys]
        for token in x[[*keys, 'token']].values:
            for i, key in enumerate(keys):
                dic[i][token[-1]].add(token[i])
        return list({key: sorted_tuple(val) for key, val in row.items()} for row in dic)
    else:
        dic = defaultdict(set)
        for token in x[[*keys, 'token']].values:
            for i, key in enumerate(keys):
                dic[token[-1]].add(token[i])
        return {key: sorted_tuple(val) for key, val in dic.items()}

def compute_postag(
    df, columns, processes=ncpu, chunksize=100, verbose=0, **kwargs
    ):
    kwargs['method'] = kwargs.pop('pchild_method', None)
    for col in columns:
        df[col + '_pos'] = list(mp_imap(
            _extract_nlp_attributes, df[col+'_nlp'], const_args=(['pos_', 'tag_'], True),
            processes=processes, chunksize=chunksize,
            verbose=verbose, **kwargs
        ))

def _pos_from_token(item):
    token, pos = item
    return sorted_tuple(set(chain.from_iterable(map(pos.__getitem__, token.split(' ')))))

@verbose_wrap
def compute_ngram_ontology(
        df, column=('label', 'description'), level=('level',),
        vertex_property=(), edge_property=(), postag=True,
        max_size=3, processes=ncpu, chunksize=100, verbose=0, **kwargs
    ):
    
    verbose('compute ngrams')
    
    vertex_property = dict(vertex_property)
    edge_property = dict(edge_property)
    
    df_ngram = df.copy()
    column = [column] if isinstance(column, (str, int)) else column
    
    compute_ngrams(
        df_ngram, column, max_size=max_size, 
        processes=processes, chunksize=chunksize, verbose=verbose, **kwargs
    )
    
    if postag:
        verbose('extract postag')
        compute_postag(
            df_ngram, column,
            processes=processes, chunksize=chunksize, verbose=verbose, **kwargs
        )
    
    verbose('process node data')
    
    vdf_ngram = pd.DataFrame()
    series_ngram = [
        df_ngram[col+'_token_n'].explode().drop_duplicates().dropna() 
        for col in column
    ]
    vdf_ngram['vertex'] = pd.concat(series_ngram, ignore_index=True)
    vdf_ngram['vertex'] = vdf_ngram['vertex'].apply(lambda x: 'ng: '+x)
    for key in level:
        vdf_ngram[key] = 'ngram'
    for key,value in vertex_property.items():
        vdf_ngram[key] = value
    vdf_ngram.drop_duplicates(inplace=True)
    for key,value in vertex_property.items():
        vdf_ngram[key] = [value]*len(vdf_ngram)
    
    verbose('process edge data')
    
    kwargs['method'] = kwargs.pop('pchild_method', None)
    edf_ngram = []
    for col in column:
        edf_ngram_ = df_ngram[[
            'vertex', col + '_token_n', *level, *((col + '_pos',) * bool(postag))
        ]].explode(col+'_token_n').drop_duplicates(['vertex', col + '_token_n']).dropna()
        if postag:
            edf_ngram_[col + '_pos'] = list(mp_imap(
                _pos_from_token, edf_ngram_[[col+'_token_n', col + '_pos']].values,
                processes=processes, chunksize=chunksize, verbose=verbose, **kwargs
            ))
        edf_ngram_.rename(columns={'vertex':'source', col+'_token_n':'target', col+'_pos': 'pos'}, inplace=True)
        edf_ngram_['tag'] = 'has_' + col
        edf_ngram.append(edf_ngram_)
    
    edf_ngram = pd.concat(edf_ngram, ignore_index=True, sort=False)
    edf_ngram['target'] = edf_ngram['target'].apply(lambda x: 'ng: '+x)
    for lvl in level:
        edf_ngram[lvl] = edf_ngram[lvl].apply(lambda x: (x,'ngram'))
#     edf_ngram['distance'] = 1.
    for key,value in edge_property.items():
        edf_ngram[key] = [value]*len(edf_ngram)
    
    verbose('append reversed edges')
    
    edf_ngram_reversed = edf_ngram.rename(columns={'source':'target','target':'source'})
    for lvl in level:
        edf_ngram_reversed[lvl] = edf_ngram_reversed[lvl].apply(reversed_tuple)
    edf_ngram_reversed['tag'] = edf_ngram_reversed['tag'].apply(lambda x: x.replace('has_', 'is_'))
    edf_ngram = pd.concat([edf_ngram, edf_ngram_reversed], ignore_index=True, sort=False)
    
    edf_ngram.drop_duplicates(inplace=True)
    
    return PartialOntology(vdf_ngram, edf_ngram)





