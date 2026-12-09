
import numpy as np, pandas as pd
from functools import reduce
from ..multiprocessing import mp_imap
from ..debug import verbose_wrap

def _get_data_(col, df, columns_, subspace, column):
    from ..math import mod_hash
    df_col_ = df[col].copy()
    stats = {}
    stat = lambda x:'%.2f +/- %.2f (%d%%=%d)'%(np.mean(x),np.std(x),int(len(x)*100/(~df_col_.isna()).sum()),len(x))
    if subspace[columns_[col]]['space'] == 'choice':
        if 'aliases' in subspace[columns_[col]]:
            df_col_ = df_col_.apply(dict(enumerate(subspace[columns_[col]]['aliases'])).get)
        else:
            df_col_ = df_col_.apply(dict(enumerate(subspace[columns_[col]]['choices'])).get)
            df_col_ = df_col_.apply(lambda x: x['name'] if isinstance(x, dict) and 'name' in x else str(x))
        stats[col] = pd.DataFrame({'_'+col+'_': df_col_, column:df[column]}).groupby('_'+col+'_')[column].apply(stat)
        stats[col].index = stats[col].index.map(lambda x: (x,))
    else:
        if subspace[columns_[col]]['space'] in {'loguniform', 'qloguniform'}:
            df_col_ = df_col_.apply(np.log)
        stats[col,'step'] = round((df_col_.max()-df_col_.min())/3.9,3)
        df_col_ = df_col_.apply(lambda x: mod_hash(x, stats[col,'step']))
        stats[col] = pd.DataFrame({'_'+col+'_': df_col_, column:df[column]}).groupby('_'+col+'_')[column].apply(stat)
        stats[col] = stats[col].copy().sort_index()
        if subspace[columns_[col]]['space'] in {'loguniform', 'qloguniform'} or columns_[col][-4:] == '_log':
            stats[col].index = stats[col].index.map(lambda x: (x,'%.2e'%np.exp(x)))
        else:
            stats[col].index = stats[col].index.map(lambda x: (x,))
    return stats, df_col_

@verbose_wrap
def get_data(trials, columns, subspace, column='loss', ncpu=1, verbose=0, pchild_method=None):
    verbose('fetching trials data')
    columns_=dict(map(reversed,columns.items()))
    df = trials[list(columns) + [column]].rename(columns=columns)
    stats={}
    for col, (stats_, df_col_) in zip(columns_, mp_imap(
        _get_data_, columns_, const_args=(df, columns_, subspace, column),
        processes=ncpu, chunksize=1, method=pchild_method, verbose=verbose
    )):
        stats.update(stats_)
        df['_'+col+'_'] = df_col_
    space = [(col,x[0],x[-1])  for col in sorted(columns_) for x in stats[col].index]
    space_flat = [(col, x) for col,x,_ in space]
    space_flat_display = [(col, x) for col,_,x in space]
    return {'df':df, 'sf':space_flat, 'sfd':space_flat_display, 'stat':stats}

def _matrix_str_(item, op, df, filt, space_flat, column):
    col, val = item
    return [
        getattr(df[filt & (df['_%s_'%col]==val) & (df['_%s_'%col_]==val_)][column], op)()
        for col_,val_ in space_flat
    ]

def _matrix_callable_(item, op, df, filt, space_flat, column):
    col, val = item
    return [
        op(df[filt & (df['_%s_'%col]==val) & (df['_%s_'%col_]==val_)][column])
        for col_,val_ in space_flat
    ]

@verbose_wrap
def matrix(data, op, column='loss', threshold=None, ncpu=1, verbose=0, pchild_method=None, **kwargs):
    df = data['df']
    space_flat = data['sf']
    verbose('computing filter')
    filt = reduce(
        pd.Series.__and__, 
        (
            (
                df['_%s_'%col]==val 
                if not isinstance(val, set) 
                else df['_%s_'%col].apply(val.__contains__)
            ) 
            for col, val in kwargs.items() 
            if col[-4:]!='_not'
        ), 
        pd.Series([True]*len(df), index=df.index)
    )
    filt = filt & reduce(
        pd.Series.__and__, 
        (
            (
                df['_%s_'%col[:-4]]!=val 
                if not isinstance(val, set) 
                else ~df['_%s_'%col[:-4]].apply(val.__contains__)
            ) 
            for col, val in kwargs.items() 
            if col[-4:]=='_not'
        ),
        filt
    )
    if isinstance(op,str) or callable(op):
        verbose('computing matrix for operator %r' % op)
        worker = _matrix_str_ if isinstance(op,str) else _matrix_callable_
        m = pd.DataFrame(
            list(mp_imap(
                worker, space_flat, const_args=(op, df, filt, space_flat, column),
                processes=ncpu, chunksize=1, method=pchild_method, verbose=verbose
            )),
            columns=pd.MultiIndex.from_tuples(data['sfd']),
            index=pd.MultiIndex.from_tuples(data['sfd'])
        )
    else:
        verbose('computing matrices')
        return reduce(
            pd.DataFrame.__add__, 
            [
                matrix(
                    df, o, threshold=threshold, 
                    ncpu=ncpu, verbose=verbose.indent, pchild_method=None, 
                    **kwargs
                )
                .applymap(lambda x: (x,))
                for o in op
            ]
        )
    if threshold is not None:
        verbose('processing threshold')
        m_len = matrix(data, len, ncpu=ncpu, verbose=verbose.indent, pchild_method=None, **kwargs)
        m[m_len < threshold] = np.nan
    return m

