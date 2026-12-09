
import numpy as np, pandas as pd, wn, warnings, threading

from wn import morphy
from Levenshtein import distance as levenshtein
from collections import defaultdict
from multiprocessing.util import ForkAwareLocal

from .util import load_own
from ..nlp.ngram import compute_ngram_ontology
from ..nlp.lang import translate_ontology, detect_lang
from ...ontology import PartialOntology, Ontology
from ....utils.nlp import nlp as _nlp
from ....utils.data import DATA_PATH, save, load
from ....utils.multiprocessing import mp_imap
from ....utils.resource import ncpu
from ....utils.debug import verbose_wrap
from ....utils import reversed_tuple, partial, sorted_tuple

_entry_pos = {
    'adjective_satellite': 'a', 
    'noun': 'n', 
    'adverb': 'r', 
    'adjective': 'a', 
    'verb': 'v'
}

_nlp_pos = {
    "ADJ": "a",    "ADP": "",    "ADV": "r",    "AUX": "",    "CONJ": "",    "CCONJ": "",
    "DET": "",    "INTJ": "",    "NOUN": "n",    "NUM": "nvar",    "PART": "",    "PRON": "",
    "PROPN": "n",    "PUNCT": "",    "SCONJ": "",    "SYM": "nvar",    "VERB": "v",    "X": "nvar",
    "EOL": "",    "SPACE": "",    ".": "",    ",": "",    "-LRB-": "",    "-RRB-": "",    "``": "",
    '""': "",    "''": "",    ":": "",    "$": "nvar",    "#": "nvar",    "AFX": "nvar",    "CC": "",
    "CD": "nvar",    "DT": "",    "EX": "",    "FW": "nvar",    "HYPH": "",    "IN": "",    "JJ": "a",
    "JJR": "a",    "JJS": "a",    "LS": "",    "MD": "",    "NIL": "nvar",    "NN": "n",    "NNP": "n",
    "NNPS": "n",    "NNS": "n",    "PDT": "",    "POS": "",    "PRP": "",    "PRP$": "",    "RB": "r",
    "RBR": "r",    "RBS": "r",    "RP": "r",    "TO": '',    "UH": "nvar",    "VB": "v",    "VBD": "v",
    "VBG": "v",    "VBN": "v",    "VBP": "v",    "VBZ": "v",    "WDT": "",    "WP": "",    "WP$": "",
    "WRB": "",    "SP": "",    "ADD": "",    "NFP": "",    "GW": "nvar",    "XX": "nvar",    "BES": '',
    "HVS": '',    "_SP": ""
}

_tls = ForkAwareLocal()
def _get_lexicon():
    try:
        return _tls.lexicon
    except AttributeError:
        _tls.lexicon = lexicon = wn.Wordnet('oewn:2023')
        lexicon.lemmatizer = morphy.Morphy(lexicon)
        return lexicon

def _get_entry(x, entry_dic, wn_pos_dic, keep_ngram):
    x, ng = x[4:], x
    if not(words := _get_lexicon().words(x)):
        return [ng] if keep_ngram and x.count(' ') == 0 else []
    entries = [entry for word in words for entry in entry_dic[word.lemma()] if wn_pos_dic[entry] == word.pos]
    if not entries:
        warnings.warn('ngram %r could not be associated with wordnet entries' % x)
    return entries

@verbose_wrap
def compute_wordnet_ontology(
    o, /, *, own=None, column=('label',), max_size=3, keep_ngram=True, 
    exclude=('wn: have#have-n', 'wn: have#have-v'), postag=True,
    verbose=1, processes=ncpu, chunksize=100, **kwargs
):
    if own is None:
        own = load_own()
    
    verbose('compute ngram links')
    
    ong = compute_ngram_ontology(
        o.v.reset_index(), column=column, level=(), postag=postag,
        vertex_property=dict(type='ngram', ontology='ngram'), edge_property=(), max_size=max_size, 
        verbose=verbose.indent, processes=processes, chunksize=chunksize, **kwargs
    )
    entry_dic = own.v.loc[own.v['type'] == 'LexicalEntry', 'canonicalForm'].reset_index().groupby('canonicalForm', group_keys=False)['vertex'].apply(list).to_dict()
    wn_pos_dic = own.v.loc[own.v['type'] == 'LexicalEntry', 'partOfSpeech'].apply(_entry_pos.__getitem__).to_dict()
    
    kwargs['method'] = kwargs.pop('pchild_method', None)
    ong.v['wn'] = list(mp_imap(
        _get_entry, ong.v.index, const_args=(entry_dic, wn_pos_dic, keep_ngram),
        verbose=verbose, processes=processes, chunksize=chunksize, **kwargs
    ))
    
    verbose('link ngrams to wordnet entries')
    
    wn_map = ong.v['wn'].to_dict()
    edf = ong.e.loc[ong.tag.str.startswith('has_'), ['pos'] * postag].reset_index()
    edf['target'] = edf['target'].apply(wn_map.__getitem__)
    edf = edf.explode('target').dropna()
    edf['tag'] = edf['tag'].apply(lambda x: x[:-3] if x[-3:] == '_en' else x)
    
    if postag and (duplicated := edf.duplicated(['source', 'target', 'tag'], keep=False)).any():
        edf = edf[['source', 'target', 'tag', 'pos']]
        pos = defaultdict(set)
        for s, t, p, a in edf[duplicated].values:
            pos[s, t, p].update(a)
        edf = pd.concat(
            [
                edf[~duplicated],
                pd.DataFrame(
                    [[*key, sorted_tuple(a)] for key, a in pos.items()],
                    columns=['source', 'target', 'tag', 'pos']
                )
            ],
            axis=0
        )
    
    edf['distance'] = 1
    if postag:
        verbose('postag selection')
        pos = edf['pos'].apply(lambda p: ''.join(map(_nlp_pos.__getitem__, p)))
        edf['pos_filter'] = [w[:3] != 'wn:' or wn_pos_dic[w] in p for w, p in zip(edf['target'], pos)]
        edf.loc[~edf['pos_filter'], 'distance'] = np.inf
    
    verbose('append reversed links')
    
    edf_reversed = edf.rename(columns={'source':'target','target':'source'})
    edf_reversed['tag'] = edf_reversed['tag'].apply(lambda x: x.replace('has_', 'is_'))
    edf = pd.concat([edf, edf_reversed], ignore_index=True, sort=False)
    edf.drop_duplicates(inplace=True)
    
    verbose('finalize')
    
    vdf = (
        ong.v.loc[edf.loc[edf['target'].str.startswith('ng:'), 'target'].unique(), ['type', 'ontology']]
        if keep_ngram
        else pd.DataFrame(columns=['type'], index=pd.Index([], name='vertex'))
    )
    
    if len(exclude):
        exclude = set(exclude)
        vdf = vdf[~vdf.index.map(exclude.__contains__).values]
        edf = edf[~(edf['source'].apply(exclude.__contains__) | edf['target'].apply(exclude.__contains__))]
    
    edf = edf.set_index(['source', 'target', 'tag'])
    
    return PartialOntology(vdf, edf)

@verbose_wrap
def wordnet_extend(
    o, /, *, own=None, column=('label',), translate=None, nlp=None, postag=True,
    max_size=3, keep_ngram=True, exclude=('wn: have#have-n', 'wn: have#have-v'), 
    predicate=None, concept=None, type=None, drop_isolated=False, 
    verbose=1, processes=ncpu, chunksize=100, **kwargs
):
    mp_kwargs = dict(verbose=verbose.indent, processes=processes, chunksize=chunksize, **kwargs)
    if translate is not None and translate is not False:
        verbose('translate ontology')
        if translate is True:
            translate = ()
        translate = dict(dest='en', column=column, **mp_kwargs) | dict(translate)
        if translate['dest'] != 'en' or not(set(translate['column']) <= set(column)):
            raise ValueError
        o = o | translate_ontology(o, **translate)
        translated_column = set(translate['column'])
        column = [col + '_en' * (col in translated_column) for col in column]
    if nlp is not None and nlp is not False:
        verbose('tokenize and compute nlp')
        if nlp is True:
            nlp = ()
        nlp = dict(nlp)
        if not (set(nlp) <= {'corpus', 'tokenizer', 'lower', 'remove_stop', 'unidecode'}):
            raise ValueError
        nlp = dict(
            lang='en', corpus='en_core_web_md', tokenizer=True, return_nlp=True,
            remove_punct=True, lower=True, remove_stop=True, unidecode=True,
            token_attributes=('text',) + ('pos_', 'tag_') * bool(postag), **mp_kwargs
        ) | nlp
        vinfo = dict()
        for col in column:
            vinfo[col + '_token'], vinfo[col+'_nlp'] = _nlp(o.v[col], **nlp)
        o = o.assign(vinfo=vinfo)
    verbose('compute wordnet entry links')
    if own is None or own == 'auto_extend':
        own = load_own(own == 'auto_extend')
    if predicate is not None:
        own = own[own.efilter(tag=set(predicate) if not isinstance(predicate, str) else predicate)]
    if concept is not None:
        own = own[own.vfilter(vertex=set(concept))]
    e = compute_wordnet_ontology(
        o, own=own, column=column, max_size=max_size, postag=postag,
        keep_ngram=keep_ngram, exclude=exclude, **mp_kwargs
    )
    verbose('extend ontology')
    if 'distance' not in own.e.keys():
        own = own.assign(einfo=dict(distance=1))
    vinfo, einfo = dict(), dict()
    if 'distance' not in o.e.keys():
        einfo['distance'] = 1
    if type is not None:
        vinfo['type'] = o.v[type] if isinstance(type, str) and type in o.v.keys() else type
    if vinfo or einfo:
        o = o.assign(vinfo=vinfo, einfo=einfo)
    own = e | own
    if drop_isolated:
        own = own.drop_isolated_vertices(e=['is_' + col for col in column])
    return o | own


@verbose_wrap
def ngram_extend(
    o, /, *, own=None, column=('label',), translate=None, nlp=None, max_size=3,
    type=None, postag=True, verbose=1, processes=ncpu, chunksize=100, **kwargs
):
    mp_kwargs = dict(verbose=verbose.indent, processes=processes, chunksize=chunksize, **kwargs)
    if translate is not None and translate is not False:
        verbose('translate ontology')
        if translate is True:
            translate = ()
        translate = dict(dest='en', column=column, **mp_kwargs) | dict(translate)
        if translate['dest'] != 'en' or not(set(translate['column']) <= set(column)):
            raise ValueError
        o = o | translate_ontology(o, **translate)
        translated_column = set(translate['column'])
        column = [col + '_en' * (col in translated_column) for col in column]
    if nlp is not None and nlp is not False:
        verbose('tokenize and compute nlp')
        if nlp is True:
            nlp = ()
        nlp = dict(nlp)
        if not (set(nlp) <= {'corpus', 'tokenizer', 'lower', 'remove_stop', 'unidecode'}):
            raise ValueError
        nlp = dict(
            lang='en', corpus='en_core_web_md', tokenizer=True, return_nlp=True,
            remove_punct=True, lower=True, remove_stop=True, unidecode=True,
            token_attributes=('text',) + ('pos_', 'tag_') * bool(postag), **mp_kwargs
        ) | nlp
        vinfo = dict()
        for col in column:
            vinfo[col + '_token'], vinfo[col+'_nlp'] = _nlp(o.v[col], **nlp)
        o = o.assign(vinfo=vinfo)
    verbose('compute ngrams')
    ong = compute_ngram_ontology(
        o.v.reset_index(), column=column, level=(), postag=postag,
        vertex_property=dict(type='ngram', ontology='ngram'), edge_property=dict(distance=1), max_size=max_size, 
        verbose=verbose.indent, processes=processes, chunksize=chunksize, **kwargs
    )
    ong = ong.assign(e=lambda e: (*e[:2], tag[:-3] if (tag := e[2])[-3:] == '_en' else tag))
    verbose('extend ontology')
    vinfo, einfo = dict(), dict()
    if 'distance' not in o.e.keys():
        einfo['distance'] = 1
    if type is not None:
        vinfo['type'] = o.v[type] if isinstance(type, str) and type in o.v.keys() else type
    if vinfo or einfo:
        o = o.assign(vinfo=vinfo, einfo=einfo)
    return o | ong
