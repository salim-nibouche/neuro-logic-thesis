

import pandas as pd
import numpy as np

import re
from unidecode import unidecode
import codecs
from Levenshtein import distance as levenshtein
from Levenshtein import editops as _editops_

from nltk.stem.snowball import FrenchStemmer, EnglishStemmer
from nltk.tokenize import RegexpTokenizer

from .multiprocessing import mp_imap, mp_map, mp_imap_unordered
from .resource import ncpu

encode_list = [
    ('Ã¡', 'á'), ('Ã€', 'À'), ('Ã¤', 'ä'), ('Ã„', 'Ä'), ('Ã£', 'ã'),
    ('Ã¥', 'å'), ('Ã…', 'Å'), ('Ã¦', 'æ'), ('Ã†', 'Æ'), ('Ã§', 'ç'),
    ('Ã‡', 'Ç'), ('Ã©', 'é'), ('Ã‰', 'É'), ('Ã¨', 'è'), ('Ãˆ', 'È'),
    ('Ãª', 'ê'), ('ÃŠ', 'Ê'), ('Ã«', 'ë'), ('Ã‹', 'Ë'), ('Ã-\xad\xad', 'í'),
    ('Ã¬', 'ì'), ('ÃŒ', 'Ì'), ('Ã®', 'î'), ('ÃŽ', 'Î'), ('Ã‚', 'Â'),
    ('Ã¯', 'ï'), ('Ã±', 'ñ'), ('Ã‘', 'Ñ'), ('Ã³', 'ó'), ('Ãƒ', 'Ã'),
    ('Ã“', 'Ó'), ('Ã²', 'ò'), ('Ã’', 'Ò'), ('Ã´', 'ô'), ('Ã”', 'Ô'),
    ('Ã¶', 'ö'), ('Ã–', 'Ö'), ('Ãµ', 'õ'), ('Ã•', 'Õ'), ('Ã¸', 'ø'),
    ('Ã˜', 'Ø'), ('Å“', 'œ'), ('Å’', 'Œ'), ('ÃŸ', 'ß'), ('Ãº', 'ú'),
    ('Ãš', 'Ú'), ('Ã¹', 'ù'), ('Ã™', 'Ù'), ('Ã»', 'û'), ('Ã›', 'Û'),
    ('Ã¼', 'ü'), ('Ãœ', 'Ü'), ('â‚¬', '€'), ('â€™', '’'), ('â€š', '‚'),
    ('Æ’', 'ƒ'), ('â€ž', '„'), ('â€¦', '…'), ('â€¡', '‡'), ('Ë†', 'ˆ'),
    ('â€°', '‰'), ('Å ', 'Š'), ('â€¹', '‹'), ('Å½', 'Ž'), ('â€˜', '‘'),
    ('â€œ', '“'), ('â€¢', '•'), ('â€“', '–'), ('â€”', '—'), ('Ëœ', '˜'),
    ('â„¢', '™'), ('Å¡', 'š'), ('â€º', '›'), ('Å¾', 'ž'), ('Å¸', 'Ÿ'),
    ('Â¡', '¡'), ('Â¢', '¢'), ('Â£', '£'), ('Â¤', '¤'), ('Â¥', '¥'),
    ('Â¦', '¦'), ('Â§', '§'), ('Â¨', '¨'), ('Â©', '©'), ('Âª', 'ª'),
    ('Â«', '«'), ('Â¬', '¬'), ('Â®', '®'), ('Â¯', '¯'), ('Â°', '°'),
    ('Â±', '±'), ('Â²', '²'), ('Â³', '³'), ('Â´', '´'), ('Âµ', 'µ'),
    ('Â¶', '¶'), ('Â·', '·'), ('Â¸', '¸'), ('Â¹', '¹'), ('Âº', 'º'),
    ('Â»', '»'), ('Â¼', '¼'), ('Â½', '½'), ('Â¾', '¾'), ('Â¿', '¿'),
    ('Ã ', 'à '), ('â€ ', '†'), ('â€', '”'), ('Ã¢', 'â'), 
    #('Ã', 'Á'), ('Ã', 'Í'), ('Ã', 'Ï')
    ('â(¬', '€'), ('â"¢', '™'), ("â€", "”"),# ("â€™", "’"),
    ('Ã', 'à'),
]
encode_list = list(sorted(encode_list, key=lambda x:x[0], reverse=True))

escape_list = [
    (':\\s*{\\n}{\\n}', ':'), ('{\\n}{\\n}', '<sep>'), ('{\\n}', '<sep>'),
    ('\\n', '\n'), ('\\r', '\r'), ('\\"', '"'), ("\\'", "'"),
]


def _text_(x):
    return re.sub(r'\(.*\)|\\b', '', x)
def _text__(x):
    return re.sub(r'\(.*\)|\\b', '', x) + ('_' if '(' in x else '')
def _plural_(x):
    return (x+'x' if x[-2:] == 'au' 
            else x if x[-1:] == 'x' or _text_(x) in {'le', 'la', 'l', 'son', 'sa', 
                                                   'au', 'à la', 'a la', 'de la', 'du', 'des'} 
            else x + 's')

suffix_couples = [
    (r'(?<=\w)', r'(?<=\w)'),
    (r'(?<=\w)', r'(?<=\w)e'),
    (r'(?<=\w)f', r'(?<=\w)ve'),
    (r'(?<=\w)au', r'(?<=\w)lle'),
    (r'(?<=\w)e', r'(?<=\w)esse'),
    (r'(?<=\w)eur', r'(?<=\w)rice'),
    (r'(?<=\w)eur', r'(?<=\w)euse'),
    (r'(?<=\w)eur', r'(?<=\w)eure'),
    (r'(?<=\w)eur', r'(?<=\w)eresse'),
    (r'(?<=\w)eur', r'(?<=\w)esse'),
    (r'(?<=\w)eux', r'(?<=\w)euse'),
    (r'(?<=\w)oux', r'(?<=\w)ouse'),
    (r'(?<=\w)er', r'(?<=\w)ère'),
    (r'(?<=\w)er', r'(?<=\w)¿re'),
    (r'(?<=\w)er', r'(?<=\w)ere'),
    (r'(?<=\w)er', r'(?<=\w)euse'),
    (r'(?<=\w)en', r'(?<=\w)ère'),
    (r'(?<=\w)en', r'(?<=\w)¿re'),
    (r'(?<=\w)en', r'(?<=\w)ere'),
    (r'(?<=\w)en', r'(?<=\w)enne'),
    (r'(?<=\w)on', r'(?<=\w)onne'),
    (r'(?<=\w)el', r'(?<=\w)elle'),
    (r'(?<=\w)et', r'(?<=\w)ette'),
    (r'(?<=\w)et', r'(?<=\w)ète'),
    (r'(?<=\w)et', r'(?<=\w)¿te'),
    (r'(?<=\w)et', r'(?<=\w)ete'),
    (r'(?<=\w)olo', r'(?<=\w)ola'),
    (r'(?<=\w)man', r'(?<=\w)maid'),
    (r'\ble', r'\bla'),
    (r'\ble', r'\bles'),
    (r'\bla', r'\bles'),
    (r'\bau', r'\bà la'),
    (r'\bau', r'\ba la'),
    (r'\bau', r'\baux'),
    (r'\bdu', r'\bde la'),
    (r'\bdu', r'\bdes'),
    (r'\bson', r'\bsa'),
    (r'\bl', r'\bla')
]

suffix_couples += [(y,x) for x,y in suffix_couples]
suffix_couples += [(_plural_(x), _plural_(y)) for x,y in suffix_couples]
suffix_couples = list(sorted(set(suffix_couples), key=lambda x: tuple(map(_text__,x)), reverse=True))

suffix_regex = list(sorted(set.union(*map(set, suffix_couples)), key=_text__, reverse=True))
suffix_regex = r'(?<=\w)(?:%s)|\b(?:%s)'%('|'.join(x[7:] for x in suffix_regex if x[:7]==r'(?<=\w)'),
                                              '|'.join(x[2:] for x in suffix_regex if x[:2]==r'\b'))

suffixes = [
    'é', 'ée', 'e', 'f', 've', 'au', 'el', 'lle', 'elle', 'rice', 'trice', 'drice',
    'eur', 'euse', 'eure', 're', 'se', 'eresse', 'esse', 'sse', 'eux', 'x', 'oux', 
    'ouse', 'er', 'ier', 'ère', '¿re', 'ere', 'ière', 'i¿re', 'iere', 'en', 'enne', 
    'nne', 'ne', 'on', 'onne', 'ette', 'tte', 'te', 'ète', '¿te', 'ete', 'at', 'man', 
    'maid', 'le', 'la', 'les', 'au', 'à la', 'a la', 'du', 'de la', 'des', 'son', 'sa'
]
suffixes += [_plural_(x) for x in suffixes] + ['s']
suffixes = list(sorted(set(suffixes), reverse=True))

days = [
    'lundis?', 'mardis?', 'mercredis?', 'jeudis?', 'vendredis?', 'samedis?', 'dimanches?'
]

months = [
    r'jan(?:vier|v?\.?)', r'f[ée]v(?:rier|r?\.?)', r'mar(?:s|\.?)', r'avr(?:il|\.?)',
    r'mai', r'juin|jun\.?', r'juil(?:let|l?\.?)', r'ao[uû](?:t|\.?)', 
    r'sep(?!>)(?:tembre|t?\.?)', r'oct(?:obre|\.?)', r'nov(?:embre|\.?)', r'd[ée]c(?:embre|\.?)',
    'january', 'february', 'march', 'april', 'may', 'june', 'july', 
    'august', 'september', 'october', 'november', 'december',
]

tld_domains = [
    'community', 'directory', 'education', 'equipment', 'institute', 'marketing', 'solutions', 
    'xn--j1amh', 'xn--l1acc', 'bargains', 'boutique', 'builders', 'catering', 'cleaning', 'clothing', 
    'computer', 'democrat', 'diamonds', 'graphics', 'holdings', 'lighting', 'partners', 'plumbing', 'training', 
    'ventures', 'xn--p1ai', 'academy', 'careers', 'company', 'cruises', 'domains', 'exposed', 'flights',
    'florist', 'gallery', 'guitars', 'holiday', 'kitchen', 'recipes', 'rentals', 'reviews', 'shiksha', 
    'singles', 'support', 'systems', 'agency', 'berlin', 'camera', 'center', 'coffee', 'condos', 'dating', 
    'estate', 'events', 'expert', 'futbol', 'kaufen', 'luxury', 'maison', 'monash', 'museum', 'nagoya', 
    'photos', 'repair', 'report', 'social', 'tattoo', 'tienda', 'travel', 'viajes', 'villas', 'vision', 
    'voting', 'voyage', 'build', 'cards', 'cheap', 'codes', 'dance', 'email', 'glass', 'house', 'ninja', 
    'parts', 'photo', 'shoes', 'solar', 'today', 'tokyo', 'tools', 'watch', 'works', 'aero', 'arpa', 'asia',
    'bike', 'blue', 'buzz', 'camp', 'club', 'cool', 'coop', 'farm', 'gift', 'guru', 'info', 'jobs', 'kiwi', 
    'land', 'limo', 'link', 'menu', 'mobi', 'moda', 'name', 'pics', 'pink', 'post', 'qpon', 'rich', 'ruhr', 
    'sexy', 'tips', 'wang', 'wien', 'zone', 'biz', 'cab', 'cat', 'ceo', 'com', 'edu', 'gov', 'int', 'kim', 
    'mil', 'net', 'onl', 'org', 'pro', 'red', 'tel', 'uno', 'wed', 'xxx', 'ac', 'ad', 'ae', 'af', 'ag', 'ai', 
    'al', 'am', 'an', 'ao', 'aq', 'ar', 'as', 'at', 'au', 'aw', 'ax', 'az', 'ba', 'bb', 'bd', 'be', 'bf', 'bg', 
    'bh', 'bi', 'bj', 'bm', 'bn', 'bo', 'br', 'bs', 'bt', 'bv', 'bw', 'by', 'bz', 'ca', 'cc', 'cd', 'cf', 'cg', 
    'ch', 'ci', 'ck', 'cl', 'cm', 'cn', 'co', 'cr', 'cu', 'cv', 'cw', 'cx', 'cy', 'cz', 'de', 'dj', 'dk', 'dm', 
    'do', 'dz', 'ec', 'ee', 'eg', 'er', 'es', 'et', 'eu', 'fi', 'fj', 'fk', 'fm', 'fo', 'fr', 'ga', 'gb', 'gd', 
    'ge', 'gf', 'gg', 'gh', 'gi', 'gl', 'gm', 'gn', 'gp', 'gq', 'gr', 'gs', 'gt', 'gu', 'gw', 'gy', 'hk', 'hm', 
    'hn', 'hr', 'ht', 'hu', 'id', 'ie', 'il', 'im', 'in', 'io', 'iq', 'ir', 'is', 'it', 'je', 'jm', 'jo', 'jp', 
    'ke', 'kg', 'kh', 'ki', 'km', 'kn', 'kp', 'kr', 'kw', 'ky', 'kz', 'la', 'lb', 'lc', 'li', 'lk', 'lr', 'ls', 
    'lt', 'lu', 'lv', 'ly', 'ma', 'mc', 'md', 'me', 'mg', 'mh', 'mk', 'ml', 'mm', 'mn', 'mo', 'mp', 'mq', 'mr', 
    'ms', 'mt', 'mu', 'mv', 'mw', 'mx', 'my', 'mz', 'na', 'nc', 'ne', 'nf', 'ng', 'ni', 'nl', 'no', 'np', 'nr', 
    'nu', 'nz', 'om', 'pa', 'pe', 'pf', 'pg', 'ph', 'pk', 'pl', 'pm', 'pn', 'pr', 'ps', 'pt', 'pw', 'py', 'qa', 
    're', 'ro', 'rs', 'ru', 'rw', 'sa', 'sb', 'sc', 'sd', 'se', 'sg', 'sh', 'si', 'sj', 'sk', 'sl', 'sm', 'sn', 
    'so', 'sr', 'st', 'su', 'sv', 'sx', 'sy', 'sz', 'tc', 'td', 'tf', 'tg', 'th', 'tj', 'tk', 'tl', 'tm', 'tn', 
    'to', 'tp', 'tr', 'tt', 'tv', 'tw', 'tz', 'ua', 'ug', 'uk', 'us', 'uy', 'uz', 'va', 'vc', 've', 'vg', 'vi', 
    'vn', 'vu', 'wf', 'ws', 'ye', 'yt', 'za', 'zm', 'zw'
]

numbers = [
    'un', 'deux', 'trois', 'quatre', 'cinq', 'six', 'sept', 'huit', 'neuf', 'dix',
    'onze', 'douze'
]

tag_patterns = (
    ('<money>', r'\b\d+(?:[\s.,-]+\d+)*\s*(?:k|milles?|m|millions?|milliards?)?\s*(?:€\d*|euro?s?|e|\$\d*|dollars?)\W|\W(?:€|euro?s?|\$|dollars?)\s*\d+(?:[\s.,-]\d+)*\b'),
    ('<day>', r'\b(?:%s)\b'%'|'.join(days)),
    ('<month>', r'\b(?:%s)(?=\W|\Z)'%'|'.join(months)),
    ('<year>', r'(?<!\d)(?:19|20)\d\d(?!\d)'),
    ('<hour>', r'(?<!\d)(?:\d\d(?::\d\d)+(?:\s*gmt)?|\d{1,2}h(?:\d\d)?(?:\W*\d{1,2}h(?:\d\d)?)*)(?!\d)'),
    ('<date>', r'(?:\d{1,2}\s*(?:à|a|au|-)\s*)?(?:\d{1,2}\W+){1,2}<year>|<year>(?:\W+\d\d){1,2}(?:T<hour>(?:\.\d+\+\d+)?)?(?!\d)|\b(?:\d{1,2}\s*(?:à|a|au|-)\s*)?\d\d(?:\s*/\s*\d\d){1,2}\b|(?:(?:<day>\s*(?:à|a|au|-)\s*)?<day>\W+)?(?:\d{1,2}\s*(?:à|a|au|-)\s*)?(?:\d{1,2}(?:er)?\W+)?(?:<month>\s*(?:à|a|au|-)\s*)?<month>(?:\W+<year>)?'),
    ('<num>', r'\b(?:\d+|%s)\s*(?=(?:h|heures?|min|minutes?|jours?|mois?|semaines?|ans?|ann[ée]es?)\b)'%'|'.join(numbers)),
    ('<phone>', r'\b(?:0|\+33 ?|0033 ?|\(\+33\) ?|\(0033\) ?)[1-9](?P<sep>\W*)(?:\d\d(?P=sep)){3,4}\d\d(?!\w|(?P=sep)\d)'),
    ('<email>', r'(?!https?|ftp|<sep>)\S+(?:@|\[a\]|\[at\])\S+(?<![.,])'),
    ('<url>', r'@\w+|(?:\S+(?<=\w)\.(?:%s)|(?:(?:https?|ftp):\/\/.?|www\.)\S+)(?:/\S+)?(?<![.,])(?!\w)'%'|'.join(tld_domains)),
    ('<postalcode>', r'\(\s*\d{2}\s*\d{3}\s*\)|\b\d{2}\s*\d{3}\b'),
    ('<code>', r'\b(?:(?!\d)\w[\w_:.-]*)?(?:\d[\w_:.-]*(?!\d)\w[\w_:.-]*){2,}(?:\d[\w_:.-]*)?\b|\b(?:\d[\w_:.-]*)?(?:(?!\d)\w[\w_:.-]*\d[\w_:.-]*){2,}(?:(?!\d)\w[\w_:.-]*)?\b|\b(?!\d)\w[\w_:.-]*\d{3,}[\w_:.-]*\b|\b\d{3,}[\w_:.-]*(?!\d)\w[\w_:.-]*\b'),
    ('<num>', r'(?<!bac\+)(?<!bac(?: \+|\+ ))(?<!bac \+ )\b\d+(?:\W+\d+)*\b'),
)





def get_random_slice(x, size):
    if size < 0 or size >= len(x):
        return x
    else:
        i = np.random.randint(len(x)-size+1)
        return x[i:i+size]


def _find_(x, pattern, size, flags=0, sep=None):
    x = get_random_slice(x, size)
    if sep is None:
        return set(re.findall(pattern, x, flags=flags))
    else:
        return set.union(*(set(re.findall(pattern, y, flags=flags)) for y in x.split(sep)))

def mp_find(pattern, x, sep=None, flags=0, index=False,
            processes=ncpu, chunksize=100, size=-1,
            verbose=0, print_step='1%'):
    
    pattern_ = re.compile(pattern, flags)
    
    imap = mp_imap if index else mp_imap_unordered
    
    matches = imap(_find_, x, 
                    const_args=(pattern,size), 
                    const_kwargs={'flags':flags, 'sep':sep},
                    processes=processes, chunksize=chunksize,
                    verbose=verbose, print_step=print_step)
    
    if index:
        func = ((lambda match_set:list(map(list,match_set)))
                if len(pattern_.groupindex) > 1
                else list)
        df = pd.DataFrame({0:list(map(func, matches))}, index=x.index)
        df = df.explode(0)
        df.dropna(inplace=True)
        if len(pattern_.groupindex) > 1:
            df = pd.DataFrame(df[0].tolist(), index=df.index)
    else:
        if len(pattern_.groupindex) > 1:
            df = pd.DataFrame(list(map(list,set.union(*matches))))
        else:
            df = pd.DataFrame(list(set.union(*matches)))
    
    df.rename(columns={i-1:key for key,i in pattern_.groupindex.items()}, inplace=True)
    
    return df

def mp_count(pattern, x, sep=None, flags=0, processes=ncpu, chunksize=100, size=-1, verbose=0, print_step='1%'):
    
    pattern_ = re.compile(pattern, flags)
    
    matches = mp_imap_unordered(_find_, x, 
                       const_args=(pattern,size), 
                       const_kwargs={'flags':flags, 'sep':sep},
                       processes=processes, chunksize=chunksize,
                       verbose=verbose, print_step=print_step)
    df = pd.Series(sum(map(list,matches), []))
    df = df.value_counts()
    
    return df


def _sub_(x, pattern, repl, *repl_args, sep=None, flags=0):
    if isinstance(repl, str):
        repl_ = repl
    else:
        repl_ = lambda match: repl(match, *repl_args)
    if isinstance(pattern, re.Pattern):
        if sep is None:
            return pattern.sub(repl_, x)
        else:
            return sep.join(pattern.sub(repl_, y) for y in x.split(sep))
    else:
        if sep is None:
            return re.sub(pattern, repl_, x, flags=flags)
        else:
            return sep.join(re.sub(pattern, repl_, y, flags=flags) for y in x.split(sep))

def mp_sub(pattern, repl, x, repl_args=(), sep=None, flags=0, 
        processes=ncpu, chunksize=1, verbose=0, print_step='1%', method=None):
    
    pattern = re.compile(pattern, flags)
    
    y = mp_imap(_sub_, x, const_args=(pattern, repl, *repl_args), const_kwargs={'flags':flags, 'sep':sep},
        method=method, processes=processes, chunksize=chunksize, verbose=verbose, print_step=print_step)
    
    return y
    return list(y)



def _multi_sub_(x, patterns, sep=None, flags=0):
    
    for repl, pattern in patterns:
        flags_ = flags if isinstance(flags,int) else flags(pattern)
        if sep is None:
            x = re.sub(pattern, repl, x, flags=flags_)
        else:
            x = sep.join(re.sub(pattern, repl, y, flags=flags_) for y in x.split(sep))
    
    return x
    

def mp_multi_sub(patterns, x, sep=None, flags=0, processes=ncpu, chunksize=1, verbose=0, print_step='1%'):
    
    y = mp_imap(_multi_sub_, x, const_args=(patterns,),
               const_kwargs={'flags':flags, 'sep':sep},
               processes=processes, chunksize=chunksize, 
               verbose=verbose, print_step=print_step)
    
    return y
    return list(y)


def match_delimiters(x, left='{', right='}'):
    lst = []
    y = None
    count = 0
    for c in x:
        if c == left:
            if count == 0:
                y = ''
            else:
                y += c
            count += 1
        elif c == right:
            if count == 1:
                lst.append(y)
                y = None
            elif y is not None:
                y += c
            count = max(count-1,0)
        elif y is not None:
            y += c
    return lst

def process_unicode_escapes(x):
    for u in set(re.findall(r'\\u\w{4}', x)):
        try:
            x = x.replace(u, codecs.unicode_escape_decode(u)[0])
        except BaseException as e:
            import warnings
            warnings.warn('could not decode : ' + str(e) + '\t' + u + '\n')
    return x



def multireplace(x, replacements, flags=0):
    
    replacements = dict(replacements)
    
    rep_escaped = (re.escape(x) for x,_ in replacements.items())
    pattern = re.compile("|".join(rep_escaped), flags)
    
    if isinstance(x, str):
        return pattern.sub(lambda match: replacements[match.group(0)], x)
    elif isinstance(x, pd.Series):
        return x.str.replace(pattern, lambda match: replacements[match.group(0)])
    else:
        return map(lambda x:pattern.sub(lambda match: replacements[match.group(0)], x), x)




class FasttextModel:
    
    def __init__(self, model_path, normalize):
        self.model_path = model_path
        self.model = None
        self.normalize= normalize
    
    def _load_(self):
        import fasttext
        self.model = fasttext.load_model(self.model_path)
    
    def __getstate__(self):
        return self.model_path, None, self.normalize
    
    def __setstate__(self, state):
        self.model_path, self.model, self.normalize = state
    
    def __getitem__(self, item):
        if self.model is None:
            self._load_()
        value = self.model[item]
        if self.normalize:
            value /= np.linalg.norm(value)
        return value
    
    def distance(self, x, y):
        return np.linalg.norm(x-y)



def levenshtein_inclusion(x, y):
    return sum(op[0] != 'insert' for op in _editops_(x,y))

def bow_similarity(words_1, words_2, p=1):
    if not np.isfinite(p):
        return max(bow_inclusion(words_1, words_2, p), bow_inclusion(words_2, words_1, p))
    elif p == 1:
        return bow_inclusion(words_1, words_2, p) + bow_inclusion(words_2, words_1, p)
    else:
        return (bow_inclusion(words_1, words_2, p)**p + bow_inclusion(words_2, words_1, p)**p)**(1/p)

def _relative_distance_(source, d):
    if source > 0:
        return d / source
    elif d == 0:
        return 0
    else:
        return 1

def bow_inclusion(target, source, p=1):
    if not np.isfinite(p):
        return max(_relative_distance_(len(w), min(levenshtein(v,w) for v in target)) for w in source)
    elif p == 1:
        return sum(_relative_distance_(len(w), min(levenshtein(v,w) for v in target)) for w in source)
    else:
        return sum((_relative_distance_(len(w), min(levenshtein(v,w) for v in target)))**p for w in source)**(1/p)

def search(words, documents, top=1, p=1, how='inclusion', preprocess=str.lower,
        processes=1, chunksize=100, verbose=0, method=None):
    
    if preprocess is not None:
        words = preprocess(words)
    
    if isinstance(words, str):
        words = words.split()
    
    if how == 'inclusion':
        worker = bow_inclusion
    elif how == 'similarity':
        worker = bow_similarity
    else:
        raise NotImplementedError
    
    if isinstance(documents, pd.Series):
        doc = documents
        if preprocess is not None:
            doc = documents.apply(preprocess)
        doc = doc.apply(str.split)
    else:
        doc = documents
        if preprocess is not None:
            doc = map(preprocess, doc)
        doc = map(str.split, doc)
    
    distances = pd.Series(mp_imap(
        worker, doc, const_args=(words, p),
        method=method, processes=processes, chunksize=chunksize, 
        verbose=verbose, print_step='1%', total=len(documents)
    ))
    
    if top == 1:
        if isinstance(documents, pd.Series):
            return documents.index[[distances.idxmin()]]
        else:
            return [distances.idxmin()]
    else:
        if isinstance(documents, pd.Series):
            return documents.index[distances.nsmallest(top).index]
        else:
            return distances.nsmallest(top).index
    


_tokenize_regexp_ = [
    r"(?:[a-zA-z_]+[&'’-])+[a-zA-z_]+", # 1 : words (only letters) linked with hyphens or apostrophes or &
    r'(?:[&\w]+[.]?)*\d+(?:[.]?[&\w]+)*', # 2 : sequences of digits and letters linked by . or & ; must contain at least one digit
    r'(?:[A-Z]+[^\s\w.,:?()«»"])+[A-Z]+', # 3 : sequences of capitals linked by specical chars
    r'[a-zA-z]+[+]{2}|[a-zA-z]+[#]|\w*[.][Nn][Ee][Tt]', # 4 : some special cases
    r'(?:[a-zA-z_][.])+[a-zA-z_]', # 5 : abreviations : single letters joined by .
    r'\w+', # 6 : simple words (only letters)
    r'[.,;:!?()/&+«»"><]' # punctuation
]

_tokenize_regexp_ = '%s'%'|'.join(map(lambda x:'(?:%s)'%x, _tokenize_regexp_))
_tokenizer_ = RegexpTokenizer(_tokenize_regexp_)

_token_attributes_ = {'token', 'dep', 'ent_iob', 'suffix', 'ent_type_', 'is_space', 'sentiment', 'lang', 'pos_', 'tag', 'lemma', 'i', 'is_ascii', 'lower', 'ent_id', 'lang_', 'text', 'pos', 'orth', 'shape', 'is_alpha', 'tag_', 'idx', 'prob', 'is_currency', 'ent_kb_id', 'is_oov', 'is_punct', 'like_num', 'prefix', 'is_title', 'rank', 'is_stop', 'ent_iob_', 'lex_id', 'is_left_punct', 'like_url', 'sent_start', 'like_email', 'string', 'shape_', 'cluster', 'is_bracket', 'suffix_', 'is_quote', 'is_digit', 'dep_', 'is_lower', 'is_upper', 'n_rights', 'orth_', 'whitespace_', 'text_with_ws', 'is_sent_start', 'has_vector', 'ent_kb_id_', 'prefix_', 'ent_id_', 'norm', 'lemma_', 'is_right_punct', 'n_lefts', 'norm_', 'ent_type', 'lower_'}

_stemmers_ = {
    'fr': FrenchStemmer, 'french': FrenchStemmer, 
    'en': EnglishStemmer, 'english': EnglishStemmer
}

_corpuses_ = {
    'fr': 'fr_core_news_sm', 'french': 'fr_core_news_sm', 
    'en' : 'en_core_web_md', 'english': 'en_core_web_md'
}

_unidecode_ = unidecode

def _compute_nlp_(
        x, token_attributes, lemmatize, stemming, unidecode, lower,
        max_len, chars, fill,
        remove_stop, remove_punct, tokenizer, lang, corpus, return_nlp
    ):
    
    if not len(x):
        return ['', pd.DataFrame(columns=sorted(token_attributes))] if return_nlp else ''
    
    global _nlp_, _nlp_corpus_
    
    if tokenizer is not None:
        x = tokenizer(x)
        if not len(x):
            return ['', pd.DataFrame(columns=sorted(token_attributes))] if return_nlp else ''
    
    if lemmatize or remove_stop or remove_punct or return_nlp:
        
        if isinstance(x, pd.DataFrame):
            x_nlp = x
        else:
            if _nlp_ is None:
                global spacy
                try:
                    spacy
                except:
                    import spacy
                _nlp_ = spacy.load(_nlp_corpus_)
            if not isinstance(x, str):
                x = ' '.join(x)
            columns = sorted(token_attributes - {'token'})
            x = x.replace(' , ', ', ').replace(' . ', '. ')
            if num_symbol := ('#' in x):
                x = x.replace('#', '§')
            x_nlp = pd.DataFrame([[getattr(token, a) for a in columns] for token in _nlp_(x)], columns=columns)
            if num_symbol:
                def restitute(value):
                    return value.replace('§', '#') if isinstance(value, str) else value
                x_nlp = x_nlp.map(restitute)
            x_nlp['token'] = x_nlp['text'] if not lemmatize else x_nlp['lemma_']
        if remove_stop:
            x_nlp = x_nlp[~x_nlp['is_stop']]
        if remove_punct:
            x_nlp = x_nlp[~x_nlp['is_punct']]
    else:
        x_nlp = x if isinstance(x, pd.DataFrame) else pd.DataFrame({'token': x.split(' ')})
    
    if stemming:
        x_nlp['token'] = x_nlp['token'].apply(_stemmers_[lang]().stem)
    
    if lower:
        x_nlp['token'] = x_nlp['token'].str.lower()
    
    if unidecode:
        x_nlp['token'] = x_nlp['token'].apply(_unidecode_)
    
    if chars is not None:
        x_nlp['token'] = x_nlp['token'].str.replace('[^%s]' % chars, fill, regex=True)
    
    if max_len is not None:
        x_nlp['token'] = (
            x_nlp['token'].str.slice(None, max_len)
                          .str.pad(width=max_len, side='right', fillchar=fill)
        )
    
    x = ' '.join(x_nlp['token'])
    
    return [x, x_nlp] if return_nlp else x

def _nlp_initialize_(corpus, lemmatize, remove_stop, return_nlp):
    global _nlp_, _nlp_corpus_
    _nlp_ = None
    _nlp_corpus_ = corpus

def nlp(
        x, token_attributes=None, lemmatize=False, stemming=False, unidecode=False, lower=False,
        max_len=None, chars=None, fill=' ',
        remove_stop=False, remove_punct=True, tokenizer=None, lang='fr', corpus=None,
        return_nlp=False, processes=ncpu, chunksize=1000, verbose=0, **kwargs
    ):
    
    kwargs['method'] = kwargs.pop('pchild_method', None)
    
    if chars is not None:
        chars = set(chars) | {fill}
    
    if tokenizer is True:
        tokenizer = _tokenizer_.tokenize
    if tokenizer is False:
        tokenizer = None
    
    if not(lemmatize or remove_stop or return_nlp):
        corpus = None
    elif corpus is None:
        corpus = _corpuses_[lang]
    
    if token_attributes is None:
        token_attributes = ()
    token_attributes = set(token_attributes) | {'text', 'token'}
    
    if lemmatize:
        token_attributes.add('lemma_')
    if remove_stop:
        token_attributes.add('is_stop')
    if remove_punct:
        token_attributes.add('is_punct')
    
    if not token_attributes <= _token_attributes_:
        raise ValueError(token_attributes)
    
    args = (
        token_attributes, lemmatize, stemming, unidecode, lower,
        max_len, chars, fill,
        remove_stop, remove_punct, tokenizer, lang, corpus, return_nlp
    )
    initargs = (
        corpus, lemmatize, remove_stop, return_nlp
    )
    
    return_type = (
        str if isinstance(x, str) 
        else type(x) if isinstance(x, (list, tuple))
        else (lambda y: pd.Series(y, index=x.index)) if isinstance(x, pd.Series)
        else list
    )
    
    if isinstance(x, str):
        _nlp_initialize_(*initargs)
        if return_nlp:
            result = tuple(_compute_nlp_(x, *args))
        else:
            result = _compute_nlp_(x, *args)
    elif return_nlp:
        df = pd.DataFrame(mp_imap(
            _compute_nlp_, x, const_args=args, 
            initializer=_nlp_initialize_, initargs=initargs,
            processes=processes, chunksize=chunksize, 
            verbose=verbose, **kwargs
        ))
        result = return_type(df[0].values), return_type(df[1].values)
    else:
        result = return_type(mp_imap(
            _compute_nlp_, x, const_args=args, 
            initializer=_nlp_initialize_, initargs=initargs,
            processes=processes, chunksize=chunksize, 
            verbose=verbose, **kwargs
        ))
    global _nlp_
    _nlp_ = None
    
    return result
    
















