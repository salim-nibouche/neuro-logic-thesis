
import os

import re, rdflib
from asteval import Interpreter

from ._small_functions_ import rpartial

aeval = Interpreter(usersyms={'rdflib':rdflib})
silent_aeval = Interpreter(usersyms={'rdflib':rdflib}, err_writer=open(os.devnull,'w'))

def atomic_eval(x):
    if isinstance(x, str):
        y = silent_aeval(x)
        if isinstance(y, (int, float, str)) or x == 'None':
            return y
    return x

def numeval(x):
    if isinstance(x, str):
        return aeval(x)
    else:
        return x

def parse_args(args):
    if isinstance(args, list) and any(isinstance(arg,str) for arg in args):
        return parse_args(list(map(ParenthesisParse,args)))
    elif isinstance(args, list) and all(re.match(r'\s*\w+\s*=',arg.x) for arg in args):
        args = (arg.split('=',1) for arg in args)
        return {key.x.strip(): parse_args(val.strip()) for key,val in args}
    elif isinstance(args, list):
        return [parse_args(arg.strip()) for arg in args]
    elif isinstance(args, str):
        return parse_args(ParenthesisParse(remove_comments(args.strip())))
    elif isinstance(args, ParenthesisParse):
        if args.x.strip() == '':
            return []
        elif ',' in args.x:
            args = args.split(',')
            if args[-1].x.strip() == '':
                args = args[:-1]
            return parse_args(args)
        elif re.match(r'\s*\w+\s*=',args.x):
            return parse_args([args])
        elif args.is_parenthesis():
            return parse_args(args.expand().strip())
        else:
            args = args.expand_all().strip()
            return atomic_eval(args)
    else:
        raise ValueError(args)

def json_eval(arg):
    if isinstance(arg, (list, tuple, set)):
        return arg.__class__(json_eval(x) for x in arg)
    elif isinstance(arg, dict):
        return {json_eval(x):json_eval(y) for x,y in arg.items()}
    else:
        return atomic_eval(arg)

def json_repr(arg):
    if isinstance(arg, (list, tuple, set)):
        return arg.__class__(json_repr(x) for x in arg)
    elif isinstance(arg, dict):
        return {json_repr(x):json_repr(y) for x,y in arg.items()}
    elif isinstance(arg, str):
        if arg[:7] == 'http://':
            return "rdflib.term.URIRef(%s)"%repr(str(arg))
        else:
            return arg
    else:
        return arg if isinstance(arg, (int, float)) or arg is None else repr(arg)


class ParenthesisParse:
    def __init__(self, x, o='(', c=')', p='<parenthesis_%s>', dic=None):
        depth = None
        if dic is None:
            dic = {}
            def _sub_(match):
                dic[max(dic,default=0)+1] = match.group(0)[1:-1]
                return p%str(max(dic))
            o_ = r'(?<!\\)[%s]'%o
            c_ = r'(?<!\\)[%s]'%c
            regex = r'(%s((?!%s)(?!%s).)*%s)'%(o_,c_,o_,c_)
            depth = 0
            while re.search(regex, x, flags=re.DOTALL):
                x = re.sub(regex, _sub_, x, flags=re.DOTALL)
                depth += 1
        self.x = x
        self.dic = dic
        self.o = o
        self.c = c
        self.p = p
        self.depth = depth
    def is_atomic(self):
        return not re.search(self.p%r'\d+', self.x)
    def is_parenthesis(self):
        return bool(re.fullmatch(self.p%r'\d+', self.x))
    def expand(self):
        index = int(re.fullmatch(self.p%r'(\d+)', self.x).group(1))
        return ParenthesisParse(self.dic[index], dic=self.dic, o=self.o, c=self.c)
    def expand_all(self):
        x = self.x
        repl = lambda match: self.o+self.dic[int(match.group(1))]+self.c
        while re.search(self.p%r'\d+', x):
            x = re.sub(self.p%r'(\d+)', repl, x)
        return x
    def split(self, sep=None, maxsplit=-1):
        return [ParenthesisParse(x,dic=self.dic, o=self.o, c=self.c) 
                for x in self.x.split(sep,maxsplit)]
    def strip(self):
        return ParenthesisParse(self.x.strip(), dic=self.dic, o=self.o, c=self.c)
    def __str__(self):
        return self.x
    def __repr__(self):
        return ', '.join((str(self), str(self.dic)))


def remove_comments(args, regex='#[^\n]*'):
    for order in ((('"','"'), ("'","'")), (("'","'"),('"','"'))):
        parse = []
        x=args
        # encode
        for i,(o,c) in enumerate(order):
            parse.append(ParenthesisParse(x, o=o, c=c, p='<%d:%%s>'%i))
            x = parse[-1].x
        # remove comments
        x = re.sub(regex, '', x)
        # decode
        for p in reversed(parse):
            p.x = x
            x = p.expand_all()
        args=x
    return args

_PYTHON_TEXT_REGEX_=[
    '"""(?P<DOC1>(?:.|\n)*?)"""',
    "'''(?P<DOC2>(?:.|\n)*?)'''",
    '"(?P<STR1>(?:[^"\\n]|\\\\")*)(?<!\\\\)"',
    "'(?P<STR2>(?:[^'\\n]|\\\\')*)(?<!\\\\)'",
    "#(?P<COMMENT>.*)$"
]
_PYTHON_TEXT_PATTERN_ = '%s'%('|'.join(_PYTHON_TEXT_REGEX_))
_PYTHON_TEXT_PATTERN_ = re.compile(_PYTHON_TEXT_PATTERN_, flags=re.M)

def _rm_flag(match, flag):
    return '' if match.group(flag) else match.group(0)

def _rm_flags(match, flags):
    groupdict = match.groupdict()
    return '' if any(map(groupdict.get, flags)) else match.group(0)

def remove_comments(script, regex=None, flags=('COMMENT',)):
    if not flags:
        return script
    repl = rpartial(_rm_flags, flags)
    if not regex:
        return _PYTHON_TEXT_PATTERN_.sub(repl, script)
    regex = '%s' % ('|'.join(_PYTHON_TEXT_REGEX_[:-1] + [regex]))
    return re.sub(regex, repl, script, flags=re.M)
    
def search_comments(script, flags=('COMMENT',)):
    for match in _PYTHON_TEXT_PATTERN_.finditer(script):
        groupdict = match.groupdict()
        if any(map(groupdict.get, flags)):
            yield match

_PYTHON_IMPORT_ALIAS_ = [
    ('<<space>>', r'(?:(?!\n)\s)'),
    ('<<indent>>', r'^(?P<indent><<space>>*)'),
    ('<<relative_module>>', r'(?P<relative_module>.*?)'),
    ('<<statements1>>', r'(?P<statements1>.*)'),
    ('<<statements2>>', r'\((?P<statements2>[^()]*)\)'),
    ('<<statements3>>', r'(?P<statements3>.*)')
]
_PYTHON_IMPORT_REGEX_=[
    r"import\b<<statements1>>",
    r"from\b<<relative_module>>\bimport<<space>>+(?:\*|<<statements2>>|<<statements3>>)"
]
_PYTHON_IMPORT_PATTERN_ = '<<indent>>(?:%s)<<space>>*$'%('|'.join(_PYTHON_IMPORT_REGEX_))
for name, repl in reversed(_PYTHON_IMPORT_ALIAS_):
    _PYTHON_IMPORT_PATTERN_ = _PYTHON_IMPORT_PATTERN_.replace(name, repl)
_PYTHON_IMPORT_PATTERN_ = re.compile(_PYTHON_IMPORT_PATTERN_, flags=re.M)





