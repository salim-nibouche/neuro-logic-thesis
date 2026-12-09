
from ._multiprocessing_ import context

__all__ = [x for x in dir(context._default_context) if not x.startswith('_')]
globals().update((name, getattr(context._default_context, name)) for name in __all__)

__all__.extend([
    'ncpu', 'mp_map', 'mp_imap', 'mp_imap_unordered', 'mp_starmap', 'mp_starimap', 'mp_qmap',
    'set_stdout', 'set_stderr', 'Empty', 'TimeoutError'
])
from ._multiprocessing_.map import mp_map, mp_imap, mp_imap_unordered, mp_starmap, mp_starimap, mp_qmap, mp_dictmap, mp_setmap, mp_numpymap, mp_seriesmap, mp_dataframemap
from ._multiprocessing_.pool import Empty, TimeoutError
from ._multiprocessing_.util import ncpu, set_stdout, set_stderr

