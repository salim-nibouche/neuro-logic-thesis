
import sys, os

import numpy as np, pandas as pd

from ...ontology import PartialOntology, Ontology
from ....utils.data import DATA_PATH, save, load
from ....utils.resource import ncpu

WORDNET_PATH = os.path.join(DATA_PATH, 'ontology', 'wordnet', 'wordnet.ontology.pkl')
WORDNET_EXTENDED_PATH = os.path.join(DATA_PATH, 'ontology', 'wordnet', 'wordnet.extended.ontology.pkl')

_own = None

def load_own(auto_extend=False):
    global _own
    return _own if _own is not None else (_own := load(WORDNET_PATH if not auto_extend else WORDNET_EXTENDED_PATH))

