
import tensorflow as tf, numpy as np, pandas as pd, typing

from ..fuzzy import AbstractFuzzyTensor, FuzzyTensor, SparseFuzzyTensor, _fuzzy_register
from ..logic import AbstractLogic, LogicTensor, _logic_register

class DescriptionLogic(LogicTensor):
    c: typing.Mapping[str, ]
    def __init__(self, c=None, r=None, **kwargs):
        super().__init__(**kwargs)
        


