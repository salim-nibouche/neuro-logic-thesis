
import numpy as np

def _default_window_callback_(trials):
    return {}

class WindowCallback:
    
    def __init__(
            self, space, start=0, scale=1, decay_rate=0, decay_step=1, decay_power=1, limit=0, **kwargs):
        self.space = space
        self.start = start
        self.scale = scale
        self.decay_rate = decay_rate
        self.decay_step = decay_step
        self.decay_power = decay_power
        self.limit = limit
        self._kwargs = kwargs
        self.rstate = space._rstate
    
    def __call__(self, trials):
        i = (trials.result['status'] == 'ok').sum()
        if self.start < 0:
            self.start = max(0, i + self.start + 1)
        decay = 1 + self.decay_rate * (max(i - self.start, 0) // self.decay_step)
        decay = decay ** (-self.decay_power)
        scale = decay * (self.scale - self.limit) + self.limit
        centers = (
            self.space.best(trials, **self._kwargs)
            if abs(scale - 1) > 0.01
            else None
        )
        if centers is not None:
            centers = trials.vals.loc[centers].dropna().to_dict()
            return {'scale': scale, 'centers': centers}
        else:
            return {'scale': scale}

class MixedWindowCallback:
    
    def __init__(self, space, windows):
        self._callbacks = []
        self._proba = []
        for window in windows:
            self._proba.append(window.pop('proba', 1.))
            self._callbacks.append(WindowCallback(space, **window))
        self._proba = np.array(self._proba) / np.sum(self._proba)
        self.rstate = space._rstate
    
    def __call__(self, trials):
        j = self.rstate.choice(len(self._proba), p=self._proba)
        return self._callbacks[j](trials)

