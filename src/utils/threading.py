
import ctypes, time
from threading import *
from queue import Empty, Queue

class SkipItem(Exception):
    pass

class PutBackItem(SkipItem):
    pass

class Counter(object):
    def __init__(self, start=0):
        self._value = start
        self._lock = Lock()
    def increment(self, step=1):
        with self._lock:
            self._value += step
    def decrement(self, step=1):
        with self._lock:
            self._value -= step
    def increment_return(self, step=1):
        with self._lock:
            self._value = (value := self._value) + step
        return value
    def decrement_return(self, step=1):
        with self._lock:
            self._value = value = self._value - step
        return value
    def get(self):
        return self._value
    def set(self, value):
        self._value = value
    def __repr__(self):
        return '%s(%r)' % (self.__class__.__name__, self._value)
    value = property(get, set)

class qmap(Thread):
    
    def __init__(self, *args, outqueue=None, stop_event=None, done_event=None, semaphore=None, timeout=0.1):
        super().__init__()
        if len(args) == 1:
            func = None
            inqueue, = args
        elif len(args) == 2:
            func, inqueue = args
        else:
            raise TypeError
        self.func = func
        self.inqueue = inqueue
        self.outqueue = Queue() if outqueue is True else outqueue
        self.timeout = timeout
        self.stop_event = stop_event if stop_event is not None else Event()
        self.done_event = done_event if done_event is not None else Event()
        self.semaphore = semaphore
        
    def run(self):
        func, inqueue, outqueue = self.func, self.inqueue, self.outqueue
        timeout, stop_event, done_event = self.timeout, self.stop_event, self.done_event
        while True:
            try:
                if self.semaphore is not None:
                    self.semaphore.acquire()
                item = inqueue.get(True, timeout)
            except Empty:
                if stop_event.is_set():
                    done_event.set()
                    break
            else:
                if func is not None:
                    try:
                        item = func(item)
                    except PutBackItem:
                        inqueue.put(item)
                    except SkipItem:
                        pass
                    else:
                        if outqueue is not None:
                            outqueue.put(item)
                elif outqueue is not None:
                    outqueue.put(item)
                del item
            finally:
                if self.semaphore is not None:
                    self.semaphore.release()
    
    def stop(self):
        self.stop_event.set()
    
    def __enter__(self):
        self.start()
        return self
    
    def __exit__(self, exc_type, exc_value, traceback):
        self.stop()



class populate_queue_thread(Thread):
    
    def __init__(self, iterable, queue, done_event=None):
        super().__init__()
        self.iterable = iterable
        self.queue = queue
        self.done_event = done_event if done_event is not None else Event()
    
    def run(self):
        for item in self.iterable:
            self.queue.put(item)
        self.done_event.set()
    
    def __enter__(self):
        self.start()
        return self
    
    def __exit__(self, exc_type, exc_value, traceback):
        pass


def _generator_from_queue_(buffer, done_event, timeout):
    while True:
        try:
            item = buffer.get(True, timeout)
        except Empty:
            if done_event.is_set():
                return
        else:
            yield item

def generator_from_queue(queue, stop_event=None, timeout=0.1):
    buffer = Queue()
    done_event = Event()
    thread = qmap(queue, outqueue=buffer, timeout=timeout, 
        stop_event=stop_event, done_event=done_event)
    thread.start()
    return _generator_from_queue_(buffer, done_event, timeout)


class _All_Event_(Thread):
    
    def __init__(self, iterable, event=None, *, timeout=None):
        super().__init__(daemon=True)
        self._events = list(iterable)
        self._timeout = timeout
        self.event = event if event is not None else Event()
    
    def run(self):
        for event in self._events:
            if not event.wait(timeout=self._timeout):
                return
        self.event.set()

def all_event(iterable, event=None, *, timeout=None):
    if event is None:
        event = Event()
    thread = _All_Event_(iterable, event, timeout=timeout)
    thread.start()
    return event

class Callback(Thread):
    
    def __init__(self, event, callback):
        super().__init__()
        self.event = event
        self.callback = callback
    
    def run(self):
        self.event.wait()
        self.callback()

# Adapted from GeeksforGeeks / Stack Overflow thread-killing recipe
class ThreadWithException(Thread):
    def get_id(self):
        if hasattr(self, '_thread_id'):
            return self._thread_id
        for id, thread in _active.items():
            if thread is self:
                return id
    def raise_exception(self):
        thread_id = self.get_id()
        res = ctypes.pythonapi.PyThreadState_SetAsyncExc(thread_id,
            ctypes.py_object(SystemExit))
        if res > 1:
            ctypes.pythonapi.PyThreadState_SetAsyncExc(thread_id, 0)
    
