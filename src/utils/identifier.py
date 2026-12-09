
from base64 import b64encode, b64decode
import pickle

def bytes_encode(buffer):
    return b64encode(buffer).decode().replace('=','_').replace('+','α').replace('/','β')

def bytes_decode(identifier):
    return b64decode(identifier.replace('_', '=').replace('α', '+').replace('β', '/'))

def encode(obj):
    return bytes_encode(pickle.dumps(obj))

def decode(identifier):
    return pickle.loads(bytes_decode(identifier))

def str_encode(string):
    return bytes_encode(string.encode())

def str_decode(identifier):
    return bytes_decode(identifier).decode()

def to_bytes(x):
    return x.to_bytes(length=(max(x.bit_length(), 1) + 7) // 8, signed=True)
