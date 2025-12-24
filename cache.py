import time

_CACHE = {}
TTL = 600  # 10 minutes

def get(key):
    if key in _CACHE:
        value, ts = _CACHE[key]
        if time.time() - ts < TTL:
            return value
    return None

def set(key, value):
    _CACHE[key] = (value, time.time())
