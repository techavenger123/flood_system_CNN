from functools import lru_cache

@lru_cache(maxsize=256)
def cached_prediction(lat, lon, model_name):
    return None
