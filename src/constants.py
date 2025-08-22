from enum import Enum

class CacheStatus(Enum):
    MISS = "MISS"
    HIT = "HIT"
    STALE = "STALE"