import threading
import time
import pytest
 

from semcache import SemanticCache
from constants import CacheStatus

def dummy_embed_fn(text):
    import numpy as np
    return np.zeros(1024, dtype=np.float32)

class DummyLLM:
    def __init__(self):
        self.call_count = 0
        self.lock = threading.Lock()
    def __call__(self, prompt):
        with self.lock:
            self.call_count += 1
        time.sleep(0.1)
        return f"response for {prompt}"

def clear_cache():
    import redis
    r = redis.Redis(host="127.0.0.1", port=6379)
    # Delete keys for all user_group variants
    prompt = "expiry test prompt"
    

    # Compute doc_ids as SemanticCache does
    from semcache import SemanticCache
    cache_temp = SemanticCache(dummy_embed_fn, DummyLLM())
    keys = [
        cache_temp._doc_id(prompt),
        
    ]
    r.delete(*keys)

def test_cache_expiry_and_stale_background_fetch():
    clear_cache()
    llm = DummyLLM()
    cache = SemanticCache(
        embed_fn=dummy_embed_fn,
        llm_fn=llm,
        ttl_seconds=2,      # Short TTL for test
        herd_wait_seconds=2   # Long enough for async refresh
    )

    prompt = "expiry test prompt"
    # Initial fetch, should call LLM
    resp1 = cache.get_response(prompt)
    assert resp1["response"] == "response for expiry test prompt"
    assert resp1["status"] == CacheStatus.MISS
    assert llm.call_count == 1

    # Immediate second fetch, should hit cache
    resp2 = cache.get_response(prompt)
    assert resp2["response"] == resp1["response"]
    assert resp2["status"] == CacheStatus.HIT
    assert llm.call_count == 1

    # Wait for cache to expire
    time.sleep(3)

    # Fetch with allow_stale=True, should return stale and trigger background refresh
    resp3 = cache.get_response(prompt, allow_stale=True)
    assert resp3["response"] == resp1["response"]  # Still stale response
    assert resp3["status"] == CacheStatus.STALE

    # Wait for background refresh to complete
    time.sleep(1)
    # Now cache should be refreshed
    resp4 = cache.get_response(prompt)
    assert resp4["response"] == "response for expiry test prompt"
    assert resp4["status"] == CacheStatus.HIT
    assert llm.call_count == 2  # One for initial, one for background refresh

    # Fetch with allow_stale=False, should block and get fresh response
    time.sleep(3)
    resp5 = cache.get_response(prompt, allow_stale=False)
    assert resp5["response"] == "response for expiry test prompt"
    assert resp5["status"] == CacheStatus.HIT
    assert llm.call_count == 3  # Third LLM call for forced refresh
