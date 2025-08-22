from semcache import SemanticCache
from constants import CacheStatus
import threading
import time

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
        return f"response for {prompt}"
    
def clear_cache_for_user_groups():
    import redis
    r = redis.Redis(host="127.0.0.1", port=6379)
    # Delete keys for all user_group variants
    prompt = "user group test"
    user_group1 = "groupA"
    user_group2 = "groupB"

    # Compute doc_ids as SemanticCache does
    from semcache import SemanticCache
    cache_temp = SemanticCache(dummy_embed_fn, DummyLLM())
    keys = [
        cache_temp._doc_id(prompt, user_group1),
        cache_temp._doc_id(prompt, user_group2),
        cache_temp._doc_id(prompt, None)
    ]
    r.delete(*keys)

def test_user_group_cache_isolation():
    clear_cache_for_user_groups()
    llm = DummyLLM()
    cache = SemanticCache(
        embed_fn=dummy_embed_fn,
        llm_fn=llm,
        ttl_seconds=10,
        herd_wait_seconds=2
    )

    prompt = "user group test"
    user_group1 = "groupA"
    user_group2 = "groupB"

    # First call for groupA, should be a MISS
    resp1 = cache.get_response(prompt, user_group=user_group1)
    assert resp1["status"] == CacheStatus.MISS
    assert resp1["response"] == "response for user group test"
    assert llm.call_count == 1

    # Second call for groupA, should be a HIT
    resp2 = cache.get_response(prompt, user_group=user_group1)
    assert resp2["status"] == CacheStatus.HIT
    assert resp2["response"] == "response for user group test"
    assert llm.call_count == 1

    # First call for groupB, should be a MISS (different cache key)
    resp3 = cache.get_response(prompt, user_group=user_group2)
    assert resp3["status"] == CacheStatus.MISS
    assert resp3["response"] == "response for user group test"
    assert llm.call_count == 2

    # Second call for groupB, should be a HIT
    resp4 = cache.get_response(prompt, user_group=user_group2)
    assert resp4["status"] == CacheStatus.HIT
    assert resp4["response"] == "response for user group test"
    assert llm.call_count == 2

    # Call with no user_group, should be a MISS (another cache key)
    resp5 = cache.get_response(prompt)
    assert resp5["status"] == CacheStatus.MISS
    assert resp5["response"] == "response for user group test"
    assert llm.call_count == 3

    # Second call with no user_group, should be a HIT
    resp6 = cache.get_response(prompt)
    assert resp6["status"] == CacheStatus.HIT
    assert resp6["response"] == "response for user group test"
    assert llm.call_count == 3