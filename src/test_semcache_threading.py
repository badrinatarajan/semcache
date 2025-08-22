import threading
import time
import pytest
import logging

# Without this, you will only see WARNING and above
logging.basicConfig(level=logging.INFO, format="%(message)s")

from semcache import SemanticCache

def dummy_embed_fn(text):
    import numpy as np
    return np.zeros(1024, dtype=np.float32)

def clear_cache():
    import redis
    r = redis.Redis(host="127.0.0.1", port=6379)
    # Delete keys for all user_group variants
    prompt = "test prompt2"
    # Compute doc_ids as SemanticCache does
    from semcache import SemanticCache
    cache_temp = SemanticCache(dummy_embed_fn, DummyLLM())
    keys = [
        cache_temp._doc_id(prompt),
        
    ]
    r.delete(*keys)

class DummyLLM:
    def __init__(self):
        self.call_count = 0
        self.lock = threading.Lock()

    def __call__(self, prompt):
        with self.lock:
            self.call_count += 1
        print(f"Simulating LLM call for prompt: {prompt} , count {self.call_count}")    
        time.sleep(0.2)  # Simulate slow LLM
        return f"response for {prompt}"

def test_thread_locking():
    clear_cache()
    llm = DummyLLM()
    cache = SemanticCache(
        embed_fn=dummy_embed_fn,
        llm_fn=llm,
        ttl_seconds=0.1,  # Make cache expire quickly
        herd_wait_seconds=15
    )

    prompt = "test prompt2"
    # Prime the cache
    cache.get_response(prompt)

    # Wait for cache to expire
    time.sleep(0.15)

    results = []
    def worker():
        resp = cache.get_response(prompt, allow_stale=False)
        results.append(resp)

    threads = [threading.Thread(target=worker) for _ in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    # Only two LLM calls should be made due to locking - one for the initial fetch and one for the first thread

    assert llm.call_count == 2
    # All threads should get the same response
    assert all(r == results[0] for r in results)