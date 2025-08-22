#!/usr/bin/env python3
import numpy as np
import redis
import threading
import time
import hashlib
from redis.commands.search.query import Query
from concurrent.futures import ThreadPoolExecutor
import logging
from constants import CacheStatus
from typing import Callable, Optional, Dict, Any, Union

logger = logging.getLogger("semcache")
logging.basicConfig(level=logging.INFO)


class SemanticCache:
    def __init__(
        self,
        embed_fn: Callable[[str], np.ndarray],
        llm_fn: Callable[[str], str],
        redis_host: str = "127.0.0.1",
        redis_port: int = 6379,
        redis_password: Optional[str] = None,
        index_name: str = "semantic_index",
        vector_dim: int = 1024,
        distance_metric: str = "COSINE",
        ttl_seconds: int = 3600,
        herd_wait_seconds: int = 5
    ):
        """
        Parameters:
        - embed_fn: callable(text: str) -> np.ndarray
        - llm_fn: callable(prompt: str) -> str
        """
        self.embed_fn = embed_fn
        self.llm_fn = llm_fn
        self.index_name = index_name
        self.vector_dim = vector_dim
        self.distance_metric = distance_metric
        self.ttl_seconds = ttl_seconds
        self.herd_wait_seconds = herd_wait_seconds

        self.r = redis.Redis(host=redis_host, port=redis_port, password=redis_password)
        self._create_index()

        # Thread locks and inflight tracking
        self._lock = threading.Lock()
        self._inflight = {}  # {prompt: threading.Event()}
        self._executor = ThreadPoolExecutor(max_workers=4)

    # --- Redis Index Setup ---
    def _create_index(self) -> None:
        try:
            logger.debug(f"Checking for index {self.index_name}")
            self.r.ft(self.index_name).info()
        except:
            logger.info(f"Creating index {self.index_name} in Redis")
            schema = (
                f"FT.CREATE {self.index_name} ON HASH PREFIX 1 doc: "
                f"SCHEMA prompt TEXT response TEXT created_at NUMERIC ttl NUMERIC "
                f"embedding VECTOR HNSW 6 TYPE FLOAT32 DIM {self.vector_dim} DISTANCE_METRIC {self.distance_metric}"
            )
            self.r.execute_command(schema)

    
    # --- Semantic Lookup ---
    def _semantic_lookup(
        self, prompt: str, k: int = 1, threshold: float = 0.85
    ) -> Optional[Dict[str, Any]]:
        
        embedding = self.embed_fn(prompt).tobytes()
        q = f"*=>[KNN {k} @embedding $vec AS score]"
        query = Query(q).dialect(2)
        #query = Query("*=>[KNN 1 @embedding $vec AS score]").dialect(2)
        params = {"vec": embedding}
        results = self.r.ft(self.index_name).search(query, query_params=params)

        logger.debug(f"Results found: {len(results.docs)}")
       
        if results.docs:
            top_doc = results.docs[0]
            sim_score = 1 - float(top_doc.score)
            logger.debug(f"Top doc ID: {top_doc.id}, similarity score: {sim_score}")
            if sim_score >= threshold:
                return {
                    "response": top_doc.response,
                    "created_at": float(top_doc.created_at),
                    "ttl": float(top_doc.ttl) if hasattr(top_doc, "ttl") else self.ttl_seconds,
                    "doc_id": top_doc.id
                }
        logger.info(f"No results found for prompt with threshold {threshold}")    
        return None

    # --- Store in Cache ---
    def _store(
        self, prompt: str, response: str, ttl_override: Optional[int] = None, doc_id: Optional[str] = None
    ) -> None:
        emb = self.embed_fn(prompt).tobytes()
        if doc_id is None:
            doc_id = self._doc_id(prompt)
           
        logger.info(f"Storing in cache with doc_id: {doc_id}")

        ttl_to_store = ttl_override if ttl_override is not None else self.ttl_seconds
        with self._lock:
            self.r.hset(doc_id, mapping={
                "prompt": prompt,
                "response": response,
                "embedding": emb,
                "created_at": time.time(),
                "ttl": ttl_to_store
            })

    # --- LLM Call ---
    def _llm_call(self, prompt: str) -> str:
        return self.llm_fn(prompt)

    def _doc_id(self, prompt: str, user_group: Optional[str] = None) -> str:
        """Stable doc_id based on SHA1 of the prompt text and user_group"""
        base = prompt if user_group is None else f"{user_group}:{prompt}"
        return "doc:" + hashlib.sha1(base.encode("utf-8")).hexdigest()

    # --- Background Refresh ---
    def _refresh_async(
        self, prompt: str, ttl_override: Optional[int] = None, doc_id: Optional[str] = None
    ) -> None:
        try:
            logger.info(f"refresh_async cache  doc_id: {doc_id}")
            response = self._llm_call(prompt)
            self._store(prompt, response, ttl_override, doc_id)
        finally:
            if doc_id in self._inflight:
                logger.debug(f"Setting event for doc_id: {doc_id}")
                self._inflight[doc_id].set()
                logger.debug(f"Removing doc_id: {doc_id} from inflight")
                del self._inflight[doc_id]
            else:
                logger.info(f"__refresh_async: doc_id: {doc_id} not found in inflight, not deleting")

    def _hash_lookup(self, doc_id: str) -> Optional[Dict[str, Any]]:
        #doc_id = self._doc_id(prompt)
        doc = self.r.hgetall(doc_id)
        if doc:
            return {
                    "response": doc[b'response'].decode(),
                    "created_at": float(doc[b'created_at']),
                    "ttl": float(doc[b'ttl']) ,
                    "doc_id": doc_id
                }
        return None

    # --- Main API ---
    def get_response(
        self,
        prompt: str,
        threshold: float = 0.85,
        allow_stale: bool = True,
        ttl_override: Optional[int] = None,
        user_group: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Parameters:
        - prompt: str
        - threshold: semantic similarity threshold
        - allow_stale: bool
            True  = return expired cache immediately (SWR (Stale-While-Revalidate) mode)
            False = force fresh (wait for refresh or call LLM directly)
        - ttl_override: int or None
            Override TTL for this key (seconds). Defaults to global ttl_seconds.
        - user_group: str or None
            If specified, used as part of the cache key.
        """
        doc_id = self._doc_id(prompt, user_group)
        result = self._hash_lookup(doc_id)
        if not result:
            logger.debug(f'No hash lookup result for prompt: {prompt}, doing semantic lookup')
            result = self._semantic_lookup(prompt, threshold=threshold)
        
        if result:
            age = time.time() - result["created_at"]
            ttl = ttl_override if ttl_override is not None else result["ttl"]
            doc_id = result["doc_id"]
            logger.info(f'Cache age: {age}, ttl: {ttl}, doc_id: {doc_id}')
            if age < ttl:
                # Fresh hit
                return {"response": result["response"], "status": CacheStatus.HIT}

            # Expired hit
            if allow_stale:
                logger.info(f'SWR mode invoked for prompt, age: {age}, ttl: {ttl}, doc_id: {doc_id} , fetching asset in the background')
                if doc_id not in self._inflight:
                    self._inflight[doc_id] = threading.Event()
                    logger.debug(f'Starting async refresh for  doc_id: {doc_id} inflight: {self._inflight[doc_id]}')
                    self._executor.submit(self._refresh_async, prompt, ttl_override, doc_id)
                return {"response": result["response"], "status": CacheStatus.STALE}
            else:
                fresh = self._fetch_with_herd_control(prompt, threshold, ttl_override, doc_id)
                return {"response": fresh, "status": CacheStatus.HIT}

        # Cache miss
        logger.info(f'Cache MISS for prompt')
        fresh = self._fetch_with_herd_control(prompt, threshold, ttl_override, doc_id)
        return {"response": fresh, "status": CacheStatus.MISS}

    # --- Herd Prevention ---
    def _fetch_with_herd_control(
        self, prompt: str, threshold: float, ttl_override: Optional[int], doc_id: str
    ) -> str:
        logger.info(f'Fetching fresh response , inflight: {self._inflight}, doc_id: {doc_id} \n')
        with self._lock:
            if doc_id not in self._inflight:
                
                self._inflight[doc_id] = threading.Event()
                first = True
                logger.debug(f'Creating new inflight event for doc_id: {doc_id}  first {first} \n')
            else:
                first = False
                logger.debug(f'Inflight event for doc_id: {doc_id} present, first {first} \n')
        if first:            
            response = self._llm_call(prompt)
            self._store(prompt, response, ttl_override, doc_id)
            self._inflight[doc_id].set()
            with self._lock:
               logger.debug(f'LLM call complete, removing event for doc_id: {doc_id} \n')
               del self._inflight[doc_id]
            return response
        else:
            event = self._inflight[doc_id]
            if event.wait(timeout=self.herd_wait_seconds):
                logger.debug(f'Herd wait complete for doc_id: {doc_id}, checking cache again')
                refreshed = self._hash_lookup(doc_id)
                logger.debug(f'Hash lookup result: {refreshed}')
                if refreshed:
                    logger.debug(f'Refresh successful for doc_id: {doc_id}, returning response')
                    return refreshed["response"]
                
                refreshed = self._semantic_lookup(prompt, threshold=threshold)
                logger.debug(f'Semantic lookup result: {refreshed}')
                if refreshed:
                    return refreshed["response"]
            # Timeout fallback
            logger.debug(f'Herd wait timeout for doc_id: {doc_id}, tw secs {self.herd_wait_seconds} calling LLM directly')
            response = self._llm_call(prompt)
            logger.info(f'Got response from llm , storing in cache')
            self._store(prompt, response, ttl_override)
            return response
