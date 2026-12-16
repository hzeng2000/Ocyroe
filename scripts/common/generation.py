"""Streaming generation, request accounting and serving checks."""

import hashlib
import json
import time

from .workloads import repetition


class GenerationAborted(RuntimeError):
    def __init__(self, record):
        self.record = record
        super().__init__(f"Generation aborted: {record['id']}: "
                         f"{record['response']['meta_info']['finish_reason']}")


def aborted(record):
    return not record.get('excluded') and (record['response']['meta_info'].get('finish_reason') or {}).get('type') == 'abort'


def input_hash(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def flush(client):
    response = client.post("/flush_cache", params={"timeout": 30})
    response.raise_for_status()


def generate(client, ids, row, method, config, *, max_new_tokens=None):
    speculative = bool(config["server"].get("speculative_algorithm"))
    workload = config["workload"]
    maximum = config["server"]["context_length"] - len(ids) - workload["context_reserve"]
    if max_new_tokens is not None:
        maximum = min(maximum, max_new_tokens)
    sampling = {key: workload[key] for key in ["temperature", "top_p", "top_k"]}
    sampling.update(max_new_tokens=maximum, sampling_seed=workload["seed"])
    rid = f"{method}-{hashlib.sha256(row['id'].encode()).hexdigest()[:24]}-{time.time_ns()}"
    begin = time.perf_counter()
    first = None
    last_chunk_at = None
    first_n = 0
    final = None
    chunks = []
    with client.stream("POST", "/generate", json=dict(input_ids=ids, rid=rid, stream=True, sampling_params=sampling)) as response:
        response.raise_for_status()
        for line in sse_lines(response):
            if not line.startswith("data:"):
                continue
            value = line[5:].strip()
            if value == "[DONE]":
                break
            item = json.loads(value)
            if "error" in item:
                raise RuntimeError(item)
            elapsed = time.perf_counter() - begin
            last_chunk_at = elapsed
            meta = item["meta_info"]
            count = meta["completion_tokens"]
            if first is None and (item.get("text") or (count and meta.get("finish_reason"))):
                first, first_n = elapsed, count
            chunks.append(dict(at_s=elapsed, tokens=count))
            final = item
            if (meta.get('finish_reason') or {}).get('type') == 'abort':
                raise GenerationAborted(dict(**row, mode=method, prompt_tokens=len(ids),
                    input_sha256=input_hash(ids), sampling=sampling, completion_tokens=count,
                    e2e_s=elapsed, response=item, chunks=chunks))
    elapsed = time.perf_counter() - begin
    if final is None or first is None or not final["meta_info"].get("finish_reason"):
        raise RuntimeError(f"Incomplete generation: {rid}")
    meta = final["meta_info"]
    if meta["prompt_tokens"] != len(ids):
        raise RuntimeError(f"Prompt token count mismatch: {rid}")
    prefill_only = meta["completion_tokens"] <= 1 and (meta.get("spec_verify_ct") or 0) <= 0
    if speculative and not prefill_only and (meta.get("spec_verify_ct") or 0) <= 0:
        raise RuntimeError(f"Speculation inactive: {rid}")
    return dict(**row, mode=method, prompt_tokens=len(ids), input_sha256=input_hash(ids), sampling=sampling,
                completion_tokens=meta["completion_tokens"], first_content_tokens=first_n,
                after_tokens=meta["completion_tokens"] - first_n, e2e_s=elapsed, ttft_s=first,
                decode_s=0.0 if prefill_only else last_chunk_at - first, cached_tokens=meta.get("cached_tokens", 0),
                prefill_only=prefill_only, loop_audit=repetition(final["text"]), response=final, chunks=chunks)


def sse_lines(response):
    """Split SSE on wire newlines, preserving Unicode separators inside JSON."""
    pending = b""
    for chunk in response.iter_bytes():
        lines = (pending + chunk).split(b"\n")
        pending = lines.pop()
        for line in lines:
            yield line.removesuffix(b"\r").decode("utf-8")
    if pending:
        yield pending.removesuffix(b"\r").decode("utf-8")
