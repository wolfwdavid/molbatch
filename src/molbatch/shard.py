"""Idempotent execution of one shard of one stage."""
import json
import time


class MissingInput(Exception):
    """The shard's input object does not exist. Retrying cannot fix this."""


def key(run, kind, index, ext):
    return f"runs/{run}/{kind}/{index:04d}.{ext}"


def attempt_key(run, stage, index, pod):
    return f"runs/{run}/attempts/{stage}/{index:04d}/{pod}.json"


def run_shard(store, in_key, out_key, marker_key, compute, min_seconds=0.0):
    """Run compute(input_bytes) -> output_bytes unless the output already exists.

    Returns "skipped", "computed" or "lost_race". The attempt marker is only
    bookkeeping for the experiment; correctness rests on the create-only write.
    """
    start = time.time()

    def mark(status):
        store.put(marker_key, json.dumps(
            {"status": status, "start": start, "end": time.time()}).encode())

    mark("started")
    if store.exists(out_key):
        status = "skipped"
    else:
        if not store.exists(in_key):
            raise MissingInput(in_key)
        output = compute(store.get(in_key))
        time.sleep(max(0.0, min_seconds - (time.time() - start)))
        status = "computed" if store.put_if_absent(out_key, output) else "lost_race"
    mark(status)
    return status
