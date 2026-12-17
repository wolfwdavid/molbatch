"""Pod entrypoint: python -m molbatch featurize|score

The shard index comes from JOB_COMPLETION_INDEX, which Kubernetes sets on every
pod of an Indexed Job.
"""
import os
import signal
import sys

from molbatch.shard import MissingInput, attempt_key, key, run_shard
from molbatch.store import S3Store

EXIT_NOT_RETRIABLE = 42  # matched by the Job's podFailurePolicy (FailIndex)


def main():
    # Exit promptly on pod deletion; nothing partial can be left behind because
    # the output is written with a single create-only PUT.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    stage = sys.argv[1]
    env = os.environ
    run, index = env["RUN_ID"], int(env["JOB_COMPLETION_INDEX"])
    store = S3Store(env["S3_ENDPOINT"], env["S3_BUCKET"],
                    env["AWS_ACCESS_KEY_ID"], env["AWS_SECRET_ACCESS_KEY"])
    # RDKit and PyTorch are imported inside compute(), so a shard that is already
    # done skips without paying for them.
    if stage == "featurize":
        in_key, out_key = key(run, "inputs", index, "csv"), key(run, "features", index, "npz")

        def compute(data):
            from molbatch.featurize import featurize
            return featurize(data)
    elif stage == "score":
        in_key, out_key = key(run, "features", index, "npz"), key(run, "scores", index, "csv")

        def compute(data):
            from molbatch.score import score
            return score(data, store.get(f"runs/{run}/model/mlp.pt"))
    else:
        sys.exit(f"unknown stage {stage!r}")
    try:
        status = run_shard(store, in_key, out_key,
                           attempt_key(run, stage, index, env["POD_NAME"]), compute,
                           min_seconds=float(env.get("SIMULATED_COMPUTE_SECONDS", "0")))
    except MissingInput as e:
        print(f"missing input {e}", flush=True)
        sys.exit(EXIT_NOT_RETRIABLE)
    print(f"stage={stage} shard={index} status={status}", flush=True)


if __name__ == "__main__":
    main()
