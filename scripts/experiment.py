"""Run the two-stage pipeline with pods killed mid-run, then re-run it, and
write what was measured to results/<run_id>.json.

Usage: uv run python scripts/experiment.py        (cluster must be up: scripts/cluster.sh up)
"""
import datetime
import json
import pathlib
import string
import subprocess
import time

from molbatch.score import new_weights
from molbatch.shard import attempt_key, key
from molbatch.store import S3Store

ROOT = pathlib.Path(__file__).resolve().parent.parent
NS = "genesis"
SHARDS = 12
POLL_SECONDS = 0.5
# Real compute per shard is too short to interrupt reliably, so each pod pads its
# compute step to sim_seconds. Pods are killed only after their worker has written
# its "started" marker, i.e. while the shard is in progress.
# Score parallelism must not exceed the simulated-GPU quota in k8s/base.yaml: the Job's
# parallelism is the strict concurrency cap. The quota's usage counter is recalculated from
# an eventually consistent pod cache and can drop the charge of a pod admitted a moment ago.
STAGES = {
    "featurize": {"parallelism": 3, "sim_seconds": 8, "kills": ["delete", "delete"]},
    "score": {"parallelism": 2, "sim_seconds": 10, "kills": ["evict", "delete"]},
}
OUTPUT_KIND = {"featurize": "features", "score": "scores"}


def kubectl(*args, stdin=None):
    cmd = ["kubectl", "--kubeconfig", str(ROOT / "kubeconfig"), "-n", NS, *args]
    return subprocess.run(cmd, input=stdin, text=True, capture_output=True, check=True).stdout


def kget(*args):
    return json.loads(kubectl("get", *args, "-o", "json"))


def kill(pod, method):
    if method == "delete":  # SIGTERM; counts as a pod failure for the Job
        kubectl("delete", "pod", pod, "--wait=false")
    else:  # Eviction API; adds the DisruptionTarget condition, which the Job ignores
        body = {"apiVersion": "policy/v1", "kind": "Eviction",
                "metadata": {"name": pod, "namespace": NS}}
        kubectl("create", "--raw", f"/api/v1/namespaces/{NS}/pods/{pod}/eviction",
                "-f", "-", stdin=json.dumps(body))


def mid_shard(store, run, stage, pod):
    """True if the pod is running and its worker has started the shard but not finished it."""
    meta = pod["metadata"]
    if pod.get("status", {}).get("phase") != "Running" or meta.get("deletionTimestamp"):
        return False
    index = int(meta["annotations"]["batch.kubernetes.io/job-completion-index"])
    marker = attempt_key(run, stage, index, meta["name"])
    return store.exists(marker) and json.loads(store.get(marker))["status"] == "started"


def run_job(store, stage, run, suffix="", kills=()):
    """Submit one stage as an Indexed Job, poll it to completion and return measurements."""
    cfg, name, kills = STAGES[stage], f"{stage}-{run}{suffix}", list(kills)
    manifest = string.Template((ROOT / "k8s" / f"job-{stage}.yaml").read_text()).substitute(
        JOB_NAME=name, RUN_ID=run, SHARDS=SHARDS,
        PARALLELISM=cfg["parallelism"], SIM_SECONDS=cfg["sim_seconds"])
    t0 = time.time()
    kubectl("apply", "-f", "-", stdin=manifest)
    seen, killed, peak_live, peak_running, samples = set(), [], 0, 0, 0
    while True:
        pods = kget("pods", "-l", f"job-name={name}")["items"]
        job = kget("job", name)
        samples += 1
        seen.update(p["metadata"]["name"] for p in pods)
        # Non-terminal pods are what the ResourceQuota charges for.
        phases = [p.get("status", {}).get("phase") for p in pods]
        peak_live = max(peak_live, sum(ph in ("Pending", "Running") for ph in phases))
        peak_running = max(peak_running, phases.count("Running"))
        if kills:
            victims = [p["metadata"]["name"] for p in pods
                       if p["metadata"]["name"] not in {k["pod"] for k in killed}
                       and mid_shard(store, run, stage, p)]
            if victims:
                method = kills.pop(0)
                kill(victims[0], method)
                killed.append({"pod": victims[0], "method": method})
        done = [c["type"] for c in job["status"].get("conditions", [])
                if c["status"] == "True" and c["type"] in ("Complete", "Failed")]
        if done:
            break
        time.sleep(POLL_SECONDS)
    quota_events = kget("events", "--field-selector",
                        f"involvedObject.name={name},reason=FailedCreate")["items"]
    return {
        "job": name, "result": done[0], "wall_seconds": round(time.time() - t0, 1),
        "parallelism": cfg["parallelism"], "simulated_compute_seconds": cfg["sim_seconds"],
        "job_status_succeeded": job["status"].get("succeeded", 0),
        "job_status_failed": job["status"].get("failed", 0),
        "pods_observed": len(seen), "pods_killed": killed,
        "peak_live_pods": peak_live, "peak_running_pods": peak_running, "samples": samples,
        # Event recording is rate-limited by the API client, so this is a lower bound.
        "quota_rejection_events": sum(
            e.get("count", 1) for e in quota_events if "exceeded quota" in e["message"]),
    }


def attempts(store, run, stage):
    """Worker-written attempt markers: {shard: {pod: status}}."""
    out = {}
    for k in store.list(f"runs/{run}/attempts/{stage}/"):
        shard, pod = k.split("/")[-2:]
        out.setdefault(shard, {})[pod.removesuffix(".json")] = json.loads(store.get(k))["status"]
    return out


def snapshot(store, run):
    """ETag and modification time of every output object."""
    out = {}
    for kind in OUTPUT_KIND.values():
        resp = store.s3.list_objects_v2(Bucket=store.bucket, Prefix=f"runs/{run}/{kind}/")
        for o in resp.get("Contents", []):
            out[o["Key"]] = [o["ETag"], o["LastModified"].isoformat()]
    return out


def main():
    run = datetime.datetime.now(datetime.timezone.utc).strftime("r%Y%m%d-%H%M%S")
    store = S3Store("http://127.0.0.1:18400", "molbatch", "genesis-local", "genesis-local-secret")
    if "molbatch" not in [b["Name"] for b in store.s3.list_buckets()["Buckets"]]:
        store.s3.create_bucket(Bucket="molbatch")

    header, *rows = (ROOT / "data" / "molecules.csv").read_text(encoding="utf-8").splitlines()
    per_shard = -(-len(rows) // SHARDS)
    for i in range(SHARDS):
        chunk = rows[i * per_shard:(i + 1) * per_shard]
        store.put(key(run, "inputs", i, "csv"), "\n".join([header, *chunk, ""]).encode())
    store.put(f"runs/{run}/model/mlp.pt", new_weights(seed=0))

    t0 = time.time()
    stages = {s: run_job(store, s, run, kills=STAGES[s]["kills"]) for s in STAGES}
    wall = round(time.time() - t0, 1)
    marks = {s: attempts(store, run, s) for s in STAGES}
    before = snapshot(store, run)

    # Second pass over the same run id: every shard should find its output and skip.
    t1 = time.time()
    rerun_jobs = {s: run_job(store, s, run, suffix="-rerun") for s in STAGES}
    rerun_wall = round(time.time() - t1, 1)
    marks_after = {s: attempts(store, run, s) for s in STAGES}
    first_pods = {s: {p for sh in marks[s].values() for p in sh} for s in STAGES}
    rerun_status = [st for s in STAGES for sh in marks_after[s].values()
                    for pod, st in sh.items() if pod not in first_pods[s]]

    scored = valid = 0
    for i in range(SHARDS):
        lines = store.get(key(run, "scores", i, "csv")).decode().splitlines()[1:]
        scored += len(lines)
        valid += sum(line.split(",")[1] == "1" for line in lines)

    for s in STAGES:
        statuses = [st for sh in marks[s].values() for st in sh.values()]
        stages[s].update({
            "shards_with_output": sum(k.startswith(f"runs/{run}/{OUTPUT_KIND[s]}/") for k in before),
            "attempts": len(statuses),
            "retries": len(statuses) - SHARDS,
            "attempts_interrupted_before_output": statuses.count("started"),
            "shards_computed_more_than_once": sum(
                max(0, sum(st in ("computed", "lost_race") for st in sh.values()) - 1)
                for sh in marks[s].values()),
        })

    nodes = kget("nodes")["items"]
    node_info = [{"name": n["metadata"]["name"],
                  "pool": n["metadata"]["labels"].get("pool", "control-plane"),
                  "simulated_gpus": int(n["status"]["allocatable"].get("example.com/gpu", 0))}
                 for n in nodes]
    quota = kget("resourcequota", "gpu-quota")["spec"]["hard"]["requests.example.com/gpu"]
    result = {
        "run_id": run,
        "cluster": {
            "kubernetes": nodes[0]["status"]["nodeInfo"]["kubeletVersion"],
            "nodes": node_info,
        },
        "dataset": {**json.loads((ROOT / "data" / "SOURCE.json").read_text()),
                    "shards": SHARDS, "molecules_per_shard": per_shard},
        "poll_seconds": POLL_SECONDS,
        "stages": stages,
        "totals": {
            "shards": 2 * SHARDS,
            "shards_completed": sum(v["shards_with_output"] for v in stages.values()),
            "pods_killed": sum(len(v["pods_killed"]) for v in stages.values()),
            "retries": sum(v["retries"] for v in stages.values()),
            "shards_computed_more_than_once": sum(
                v["shards_computed_more_than_once"] for v in stages.values()),
            "wall_seconds": wall,
            "gpu_quota": int(quota),
            "gpu_node_capacity": max(n["simulated_gpus"] for n in node_info),
            "peak_gpu_pods": stages["score"]["peak_live_pods"],
            "molecules_in": len(rows), "molecules_scored_rows": scored,
            "molecules_valid": valid,
        },
        "rerun": {
            "jobs": rerun_jobs, "wall_seconds": rerun_wall,
            "shards_skipped": rerun_status.count("skipped"),
            "shards_recomputed": sum(st != "skipped" for st in rerun_status),
            "outputs_unchanged": snapshot(store, run) == before,
        },
    }
    out = ROOT / "results" / f"{run}.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["totals"], indent=2), json.dumps(result["rerun"] | {"jobs": "..."}))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
