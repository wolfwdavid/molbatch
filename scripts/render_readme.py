"""Rewrite the results block of README.md from a results/<run_id>.json file.

Usage: uv run python scripts/render_readme.py [results/<run_id>.json]   (default: newest)
"""
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
START, END = "<!-- results:start -->", "<!-- results:end -->"


def render(r, source):
    t, a, b, rr = r["totals"], r["stages"]["featurize"], r["stages"]["score"], r["rerun"]

    def kills(s):
        return f"{len(s['pods_killed'])} ({', '.join(k['method'] for k in s['pods_killed'])})"

    rows = [
        ("Shards with an output object", f"{a['shards_with_output']} / {r['dataset']['shards']}",
         f"{b['shards_with_output']} / {r['dataset']['shards']}"),
        ("Pods killed mid-run (method)", kills(a), kills(b)),
        ("Pod attempts recorded by workers", a["attempts"], b["attempts"]),
        ("Retries (attempts - shards)", a["retries"], b["retries"]),
        ("Failures counted by the Job (`status.failed`)",
         a["job_status_failed"], b["job_status_failed"]),
        ("Shards computed more than once", a["shards_computed_more_than_once"],
         b["shards_computed_more_than_once"]),
        ("Job parallelism requested", a["parallelism"], b["parallelism"]),
        ("Peak live pods observed", a["peak_live_pods"], b["peak_live_pods"]),
        ("Simulated-GPU quota / node capacity", "n/a",
         f"{t['gpu_quota']} / {t['gpu_node_capacity']}"),
        ("Quota rejection events recorded (lower bound)", a["quota_rejection_events"],
         b["quota_rejection_events"]),
        ("Wall time (s)", a["wall_seconds"], b["wall_seconds"]),
    ]
    table = "\n".join(f"| {m} | {x} | {y} |" for m, x, y in rows)
    return f"""{START}
**{t['shards_completed']} of {t['shards']} shards completed in {t['wall_seconds']} s with \
{t['pods_killed']} pods killed mid-run: {t['retries']} retries, \
{t['shards_computed_more_than_once']} shards computed more than once, and at most \
{t['peak_gpu_pods']} simulated-GPU pods live against a quota of {t['gpu_quota']}. \
A second pass over the same run skipped {rr['shards_skipped']} of {t['shards']} shards and \
recomputed {rr['shards_recomputed']}; during that pass the peak was \
{rr['jobs']['score']['peak_live_pods']} simulated-GPU pods against the same quota.**

| Metric | Stage A: featurize (CPU pool) | Stage B: score (simulated GPU pool) |
|---|---|---|
{table}

- Molecules: {t['molecules_in']} in, {t['molecules_scored_rows']} rows scored, \
{t['molecules_valid']} parsed by RDKit ({r['dataset']['chembl_db_version']}).
- Re-run: {rr['wall_seconds']} s, {rr['shards_skipped']} shards skipped, \
{rr['shards_recomputed']} recomputed, output objects byte-identical and unmodified \
(ETag and LastModified compared): {str(rr['outputs_unchanged']).lower()}. Peak live pods in \
the re-run: {rr['jobs']['featurize']['peak_live_pods']} (Stage A), \
{rr['jobs']['score']['peak_live_pods']} (Stage B, quota {t['gpu_quota']}).
- Cluster: Kubernetes {r['cluster']['kubernetes']}, {len(r['cluster']['nodes'])} nodes. \
Pod states sampled every {r['poll_seconds']} s.
- Source: `{source}` (run `{r['run_id']}`).
{END}"""


def main():
    path = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else max((ROOT / "results").glob("r*.json"))
    block = render(json.loads(path.read_text()), f"results/{path.name}")
    readme = ROOT / "README.md"
    text = readme.read_text(encoding="utf-8")
    head, rest = text.split(START, 1)
    readme.write_text(head + block + rest.split(END, 1)[1], encoding="utf-8")
    print(f"README.md results block rendered from {path.name}")


if __name__ == "__main__":
    main()
