import importlib.util
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parent.parent


def test_score_parallelism_does_not_exceed_gpu_quota():
    # The ResourceQuota alone can be overshot, so the Job's parallelism is the hard cap.
    spec = importlib.util.spec_from_file_location("experiment", ROOT / "scripts" / "experiment.py")
    experiment = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(experiment)
    quota = int(re.search(r'requests\.example\.com/gpu: "(\d+)"',
                          (ROOT / "k8s" / "base.yaml").read_text()).group(1))
    assert experiment.STAGES["score"]["parallelism"] <= quota
