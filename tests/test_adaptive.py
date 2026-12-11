import sys

import numpy as np
import pytest
import torch

import run_anomalydino
import src.adaptive
from src.adaptive import AdmissionTracker, resolution_override
from src.backbones import DINOv2Wrapper
from src.detection import run_anomaly_detection


@pytest.fixture(autouse=True)
def no_cuda_sync(monkeypatch):
    # run_anomaly_detection synchronizes CUDA for timing, not needed for the dummy model (and fails without GPU)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)


def parse(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["prog", *argv])
    return run_anomalydino.parse_args()


def run_adaptive(toy_dataset, dummy_model, tmp_path, **kwargs):
    kwargs.setdefault("faiss_on_cpu", True)
    return run_anomaly_detection(dummy_model, "toy", str(toy_dataset), n_ref_samples=1, object_anomalies={"toy": ["bad"]},
                                 plots_dir=str(tmp_path), adaptive=True, **kwargs)


def test_adaptive_mode_off_by_default(monkeypatch):
    args = parse(monkeypatch)
    assert args.adaptive is False


@pytest.mark.parametrize("argv, expected", [([], False), (["--adaptive"], True), (["--no-adaptive"], False)])
def test_adaptive_flag(monkeypatch, argv, expected):
    assert parse(monkeypatch, *argv).adaptive is expected


def test_adaptive_defaults_and_hyperparameters(monkeypatch):
    args = parse(monkeypatch)
    assert args.gate_resolution == 224 and args.map_resolution == 896
    assert args.gate_threshold is None and args.flag_threshold is None
    assert args.admission_cap == 1

    args = parse(monkeypatch, "--adaptive", "--gate_resolution", "256", "--map_resolution", "1024",
                 "--gate_threshold", "0.3", "--admission_cap", "2", "--flag_threshold", "0.4")
    assert args.adaptive is True
    assert args.gate_resolution == 256 and args.map_resolution == 1024
    assert args.gate_threshold == 0.3 and args.flag_threshold == 0.4
    assert args.admission_cap == 2


def test_resolution_override_restores_wrapper():
    w = object.__new__(DINOv2Wrapper)
    w.smaller_edge_size, w.transform = 448, "orig-transform"
    w._dino_transform = lambda: "new-transform"
    with resolution_override(w, 224):
        assert w.smaller_edge_size == 224 and w.transform == "new-transform"
    assert w.smaller_edge_size == 448 and w.transform == "orig-transform"


def test_resolution_override_leaves_plain_models_unchanged(dummy_model):
    # models without resolution handling (e.g., the dummy model or torchvision ViTs) are not modified
    with resolution_override(dummy_model, 896):
        assert not hasattr(dummy_model, "smaller_edge_size")


def test_gate_skips_admission_below_threshold(toy_dataset, dummy_model, tmp_path):
    # a screening threshold above every possible score: all test images are skipped by the gate
    _, _, _, audit = run_adaptive(toy_dataset, dummy_model, tmp_path, gate_threshold=1e9)
    assert audit["n_skipped_by_gate"] == 6
    assert audit["n_admission_candidates"] == 0
    assert all(admitted == [] for admitted in audit["admitted"].values())

    # a screening threshold below every possible score: all test images pass the gate ...
    _, _, _, audit = run_adaptive(toy_dataset, dummy_model, tmp_path, gate_threshold=-1.0)
    assert audit["n_skipped_by_gate"] == 0
    assert audit["n_admission_candidates"] == 6


def test_admission_cap_one_per_round(toy_dataset, dummy_model, tmp_path):
    # all test images pass the gate, but at most one image per class and round ('bad' and 'good') is admitted
    _, _, _, audit = run_adaptive(toy_dataset, dummy_model, tmp_path, gate_threshold=-1.0)
    assert set(audit["admitted"]) == {"1", "2"}  # one round per anomaly type
    assert all(len(admitted) == 1 for admitted in audit["admitted"].values())
    assert audit["n_admitted"] == 2
    # the admission audit records exactly which images were admitted (transitivity of the scores is traced by it)
    admitted_keys = {keys[0] for keys in audit["admitted"].values()}
    assert admitted_keys <= {f"{t}/{i:03d}.png" for t in ["bad", "good"] for i in range(3)}


def test_calibration_uses_reference_gate_scores(toy_dataset, dummy_model, tmp_path):
    # default: the gate threshold is calibrated as the maximum gate score of the reference images
    _, _, _, audit = run_adaptive(toy_dataset, dummy_model, tmp_path)
    assert np.isfinite(audit["gate_threshold"])
    assert audit["gate_threshold"] == audit["flag_threshold"]


def test_adaptive_outputs_and_scores(toy_dataset, dummy_model, tmp_path):
    # closed gate (threshold above every possible score): no admission, scores stay purely reference-based
    scores, time_memorybank, inference_times, audit = run_adaptive(toy_dataset, dummy_model, tmp_path, gate_threshold=1e9)
    keys = {f"{t}/{i:03d}.png" for t in ["bad", "good"] for i in range(3)}
    assert set(scores) == set(inference_times) == set(audit["gate_scores"]) == keys
    assert audit["n_admitted"] == 0
    assert time_memorybank >= 0
    good = [scores[f"good/{i:03d}.png"] for i in range(3)]
    bad = [scores[f"bad/{i:03d}.png"] for i in range(3)]
    assert max(bad) > 0 and min(bad) > max(good)  # the image-level scores separate the toy classes


    # anomaly maps of the right shape are saved for all test images
    anomaly_maps = tmp_path / "anomaly_maps" / "seed=0" / "toy" / "test"
    for t in ["bad", "good"]:
        for i in range(3):
            assert np.load(anomaly_maps / t / f"{i:03d}.npy").shape == (8, 10)


def test_scores_are_transitive_across_the_batch(toy_dataset, dummy_model, tmp_path):
    # deliberate property (documented in run_adaptive_detection/AdmissionTracker): the bank is updated with
    # unlabeled test images, so later images of a round are scored against the earlier admissions.
    # 'bad/000.png' is admitted (first round, cap 1) -> the red patches of 'bad/001.png' match it -> distance 0.
    scores, _, _, audit = run_adaptive(toy_dataset, dummy_model, tmp_path, gate_threshold=-1.0)
    assert audit["n_admitted"] == 2
    assert scores["bad/001.png"] == pytest.approx(0.0)
    assert scores["bad/000.png"] > scores["bad/001.png"]  # scored before its own admission


def test_highres_refinement_only_for_flagged_images(toy_dataset, dummy_model, tmp_path, monkeypatch):
    calls = []
    orig_refine = src.adaptive.refine_anomaly_map

    def counting_refine(*args, **kwargs):
        calls.append(kwargs.get("map_resolution"))
        return orig_refine(*args, **kwargs)

    monkeypatch.setattr(src.adaptive, "refine_anomaly_map", counting_refine)
    scores, _, _, audit = run_adaptive(toy_dataset, dummy_model, tmp_path, gate_threshold=1e9, flag_threshold=0.01)


    # only images whose final score exceeds the flag threshold get a high-resolution anomaly map
    flagged = {key for key, score in scores.items() if score > 0.01}
    assert flagged  # the anomalous toy images are flagged
    assert set(audit["flagged_highres"]) == flagged
    assert audit["n_maps_highres"] == len(calls) == len(flagged)
    assert all(resolution == 896 for resolution in calls)
    assert all(key.startswith("bad/") for key in audit["flagged_highres"])


def test_default_behavior_unchanged(toy_dataset, dummy_model, tmp_path):
    # without the adaptive flag, run_anomaly_detection returns the same 3-tuple contract as before
    result = run_anomaly_detection(dummy_model, "toy", str(toy_dataset), n_ref_samples=1, object_anomalies={"toy": ["bad"]},
                                   plots_dir=str(tmp_path), faiss_on_cpu=True)
    assert len(result) == 3
    scores, time_memorybank, inference_times = result
    assert set(scores) == set(inference_times) == {f"{t}/{i:03d}.png" for t in ["bad", "good"] for i in range(3)}
