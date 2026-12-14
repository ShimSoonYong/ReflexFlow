"""Unit and integration tests for provenance, statistical gates, adaptive proposer, and campaign runner."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest

from robot_intel.campaigns import (
    AdaptiveUpgradeProposer,
    ExperimentCampaign,
    PromotionGateSpec,
    ProposerSpec,
    evaluate_promotion_gate,
    holm_bonferroni,
    load_campaign,
    permutation_test_two_sided,
    run_campaign,
)
from robot_intel.campaigns.storage import FileLock, atomic_write_json, read_json_safe, read_jsonl
from robot_intel.env_paths import configure_local_env
from robot_intel.provenance import capture_provenance, sha256_json


def test_provenance_capture_and_deterministic_config_hash() -> None:
    cfg = {"a": 1, "b": [2, 3]}
    p1 = capture_provenance(config_obj=cfg)
    p2 = capture_provenance(config_obj={"b": [2, 3], "a": 1})
    assert p1["config_sha256"] == p2["config_sha256"] == sha256_json(cfg)
    assert p1["git_sha"] is not None
    assert len(p1["git_sha"]) == 40
    assert p1["uv_lock_sha256"] is not None
    assert p1["hostname"] == "workstation"


def test_env_paths_windows_avoids_egl() -> None:
    env = configure_local_env()
    if not sys.platform.startswith("linux"):
        assert "MUJOCO_GL" not in env
        assert os.environ.get("MUJOCO_GL") != "egl"


def test_ensure_libero_config_regenerates_mismatched_os_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from robot_intel import env_paths

    cfg_dir = tmp_path / "libero"
    cfg_dir.mkdir(parents=True)
    cfg_file = cfg_dir / "config.yaml"
    if os.name == "nt":
        cfg_file.write_text("benchmark_root: /workspace/.venv/lib/python3.12/site-packages/libero/libero\n", encoding="utf-8")
    else:
        cfg_file.write_text("benchmark_root: C:\\Users\\example\\libero\\libero\n", encoding="utf-8")

    fake_pkg = tmp_path / "site_pkg" / "libero" / "libero"
    fake_pkg.mkdir(parents=True)
    (fake_pkg / "assets").mkdir()

    class _DummySpec:
        submodule_search_locations = [str(tmp_path / "site_pkg" / "libero")]

    monkeypatch.setattr("importlib.util.find_spec", lambda name: _DummySpec() if name == "libero" else None)
    env_paths._ensure_libero_config(cfg_dir)
    updated = cfg_file.read_text(encoding="utf-8")
    assert str(fake_pkg) in updated


def test_paper_arxiv_and_bibtex_invariants() -> None:
    import re

    from robot_intel.env_paths import project_root

    root = project_root()
    tex_path = root / "paper" / "main.tex"
    bib_path = root / "paper" / "references.bib"
    if not tex_path.exists() or not bib_path.exists():
        pytest.skip("paper sources not present")

    tex = tex_path.read_text(encoding="utf-8")
    bib = bib_path.read_text(encoding="utf-8")
    assert r"\pdfoutput=1" in "\n".join(tex.splitlines()[:5])

    cites = {k.strip() for m in re.finditer(r"\\cite\{([^}]+)\}", tex) for k in m.group(1).split(",")}
    bib_keys = set(re.findall(r"@\w+\{([^,]+),", bib))
    assert cites - bib_keys == set()
    assert bib_keys - cites == set()


def test_atomic_io_and_file_lock(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "metrics.json"
    atomic_write_json(target, {"sr": 0.75, "ok": True})
    assert read_json_safe(target) == {"sr": 0.75, "ok": True}

    lock_file = tmp_path / "run.lock"
    with FileLock(lock_file):
        assert lock_file.exists()
        with pytest.raises(RuntimeError, match="lockfile already exists"), FileLock(lock_file):
            pass
    assert not lock_file.exists()


def test_statistical_gates_holm_and_pareto() -> None:
    adj = holm_bonferroni([0.01, 0.04, 0.20])
    assert np.allclose(adj, [0.03, 0.08, 0.20])

    a = np.array([0.0] * 25 + [1.0] * 5)
    b = np.array([0.0] * 5 + [1.0] * 25)
    p = permutation_test_two_sided(a, b, n_perm=500, seed=42)
    assert p < 0.01

    spec = PromotionGateSpec(min_sr_delta=0.05, max_vram_mb=500.0, min_deadline_50hz_pct=95.0, n_permutations=200)
    champ = {
        "success_rate": 0.40,
        "mean_max_reward": 0.70,
        "peak_gpu_vram_mb": 200.0,
        "telemetry": {"e2e_p95_ms": 18.0, "deadline_50hz_pct": 98.0, "wire_bytes_per_frame": 1344},
        "episodes": [{"success": i < 8, "max_reward": 0.7} for i in range(20)],
    }

    bad_vram = {**champ, "success_rate": 0.90, "peak_gpu_vram_mb": 900.0}
    dec_bad = evaluate_promotion_gate(champ, bad_vram, spec)
    assert not dec_bad.promoted
    assert not dec_bad.sla_checks["vram_within_budget"]

    better_sr = {
        **champ,
        "success_rate": 0.75,
        "mean_max_reward": 0.90,
        "episodes": [{"success": i < 15, "max_reward": 0.9} for i in range(20)],
    }
    dec_win = evaluate_promotion_gate(champ, better_sr, spec)
    assert dec_win.promoted
    assert dec_win.sr_delta == pytest.approx(0.35)

    pareto_ch = {
        **champ,
        "telemetry": {"e2e_p95_ms": 12.0, "deadline_50hz_pct": 99.5, "wire_bytes_per_frame": 684},
    }
    dec_pareto = evaluate_promotion_gate(champ, pareto_ch, spec)
    assert dec_pareto.promoted
    assert dec_pareto.pareto_dominates


def test_adaptive_proposer_deduplication_and_bottleneck_targeting() -> None:
    spec = ProposerSpec(
        enabled=True,
        max_rounds=4,
        seed=42,
        benchmark="pusht_cpu_zip",
        executor="synthetic_smoke",
        base_params={"num_steps": 4, "latent_dtype": "fp16", "num_candidates": 4},
        search_space={"num_steps": [1, 2, 4], "latent_dtype": ["fp16", "int8"], "num_candidates": [4, 8]},
    )
    prop = AdaptiveUpgradeProposer(spec)
    champ = {
        "success_rate": 0.30,
        "params": {"num_steps": 4, "latent_dtype": "fp16", "num_candidates": 4},
        "telemetry": {"e2e_p95_ms": 35.0, "deadline_50hz_pct": 85.0, "mean_overlap_rms": 0.08},
    }
    t1 = prop.propose_next(1, champ, [{"params": champ["params"]}])
    t2 = prop.propose_next(2, champ, [{"params": champ["params"]}])
    assert t1 is not None and t2 is not None
    assert t1.params != t2.params
    assert "latency" in t1.description


def test_campaign_smoke_fault_isolation_and_promotion(tmp_path: Path) -> None:
    campaign = load_campaign("configs/campaigns/smoke.yaml")
    campaign = ExperimentCampaign(
        campaign_id="pytest_smoke",
        description=campaign.description,
        output_root=str(tmp_path / "campaigns"),
        champions_root=str(tmp_path / "champions"),
        max_hours=0.1,
        gate=campaign.gate,
        proposer=campaign.proposer,
        trials=campaign.trials,
    )
    summary = run_campaign(campaign, root=tmp_path)
    assert summary["failed_trials"] == 1
    assert summary["completed_trials"] >= 3
    cdir = Path(summary["campaign_dir"])
    assert (cdir / "SUMMARY.md").exists()
    assert len(read_jsonl(cdir / "failures.jsonl")) == 1
    champ = read_json_safe(tmp_path / "champions" / "pusht_cpu_zip_smoke.json")
    assert champ is not None
    assert champ["success_rate"] >= 0.60
