"""回归保护：`CandidateGate` 与 `can_reuse_baseline` 必须拒绝不可复核的证据引用（C2 修复）。

背景：此前 `CandidateGate.decide()` 只查 `EvidenceStatus` 是否 `VERIFIED`，
`can_reuse_baseline()` 也只检查缓存报告的状态和 trial key，不检查
`evidence_refs` 指向的本地产物文件是否还在或是否为空。如果旧缓存产物已被清理
或算子写出了空文件/错误路径，报告只要标着 VERIFIED 仍可能被复用或判为 `ADOPT_CANDIDATE`。

本文件覆盖三类边界：
1. 路径型引用不可复核（不存在 / 0 字节）→ `ABSTAIN`，且不得复用该 baseline
2. 跨平台绝对路径与相对路径（含多级后缀、3D/媒体产物后缀）均能正确识别
3. 非路径字符串标识（裸 evidence id，见单测 mock 及上层透传）不被误判为缺失文件
"""

from __future__ import annotations

from pathlib import Path

import pytest

from dataevolver.harness.evaluator import EvaluatorContract
from dataevolver.harness.experiments import (
    CandidateDecision,
    CandidateGate,
    can_reuse_baseline,
    looks_like_path,
    unverifiable_evidence,
)
from dataevolver.harness.models import (
    EvaluationReport,
    EvidenceStatus,
    EvidenceValue,
    MatchedTrialKey,
)

ROOT = Path(__file__).resolve().parents[1]
EVALUATOR = ROOT / "configs/harness/visual_mock_evaluator.json"


def _trial_key(**overrides) -> MatchedTrialKey:
    payload = {
        "input_artifact_hash": "a" * 64,
        "parent_artifact_hash": "b" * 64,
        "seed": 23,
        "operator_id": "visual.contract_mock",
        "operator_version": "1",
        "model_config_hash": "c" * 64,
        "preprocessing_hash": "d" * 64,
        "evaluator_hash": "e" * 64,
        "environment_contract_hash": "f" * 64,
    }
    payload.update(overrides)
    return MatchedTrialKey.from_dict(payload)


def _value(metric: str, value, status=EvidenceStatus.VERIFIED) -> EvidenceValue:
    return EvidenceValue(metric=metric, status=status, value=value, required=True)


def _report(*, evidence_refs: tuple[str, ...] = (), completion: float = 1.0) -> EvaluationReport:
    """一份满足全部 required 证据的报告；只有 evidence_refs 由调用方决定。"""
    return EvaluationReport(
        evaluator_id="visual-contract-mock-v1",
        evaluator_revision="1",
        evaluator_hash="e" * 64,
        hard_constraints={"artifact_valid": _value("artifact_valid", True)},
        target_metrics={"completion_ratio": _value("completion_ratio", completion)},
        protected_metrics={"resource_policy_respected": _value("resource_policy_respected", True)},
        failure_slices=(),
        matched_trial_key=_trial_key(),
        evidence_refs=evidence_refs,
    )


@pytest.fixture(scope="module")
def gate() -> CandidateGate:
    return CandidateGate(EvaluatorContract.from_path(EVALUATOR))


# ---------------------------------------------------------------- looks_like_path


@pytest.mark.parametrize(
    ("reference", "expected"),
    [
        ("evidence-abc", False),
        ("run/001", False),
        ("clarity_proxy:dev", False),
        ("", False),
        ("   ", False),
        ("a/b.json", True),
        ("pairs.jsonl", True),
        ("artifacts/pairs.json.DELETED", True),
        ("renders/mesh.glb", True),
        ("renders/scene.blend", True),
        ("C:/x/y.json", True),
        ("C:/x/y.DELETED", True),
        ("work\\artifact", True),
        ("./artifact", True),
        ("../artifact", True),
        (" /abs/path/missing", True),
        ("/abs/path/report.md", True),
        ("/abs/path/pairs.json.DELETED", True),
        ("weights.safetensors", True),
        ("SHARD.PNG", True),
        ("unknown-extension.evidenceid", False),
    ],
)
def test_looks_like_path_separates_paths_from_evidence_ids(reference, expected):
    """区分路径与非路径 evidence id，并在 Windows/POSIX 上保持一致。"""
    assert looks_like_path(reference) is expected


def test_non_path_reference_is_skipped_not_treated_as_missing():
    """不存在的 evidence id 不应进 unverifiable_evidence。"""
    report = _report(evidence_refs=("evidence-abc", "run/001"))
    assert unverifiable_evidence(report) == []


# ------------------------------------------------------------ 不可复核 → ABSTAIN


def test_dead_path_reference_forces_abstain(gate, tmp_path):
    """核心回归：引用指向不存在文件时，裁决必须是 ABSTAIN 而非 ADOPT。"""
    dead = tmp_path / "pairs.json.DELETED"
    baseline = _report()
    candidate = _report(evidence_refs=(str(dead),))

    record = gate.decide(baseline, candidate)

    assert record.decision is CandidateDecision.ABSTAIN
    assert "not re-verifiable" in record.reasons[0]
    assert str(dead) in record.reasons[0]


def test_empty_evidence_file_is_not_reverifiable(gate, tmp_path):
    """存在但为空（0 字节）的引用同样不算可复核。"""
    empty = tmp_path / "pairs.json"
    empty.write_bytes(b"")

    record = gate.decide(_report(), _report(evidence_refs=(str(empty),)))

    assert record.decision is CandidateDecision.ABSTAIN
    assert str(empty) in record.reasons[0]


def test_baseline_side_dead_reference_also_abstains(gate, tmp_path):
    """baseline 侧断链同样拦——不能只查 candidate。"""
    dead = tmp_path / "missing.json"
    record = gate.decide(_report(evidence_refs=(str(dead),)), _report())

    assert record.decision is CandidateDecision.ABSTAIN
    assert record.reasons[0].startswith("baseline evidence refs")


def test_live_reference_keeps_adopt(gate, tmp_path):
    """对照组：真实存在的引用不改变裁决，防止修复把健康样本一起打掉。"""
    live = tmp_path / "pairs.json"
    live.write_text('{"pairs": []}', encoding="utf-8")

    record = gate.decide(_report(), _report(evidence_refs=(str(live),)))

    assert record.decision is CandidateDecision.ADOPT_CANDIDATE
    assert record.reasons == ("all adoption gates passed",)


def test_evidence_id_refs_do_not_block_adopt(gate):
    """catalog 路由把 evidence_refs 当 id 用，不得因"文件不存在"而 ABSTAIN。"""
    record = gate.decide(
        _report(),
        _report(evidence_refs=("evidence-abc", "clarity_proxy:dev")),
    )

    assert record.decision is CandidateDecision.ADOPT_CANDIDATE


def test_missing_required_evidence_still_abstains(gate):
    """C2 的检查排在 required-evidence 之前，但缺证据仍须 ABSTAIN（C3 的结论）。"""
    baseline = _report()
    candidate = EvaluationReport(
        evaluator_id=baseline.evaluator_id,
        evaluator_revision=baseline.evaluator_revision,
        evaluator_hash=baseline.evaluator_hash,
        hard_constraints=baseline.hard_constraints,
        target_metrics={"completion_ratio": _value("completion_ratio", None, EvidenceStatus.UNOBSERVED)},
        protected_metrics=baseline.protected_metrics,
        failure_slices=(),
        matched_trial_key=_trial_key(),
        evidence_refs=(),
    )

    record = gate.decide(baseline, candidate)

    assert record.decision is CandidateDecision.ABSTAIN
    assert "not VERIFIED" in record.reasons[0]


# ------------------------------------------------------- can_reuse_baseline


def test_can_reuse_baseline_rejects_deleted_evidence_ref(tmp_path):
    """缓存 baseline 指向的产物已删除时，不得复用，应触发重算。"""
    dead = tmp_path / "pairs.json.DELETED"
    key = _trial_key()
    baseline = _report(evidence_refs=(str(dead),))
    assert can_reuse_baseline(baseline, key, key) is False


def test_can_reuse_baseline_rejects_empty_evidence_ref(tmp_path):
    """缓存 baseline 指向的产物为空文件时，不得复用。"""
    empty = tmp_path / "pairs.json"
    empty.write_bytes(b"")
    key = _trial_key()
    baseline = _report(evidence_refs=(str(empty),))
    assert can_reuse_baseline(baseline, key, key) is False


def test_can_reuse_baseline_accepts_live_evidence_ref(tmp_path):
    """缓存 baseline 产物真实存在且非空时，正常允许复用。"""
    live = tmp_path / "pairs.json"
    live.write_text('{"pairs": []}', encoding="utf-8")
    key = _trial_key()
    baseline = _report(evidence_refs=(str(live),))
    assert can_reuse_baseline(baseline, key, key) is True
