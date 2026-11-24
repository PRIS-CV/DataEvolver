from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path

from .evaluator import EvaluatorContract
from .models import EvaluationReport, EvidenceStatus, JsonModel, MatchedTrialKey


PATH_SUFFIXES = frozenset(
    {".json", ".jsonl", ".png", ".jpg", ".jpeg", ".pt", ".safetensors", ".txt", ".md", ".npz", ".parquet"}
)


def looks_like_path(reference: str) -> bool:
    """`evidence_refs` 里的字符串是文件路径还是 evidence id。

    `catalog_rsi.py:90` 把 `evidence_refs` 当 evidence id 用
    （`available_evidence_ids`），不是文件路径；那些标识符既非绝对路径、
    也没有已知产物后缀，在这里会被跳过，不会被误判成缺失文件。
    """
    if not isinstance(reference, str) or not reference:
        return False
    if Path(reference).is_absolute():
        return True
    return Path(reference).suffix.lower() in PATH_SUFFIXES


def unverifiable_evidence(report: EvaluationReport) -> list[str]:
    """声称指向本地产物、但已不存在或为空的引用。"""
    missing: list[str] = []
    for reference in report.evidence_refs:
        if not looks_like_path(reference):
            continue
        try:
            path = Path(reference)
            if not path.is_file() or path.stat().st_size == 0:
                missing.append(reference)
        except OSError:
            missing.append(reference)
    return missing


class CandidateDecision(str, Enum):
    ADOPT_CANDIDATE = "ADOPT_CANDIDATE"
    ROLLBACK = "ROLLBACK"
    ABSTAIN = "ABSTAIN"


@dataclass(frozen=True)
class DecisionRecord(JsonModel):
    decision: CandidateDecision
    reasons: tuple[str, ...]


def can_reuse_baseline(
    baseline: EvaluationReport,
    baseline_key: MatchedTrialKey,
    expected_key: MatchedTrialKey,
) -> bool:
    return (
        baseline_key.digest() == expected_key.digest()
        and baseline.matched_trial_key is not None
        and baseline.matched_trial_key.digest() == expected_key.digest()
        and baseline.all_required_verified()
    )


class CandidateGate:
    def __init__(self, contract: EvaluatorContract):
        self.contract = contract

    def decide(
        self,
        baseline: EvaluationReport,
        candidate: EvaluationReport,
        *,
        targeted_metrics: tuple[str, ...] = (),
        progressive: bool = False,
    ) -> DecisionRecord:
        if baseline.matched_trial_key is None or candidate.matched_trial_key is None:
            return DecisionRecord(CandidateDecision.ABSTAIN, ("matched trial key is missing",))
        if baseline.matched_trial_key.digest() != candidate.matched_trial_key.digest():
            return DecisionRecord(CandidateDecision.ABSTAIN, ("matched trial key mismatch",))
        for report_name, report in (("baseline", baseline), ("candidate", candidate)):
            unverifiable = unverifiable_evidence(report)
            if unverifiable:
                return DecisionRecord(
                    CandidateDecision.ABSTAIN,
                    (f"{report_name} evidence refs are not re-verifiable: {', '.join(unverifiable)}",),
                )
        for report_name, report in (("baseline", baseline), ("candidate", candidate)):
            unverified = [value.metric for value in report.required_evidence() if value.status is not EvidenceStatus.VERIFIED]
            if unverified:
                return DecisionRecord(
                    CandidateDecision.ABSTAIN,
                    (f"{report_name} required evidence is not VERIFIED: {', '.join(unverified)}",),
                )

        reasons: list[str] = []
        for name, value in candidate.hard_constraints.items():
            if value.value is not True:
                reasons.append(f"hard constraint failed: {name}")
        for name, spec in self.contract.payload.get("target_metrics", {}).items():
            baseline_value = float(baseline.target_metrics[name].value)
            candidate_value = float(candidate.target_metrics[name].value)
            if progressive:
                if not targeted_metrics:
                    reasons.append("progressive adoption requires targeted metrics")
                    continue
                if name in targeted_metrics:
                    improvement = float(spec.get("minimum_improvement", 0.0))
                    if candidate_value - baseline_value < improvement:
                        reasons.append(f"target metric improvement too small: {name}")
                else:
                    tolerance = float(spec.get("max_regression", 0.0))
                    if candidate_value < baseline_value - tolerance:
                        reasons.append(f"non-target metric regressed: {name}")
            else:
                minimum = float(spec.get("minimum", float("-inf")))
                improvement = float(spec.get("minimum_improvement", 0.0))
                if candidate_value < minimum:
                    reasons.append(f"target metric below minimum: {name}")
                if candidate_value - baseline_value < improvement:
                    reasons.append(f"target metric improvement too small: {name}")
        for name, spec in self.contract.payload.get("protected_metrics", {}).items():
            baseline_value = float(baseline.protected_metrics[name].value)
            candidate_value = float(candidate.protected_metrics[name].value)
            tolerance = float(spec.get("max_regression", 0.0))
            if candidate_value < baseline_value - tolerance:
                reasons.append(f"protected metric regressed: {name}")
        if reasons:
            return DecisionRecord(CandidateDecision.ROLLBACK, tuple(reasons))
        return DecisionRecord(CandidateDecision.ADOPT_CANDIDATE, ("all adoption gates passed",))
