"""回归保护：独立校验器必须拒绝跨文件不一致的 v2 导出包（C8 / C9 / C10 修复）。

背景：`dataset/layout_loader.py` 自称「Independent portable v2 loader」，
导出物里也写 `independent_loader_verified: true`。修复前（commit `85b0778`，
tag `kept-A9` 之前）它只做两件事：members 逐文件 sha256 比对、manifest
逐行字段校验。`quarantine.jsonl` 与 `reviews.jsonl` 内容从不解析，
`dataset.json` 也没有 `input_count`，所以跨文件一致性完全没验。

本文件用**真实导出的自洽伪造**来守，而不是手搓假数据：
先跑一遍 `data.image_curation` v2 图拿到真包，再改内容并重算
`members` / `count` / `loader_validation.json` / `dataset.json`
（模拟一个能把哈希也改对的对手），最后看 `load_export` 会不会拒。

只改内容不重算哈希是没意义的——那种改动会被 members 比对直接拦下，
测不到校验**逻辑**的缺项。
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import pytest

from dataevolver.dataset.contracts import ArtifactRef, canonical_json, payload_sha256
from dataevolver.dataset.curation_loader import load_export
from dataevolver.harness.adapters.image_pipeline import ImageCollectionOperator, ImageLayoutOperator
from dataevolver.harness.models import OperatorCall, StageStatus
from dataevolver.tools.image_pipeline_fixture import prepare_fixture, prepare_layout


# --------------------------------------------------------------------- fixture


def _build_export(root: Path) -> Path:
    """跑一遍真图，返回 v2 导出目录（7 行导出 / 1 行隔离 / input_count 8）。"""
    fixture = prepare_fixture(root / "assets", count_per_source=4)

    collection_contract = fixture["collection_contract"]
    collection = ImageCollectionOperator(
        allowed_write_root=root / "campaign-collection",
        contract=collection_contract,
        roots={"raw": fixture["raw"], "bundle": fixture["bundle_root"]},
    )
    call = OperatorCall(
        "fixture", "collect", "collect", collection.operator_id, "1", 0,
        str(collection.root / "execute"), parameters=collection_contract,
    )
    assert collection.execute(call).status is StageStatus.SUCCESS
    run = json.loads((Path(call.work_dir) / "node_runs/collect/node_run.json").read_text(encoding="utf-8"))
    bundle_ref = ArtifactRef.from_dict(run["outputs"]["source_bundle"])

    contract = prepare_layout(fixture, bundle_ref)
    layout = ImageLayoutOperator(
        allowed_write_root=root / "campaign-layout",
        contract=contract,
        roots={"raw": fixture["raw"], "bundle": fixture["bundle_root"], "dataset": fixture["dataset_root"]},
    )
    lcall = OperatorCall(
        "fixture", "layout", "layout", layout.operator_id, "3", 0,
        str(layout.root / "execute"), parameters=contract,
    )
    assert layout.execute(lcall).status is StageStatus.SUCCESS
    lrun = json.loads((Path(lcall.work_dir) / "node_runs/export/node_run.json").read_text(encoding="utf-8"))
    return layout.store.resolve(ArtifactRef.from_dict(lrun["outputs"]["dataset"])).parent


@pytest.fixture(scope="module")
def pristine(tmp_path_factory) -> Path:
    """模块级真跑一次导出包，后续每个用例各自复制一份去伪造。"""
    return _build_export(tmp_path_factory.mktemp("pristine"))


@pytest.fixture
def package(pristine, tmp_path) -> Path:
    target = tmp_path / "package"
    shutil.copytree(pristine, target)
    _unlock(target)
    return target


def _unlock(root: Path) -> None:
    """fixture 产物带只读位，Windows 下改不动。"""
    import os
    import stat as stat_module

    for base, dirs, files in os.walk(root):
        for name in [*dirs, *files]:
            path = Path(base) / name
            try:
                os.chmod(path, stat_module.S_IWRITE | stat_module.S_IREAD)
            except OSError:
                pass


# ------------------------------------------------------------------ 伪造工具


def _read_rows(root: Path, name: str) -> list[dict]:
    return [
        json.loads(line)
        for line in (root / name).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _write_rows(root: Path, name: str, rows: list[dict]) -> None:
    (root / name).write_text(
        "".join(canonical_json(row) + "\n" for row in rows), encoding="utf-8"
    )


def _reseed(root: Path, *, count: int) -> None:
    """自洽重算 members / loader_validation.json / dataset.json，模拟能改对哈希的对手。"""
    metadata = json.loads((root / "dataset.json").read_text(encoding="utf-8"))
    members: dict[str, str] = {}
    for relative in metadata["members"]:
        if relative == "loader_validation.json":
            continue
        members[relative] = hashlib.sha256((root / relative).read_bytes()).hexdigest()
    receipt = {
        "manifest_sha256": members["manifest.jsonl"],
        "members_hash": payload_sha256(members),
        "count": count,
        "independent_loader_verified": True,
    }
    (root / "loader_validation.json").write_text(canonical_json(receipt), encoding="utf-8")
    members["loader_validation.json"] = hashlib.sha256(
        (root / "loader_validation.json").read_bytes()
    ).hexdigest()
    metadata["members"] = members
    metadata["count"] = count
    (root / "dataset.json").write_text(canonical_json(metadata), encoding="utf-8")


# -------------------------------------------------------------------- 基线事实


def test_pristine_package_loads(package):
    """对照：未篡改的包必须通过，否则后面的"被拒"没有意义。"""
    rows = load_export(package)
    assert len(rows) == 7
    assert {row["governance"] for row in rows} == {"mock_verified"}

    metadata = json.loads((package / "dataset.json").read_text(encoding="utf-8"))
    assert metadata["count"] == 7
    assert metadata["input_count"] == 8
    assert len(_read_rows(package, "quarantine.jsonl")) == 1
    assert len(_read_rows(package, "reviews.jsonl")) == 7


# ------------------------------------------------------- C8：任何 governance 都不得带 fail


def test_fail_gate_in_mock_export_is_rejected(package):
    """C8：governance=mock_verified 时也查 fail 门（修复前只在 training_candidate 分支查）。"""
    rows = _read_rows(package, "manifest.jsonl")
    gate_name = sorted(rows[0]["gates"])[0]
    rows[0]["gates"][gate_name]["status"] = "fail"
    _write_rows(package, "manifest.jsonl", rows)
    _reseed(package, count=len(rows))

    with pytest.raises(ValueError, match="failed gate cannot be exported"):
        load_export(package)


def test_fail_gate_in_technical_candidate_export_is_rejected(package):
    """C8 第二个 case：换成真实生产 governance 同样拒绝。"""
    rows = _read_rows(package, "manifest.jsonl")
    gate_name = sorted(rows[0]["gates"])[0]
    for row in rows:
        row["governance"] = "technical_candidate_pending_independent_review"
        row["evidence_level"] = "engineering_verified"
        row["layout_ready"] = False
        row["verified_caption"] = None
        row["capability_tags"] = []
        row["gates"][gate_name]["status"] = "fail"
    _write_rows(package, "manifest.jsonl", rows)

    metadata = json.loads((package / "dataset.json").read_text(encoding="utf-8"))
    metadata["governance"] = "technical_candidate_pending_independent_review"
    metadata["evidence_level"] = "engineering_verified"
    (package / "dataset.json").write_text(canonical_json(metadata), encoding="utf-8")
    _reseed(package, count=len(rows))

    with pytest.raises(ValueError, match="failed gate cannot be exported"):
        load_export(package)


# ----------------------------------------------------- C9：导出 + 隔离必须等于检查总数


def test_row_loss_is_rejected(package):
    """C9：删 1 行并同步 count/reviews 仍要被 input_count 抓住。"""
    rows = _read_rows(package, "manifest.jsonl")
    dropped = rows.pop()
    _write_rows(package, "manifest.jsonl", rows)

    reviews = [row for row in _read_rows(package, "reviews.jsonl") if row["id"] != dropped["id"]]
    _write_rows(package, "reviews.jsonl", reviews)
    _reseed(package, count=len(rows))

    with pytest.raises(ValueError, match="do not cover every inspected input"):
        load_export(package)


def test_missing_input_count_is_rejected(package):
    """C9：input_count 是必填项，删掉字段不能变成旁路。"""
    metadata = json.loads((package / "dataset.json").read_text(encoding="utf-8"))
    metadata.pop("input_count")
    (package / "dataset.json").write_text(canonical_json(metadata), encoding="utf-8")
    _reseed(package, count=metadata["count"])

    with pytest.raises(ValueError, match="missing the inspected input count"):
        load_export(package)


def test_quarantine_record_without_reason_is_rejected(package):
    """C9：quarantine 行的 reasons 不能为空。"""
    held = _read_rows(package, "quarantine.jsonl")
    held[0]["reasons"] = []
    _write_rows(package, "quarantine.jsonl", held)
    _reseed(package, count=7)

    with pytest.raises(ValueError, match="quarantine record has no reason"):
        load_export(package)


def test_quarantine_reason_contradicting_its_gate_is_rejected(package):
    """C9：quarantine 说某 gate 不过，但该 gate 实际是 pass —— 自相矛盾。"""
    held = _read_rows(package, "quarantine.jsonl")
    gate_name = next(
        name for name, check in held[0]["gates"].items() if check["status"] == "pass"
    )
    held[0]["reasons"] = [gate_name]
    _write_rows(package, "quarantine.jsonl", held)
    _reseed(package, count=7)

    with pytest.raises(ValueError, match="reasons do not match its own gate records"):
        load_export(package)


def test_quarantine_id_overlapping_export_is_rejected(package):
    """C9：同一 id 既在 manifest 又在 quarantine，说明跨文件身份链坏了。"""
    rows = _read_rows(package, "manifest.jsonl")
    held = _read_rows(package, "quarantine.jsonl")
    held[0]["id"] = rows[0]["id"]
    _write_rows(package, "quarantine.jsonl", held)
    _reseed(package, count=7)

    with pytest.raises(ValueError, match="identities are duplicated or overlap"):
        load_export(package)


# ------------------------------------------------------------ C10：reviews 必须逐 id 对应


def test_reviews_wiped_is_rejected(package):
    """C10：reviews.jsonl 清空后，hash 重算也要被逐行核对拦下。"""
    (package / "reviews.jsonl").write_text("", encoding="utf-8")
    _reseed(package, count=7)

    with pytest.raises(ValueError, match="independent review rows do not match"):
        load_export(package)


def test_reviews_with_foreign_id_is_rejected(package):
    """C10：reviews 里塞一条 manifest 没有的 id 同样拒绝。"""
    reviews = _read_rows(package, "reviews.jsonl")
    reviews[0]["id"] = "img-not-in-manifest"
    _write_rows(package, "reviews.jsonl", reviews)
    _reseed(package, count=7)

    with pytest.raises(ValueError, match="independent review rows do not match"):
        load_export(package)


# ------------------------------------------------------- 反例：既有保证不得被打坏


def test_member_tampering_still_caught_by_hash(package):
    """原有的 members 逐文件 hash 校验不能被新检查架空。"""
    rows = _read_rows(package, "manifest.jsonl")
    rows[0]["split"] = "eval" if rows[0]["split"] != "eval" else "train"
    _write_rows(package, "manifest.jsonl", rows)
    # 故意不重算 members

    with pytest.raises(ValueError, match="layout member is missing or modified"):
        load_export(package)
