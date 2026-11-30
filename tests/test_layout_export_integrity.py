"""回归保护：独立校验器必须拒绝跨文件不一致的 v2 导出包（C8 / C9 / C10 修复）。

背景：`dataset/layout_loader.py` 作为独立便携 v2 加载校验器，负责在导出末尾和
下游加载前核对数据包完整性。此前它只做两件事：members 逐文件 sha256 比对、
manifest 逐行字段校验；`quarantine.jsonl` 与 `reviews.jsonl` 内容从不解析，
`dataset.json` 也没有 `input_count`，因此若导出代码重构出错（如静默丢行、
放出未通过的门、副表写空或脱节），即便写出合法哈希仍会被误判通过。

本文件通过**在真实导出包上注入不一致并重算哈希**来测试校验逻辑本身：
先跑一遍 `data.image_curation` v2 图拿到真实导出包，再构造各类跨文件不一致并重算
`members` / `count` / `loader_validation.json` / `dataset.json`（模拟导出代码带 Bug
但仍产出正确 SHA-256 哈希的情形），验证 `load_export` 能够稳定拦截。

注：本地无签名导出包不构成对抗恶意篡改者的密码学防线；这里的校验用于防止导出端
逻辑回归或缓存/拷贝损坏导致的静默放水。
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat as stat_module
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
    """模块级真跑一次导出包，后续每个用例各自复制一份注入缺陷场景。"""
    return _build_export(tmp_path_factory.mktemp("pristine"))


@pytest.fixture
def package(pristine, tmp_path) -> Path:
    target = tmp_path / "package"
    shutil.copytree(pristine, target)
    _unlock(target)
    return target


def _unlock(root: Path) -> None:
    """移除 fixture 产物的只读位，并确保目录保留 POSIX 执行位以允许遍历和读取。"""
    for base, dirs, files in os.walk(root):
        base_path = Path(base)
        try:
            os.chmod(base_path, base_path.stat().st_mode | stat_module.S_IRWXU)
        except OSError:
            pass
        for name in dirs:
            path = base_path / name
            try:
                os.chmod(path, path.stat().st_mode | stat_module.S_IRWXU)
            except OSError:
                pass
        for name in files:
            path = base_path / name
            try:
                os.chmod(path, path.stat().st_mode | stat_module.S_IWRITE | stat_module.S_IREAD)
            except OSError:
                pass


# ------------------------------------------------------------------ 辅助工具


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
    """重算 members / loader_validation.json / dataset.json，绕过前置哈希检查以测业务校验逻辑。"""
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
    """对照：正常导出的包必须通过，否则后面的拒绝断言没有意义。"""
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


def test_unknown_quality_gate_in_manifest_is_rejected(package):
    """C8 补强：非保护门（质量/技术门）为 unknown 时也不允许导出。"""
    rows = _read_rows(package, "manifest.jsonl")
    rows[0]["gates"]["attributes"]["status"] = "unknown"
    _write_rows(package, "manifest.jsonl", rows)
    _reseed(package, count=len(rows))

    with pytest.raises(ValueError, match="non-protected gate must pass"):
        load_export(package)


def test_missing_gates_in_manifest_is_rejected(package):
    """C8 补强：manifest 行缺少必需门或 gates 被清空时必须拒绝。"""
    rows = _read_rows(package, "manifest.jsonl")
    rows[0]["gates"] = {}
    _write_rows(package, "manifest.jsonl", rows)
    _reseed(package, count=len(rows))

    with pytest.raises(ValueError, match="missing required gate records"):
        load_export(package)


def test_invalid_gate_status_in_manifest_is_rejected(package):
    """C8 补强：manifest 行出现非法门状态时必须拒绝。"""
    rows = _read_rows(package, "manifest.jsonl")
    rows[0]["gates"]["attributes"]["status"] = "skipped"
    _write_rows(package, "manifest.jsonl", rows)
    _reseed(package, count=len(rows))

    with pytest.raises(ValueError, match="invalid gate status"):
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


@pytest.mark.parametrize("bad_count", [True, -1, "8", 8.0])
def test_invalid_input_count_type_is_rejected(package, bad_count):
    """C9 补强：input_count 必须是非负整数（拒绝 bool/负值/字符串/浮点）。"""
    metadata = json.loads((package / "dataset.json").read_text(encoding="utf-8"))
    metadata["input_count"] = bad_count
    (package / "dataset.json").write_text(canonical_json(metadata), encoding="utf-8")
    _reseed(package, count=metadata["count"])

    with pytest.raises(ValueError, match="input_count must be a non-negative integer"):
        load_export(package)


def test_quarantine_record_without_reason_is_rejected(package):
    """C9：quarantine 行的 reasons 不能为空。"""
    held = _read_rows(package, "quarantine.jsonl")
    held[0]["reasons"] = []
    _write_rows(package, "quarantine.jsonl", held)
    _reseed(package, count=7)

    with pytest.raises(ValueError, match="quarantine record has no reason"):
        load_export(package)


def test_quarantine_non_list_reasons_is_rejected(package):
    """C9 补强：reasons 必须是字符串列表，不能写成裸字符串绕过遍历。"""
    held = _read_rows(package, "quarantine.jsonl")
    held[0]["reasons"] = "attributes"
    _write_rows(package, "quarantine.jsonl", held)
    _reseed(package, count=7)

    with pytest.raises(ValueError, match="quarantine record has no reason"):
        load_export(package)


def test_quarantine_unknown_reason_is_rejected(package):
    """C9 补强：非白名单且不在 gates 里的编造 reason 必须拒绝。"""
    held = _read_rows(package, "quarantine.jsonl")
    held[0]["reasons"] = ["made_up_reason"]
    _write_rows(package, "quarantine.jsonl", held)
    _reseed(package, count=7)

    with pytest.raises(ValueError, match="reasons do not match its own gate records"):
        load_export(package)


def test_quarantine_protected_unknown_reason_is_rejected(package):
    """C9 补强：保护门 unknown 不应成为隔离理由。"""
    held = _read_rows(package, "quarantine.jsonl")
    held[0]["gates"]["privacy"]["status"] = "unknown"
    held[0]["reasons"] = ["privacy"]
    _write_rows(package, "quarantine.jsonl", held)
    _reseed(package, count=7)

    with pytest.raises(ValueError, match="reasons do not match its own gate records"):
        load_export(package)


def test_quarantine_broken_portable_reference_is_rejected(package):
    """C9 补强：quarantine 内嵌的便携证据引用也必须通过哈希核对。"""
    held = _read_rows(package, "quarantine.jsonl")
    held[0]["gates"]["privacy"]["evidence"] = [{"path": "evidence/missing.bin", "sha256": "0" * 64}]
    _write_rows(package, "quarantine.jsonl", held)
    _reseed(package, count=7)

    with pytest.raises(ValueError, match="portable evidence reference is missing or changed"):
        load_export(package)


def test_quarantine_empty_gates_with_duplicate_reason_is_rejected(package):
    """C9 补强：即使理由是重复代表，quarantine 也不能缺失必需基础门（gates={}）。"""
    held = _read_rows(package, "quarantine.jsonl")
    held[0]["gates"] = {}
    held[0]["reasons"] = ["duplicate_representative_already_selected"]
    _write_rows(package, "quarantine.jsonl", held)
    _reseed(package, count=7)

    with pytest.raises(ValueError, match="quarantine record is missing gate records"):
        load_export(package)


def test_quarantine_omitting_failed_gate_reason_is_rejected(package):
    """C9 补强：quarantine 的 gates 里存在 fail 门却未列入 reasons 时必须拒绝。"""
    held = _read_rows(package, "quarantine.jsonl")
    held[0]["gates"]["privacy"]["status"] = "fail"
    held[0]["reasons"] = ["duplicate_representative_already_selected"]
    _write_rows(package, "quarantine.jsonl", held)
    _reseed(package, count=7)

    with pytest.raises(ValueError, match="reasons do not match its own gate records"):
        load_export(package)


def test_quarantine_duplicate_reason_with_empty_export_is_rejected(package):
    """C9 补强：manifest 为空时不存在已选代表，quarantine 不能以重复代表为由。"""
    rows = _read_rows(package, "manifest.jsonl")
    held = _read_rows(package, "quarantine.jsonl")
    all_held = list(held)
    for row in rows:
        all_held.append({
            "id": row["id"],
            "source_id": row["source_id"],
            "gates": row["gates"],
            "reasons": ["duplicate_representative_already_selected"],
            "repair_count": row["repair_count"],
        })
    _write_rows(package, "manifest.jsonl", [])
    _write_rows(package, "reviews.jsonl", [])
    _write_rows(package, "quarantine.jsonl", all_held)
    metadata = json.loads((package / "dataset.json").read_text(encoding="utf-8"))
    metadata["outcome"] = "NO_QUALIFIED_OUTPUT"
    (package / "dataset.json").write_text(canonical_json(metadata), encoding="utf-8")
    _reseed(package, count=0)

    with pytest.raises(ValueError, match="reasons do not match its own gate records"):
        load_export(package)


def test_quarantine_unknown_source_id_is_rejected(package):
    """C9 补强：quarantine 的 source_id 必须属于 sources.json。"""
    held = _read_rows(package, "quarantine.jsonl")
    held[0]["source_id"] = "unknown-source"
    _write_rows(package, "quarantine.jsonl", held)
    _reseed(package, count=7)

    with pytest.raises(ValueError, match="quarantine source provenance binding changed"):
        load_export(package)


def test_malformed_unhashable_fields_raise_value_error(package):
    """契约补强：非字符串/不可哈希 id 或 status 应抛 ValueError 而非 TypeError。"""
    held = _read_rows(package, "quarantine.jsonl")
    held[0]["id"] = ["unhashable"]
    _write_rows(package, "quarantine.jsonl", held)
    _reseed(package, count=7)

    with pytest.raises(ValueError, match="quarantine record is missing identity"):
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


def test_reviews_content_mismatch_is_rejected(package):
    """C10 补强：reviews.jsonl 的 id 匹配但 reviews 内容被清空或改写时同样拒绝。"""
    reviews = _read_rows(package, "reviews.jsonl")
    reviews[0]["reviews"] = []
    _write_rows(package, "reviews.jsonl", reviews)
    _reseed(package, count=7)

    with pytest.raises(ValueError, match="independent review rows do not match"):
        load_export(package)


def test_reviews_duplicate_id_with_matching_length_is_rejected(package):
    """C10 补强：reviews.jsonl 行数相同但含重复 id（缺另一条 id）时必须拒绝。"""
    reviews = _read_rows(package, "reviews.jsonl")
    reviews[1] = dict(reviews[0])
    _write_rows(package, "reviews.jsonl", reviews)
    _reseed(package, count=7)

    with pytest.raises(ValueError, match="independent review rows do not match"):
        load_export(package)


def test_reviews_non_list_payload_raises_value_error(package):
    """C10 补强：reviews.jsonl 的 reviews 字段类型错误（如 None）应抛 ValueError。"""
    reviews = _read_rows(package, "reviews.jsonl")
    reviews[0]["reviews"] = None
    _write_rows(package, "reviews.jsonl", reviews)
    _reseed(package, count=7)

    with pytest.raises(ValueError, match="independent review rows do not match"):
        load_export(package)


# ------------------------------------------------------- 反例：既有保证不得被打坏


def test_member_modification_still_caught_by_hash(package):
    """原有的 members 逐文件 hash 校验不能被新检查架空。"""
    rows = _read_rows(package, "manifest.jsonl")
    rows[0]["split"] = "eval" if rows[0]["split"] != "eval" else "train"
    _write_rows(package, "manifest.jsonl", rows)
    # 故意不重算 members

    with pytest.raises(ValueError, match="layout member is missing or modified"):
        load_export(package)
