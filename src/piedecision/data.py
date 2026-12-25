"""Dataset ingestion, MASSIVE adapter, programmatic 240 dev builder, leakage audit, and Parquet shards."""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from piedecision.schema import (
    ChoiceOption,
    ChoiceQuestion,
    DecisionSample,
    NoulQuestion,
    ScoreLevel,
    ScoreQuestion,
    SplitName,
    StatePayload,
    TeacherLabelRow,
)

TEACHER_PARQUET_SCHEMA = pa.schema(
    [
        ("sample_id", pa.string()),
        ("group_id", pa.string()),
        ("split", pa.string()),
        ("schema_id", pa.string()),
        ("kind", pa.string()),
        ("option_ids", pa.list_(pa.string())),
        ("codes_by_option", pa.list_(pa.string())),
        ("logp_vocab", pa.list_(pa.float32())),
        ("valid_mass", pa.float32()),
        ("gold_id", pa.string()),
        ("gold_source", pa.string()),
        ("teacher_run_id", pa.string()),
        ("permutation", pa.int32()),
        ("prompt_hash", pa.string()),
    ]
)


class DataLeakageError(Exception):
    """Raised when split leakage (group_id, sample_id, heldout schema, or duplicate state) is found."""


@dataclass(frozen=True)
class LeakageReport:
    """Detailed split isolation audit report."""

    ok: bool
    sample_id_overlaps: dict[str, list[str]] = field(default_factory=dict)
    group_id_overlaps: dict[str, list[str]] = field(default_factory=dict)
    heldout_schema_leaks: list[str] = field(default_factory=list)
    state_fingerprint_overlaps: dict[str, list[str]] = field(default_factory=dict)


def normalize_state_fingerprint(state: StatePayload) -> str:
    """Compute a whitespace/case-normalized SHA-256 fingerprint of a sample state."""
    raw = json.dumps(state, ensure_ascii=False, sort_keys=True)
    normalized = re.sub(r"\s+", " ", raw.lower()).strip()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def audit_split_leakage(
    samples: Sequence[DecisionSample],
    *,
    heldout_schema_families: set[str] | None = None,
    raise_on_error: bool = False,
) -> LeakageReport:
    """Verify strict isolation across splits for sample_id, group_id, state text, and heldout schemas."""
    sample_splits: dict[str, set[str]] = defaultdict(set)
    group_splits: dict[str, set[str]] = defaultdict(set)
    state_splits: dict[str, set[str]] = defaultdict(set)
    heldout_leaks: set[str] = set()
    heldout = heldout_schema_families or set()

    for s in samples:
        sample_splits[s.sample_id].add(s.split)
        group_splits[s.group_id].add(s.split)
        state_splits[normalize_state_fingerprint(s.state)].add(s.split)
        if s.split == "train_pilot" and s.schema_family in heldout:
            heldout_leaks.add(s.schema_family)

    sample_overlaps = {k: sorted(v) for k, v in sample_splits.items() if len(v) > 1}
    group_overlaps = {k: sorted(v) for k, v in group_splits.items() if len(v) > 1}
    state_overlaps = {k: sorted(v) for k, v in state_splits.items() if len(v) > 1}
    sorted_heldout = sorted(heldout_leaks)

    ok = not (sample_overlaps or group_overlaps or state_overlaps or sorted_heldout)
    report = LeakageReport(
        ok=ok,
        sample_id_overlaps=sample_overlaps,
        group_id_overlaps=group_overlaps,
        heldout_schema_leaks=sorted_heldout,
        state_fingerprint_overlaps=state_overlaps,
    )
    if raise_on_error and not ok:
        reasons: list[str] = []
        if sample_overlaps:
            reasons.append(f"sample_id overlaps across splits: {list(sample_overlaps)[:5]}")
        if group_overlaps:
            reasons.append(f"group_id overlaps across splits: {list(group_overlaps)[:5]}")
        if sorted_heldout:
            reasons.append(f"heldout schema_family leaked into train_pilot: {sorted_heldout}")
        if state_overlaps:
            reasons.append(f"normalized state overlaps across splits ({len(state_overlaps)})")
        raise DataLeakageError("; ".join(reasons))
    return report


def save_dataset_jsonl(samples: Sequence[DecisionSample], path: Path) -> Path:
    """Persist DecisionSample objects deterministically as UTF-8 JSONL."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8", newline="\n") as fh:
        for sample in samples:
            fh.write(sample.model_dump_json() + "\n")
    os.replace(tmp_path, path)
    return path


def load_dataset_jsonl(path: Path) -> list[DecisionSample]:
    """Load and validate DecisionSample objects from UTF-8 JSONL."""
    samples: list[DecisionSample] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                samples.append(DecisionSample.model_validate_json(stripped))
    return samples


def build_manifest(
    samples: Sequence[DecisionSample],
    *,
    dataset_name: str,
    source_notes: str = "",
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Create a deterministic dataset manifest with content SHA-256 and split/language/kind breakdowns."""
    hasher = hashlib.sha256()
    counts_by_split: Counter[str] = Counter()
    counts_by_kind: Counter[str] = Counter()
    counts_by_lang: Counter[str] = Counter()
    groups: set[str] = set()
    families: set[str] = set()

    for s in sorted(samples, key=lambda x: x.sample_id):
        hasher.update(s.model_dump_json().encode("utf-8"))
        hasher.update(b"\n")
        counts_by_split[s.split] += 1
        counts_by_kind[s.question.type] += 1
        counts_by_lang[s.state_lang] += 1
        groups.add(s.group_id)
        families.add(s.schema_family)

    manifest: dict[str, Any] = {
        "dataset_name": dataset_name,
        "source_notes": source_notes,
        "total_samples": len(samples),
        "unique_groups": len(groups),
        "unique_schema_families": len(families),
        "schema_families": sorted(families),
        "counts_by_split": dict(sorted(counts_by_split.items())),
        "counts_by_kind": dict(sorted(counts_by_kind.items())),
        "counts_by_state_lang": dict(sorted(counts_by_lang.items())),
        "content_sha256": hasher.hexdigest(),
    }
    if extra:
        manifest["extra"] = dict(extra)
    return manifest


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def shard_manifest_path(shard_path: Path) -> Path:
    return shard_path.with_suffix(shard_path.suffix + ".manifest.json")


def write_teacher_shard_atomic(
    rows: Sequence[TeacherLabelRow],
    shard_path: Path,
    *,
    config_hash: str,
    metadata: Mapping[str, Any] | None = None,
) -> Path:
    """Atomically write a verified Parquet shard and companion SHA-256 manifest for idempotent resume."""
    if not rows:
        raise ValueError("Cannot write an empty teacher shard")

    seen_keys: set[tuple[str, str, int, str]] = set()
    records: list[dict[str, Any]] = []
    for row in rows:
        key = (row.sample_id, row.teacher_run_id, row.permutation, row.prompt_hash)
        if key in seen_keys:
            raise ValueError(f"Duplicate teacher shard key encountered: {key}")
        seen_keys.add(key)
        records.append(row.model_dump())

    shard_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_parquet = shard_path.with_suffix(shard_path.suffix + ".tmp")
    table = pa.Table.from_pylist(records, schema=TEACHER_PARQUET_SCHEMA)
    pq.write_table(table, tmp_parquet, compression="zstd")

    # Verify readability and row count before atomic rename
    written_meta = pq.read_metadata(tmp_parquet)
    if written_meta.num_rows != len(rows):
        tmp_parquet.unlink(missing_ok=True)
        raise RuntimeError(
            f"Parquet row count mismatch: expected {len(rows)}, wrote {written_meta.num_rows}"
        )

    os.replace(tmp_parquet, shard_path)
    file_sha = _sha256_file(shard_path)

    manifest = {
        "shard_file": shard_path.name,
        "num_rows": len(rows),
        "config_hash": config_hash,
        "parquet_sha256": file_sha,
        "metadata": dict(metadata or {}),
    }
    m_path = shard_manifest_path(shard_path)
    tmp_manifest = m_path.with_suffix(m_path.suffix + ".tmp")
    tmp_manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp_manifest, m_path)
    return shard_path


def is_shard_complete(
    shard_path: Path,
    *,
    expected_count: int,
    expected_config_hash: str,
) -> bool:
    """Return True iff shard Parquet + manifest exist, match config/count, and pass SHA-256 check."""
    m_path = shard_manifest_path(shard_path)
    if not shard_path.is_file() or not m_path.is_file():
        return False
    try:
        manifest = json.loads(m_path.read_text(encoding="utf-8"))
        if manifest.get("config_hash") != expected_config_hash:
            return False
        if int(manifest.get("num_rows", -1)) != expected_count:
            return False
        if _sha256_file(shard_path) != manifest.get("parquet_sha256"):
            return False
        meta = pq.read_metadata(shard_path)
        return meta.num_rows == expected_count
    except Exception:
        return False


def read_teacher_shard(shard_path: Path) -> list[TeacherLabelRow]:
    """Read and validate all TeacherLabelRow entries from a Parquet shard."""
    table = pq.read_table(shard_path)
    return [TeacherLabelRow.model_validate(rec) for rec in table.to_pylist()]


def decode_massive_parquet_table(table: pa.Table) -> list[dict[str, Any]]:
    """Convert a MASSIVE Arrow table to Python dicts, decoding int ClassLabels via HF metadata."""
    intent_names: list[str] | None = None
    scenario_names: list[str] | None = None
    meta = table.schema.metadata or {}
    if b"huggingface" in meta:
        try:
            hf_info = json.loads(meta[b"huggingface"].decode("utf-8"))
            features = hf_info.get("info", {}).get("features", {})
            intent_names = features.get("intent", {}).get("names")
            scenario_names = features.get("scenario", {}).get("names")
        except Exception:
            intent_names = None
            scenario_names = None

    rows: list[dict[str, Any]] = []
    for rec in table.to_pylist():
        item = dict(rec)
        if isinstance(item.get("intent"), int) and intent_names is not None:
            item["intent"] = intent_names[item["intent"]]
        if isinstance(item.get("scenario"), int) and scenario_names is not None:
            item["scenario"] = scenario_names[item["scenario"]]
        rows.append(item)
    return rows


def fetch_massive_records(
    *,
    locales: Sequence[str] = ("vi-VN", "en-US"),
    split: str = "train",
    cache_dir: Path | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Download AmazonScience/massive Parquet from refs/convert/parquet via huggingface_hub (CC-BY-4.0)."""
    from huggingface_hub import hf_hub_download

    result: dict[str, list[dict[str, Any]]] = {}
    for locale in locales:
        filename = f"{locale}/{split}/0000.parquet"
        local_path = hf_hub_download(
            repo_id="AmazonScience/massive",
            repo_type="dataset",
            revision="refs/convert/parquet",
            filename=filename,
            cache_dir=str(cache_dir) if cache_dir else None,
        )
        table = pq.read_table(local_path)
        result[locale] = decode_massive_parquet_table(table)
    return result


def _humanize_massive_intent(intent: str, scenario: str, lang: str) -> str:
    clean_intent = intent.replace("_", " ")
    clean_scenario = scenario.replace("_", " ")
    if lang == "vi":
        return f"Ý định '{clean_intent}' trong ngữ cảnh {clean_scenario}"
    return f"User intent '{clean_intent}' in the {clean_scenario} domain"


def build_massive_choice_samples(
    *,
    vi_records: Sequence[Mapping[str, Any]],
    en_records: Sequence[Mapping[str, Any]],
    split: SplitName,
    count_per_lang: int,
    seed: int = 17,
    k_choices: Sequence[int] = (2, 3, 4, 6, 8),
) -> list[DecisionSample]:
    """Construct bilingual choice samples from MASSIVE aligned by SLURP ID as group_id."""
    vi_by_id = {str(r["id"]): r for r in vi_records}
    en_by_id = {str(r["id"]): r for r in en_records}
    shared_ids = sorted(set(vi_by_id) & set(en_by_id))
    if len(shared_ids) < count_per_lang:
        raise ValueError(
            f"Requested {count_per_lang} aligned MASSIVE pairs, only {len(shared_ids)} available"
        )

    rng = random.Random(seed)
    chosen_ids = list(shared_ids)
    rng.shuffle(chosen_ids)
    selected_ids = chosen_ids[:count_per_lang]

    # Collect intent -> scenario mapping across available records for hard distractors
    intent_to_scenario: dict[str, str] = {}
    scenario_to_intents: dict[str, list[str]] = defaultdict(list)
    for rec in list(vi_records) + list(en_records):
        intent = str(rec["intent"])
        scenario = str(rec.get("scenario", intent.split("_")[0]))
        if intent not in intent_to_scenario:
            intent_to_scenario[intent] = scenario
            scenario_to_intents[scenario].append(intent)
    all_intents = sorted(intent_to_scenario)

    samples: list[DecisionSample] = []
    for idx, slurp_id in enumerate(selected_ids):
        k = int(k_choices[idx % len(k_choices)])
        k = min(k, len(all_intents))
        if k < 2:
            raise ValueError("Need at least 2 distinct intents in MASSIVE records")

        gold_intent = str(vi_by_id[slurp_id]["intent"])
        gold_scenario = intent_to_scenario[gold_intent]

        same_domain = [i for i in scenario_to_intents[gold_scenario] if i != gold_intent]
        other_domain = [i for i in all_intents if i != gold_intent and i not in same_domain]
        rng.shuffle(same_domain)
        rng.shuffle(other_domain)
        distractors = (same_domain + other_domain)[: k - 1]
        option_intents = [gold_intent, *distractors]
        rng.shuffle(option_intents)

        for lang, rec_map, q_text in (
            ("vi", vi_by_id, "Ý định nào mô tả đúng nhất câu lệnh của người dùng?"),
            ("en", en_by_id, "Which intent best describes the user's utterance?"),
        ):
            rec = rec_map[slurp_id]
            options = [
                ChoiceOption(
                    id=intent_name,
                    description=_humanize_massive_intent(
                        intent_name, intent_to_scenario[intent_name], lang
                    ),
                )
                for intent_name in option_intents
            ]
            samples.append(
                DecisionSample(
                    sample_id=f"massive-{split}-{lang}-{slurp_id}",
                    group_id=f"massive-slurp-{slurp_id}",
                    split=split,
                    schema_family=f"massive_intent_{gold_scenario}",
                    schema_id=f"massive-{gold_scenario}-k{k}-{lang}",
                    state_lang=lang,
                    question_lang=lang,
                    option_lang=lang,
                    state={"utterance": str(rec["utt"]), "locale": str(rec.get("locale", lang))},
                    question=ChoiceQuestion(
                        type="choice",
                        instructions=q_text,
                        options=options,
                    ),
                    gold_id=gold_intent,
                    gold_source="massive_gold",
                    metadata={"slurp_id": slurp_id, "scenario": gold_scenario},
                )
            )
    return samples


# --- Deterministic rule-based bilingual generators for Session 1 initial 240-sample dev set ---


def _eval_choice_policy_rule(record: dict[str, Any]) -> str:
    """Rule-based ground truth evaluator completely separate from text verbalization."""
    domain = record["domain"]
    if domain == "finance_dispute":
        if record["unauthorized"]:
            return "fraud"
        if record["duplicate_charge"]:
            return "duplicate"
        if record["wrong_currency"]:
            return "fx_fee"
        return "merchant_cancel"
    if domain == "logistics_triage":
        if record["damaged"]:
            return "damaged"
        if record["missing_days"] >= 5:
            return "lost"
        if record["wrong_address"]:
            return "reroute"
        if record["customs_hold"]:
            return "customs"
        return "delay"
    if domain == "saas_ops":
        if record["api_5xx"]:
            return "outage"
        if record["sso_blocked"]:
            return "auth"
        if record["seat_request"]:
            return "billing_seats"
        if record["webhook_retry"]:
            return "integration"
        if record["data_delete"]:
            return "privacy"
        return "howto"
    raise ValueError(f"Unknown choice domain: {domain}")


def _generate_dev_choice_samples(rng: random.Random, count_per_lang: int = 60) -> list[DecisionSample]:
    """Generate 120 balanced VI/EN choice samples across 3 distinct schema families (K=4, 5, 6)."""
    schemas = {
        "finance_dispute": {
            "family": "dev_finance_dispute",
            "vi_q": "Loại tranh chấp giao dịch thẻ nào đúng với hồ sơ trên?",
            "en_q": "Which card dispute category matches this case record?",
            "vi_opts": [
                ("fraud", "Giao dịch trái phép, chủ thẻ không thực hiện"),
                ("duplicate", "Bị trừ tiền hai lần cho cùng một hóa đơn"),
                ("fx_fee", "Sai tỷ giá hoặc phí ngoại tệ bất thường"),
                ("merchant_cancel", "Đơn đã hủy với người bán nhưng chưa hoàn tiền"),
            ],
            "en_opts": [
                ("fraud", "Unauthorized transaction not made by cardholder"),
                ("duplicate", "Duplicate charge for the same invoice"),
                ("fx_fee", "Incorrect FX conversion rate or foreign currency fee"),
                ("merchant_cancel", "Order canceled with merchant without refund"),
            ],
        },
        "logistics_triage": {
            "family": "dev_logistics_triage",
            "vi_q": "Phân loại sự cố vận chuyển nào cần áp dụng cho vận đơn này?",
            "en_q": "Which logistics exception category applies to this shipment?",
            "vi_opts": [
                ("damaged", "Hàng bị vỡ, móp hoặc hư hỏng khi nhận"),
                ("lost", "Kiện hàng mất dấu từ 5 ngày trở lên"),
                ("reroute", "Cần đổi địa chỉ giao hàng do ghi sai địa chỉ"),
                ("customs", "Kiện hàng đang bị giữ chờ thủ tục hải quan"),
                ("delay", "Chậm tiến độ giao hàng dưới 5 ngày, vẫn có cập nhật"),
            ],
            "en_opts": [
                ("damaged", "Parcel arrived broken, crushed, or physically damaged"),
                ("lost", "No carrier scan for 5 or more days; presumed lost"),
                ("reroute", "Delivery address correction or rerouting required"),
                ("customs", "Shipment held pending customs clearance"),
                ("delay", "Minor transit delay under 5 days with active scans"),
            ],
        },
        "saas_ops": {
            "family": "dev_saas_ops",
            "vi_q": "Chuyển yêu cầu kỹ thuật doanh nghiệp này tới hàng đợi nào?",
            "en_q": "Which enterprise operations queue should receive this ticket?",
            "vi_opts": [
                ("outage", "Sự cố API trả lỗi 5xx ảnh hưởng hệ thống sản xuất"),
                ("auth", "Lỗi đăng nhập SSO, SAML hoặc phân quyền truy cập"),
                ("billing_seats", "Điều chỉnh số lượng tài khoản và hóa đơn gói thuê bao"),
                ("integration", "Lỗi webhook, đồng bộ sự kiện hoặc khóa API tích hợp"),
                ("privacy", "Yêu cầu xóa dữ liệu cá nhân hoặc tuân thủ quyền riêng tư"),
                ("howto", "Câu hỏi hướng dẫn sử dụng cấu hình thông thường"),
            ],
            "en_opts": [
                ("outage", "Production API returning 5xx errors or service outage"),
                ("auth", "SSO, SAML login failure, or RBAC permission lockout"),
                ("billing_seats", "Seat count updates, quota adjustments, or invoicing"),
                ("integration", "Webhook delivery retries, sync failures, or API keys"),
                ("privacy", "Data erasure request or regulatory privacy compliance"),
                ("howto", "General configuration question or documentation inquiry"),
            ],
        },
    }

    domains = ["finance_dispute", "logistics_triage", "saas_ops"]
    samples: list[DecisionSample] = []

    for lang in ("vi", "en"):
        for idx in range(count_per_lang):
            domain = domains[idx % len(domains)]
            case_num = 1000 + idx + (0 if lang == "vi" else 500)
            if domain == "finance_dispute":
                pick = idx % 4
                rec = {
                    "domain": domain,
                    "unauthorized": pick == 0,
                    "duplicate_charge": pick == 1,
                    "wrong_currency": pick == 2,
                }
                gold = _eval_choice_policy_rule(rec)
                vi_texts = {
                    "fraud": f"Giao dịch #{case_num} thanh toán lúc 3h sáng ở nước ngoài khi thẻ vẫn trong ví tôi, tôi không thực hiện.",
                    "duplicate": f"Đơn #{case_num} bị trừ 2 lần số tiền 1.250.000đ cách nhau đúng 1 phút.",
                    "fx_fee": f"Hóa đơn #{case_num} niêm yết 50 USD nhưng sao kê tính tỷ giá lệch 12% và thu phí ngoại tệ lạ.",
                    "merchant_cancel": f"Nhà bán đã hủy đơn #{case_num} từ tuần trước nhưng tiền vẫn chưa hoàn về thẻ.",
                }
                en_texts = {
                    "fraud": f"Transaction #{case_num} occurred at 3 AM overseas while my physical card was with me; I never authorized it.",
                    "duplicate": f"Order #{case_num} posted two identical $84.00 debits one minute apart.",
                    "fx_fee": f"Invoice #{case_num} was billed at an inflated FX rate with an unexpected foreign currency surcharge.",
                    "merchant_cancel": f"The merchant confirmed cancellation of order #{case_num} last week, yet no refund appeared.",
                }
                narrative = vi_texts[gold] if lang == "vi" else en_texts[gold]
            elif domain == "logistics_triage":
                pick = idx % 5
                rec = {
                    "domain": domain,
                    "damaged": pick == 0,
                    "missing_days": 7 if pick == 1 else (2 if pick == 4 else 0),
                    "wrong_address": pick == 2,
                    "customs_hold": pick == 3,
                }
                gold = _eval_choice_policy_rule(rec)
                vi_texts = {
                    "damaged": f"Vận đơn #{case_num} giao tới trong tình trạng thùng bị ướt và màn hình bên trong nứt góc.",
                    "lost": f"Vận đơn #{case_num} không còn bất kỳ lượt quét kho nào suốt 7 ngày qua.",
                    "reroute": f"Tôi ghi nhầm số nhà trên vận đơn #{case_num}, nhờ chuyển sang địa chỉ văn phòng mới.",
                    "customs": f"Vận đơn #{case_num} hiện báo tạm giữ tại cửa khẩu chờ bổ sung tờ khai hải quan.",
                    "delay": f"Vận đơn #{case_num} chậm hơn dự kiến 2 ngày do mưa bão nhưng vừa rời kho Đà Nẵng sáng nay.",
                }
                en_texts = {
                    "damaged": f"Shipment #{case_num} arrived with a crushed carton and shattered glass inside.",
                    "lost": f"Shipment #{case_num} has had zero carrier tracking scans for 7 consecutive days.",
                    "reroute": f"I entered the wrong street number on shipment #{case_num}; please reroute to our office.",
                    "customs": f"Shipment #{case_num} is currently held at border inspection awaiting customs paperwork.",
                    "delay": f"Shipment #{case_num} is running 2 days behind schedule due to weather, last scanned this morning.",
                }
                narrative = vi_texts[gold] if lang == "vi" else en_texts[gold]
            else:
                pick = idx % 6
                rec = {
                    "domain": domain,
                    "api_5xx": pick == 0,
                    "sso_blocked": pick == 1,
                    "seat_request": pick == 2,
                    "webhook_retry": pick == 3,
                    "data_delete": pick == 4,
                }
                gold = _eval_choice_policy_rule(rec)
                vi_texts = {
                    "outage": f"Phiếu #{case_num}: Endpoint /v2/events trên production đang trả HTTP 502 liên tục cho mọi request.",
                    "auth": f"Phiếu #{case_num}: Toàn bộ nhân sự không thể đăng nhập qua Okta SAML sau khi xoay chứng chỉ.",
                    "billing_seats": f"Phiếu #{case_num}: Nhờ tăng thêm 15 ghế thành viên và xuất hóa đơn VAT quý 4.",
                    "integration": f"Phiếu #{case_num}: Webhook thanh toán thất bại liên tục dù endpoint đích vẫn trả 200.",
                    "privacy": f"Phiếu #{case_num}: Khách hàng yêu cầu xóa vĩnh viễn toàn bộ dữ liệu cá nhân theo luật bảo vệ dữ liệu.",
                    "howto": f"Phiếu #{case_num}: Cho mình hỏi cách bật chế độ thông báo qua Slack trong phần cài đặt dự án.",
                }
                en_texts = {
                    "outage": f"Ticket #{case_num}: Production endpoint /v2/events is returning continuous HTTP 502 errors.",
                    "auth": f"Ticket #{case_num}: Employees cannot sign in via Okta SAML after certificate rotation.",
                    "billing_seats": f"Ticket #{case_num}: Please add 15 seats to our plan and issue an updated Q4 invoice.",
                    "integration": f"Ticket #{case_num}: Payment webhook deliveries keep failing retries despite our healthy endpoint.",
                    "privacy": f"Ticket #{case_num}: Customer submitted a formal right-to-erasure request to delete all PII.",
                    "howto": f"Ticket #{case_num}: Where in project settings can I enable weekly digest alerts for Slack?",
                }
                narrative = vi_texts[gold] if lang == "vi" else en_texts[gold]

            spec = schemas[domain]
            opt_pairs = spec["vi_opts"] if lang == "vi" else spec["en_opts"]
            # Vary option subset slightly while preserving gold so K varies across 2..6
            if idx % 7 == 0 and len(opt_pairs) > 3:
                kept = [p for p in opt_pairs if p[0] == gold]
                others = [p for p in opt_pairs if p[0] != gold]
                rng.shuffle(others)
                opt_pairs = kept + others[:2]
                rng.shuffle(opt_pairs)

            samples.append(
                DecisionSample(
                    sample_id=f"dev240-c-{lang}-{idx:03d}",
                    group_id=f"dev240-grp-c-{lang}-{idx:03d}",
                    split="dev",
                    schema_family=str(spec["family"]),
                    schema_id=f"{spec['family']}-{lang}-k{len(opt_pairs)}",
                    state_lang=lang,
                    question_lang=lang,
                    option_lang=lang,
                    state={"case_id": case_num, "summary": narrative},
                    question=ChoiceQuestion(
                        type="choice",
                        instructions=str(spec["vi_q"] if lang == "vi" else spec["en_q"]),
                        options=[ChoiceOption(id=oid, description=desc) for oid, desc in opt_pairs],
                    ),
                    gold_id=gold,
                    gold_source="rule",
                    metadata={"domain": domain},
                )
            )
    return samples


def _eval_noul_rule(kind: str, facts: dict[str, Any]) -> bool:
    """Deterministic boolean ground-truth evaluator separate from verbalization."""
    if kind == "sla_breach":
        return float(facts["elapsed_hours"]) > float(facts["sla_limit_hours"]) and not bool(
            facts["resolved"]
        )
    if kind == "refund_settled":
        return facts["refund_state"] == "settled"
    if kind == "approval_complete":
        return bool(facts["manager_approved"]) and bool(facts["security_approved"])
    if kind == "order_delivered":
        return "delivered" in facts["events"] and "returned_to_sender" not in facts["events"]
    raise ValueError(f"Unknown noul rule kind: {kind}")


def _generate_dev_noul_samples(count_per_lang: int = 40) -> list[DecisionSample]:
    """Generate 80 balanced VI/EN noul samples as counterfactual true/false pairs."""
    if count_per_lang % 2 != 0:
        raise ValueError("count_per_lang for noul must be even to keep true/false balanced")
    rule_kinds = ["sla_breach", "refund_settled", "approval_complete", "order_delivered"]
    samples: list[DecisionSample] = []

    for lang in ("vi", "en"):
        num_pairs = count_per_lang // 2
        for pair_idx in range(num_pairs):
            rk = rule_kinds[pair_idx % len(rule_kinds)]
            ref_id = 2000 + pair_idx + (0 if lang == "vi" else 200)
            gid = f"dev240-grp-n-{lang}-{pair_idx:03d}"

            if rk == "sla_breach":
                true_facts = {"elapsed_hours": 14, "sla_limit_hours": 8, "resolved": False}
                false_facts = {"elapsed_hours": 6, "sla_limit_hours": 8, "resolved": False}
                q_text = (
                    f"Phiếu #{ref_id} hiện đã vi phạm cam kết thời gian xử lý (SLA) chưa?"
                    if lang == "vi"
                    else f"Has ticket #{ref_id} breached its SLA response window?"
                )
            elif rk == "refund_settled":
                true_facts = {"refund_state": "settled", "amount": 320}
                false_facts = {"refund_state": "initiated_not_settled", "amount": 320}
                q_text = (
                    f"Khoản hoàn tiền cho hồ sơ #{ref_id} đã hoàn tất về tài khoản khách chưa?"
                    if lang == "vi"
                    else f"Has the refund for case #{ref_id} been fully settled to the customer?"
                )
            elif rk == "approval_complete":
                true_facts = {"manager_approved": True, "security_approved": True}
                false_facts = {"manager_approved": True, "security_approved": False}
                q_text = (
                    f"Yêu cầu #{ref_id} đã nhận đủ cả phê duyệt quản lý lẫn bảo mật chưa?"
                    if lang == "vi"
                    else f"Has request #{ref_id} received both manager and security approval?"
                )
            else:
                true_facts = {"events": ["created", "packed", "in_transit", "delivered"]}
                false_facts = {"events": ["created", "packed", "in_transit", "returned_to_sender"]}
                q_text = (
                    f"Đơn hàng #{ref_id} đã được giao thành công tới người nhận chưa?"
                    if lang == "vi"
                    else f"Was order #{ref_id} successfully delivered to the recipient?"
                )

            for variant_idx, facts in enumerate((true_facts, false_facts)):
                truth = _eval_noul_rule(rk, facts)
                if lang == "vi":
                    note = f"Bản ghi trạng thái hồ sơ #{ref_id}"
                else:
                    note = f"Structured status log for reference #{ref_id}"
                samples.append(
                    DecisionSample(
                        sample_id=f"dev240-n-{lang}-{pair_idx:02d}-{variant_idx}",
                        group_id=gid,
                        split="dev",
                        schema_family=f"dev_noul_{rk}",
                        schema_id=f"dev-noul-{rk}-{lang}-v1",
                        state_lang=lang,
                        question_lang=lang,
                        option_lang="en",
                        state={"reference_id": ref_id, "summary": note, "facts": facts},
                        question=NoulQuestion(type="noul", instructions=q_text),
                        gold_id="true" if truth else "false",
                        gold_source="rule",
                        metadata={"counterfactual_pair": pair_idx, "rule_kind": rk},
                    )
                )
    return samples


def _eval_score_rule(rubric: str, fields: dict[str, bool]) -> int:
    """Deterministic 0..4 rubric evaluator independent of wording."""
    if rubric == "onboarding_readiness":
        keys = ("domain_verified", "billing_active", "sso_tested", "team_invited")
        return sum(1 for k in keys if fields.get(k, False))
    if rubric == "dispute_evidence":
        keys = ("has_order_id", "has_timestamp", "has_amount", "has_bank_proof")
        return sum(1 for k in keys if fields.get(k, False))
    raise ValueError(f"Unknown score rubric: {rubric}")


def _generate_dev_score_samples(count_per_lang: int = 20) -> list[DecisionSample]:
    """Generate 40 balanced VI/EN 5-level (0..4) score samples covering every level evenly."""
    rubrics = {
        "onboarding_readiness": {
            "vi_q": "Đánh giá mức độ sẵn sàng triển khai (0–4) dựa trên số hạng mục đã hoàn tất.",
            "en_q": "Score deployment readiness (0–4) based on the number of completed milestones.",
            "keys": ("domain_verified", "billing_active", "sso_tested", "team_invited"),
            "vi_levels": [
                ScoreLevel(value=0, description="Chưa hoàn tất hạng mục nào (0/4)"),
                ScoreLevel(value=1, description="Hoàn tất đúng 1 hạng mục trong 4 mục"),
                ScoreLevel(value=2, description="Hoàn tất đúng 2 hạng mục trong 4 mục"),
                ScoreLevel(value=3, description="Hoàn tất đúng 3 hạng mục trong 4 mục"),
                ScoreLevel(value=4, description="Hoàn tất đầy đủ cả 4 hạng mục sẵn sàng vận hành"),
            ],
            "en_levels": [
                ScoreLevel(value=0, description="Zero of four onboarding milestones completed"),
                ScoreLevel(value=1, description="Exactly one of four milestones completed"),
                ScoreLevel(value=2, description="Exactly two of four milestones completed"),
                ScoreLevel(value=3, description="Exactly three of four milestones completed"),
                ScoreLevel(value=4, description="All four onboarding milestones completed"),
            ],
        },
        "dispute_evidence": {
            "vi_q": "Chấm điểm độ đầy đủ chứng từ khiếu nại từ 0 đến 4.",
            "en_q": "Rate the completeness of dispute evidence on the 0–4 scale.",
            "keys": ("has_order_id", "has_timestamp", "has_amount", "has_bank_proof"),
            "vi_levels": [
                ScoreLevel(value=0, description="Không có chứng từ bắt buộc nào (0/4)"),
                ScoreLevel(value=1, description="Có 1 trong 4 thông tin chứng từ"),
                ScoreLevel(value=2, description="Có 2 trong 4 thông tin chứng từ"),
                ScoreLevel(value=3, description="Có 3 trong 4 thông tin chứng từ"),
                ScoreLevel(value=4, description="Có đủ cả 4 chứng từ đối soát"),
            ],
            "en_levels": [
                ScoreLevel(value=0, description="No required evidence items supplied (0/4)"),
                ScoreLevel(value=1, description="One of four evidence items supplied"),
                ScoreLevel(value=2, description="Two of four evidence items supplied"),
                ScoreLevel(value=3, description="Three of four evidence items supplied"),
                ScoreLevel(value=4, description="All four required evidence items supplied"),
            ],
        },
    }
    rubric_names = ["onboarding_readiness", "dispute_evidence"]
    samples: list[DecisionSample] = []

    for lang in ("vi", "en"):
        for idx in range(count_per_lang):
            r_name = rubric_names[idx % len(rubric_names)]
            spec = rubrics[r_name]
            target_level = idx % 5
            keys = spec["keys"]
            # Rotate which keys are True so the model cannot memorize key positions
            offset = idx % len(keys)
            rotated_keys = keys[offset:] + keys[:offset]
            fields = {k: (pos < target_level) for pos, k in enumerate(rotated_keys)}
            gold_int = _eval_score_rule(r_name, fields)
            assert gold_int == target_level

            case_id = 3000 + idx + (0 if lang == "vi" else 100)
            note = (
                f"Bảng kiểm hồ sơ #{case_id}"
                if lang == "vi"
                else f"Checklist snapshot for record #{case_id}"
            )
            levels = spec["vi_levels"] if lang == "vi" else spec["en_levels"]
            samples.append(
                DecisionSample(
                    sample_id=f"dev240-s-{lang}-{idx:03d}",
                    group_id=f"dev240-grp-s-{lang}-{idx:03d}",
                    split="dev",
                    schema_family=f"dev_score_{r_name}",
                    schema_id=f"dev-score-{r_name}-{lang}-v1",
                    state_lang=lang,
                    question_lang=lang,
                    option_lang=lang,
                    state={"record_id": case_id, "title": note, "checklist": fields},
                    question=ScoreQuestion(
                        type="score",
                        instructions=str(spec["vi_q"] if lang == "vi" else spec["en_q"]),
                        levels=list(levels),
                    ),
                    gold_id=str(gold_int),
                    gold_source="rule",
                    metadata={"rubric": r_name},
                )
            )
    return samples


def build_initial_dev_240(
    *,
    seed: int = 17,
    massive_vi: Sequence[Mapping[str, Any]] | None = None,
    massive_en: Sequence[Mapping[str, Any]] | None = None,
) -> list[DecisionSample]:
    """Build Session 1's 240-sample balanced dev split (120 choice / 80 noul / 40 score; 50/50 VI/EN).

    When MASSIVE records are provided, mixes 60 MASSIVE choice samples (30 VI, 30 EN) with
    60 policy/operations choice samples (30 VI, 30 EN) so MASSIVE never represents System One alone.
    """
    rng = random.Random(seed)
    if massive_vi is not None and massive_en is not None:
        choice_samples = build_massive_choice_samples(
            vi_records=massive_vi,
            en_records=massive_en,
            split="dev",
            count_per_lang=30,
            seed=seed,
        ) + _generate_dev_choice_samples(rng, count_per_lang=30)
    else:
        choice_samples = _generate_dev_choice_samples(rng, count_per_lang=60)

    noul_samples = _generate_dev_noul_samples(count_per_lang=40)
    score_samples = _generate_dev_score_samples(count_per_lang=20)
    all_samples = choice_samples + noul_samples + score_samples
    audit_split_leakage(all_samples, raise_on_error=True)
    return all_samples


def chunk_samples(samples: Sequence[DecisionSample], shard_size: int) -> list[list[DecisionSample]]:
    """Split samples into deterministic fixed-size shards for resumable Modal batch jobs."""
    if shard_size <= 0:
        raise ValueError(f"shard_size must be > 0, got {shard_size}")
    return [list(samples[i : i + shard_size]) for i in range(0, len(samples), shard_size)]


def iter_unique_group_ids(samples: Iterable[DecisionSample]) -> list[str]:
    return sorted({s.group_id for s in samples})
