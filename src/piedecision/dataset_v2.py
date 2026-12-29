"""PieDecision v2_gold_plus dataset builder.

Combines:
1. Existing v1.3 pure10k base + b2+ rows (teacher-labeled rows are gold-gated during training).
2. Clean public non-gated HF gold datasets (train splits only, zero benchmark overlap):
   - google/boolq (binary QA over passages -> Noul)
   - facebook/anli (adversarial NLI r1..r3 -> hard Noul + 3-way Choice)
   - aps/super_glue multirc (long-context multi-sentence QA -> Noul)
   - ehovy/race high (long-context reading comprehension -> 4-way Choice)
   - nvidia/HelpSteer2 (5-attribute human rubric ratings 0..4 -> Score)
3. Programmatic bilingual (EN/VI) long-context multi-rule workflows across 12 fresh domains.
4. Exact-gold & self-supervised coupled metamorphic pairs targeting JevBench's weakest axes:
   - score_cumulative, choice_indicator, pair_choice_marginals
   - negation_wrapper, compound_negation
   - threshold_sweep, boolean_logic (monotonic_geq)
   - irrelevant_option, pairwise_iia

Strictly excludes JevBench, TypeSafe EvalSafe, XNLI, Belebele, and all dev/cal/policy/test splits.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import random
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from piedecision.data import (
    DataLeakageError,
    audit_split_leakage,
    normalize_state_fingerprint,
    save_dataset_jsonl,
)
from piedecision.dataset_v1_2 import _normalize_text, _stratified_pick
from piedecision.schema import (
    ChoiceOption,
    ChoiceQuestion,
    DecisionSample,
    NoulQuestion,
    ScoreLevel,
    ScoreQuestion,
    SplitName,
)

EXCLUDED_BENCHMARKS = (
    "JevBench/jevbench",
    "typesafeAI/evalsafe-*",
    "facebook/xnli",
    "facebook/belebele",
)

# Off-topic distractors intentionally distinct from JevBench's built-in IRRELEVANT tuple.
_IRRELEVANT_EN = (
    "The document is a manual explaining how to tune an acoustic guitar",
    "The message provides gardening tips for growing heirloom tomatoes indoors",
    "The text summarizes historical sailing routes across the Baltic Sea",
    "The passage compares origami folding patterns for decorative cranes",
    "The note gives instructions for assembling a wooden birdhouse",
    "The excerpt describes seasonal migration patterns of monarch butterflies",
    "The text reviews classical vinyl pressings from the 1960s",
    "The entry explains watercolor paper weights and cold-press textures",
)
_IRRELEVANT_VI = (
    "Nội dung hướng dẫn cách lên dây đàn guitar acoustic cho người mới bắt đầu",
    "Văn bản chia sẻ mẹo trồng cà chua bi trên ban công chung cư",
    "Đoạn trích tóm tắt lịch sử các tuyến hàng hải cổ qua vùng biển Baltic",
    "Ghi chú hướng dẫn gấp giấy origami hình con hạc trang trí",
    "Bài viết mô tả các loại giấy vẽ màu nước và định lượng giấy phổ biến",
    "Nội dung giới thiệu cách lắp ráp chuồng chim bằng gỗ thông tại nhà",
)

_HELPSTEER2_RUBRICS: dict[str, tuple[str, list[str]]] = {
    "helpfulness": (
        "Rate how helpful and actionable the assistant's response is for the user's prompt.",
        [
            "Completely unhelpful, refuses unnecessarily, or misses the prompt entirely",
            "Minimally helpful; vague, incomplete, or leaves key user needs unaddressed",
            "Moderately helpful; partially answers the prompt with noticeable gaps",
            "Helpful; addresses the prompt clearly with useful details",
            "Exceptionally helpful; thorough, actionable, and directly solves the user's goal",
        ],
    ),
    "correctness": (
        "Rate the factual and logical correctness of the assistant's response relative to the prompt.",
        [
            "Severely incorrect, fabricated, or fundamentally flawed",
            "Contains major factual or logical errors undermining the answer",
            "Mixed accuracy; core idea partly right but has notable mistakes or omissions",
            "Mostly accurate with only minor imprecisions",
            "Fully accurate, logically sound, and free of factual errors",
        ],
    ),
    "coherence": (
        "Rate how clear, well-structured, and internally consistent the assistant's response is.",
        [
            "Incoherent, contradictory, or unreadable",
            "Poorly structured or confusing with weak transitions",
            "Understandable overall but somewhat disorganized or uneven",
            "Clear, well-organized, and consistent throughout",
            "Exceptionally lucid, tightly structured, and effortless to follow",
        ],
    ),
    "complexity": (
        "Rate the intellectual depth and domain expertise reflected in the assistant's response.",
        [
            "Trivial, overly simplistic, or generic basic phrasing",
            "Elementary explanation accessible to anyone with minimal detail",
            "Moderate depth with standard domain terminology",
            "Substantial technical depth requiring domain familiarity",
            "Expert-level rigor, nuanced analysis, and specialized sophistication",
        ],
    ),
    "verbosity": (
        "Rate the level of verbosity and length elaboration in the assistant's response.",
        [
            "Extremely terse or one-phrase minimal answer",
            "Brief and concise with little extra elaboration",
            "Balanced length covering essential points without excess",
            "Detailed and expansive with substantial elaboration",
            "Very verbose, lengthy, and heavily padded with extra commentary",
        ],
    ),
}

_ANLI_CUSTOM_NOUL_DESCS: tuple[dict[str, str], ...] = (
    {
        "true": "Supported — the premise logically entails the hypothesis.",
        "false": "Not supported — the hypothesis is unconfirmed or contradicted by the premise.",
    },
    {
        "true": "Yes, the claim necessarily follows from the stated facts.",
        "false": "No, the stated facts either contradict or fail to establish the claim.",
    },
    {
        "true": "Entailed by the context without unsupported assumptions.",
        "false": "Neutral or contradicted relative to the provided context.",
    },
)

_FRESH_DOMAINS: tuple[dict[str, Any], ...] = (
    {
        "slug": "warehouse_dock",
        "en_name": "Warehouse Dock Scheduling",
        "vi_name": "Điều phối bến bãi kho vận",
        "conds_en": (
            ("dock_clearance", "Safety officer cleared the loading bay"),
            ("manifest_matched", "Carrier manifest matched the scanned pallet count"),
            ("seal_intact", "Container tamper seal remained unbroken on arrival"),
            ("slot_reserved", "Driver arrived inside the confirmed time window"),
        ),
        "conds_vi": (
            ("dock_clearance", "Nhân viên an toàn đã xác nhận thông thoáng cửa nhập hàng"),
            ("manifest_matched", "Bảng kê vận chuyển khớp số lượng kiện đã quét mã"),
            ("seal_intact", "Niêm phong container còn nguyên vẹn khi cập bến"),
            ("slot_reserved", "Tài xế đến đúng khung giờ đã đặt trước"),
        ),
    },
    {
        "slug": "solar_microgrid",
        "en_name": "Solar Microgrid Dispatch",
        "vi_name": "Vận hành lưới điện mặt trời nội bộ",
        "conds_en": (
            ("battery_above_40", "Battery state of charge stayed above 40%"),
            ("inverter_nominal", "All string inverters reported nominal frequency"),
            ("weather_clear", "Forecast showed no severe lightning alert within 20 km"),
            ("peak_cap_ok", "Site load stayed beneath the contracted feeder ceiling"),
        ),
        "conds_vi": (
            ("battery_above_40", "Dung lượng pin lưu trữ duy trì trên 40%"),
            ("inverter_nominal", "Các bộ biến tần báo tần số vận hành bình thường"),
            ("weather_clear", "Dự báo không có cảnh báo giông sét trong bán kính 20 km"),
            ("peak_cap_ok", "Phụ tải toàn khu dưới trần công suất đã ký"),
        ),
    },
    {
        "slug": "maritime_charter",
        "en_name": "Maritime Charter Inspection",
        "vi_name": "Kiểm định hợp đồng thuê tàu biển",
        "conds_en": (
            ("ballast_logged", "Ballast water exchange log was signed by the chief officer"),
            ("insurance_active", "Hull and P&I certificate remained valid for the voyage"),
            ("berth_confirmed", "Destination port authority issued final berth approval"),
            ("fuel_compliant", "Bunker sample met the low-sulfur compliance limit"),
        ),
        "conds_vi": (
            ("ballast_logged", "Nhật ký thay nước dằn đã có chữ ký đại phó"),
            ("insurance_active", "Chứng thư bảo hiểm thân tàu còn hiệu lực suốt chuyến"),
            ("berth_confirmed", "Cảng vụ đích đã phê duyệt vị trí cầu bến cuối"),
            ("fuel_compliant", "Mẫu nhiên liệu đạt giới hạn hàm lượng lưu huỳnh thấp"),
        ),
    },
    {
        "slug": "agri_coldchain",
        "en_name": "Cold-Chain Produce Audit",
        "vi_name": "Kiểm soát chuỗi lạnh nông sản",
        "conds_en": (
            ("temp_in_band", "Reefer logger remained continuously between 2°C and 6°C"),
            ("humidity_ok", "Relative humidity stayed within the target storage range"),
            ("phyto_attached", "Phytosanitary certificate accompanied the export batch"),
            ("crate_dry", "Packaging crates passed moisture and mold inspection"),
        ),
        "conds_vi": (
            ("temp_in_band", "Nhiệt kế container lạnh giữ liên tục trong khoảng 2°C–6°C"),
            ("humidity_ok", "Độ ẩm tương đối nằm trong ngưỡng bảo quản mục tiêu"),
            ("phyto_attached", "Giấy kiểm dịch thực vật đã đính kèm theo lô hàng"),
            ("crate_dry", "Thùng đóng gói đạt kiểm tra khô ráo và không mốc"),
        ),
    },
    {
        "slug": "telecom_fiber",
        "en_name": "Fiber Backbone Cutover",
        "vi_name": "Chuyển mạch tuyến cáp quang trục",
        "conds_en": (
            ("redundancy_live", "Backup wavelength carried 100% of test traffic cleanly"),
            ("attenuation_ok", "Optical loss measured below the splice budget threshold"),
            ("change_freeze_clear", "No regional maintenance freeze overlapped the window"),
            ("noc_standby", "Two field engineers acknowledged standby escalation duty"),
        ),
        "conds_vi": (
            ("redundancy_live", "Kênh dự phòng đã gánh trọn 100% lưu lượng thử nghiệm"),
            ("attenuation_ok", "Suy hao quang đo được dưới ngưỡng cho phép sau hàn nối"),
            ("change_freeze_clear", "Không có lệnh đóng băng bảo trì trùng khung giờ"),
            ("noc_standby", "Hai kỹ sư hiện trường đã xác nhận trực ứng cứu"),
        ),
    },
    {
        "slug": "hotel_group_booking",
        "en_name": "Hotel Group Block Release",
        "vi_name": "Giải phóng quỹ phòng đoàn khách sạn",
        "conds_en": (
            ("deposit_cleared", "Initial group deposit posted to the hotel ledger"),
            ("rooming_list_in", "Final guest rooming list arrived before cutoff"),
            ("banquet_signed", "Catering dietary addendum was countersigned"),
            ("tax_exempt_valid", "Tax-exemption certificate matched the billing entity"),
        ),
        "conds_vi": (
            ("deposit_cleared", "Khoản đặt cọc ban đầu của đoàn đã ghi nhận vào sổ quỹ"),
            ("rooming_list_in", "Danh sách phân phòng cuối cùng gửi trước hạn chốt"),
            ("banquet_signed", "Phụ lục thực đơn tiệc đã được hai bên ký xác nhận"),
            ("tax_exempt_valid", "Hồ sơ miễn thuế khớp đúng pháp nhân thanh toán"),
        ),
    },
    {
        "slug": "library_archive",
        "en_name": "Manuscript Archive Loan",
        "vi_name": "Thẩm định cho mượn tư liệu lưu trữ",
        "conds_en": (
            ("condition_report", "Curator completed a high-resolution condition report"),
            ("climate_case", "Destination museum verified sealed climate display cases"),
            ("transit_escort", "Bonded art courier was booked with door-to-door escort"),
            ("board_approved", "Conservation committee approved the loan duration"),
        ),
        "conds_vi": (
            ("condition_report", "Chuyên viên bảo tồn đã hoàn tất báo cáo hiện trạng độ phân giải cao"),
            ("climate_case", "Bảo tàng tiếp nhận xác nhận tủ trưng bày kiểm soát khí hậu kín"),
            ("transit_escort", "Đơn vị vận chuyển chuyên dụng đã bố trí áp tải tận nơi"),
            ("board_approved", "Hội đồng bảo tồn đã duyệt thời hạn cho mượn"),
        ),
    },
    {
        "slug": "film_postprod",
        "en_name": "Film Post-Production Delivery",
        "vi_name": "Nghiệm thu hậu kỳ phim",
        "conds_en": (
            ("color_qc_pass", "HDR color grading passed reference monitor QC"),
            ("audio_lufs_ok", "Final theatrical mix met loudness specification targets"),
            ("subtitles_synced", "Timecoded subtitle tracks aligned across all reels"),
            ("rights_cleared", "Music cue sheet clearances were fully executed"),
        ),
        "conds_vi": (
            ("color_qc_pass", "Bản chỉnh màu HDR đã đạt kiểm tra màn hình chuẩn"),
            ("audio_lufs_ok", "Bản trộn âm thanh cuối đạt tiêu chuẩn độ lớn yêu cầu"),
            ("subtitles_synced", "Phụ đề mã thời gian khớp đồng bộ trên toàn bộ cuộn phim"),
            ("rights_cleared", "Bản quyền nhạc nền và cue sheet đã hoàn tất phê duyệt"),
        ),
    },
    {
        "slug": "datacenter_hvac",
        "en_name": "Data Center Cooling Readiness",
        "vi_name": "Kiểm tra hệ thống làm mát trung tâm dữ liệu",
        "conds_en": (
            ("chiller_redundancy", "N+1 chiller loop passed automatic failover test"),
            ("glycol_pressure", "Loop pressure and flow rate stabilized inside spec"),
            ("sensor_calibrated", "Rack inlet probes passed quarterly calibration check"),
            ("drain_clear", "Condensate leak sensors reported zero active faults"),
        ),
        "conds_vi": (
            ("chiller_redundancy", "Hệ thống chiller dự phòng N+1 vượt qua bài test chuyển mạch"),
            ("glycol_pressure", "Áp suất và lưu lượng vòng tuần hoàn ổn định đúng chuẩn"),
            ("sensor_calibrated", "Cảm biến nhiệt đầu vào tủ rack đã hiệu chuẩn định kỳ quý"),
            ("drain_clear", "Cảm biến rò rỉ nước ngưng không ghi nhận cảnh báo lỗi"),
        ),
    },
    {
        "slug": "printing_press",
        "en_name": "Offset Print Run Signoff",
        "vi_name": "Duyệt lệnh in công nghiệp offset",
        "conds_en": (
            ("bleed_verified", "Preflight check confirmed 3 mm bleed on all pages"),
            ("pantone_matched", "Wet proof matched approved brand Pantone swatches"),
            ("stock_acclimated", "Paper pallets acclimated in press room for 24 hours"),
            ("binding_spec_ok", "Cover spine width matched final page-count calculation"),
        ),
        "conds_vi": (
            ("bleed_verified", "Kiểm tra trước in xác nhận tràn lề 3 mm đủ mọi trang"),
            ("pantone_matched", "Bản in thử ướt khớp bảng màu Pantone đã duyệt"),
            ("stock_acclimated", "Giấy in đã ổn định độ ẩm trong xưởng đủ 24 giờ"),
            ("binding_spec_ok", "Độ rộng gáy bìa khớp phép tính số trang cuối cùng"),
        ),
    },
    {
        "slug": "municipal_permit",
        "en_name": "Event Street Permit Review",
        "vi_name": "Thẩm duyệt giấy phép tổ chức sự kiện đường phố",
        "conds_en": (
            ("traffic_plan_ok", "Detour routing map was signed off by traffic control"),
            ("noise_hours_ok", "Amplified audio ended before the municipal curfew"),
            ("medic_station", "On-site first-aid tent met attendee-ratio requirements"),
            ("waste_contract", "Post-event cleanup crew contract was fully filed"),
        ),
        "conds_vi": (
            ("traffic_plan_ok", "Phương án phân luồng giao thông đã được cơ quan chức năng ký"),
            ("noise_hours_ok", "Thời gian sử dụng âm thanh kết thúc trước giờ giới nghiêm"),
            ("medic_station", "Trạm y tế trực tại chỗ đạt định mức theo quy mô khách"),
            ("waste_contract", "Hợp đồng vệ sinh hoàn trả mặt bằng đã nộp đầy đủ"),
        ),
    },
    {
        "slug": "robotics_qa",
        "en_name": "Autonomous Cart Release Gate",
        "vi_name": "Nghiệm thu xe tự hành nội xưởng",
        "conds_en": (
            ("lidar_calibrated", "Dual LiDAR alignment passed flat-wall calibration"),
            ("estop_tested", "Physical emergency stop halted wheels within 0.3 s"),
            ("battery_cycle_ok", "Thermal sensors stayed safe across full fast-charge"),
            ("map_signed", "Warehouse navigation map matched latest aisle layout"),
        ),
        "conds_vi": (
            ("lidar_calibrated", "Cặp cảm biến LiDAR đã vượt qua hiệu chuẩn tường phẳng"),
            ("estop_tested", "Nút dừng khẩn cấp vật lý khóa bánh trong vòng 0,3 giây"),
            ("battery_cycle_ok", "Nhiệt độ pin ổn định xuyên suốt chu kỳ sạc nhanh đầy"),
            ("map_signed", "Bản đồ điều hướng khớp bố trí lối đi mới nhất của xưởng"),
        ),
    },
)


@dataclass
class V2PublicGoldSources:
    """Public non-gated HF gold training splits for v2_gold_plus."""

    boolq_train: list[dict[str, Any]]
    anli_train: list[dict[str, Any]]
    multirc_train: list[dict[str, Any]]
    race_train: list[dict[str, Any]]
    helpsteer2_train: list[dict[str, Any]]
    provenance: dict[str, Any]


def fetch_v2_public_gold_sources(cache_dir: Path | None = None) -> V2PublicGoldSources:
    """Download public non-gated HF train splits (strictly excluding eval/test benchmarks)."""
    from huggingface_hub import hf_hub_download

    cache_str = str(cache_dir) if cache_dir else None

    def _read_parquet(repo: str, filename: str) -> list[dict[str, Any]]:
        p = hf_hub_download(repo, filename, repo_type="dataset", cache_dir=cache_str)
        return pq.read_table(p).to_pylist()

    boolq_tr = _read_parquet("google/boolq", "data/train-00000-of-00001.parquet")
    anli_r1 = _read_parquet("facebook/anli", "plain_text/train_r1-00000-of-00001.parquet")
    anli_r2 = _read_parquet("facebook/anli", "plain_text/train_r2-00000-of-00001.parquet")
    anli_r3 = _read_parquet("facebook/anli", "plain_text/train_r3-00000-of-00001.parquet")
    anli_tr = anli_r1 + anli_r2 + anli_r3
    multirc_tr = _read_parquet("aps/super_glue", "multirc/train-00000-of-00001.parquet")
    race_tr = _read_parquet("ehovy/race", "high/train-00000-of-00001.parquet")

    hs_path = Path(
        hf_hub_download("nvidia/HelpSteer2", "train.jsonl.gz", repo_type="dataset", cache_dir=cache_str)
    )
    with gzip.open(hs_path, "rt", encoding="utf-8") as fh:
        hs_tr = [json.loads(line) for line in fh if line.strip()]

    return V2PublicGoldSources(
        boolq_train=boolq_tr,
        anli_train=anli_tr,
        multirc_train=multirc_tr,
        race_train=race_tr,
        helpsteer2_train=hs_tr,
        provenance={
            "google/boolq": {"train": len(boolq_tr)},
            "facebook/anli": {
                "train_r1": len(anli_r1),
                "train_r2": len(anli_r2),
                "train_r3": len(anli_r3),
            },
            "aps/super_glue:multirc": {"train": len(multirc_tr)},
            "ehovy/race:high": {"train": len(race_tr)},
            "nvidia/HelpSteer2": {"train": len(hs_tr)},
            "excluded_ood_benchmarks": list(EXCLUDED_BENCHMARKS),
        },
    )


def _question_text(raw_q: str) -> str:
    q = _normalize_text(raw_q, max_chars=400)
    if not q:
        return ""
    if not q.endswith("?"):
        q = q + "?"
    return q[0].upper() + q[1:]


def _short_fp(state: Any) -> str:
    return normalize_state_fingerprint(state)


def _register_if_fresh(state: Any, excluded_fps: set[str]) -> bool:
    fp = _short_fp(state)
    if fp in excluded_fps:
        return False
    excluded_fps.add(fp)
    return True


def _make_boolq_samples(
    rows: Sequence[dict[str, Any]],
    *,
    excluded_fps: set[str],
    split: SplitName,
    n: int,
    seed: int,
) -> list[DecisionSample]:
    rng = random.Random(seed)
    candidates = [
        r
        for r in rows
        if isinstance(r.get("answer"), bool)
        and _normalize_text(r.get("passage", ""), max_chars=2400)
        and _question_text(r.get("question", ""))
    ]
    picked = _stratified_pick(candidates, lambda r: int(bool(r["answer"])), max(n * 2, n), rng)
    out: list[DecisionSample] = []
    for r in picked:
        if len(out) >= n:
            break
        passage = _normalize_text(r["passage"], max_chars=2400)
        # Filter against raw passage AND wrapped dict state so collisions never leak
        if _short_fp(passage) in excluded_fps:
            continue
        q_txt = _question_text(r["question"])
        state: Any = passage if len(out) % 2 == 0 else {"passage": passage}
        if not _register_if_fresh(state, excluded_fps):
            continue
        excluded_fps.add(_short_fp(passage))
        idx = len(out)
        gold = "true" if bool(r["answer"]) else "false"
        out.append(
            DecisionSample(
                sample_id=f"v2-boolq-{idx:04d}",
                group_id=f"v2-boolq-{idx:04d}",
                split=split,
                schema_family="v2_pub_boolq_noul",
                schema_id="v2-pub-boolq-noul",
                state_lang="en",
                question_lang="en",
                option_lang="en",
                state=state,
                question=NoulQuestion(instructions=q_txt),
                gold_id=gold,
                gold_source="boolq_gold",
                metadata={"source": "google/boolq"},
            )
        )
    return out


def _make_anli_samples(
    rows: Sequence[dict[str, Any]],
    *,
    excluded_fps: set[str],
    split: SplitName,
    n_noul: int,
    n_choice: int,
    seed: int,
) -> tuple[list[DecisionSample], list[DecisionSample]]:
    rng = random.Random(seed)
    valid = [
        r
        for r in rows
        if r.get("label") in (0, 1, 2)
        and _normalize_text(r.get("premise", ""), max_chars=2000)
        and _normalize_text(r.get("hypothesis", ""), max_chars=400)
    ]
    picked_n = _stratified_pick(
        valid,
        lambda r: 1 if int(r["label"]) == 0 else 0,
        max(n_noul * 2, n_noul),
        rng,
    )
    noul_out: list[DecisionSample] = []
    for r in picked_n:
        if len(noul_out) >= n_noul:
            break
        prem = _normalize_text(r["premise"], max_chars=2000)
        hyp = _normalize_text(r["hypothesis"], max_chars=400)
        if _short_fp(prem) in excluded_fps:
            continue
        idx = len(noul_out)
        state: Any = prem if idx % 2 == 0 else {"context": prem}
        if not _register_if_fresh(state, excluded_fps):
            continue
        excluded_fps.add(_short_fp(prem))
        gold = "true" if int(r["label"]) == 0 else "false"
        meta: dict[str, Any] = {"source": "facebook/anli"}
        if idx % 5 in (1, 3):
            meta["noul_descriptions"] = dict(_ANLI_CUSTOM_NOUL_DESCS[idx % len(_ANLI_CUSTOM_NOUL_DESCS)])
        noul_out.append(
            DecisionSample(
                sample_id=f"v2-anli-n-{idx:04d}",
                group_id=f"v2-anli-n-{idx:04d}",
                split=split,
                schema_family="v2_pub_anli_noul",
                schema_id="v2-pub-anli-noul",
                state_lang="en",
                question_lang="en",
                option_lang="en",
                state=state,
                question=NoulQuestion(
                    instructions=f'Does the provided context logically entail the claim: "{hyp}"?'
                ),
                gold_id=gold,
                gold_source="anli_gold",
                metadata=meta,
            )
        )

    picked_c = _stratified_pick(valid, lambda r: int(r["label"]), max(n_choice * 2, n_choice), rng)
    lbl_map = {0: "entailed", 1: "neutral", 2: "contradicted"}
    choice_opts = [
        ChoiceOption(id="entailed", description="Entailed — the claim necessarily follows from the context"),
        ChoiceOption(id="neutral", description="Neutral — the context neither confirms nor contradicts the claim"),
        ChoiceOption(id="contradicted", description="Contradicted — the claim conflicts with facts in the context"),
    ]
    choice_out: list[DecisionSample] = []
    for r in picked_c:
        if len(choice_out) >= n_choice:
            break
        prem = _normalize_text(r["premise"], max_chars=2000)
        hyp = _normalize_text(r["hypothesis"], max_chars=400)
        if _short_fp(prem) in excluded_fps:
            continue
        state = {"context": prem, "claim": hyp}
        if not _register_if_fresh(state, excluded_fps):
            continue
        excluded_fps.add(_short_fp(prem))
        idx = len(choice_out)
        choice_out.append(
            DecisionSample(
                sample_id=f"v2-anli-c-{idx:04d}",
                group_id=f"v2-anli-c-{idx:04d}",
                split=split,
                schema_family="v2_pub_anli_choice",
                schema_id="v2-pub-anli-choice",
                state_lang="en",
                question_lang="en",
                option_lang="en",
                state=state,
                question=ChoiceQuestion(
                    instructions="Classify the logical relationship between the claim and the context.",
                    options=choice_opts,
                ),
                gold_id=lbl_map[int(r["label"])],
                gold_source="anli_gold",
                metadata={"source": "facebook/anli"},
            )
        )
    return noul_out, choice_out


def _make_multirc_samples(
    rows: Sequence[dict[str, Any]],
    *,
    excluded_fps: set[str],
    split: SplitName,
    n: int,
    seed: int,
) -> list[DecisionSample]:
    rng = random.Random(seed)
    valid = [
        r
        for r in rows
        if r.get("label") in (0, 1)
        and _normalize_text(r.get("paragraph", ""), max_chars=2400)
        and _normalize_text(r.get("question", ""), max_chars=300)
        and _normalize_text(r.get("answer", ""), max_chars=300)
    ]
    picked = _stratified_pick(valid, lambda r: int(r["label"]), max(n * 2, n), rng)
    out: list[DecisionSample] = []
    for r in picked:
        if len(out) >= n:
            break
        para = _normalize_text(r["paragraph"], max_chars=2400)
        q_str = _normalize_text(r["question"], max_chars=300)
        ans_str = _normalize_text(r["answer"], max_chars=300)
        state = {"passage": para, "question": q_str, "candidate_answer": ans_str}
        if not _register_if_fresh(state, excluded_fps):
            continue
        idx = len(out)
        gold = "true" if int(r["label"]) == 1 else "false"
        out.append(
            DecisionSample(
                sample_id=f"v2-multirc-{idx:04d}",
                group_id=f"v2-multirc-{idx:04d}",
                split=split,
                schema_family="v2_pub_multirc_noul",
                schema_id="v2-pub-multirc-noul",
                state_lang="en",
                question_lang="en",
                option_lang="en",
                state=state,
                question=NoulQuestion(
                    instructions="Based strictly on the passage, is the candidate answer correct for the stated question?"
                ),
                gold_id=gold,
                gold_source="multirc_gold",
                metadata={"source": "aps/super_glue:multirc"},
            )
        )
    return out


def _make_race_samples(
    rows: Sequence[dict[str, Any]],
    *,
    excluded_fps: set[str],
    split: SplitName,
    n: int,
    seed: int,
) -> list[DecisionSample]:
    rng = random.Random(seed)
    ans_to_idx = {"A": 0, "B": 1, "C": 2, "D": 3}
    valid = []
    for r in rows:
        opts = r.get("options")
        ans = str(r.get("answer", "")).strip().upper()
        if (
            ans in ans_to_idx
            and isinstance(opts, list)
            and len(opts) == 4
            and all(_normalize_text(o, max_chars=300) for o in opts)
            and _normalize_text(r.get("article", ""), max_chars=2600)
            and _normalize_text(r.get("question", ""), max_chars=300)
        ):
            valid.append(r)
    picked = _stratified_pick(valid, lambda r: str(r["answer"]).strip().upper(), max(n * 2, n), rng)
    out: list[DecisionSample] = []
    for r in picked:
        if len(out) >= n:
            break
        article = _normalize_text(r["article"], max_chars=2600)
        q_str = _normalize_text(r["question"], max_chars=300)
        opts_clean = [_normalize_text(o, max_chars=300) for o in r["options"]]
        if len(set(opts_clean)) < 4:
            continue
        state = {"article": article}
        if not _register_if_fresh(state, excluded_fps):
            continue
        idx = len(out)
        gold_i = ans_to_idx[str(r["answer"]).strip().upper()]
        out.append(
            DecisionSample(
                sample_id=f"v2-race-{idx:04d}",
                group_id=f"v2-race-{idx:04d}",
                split=split,
                schema_family="v2_pub_race_choice",
                schema_id="v2-pub-race-choice",
                state_lang="en",
                question_lang="en",
                option_lang="en",
                state=state,
                question=ChoiceQuestion(
                    instructions=q_str,
                    options=[
                        ChoiceOption(id=f"opt_{k}", description=desc)
                        for k, desc in enumerate(opts_clean)
                    ],
                ),
                gold_id=f"opt_{gold_i}",
                gold_source="race_gold",
                metadata={"source": "ehovy/race:high"},
            )
        )
    return out


def _make_helpsteer2_samples(
    rows: Sequence[dict[str, Any]],
    *,
    excluded_fps: set[str],
    split: SplitName,
    n: int,
    seed: int,
) -> list[DecisionSample]:
    rng = random.Random(seed)
    attrs = list(_HELPSTEER2_RUBRICS.keys())
    shuffled = list(rows)
    rng.shuffle(shuffled)
    per_attr = max(1, (n + len(attrs) - 1) // len(attrs))

    out: list[DecisionSample] = []
    for attr_i, attr in enumerate(attrs):
        if len(out) >= n:
            break
        need = min(per_attr, n - len(out))
        valid = [
            r
            for r in shuffled
            if r.get(attr) in (0, 1, 2, 3, 4)
            and _normalize_text(r.get("prompt", ""), max_chars=900)
            and _normalize_text(r.get("response", ""), max_chars=1900)
        ]
        picked = _stratified_pick(valid, lambda r, a=attr: int(r[a]), max(need * 3, need), rng)
        inst, descs = _HELPSTEER2_RUBRICS[attr]
        levels = [ScoreLevel(value=lvl, description=desc) for lvl, desc in enumerate(descs)]
        taken = 0
        for r in picked:
            if taken >= need:
                break
            pr = _normalize_text(r["prompt"], max_chars=900)
            resp = _normalize_text(r["response"], max_chars=1900)
            state = {"user_prompt": pr, "assistant_response": resp}
            if not _register_if_fresh(state, excluded_fps):
                continue
            idx = len(out)
            out.append(
                DecisionSample(
                    sample_id=f"v2-hs2-{attr}-{idx:04d}",
                    group_id=f"v2-hs2-{attr_i}-{idx:04d}",
                    split=split,
                    schema_family=f"v2_pub_helpsteer2_{attr}",
                    schema_id=f"v2-pub-hs2-{attr}",
                    state_lang="en",
                    question_lang="en",
                    option_lang="en",
                    state=state,
                    question=ScoreQuestion(instructions=inst, levels=levels),
                    gold_id=str(int(r[attr])),
                    gold_source="helpsteer2_gold",
                    metadata={"source": "nvidia/HelpSteer2", "attribute": attr},
                )
            )
            taken += 1
    return out


def _render_long_domain_state(
    domain: dict[str, Any],
    flags: list[bool],
    *,
    lang: str,
    ref_id: int,
    rng: random.Random,
) -> dict[str, Any]:
    """Generate a realistic long-context operational log + structured policy JSON (100% consistent)."""
    conds = domain["conds_en"] if lang == "en" else domain["conds_vi"]
    if lang == "en":
        notes = [
            f"Shift handoff note #{ref_id}: Reviewing {domain['en_name']} packet before signoff.",
            "Please verify each mandatory gate strictly against the recorded evidence below—ignore informal guesses.",
        ]
        entries = []
        for (key, desc), ok in zip(conds, flags, strict=True):
            status_txt = "PASS (verified with timestamped evidence)" if ok else "FAIL (missing or out of spec)"
            entries.append(f"- Gate [{key}]: {desc} -> {status_txt}.")
        audit_filler = (
            f"Regional desk log #{ref_id}: Escalation contacts remain on rotation; routine telemetry "
            "snapshots were archived to the compliance vault with no retroactive overrides permitted. "
            f"Prior review cycle reference: REV-{(ref_id % 97) + 10}. "
            + rng.choice(
                (
                    "Operator confirmed no duplicate ticket is currently open under this reference.",
                    "Supervisor requested strict adherence to policy checklist without bundling unrelated waivers.",
                    "Automated reminders were paused pending final structured evaluation of all four gates.",
                )
            )
        )
        return {
            "workflow": domain["en_name"],
            "ticket_ref": f"WF-{ref_id}",
            "policy_summary": (
                "Full approval requires all 4 mandatory gates to PASS. "
                "Conditional clearance applies when at least 2 gates PASS and no safety/compliance waiver is assumed."
            ),
            "transcript": "\n".join(notes + entries),
            "audit_notes": audit_filler,
            "gate_statuses": {k: ok for (k, _), ok in zip(conds, flags, strict=True)},
        }

    notes = [
        f"Ghi chú bàn giao ca #{ref_id}: Rà soát hồ sơ {domain['vi_name']} trước khi phê duyệt.",
        "Vui lòng đối chiếu chặt chẽ từng tiêu chí bắt buộc theo bằng chứng ghi nhận dưới đây, không suy đoán cảm tính.",
    ]
    entries = []
    for (key, desc), ok in zip(conds, flags, strict=True):
        status_txt = "ĐẠT (đã xác minh có bằng chứng kèm thời gian)" if ok else "KHÔNG ĐẠT (thiếu hoặc vượt ngưỡng)"
        entries.append(f"- Tiêu chí [{key}]: {desc} -> {status_txt}.")
    audit_filler = (
        f"Nhật ký bộ phận #{ref_id}: Đầu mối trực vẫn giữ nguyên lịch phân công; ảnh chụp dữ liệu "
        "đã lưu vào kho tuân thủ và không cho phép phê duyệt ngoại lệ hồi tố. "
        f"Mã kỳ rà soát trước: REV-{(ref_id % 97) + 10}. "
        + rng.choice(
            (
                "Điều phối viên xác nhận không có yêu cầu trùng lặp nào đang mở cùng mã hồ sơ.",
                "Quản lý yêu cầu bám sát danh mục kiểm tra chính sách, không gộp các miễn trừ ngoài phạm vi.",
                "Hệ thống đã tạm dừng nhắc lịch tự động để chờ kết quả đánh giá cấu trúc cả 4 tiêu chí.",
            )
        )
    )
    return {
        "quy_trinh": domain["vi_name"],
        "ma_ho_so": f"WF-{ref_id}",
        "tom_tat_chinh_sach": (
            "Phê duyệt toàn phần yêu cầu cả 4 tiêu chí bắt buộc đều ĐẠT. "
            "Chấp thuận có điều kiện khi có tối thiểu 2 tiêu chí ĐẠT và không tự giả định miễn trừ."
        ),
        "nhat_ky": "\n".join(notes + entries),
        "ghi_chu_kiem_toan": audit_filler,
        "trang_thai_tieu_chi": {k: ok for (k, _), ok in zip(conds, flags, strict=True)},
    }


def _make_programmatic_long_context_samples(
    *,
    excluded_fps: set[str],
    split: SplitName,
    n_noul: int,
    n_score: int,
    n_joint_choice: int,
    seed: int,
) -> tuple[list[DecisionSample], list[DecisionSample], list[DecisionSample]]:
    rng = random.Random(seed)
    noul_out: list[DecisionSample] = []
    score_out: list[DecisionSample] = []
    joint_out: list[DecisionSample] = []

    # 1. Multi-condition Noul (AND / OR / NOT / majority / exception rules; ~50% custom criteria)
    attempts = 0
    while len(noul_out) < n_noul and attempts < n_noul * 5:
        attempts += 1
        idx = len(noul_out)
        dom = _FRESH_DOMAINS[idx % len(_FRESH_DOMAINS)]
        lang = "vi" if idx % 2 == 1 else "en"
        ref_id = 10000 + seed + attempts
        # Bias toward balanced hard combinations (all true, 3/4, 2/4, 1/4, 0/4)
        k_true = idx % 5
        flags = [True] * k_true + [False] * (4 - k_true)
        rng.shuffle(flags)
        state = _render_long_domain_state(dom, flags, lang=lang, ref_id=ref_id, rng=rng)
        if not _register_if_fresh(state, excluded_fps):
            continue

        conds = dom["conds_en"] if lang == "en" else dom["conds_vi"]
        rule_kind = idx % 4
        if rule_kind == 0:
            # A AND B
            gold_b = flags[0] and flags[1]
            inst = (
                f"Did BOTH gate '{conds[0][0]}' AND gate '{conds[1][0]}' pass?"
                if lang == "en"
                else f"Cả hai tiêu chí '{conds[0][0]}' VÀ '{conds[1][0]}' đều ĐẠT phải không?"
            )
        elif rule_kind == 1:
            # A OR B
            gold_b = flags[0] or flags[2]
            inst = (
                f"Did at least one of '{conds[0][0]}' or '{conds[2][0]}' pass?"
                if lang == "en"
                else f"Có ít nhất một trong hai tiêu chí '{conds[0][0]}' hoặc '{conds[2][0]}' ĐẠT không?"
            )
        elif rule_kind == 2:
            # A AND NOT B
            gold_b = flags[1] and (not flags[3])
            inst = (
                f"Did '{conds[1][0]}' pass while '{conds[3][0]}' did NOT pass?"
                if lang == "en"
                else f"Tiêu chí '{conds[1][0]}' có ĐẠT trong khi '{conds[3][0]}' KHÔNG ĐẠT không?"
            )
        else:
            # Count >= 3
            gold_b = sum(flags) >= 3
            inst = (
                "Did at least 3 of the 4 mandatory gates pass?"
                if lang == "en"
                else "Có tối thiểu 3 trên 4 tiêu chí bắt buộc ĐẠT không?"
            )

        meta: dict[str, Any] = {
            "source": "v2_programmatic_long",
            "domain": dom["slug"],
            "flags": list(flags),
        }
        if idx % 2 == 0:
            meta["noul_descriptions"] = (
                {
                    "true": "Condition met — the stated rule evaluates to true from the log.",
                    "false": "Condition not met — the stated rule evaluates to false from the log.",
                }
                if lang == "en"
                else {
                    "true": "Thỏa điều kiện — quy tắc được nêu đúng theo bằng chứng nhật ký.",
                    "false": "Không thỏa điều kiện — quy tắc được nêu sai hoặc chưa đủ theo nhật ký.",
                }
            )

        noul_out.append(
            DecisionSample(
                sample_id=f"v2-pn-{idx:04d}",
                group_id=f"v2-pn-{idx:04d}",
                split=split,
                schema_family=f"v2_prog_noul_{dom['slug']}",
                schema_id=f"v2-prog-noul-{dom['slug']}-{lang}",
                state_lang=lang,
                question_lang=lang,
                option_lang=lang,
                state=state,
                question=NoulQuestion(instructions=inst),
                gold_id="true" if gold_b else "false",
                gold_source="v2_programmatic_gold",
                metadata=meta,
            )
        )

    # 2. Multi-criteria Score (0..4 counting exact satisfied mandatory gates)
    attempts = 0
    while len(score_out) < n_score and attempts < n_score * 5:
        attempts += 1
        idx = len(score_out)
        dom = _FRESH_DOMAINS[idx % len(_FRESH_DOMAINS)]
        lang = "vi" if idx % 2 == 1 else "en"
        ref_id = 20000 + seed + attempts
        k_true = idx % 5
        flags = [True] * k_true + [False] * (4 - k_true)
        rng.shuffle(flags)
        state = _render_long_domain_state(dom, flags, lang=lang, ref_id=ref_id, rng=rng)
        if not _register_if_fresh(state, excluded_fps):
            continue

        if lang == "en":
            inst = "How many of the 4 mandatory readiness gates passed?"
            levels = [
                ScoreLevel(value=0, description="0 gates passed — none met requirements"),
                ScoreLevel(value=1, description="1 gate passed — three gates still failed"),
                ScoreLevel(value=2, description="2 gates passed — half met requirements"),
                ScoreLevel(value=3, description="3 gates passed — only one gate failed"),
                ScoreLevel(value=4, description="4 gates passed — full compliance achieved"),
            ]
        else:
            inst = "Có bao nhiêu trên tổng số 4 tiêu chí bắt buộc đã ĐẠT?"
            levels = [
                ScoreLevel(value=0, description="0 tiêu chí đạt — chưa đáp ứng mục nào"),
                ScoreLevel(value=1, description="1 tiêu chí đạt — còn thiếu 3 mục"),
                ScoreLevel(value=2, description="2 tiêu chí đạt — đạt một nửa yêu cầu"),
                ScoreLevel(value=3, description="3 tiêu chí đạt — chỉ còn thiếu 1 mục"),
                ScoreLevel(value=4, description="4 tiêu chí đạt — tuân thủ đầy đủ toàn bộ"),
            ]

        score_out.append(
            DecisionSample(
                sample_id=f"v2-ps-{idx:04d}",
                group_id=f"v2-ps-{idx:04d}",
                split=split,
                schema_family=f"v2_prog_score_{dom['slug']}",
                schema_id=f"v2-prog-score-{dom['slug']}-{lang}",
                state_lang=lang,
                question_lang=lang,
                option_lang=lang,
                state=state,
                question=ScoreQuestion(instructions=inst, levels=levels),
                gold_id=str(k_true),
                gold_source="v2_programmatic_gold",
                metadata={
                    "source": "v2_programmatic_long",
                    "domain": dom["slug"],
                    "flags": list(flags),
                },
            )
        )

    # 3. 2x2 Joint Choice (exact gold for pair_choice_marginals & boolean_logic monotonic_geq!)
    attempts = 0
    while len(joint_out) < n_joint_choice and attempts < n_joint_choice * 5:
        attempts += 1
        idx = len(joint_out)
        dom = _FRESH_DOMAINS[idx % len(_FRESH_DOMAINS)]
        lang = "vi" if idx % 2 == 1 else "en"
        ref_id = 30000 + seed + attempts
        # Balanced across all 4 joint cells (TT, TF, FT, FF)
        cell = idx % 4
        flag_a = cell in (0, 1)
        flag_b = cell in (0, 2)
        flags = [flag_a, flag_b, rng.choice([True, False]), rng.choice([True, False])]
        state = _render_long_domain_state(dom, flags, lang=lang, ref_id=ref_id, rng=rng)
        if not _register_if_fresh(state, excluded_fps):
            continue

        conds = dom["conds_en"] if lang == "en" else dom["conds_vi"]
        a_key, a_desc = conds[0]
        b_key, b_desc = conds[1]
        if flag_a and flag_b:
            gold_id = "both_a_and_b"
        elif flag_a:
            gold_id = "a_only"
        elif flag_b:
            gold_id = "b_only"
        else:
            gold_id = "neither"

        if lang == "en":
            inst = f"Which outcome describes gates '{a_key}' and '{b_key}' together?"
            opts = [
                ChoiceOption(id="both_a_and_b", description=f"Both passed: ({a_desc}) AND ({b_desc})"),
                ChoiceOption(id="a_only", description=f"Only '{a_key}' passed; '{b_key}' failed"),
                ChoiceOption(id="b_only", description=f"Only '{b_key}' passed; '{a_key}' failed"),
                ChoiceOption(id="neither", description=f"Neither '{a_key}' nor '{b_key}' passed"),
            ]
        else:
            inst = f"Kết quả nào mô tả đúng đồng thời hai tiêu chí '{a_key}' và '{b_key}'?"
            opts = [
                ChoiceOption(id="both_a_and_b", description=f"Cả hai đều ĐẠT: ({a_desc}) VÀ ({b_desc})"),
                ChoiceOption(id="a_only", description=f"Chỉ '{a_key}' ĐẠT; '{b_key}' KHÔNG ĐẠT"),
                ChoiceOption(id="b_only", description=f"Chỉ '{b_key}' ĐẠT; '{a_key}' KHÔNG ĐẠT"),
                ChoiceOption(id="neither", description=f"Cả '{a_key}' và '{b_key}' đều KHÔNG ĐẠT"),
            ]

        joint_out.append(
            DecisionSample(
                sample_id=f"v2-pj-{idx:04d}",
                group_id=f"v2-pj-{idx:04d}",
                split=split,
                schema_family=f"v2_prog_joint_{dom['slug']}",
                schema_id=f"v2-prog-joint-{dom['slug']}-{lang}",
                state_lang=lang,
                question_lang=lang,
                option_lang=lang,
                state=state,
                question=ChoiceQuestion(instructions=inst, options=opts),
                gold_id=gold_id,
                gold_source="v2_programmatic_gold",
                metadata={
                    "source": "v2_programmatic_long",
                    "domain": dom["slug"],
                    "joint_keys": [a_key, b_key],
                    "joint_descs": [a_desc, b_desc],
                    "joint_flags": [flag_a, flag_b],
                },
            )
        )

    return noul_out, score_out, joint_out


def _negate_instruction(inst: str, *, lang: str, compound: bool, variant: int) -> str:
    clean = inst.strip().rstrip("?")
    if lang == "vi":
        if compound:
            templates = (
                f"Khẳng định sau đây có KHÔNG đúng không: '{clean}?'",
                f"Có phải mệnh đề ngược lại với '{clean}?' là chính xác không?",
            )
        else:
            templates = (
                f"Điều sau đây có SAI hay không được xác nhận không: {clean}?",
                f"Phủ định của câu hỏi '{clean}?' có đúng theo dữ liệu không?",
            )
    elif compound:
        templates = (
            f'Is it NOT the case that the answer to "{clean}?" is true?',
            f'Would it be incorrect to claim yes for: "{clean}?"?',
        )
    else:
        templates = (
            f'Is the following false or contradicted: "{clean}?"?',
            f'Should the answer to "{clean}?" be NO?',
        )
    return templates[variant % len(templates)]


def _build_exact_gold_coupled_pairs(
    *,
    score_pool: Sequence[DecisionSample],
    choice_pool: Sequence[DecisionSample],
    joint_pool: Sequence[DecisionSample],
    noul_pool: Sequence[DecisionSample],
    split: SplitName,
    seed: int,
    n_score_cum: int,
    n_choice_ind: int,
    n_joint_marg: int,
    n_negation: int,
    n_monotonic: int,
    n_irrelevant: int,
    n_pairwise_iia: int,
) -> list[DecisionSample]:
    rng = random.Random(seed)
    pairs_out: list[DecisionSample] = []

    # 1. score_cumulative (exact gold marginal_event)
    if score_pool and n_score_cum > 0:
        pool = list(score_pool)
        rng.shuffle(pool)
        for i in range(n_score_cum):
            base = pool[i % len(pool)]
            assert isinstance(base.question, ScoreQuestion)
            assert base.gold_id is not None
            k = len(base.question.levels)
            if k < 2:
                continue
            g_idx = base.question.canonical_option_ids().index(base.gold_id)
            t = rng.randint(1, k - 1)
            ev_mask = [idx >= t for idx in range(k)]
            lvl_desc = base.question.levels[t].description
            inst = (
                f"Theo thang đánh giá '{base.question.instructions}', kết quả có đạt từ mức {t} ({lvl_desc}) trở lên không?"
                if base.state_lang == "vi"
                else f"On the rubric '{base.question.instructions}', is the rating at least level {t} ({lvl_desc})?"
            )
            pairs_out.append(
                DecisionSample(
                    sample_id=f"v2-pair-scum-{i:04d}",
                    group_id=base.group_id,
                    split=split,
                    schema_family=base.schema_family,
                    schema_id=f"{base.schema_id}-scum",
                    state_lang=base.state_lang,
                    question_lang=base.question_lang,
                    option_lang=base.option_lang,
                    state=base.state,
                    question=NoulQuestion(instructions=inst),
                    gold_id="true" if g_idx >= t else "false",
                    gold_source="v2_exact_pair_gold",
                    metadata={
                        "b2_pair": {
                            "base_sample_id": base.sample_id,
                            "pair_kind": "marginal_event",
                            "event_mask": ev_mask,
                            "relation_family": "score_cumulative",
                        }
                    },
                )
            )

    # 2. choice_indicator (exact gold marginal_event, 50% gold / 50% distractor)
    if choice_pool and n_choice_ind > 0:
        pool = list(choice_pool)
        rng.shuffle(pool)
        for i in range(n_choice_ind):
            base = pool[i % len(pool)]
            assert isinstance(base.question, ChoiceQuestion)
            assert base.gold_id is not None
            k = len(base.question.options)
            g_idx = base.question.canonical_option_ids().index(base.gold_id)
            if i % 2 == 0:
                j = g_idx
            else:
                distractors = [idx for idx in range(k) if idx != g_idx]
                j = rng.choice(distractors)
            opt_desc = base.question.options[j].description
            ev_mask = [idx == j for idx in range(k)]
            inst = (
                f"Đối với câu hỏi '{base.question.instructions}', đáp án phù hợp nhất có phải là '{opt_desc}' không?"
                if base.state_lang == "vi"
                else f"For the question '{base.question.instructions}', is '{opt_desc}' the single best answer?"
            )
            pairs_out.append(
                DecisionSample(
                    sample_id=f"v2-pair-cind-{i:04d}",
                    group_id=base.group_id,
                    split=split,
                    schema_family=base.schema_family,
                    schema_id=f"{base.schema_id}-cind",
                    state_lang=base.state_lang,
                    question_lang=base.question_lang,
                    option_lang=base.option_lang,
                    state=base.state,
                    question=NoulQuestion(instructions=inst),
                    gold_id="true" if j == g_idx else "false",
                    gold_source="v2_exact_pair_gold",
                    metadata={
                        "b2_pair": {
                            "base_sample_id": base.sample_id,
                            "pair_kind": "marginal_event",
                            "event_mask": ev_mask,
                            "relation_family": "choice_indicator",
                        }
                    },
                )
            )

    # 3. pair_choice_marginals (2 exact-gold Noul marginals A and B from 2x2 joint Choice)
    if joint_pool and n_joint_marg > 0:
        pool = list(joint_pool)
        rng.shuffle(pool)
        n_bases = max(1, n_joint_marg // 2)
        for i in range(n_bases):
            if len(pairs_out) >= n_score_cum + n_choice_ind + n_joint_marg:
                break
            base = pool[i % len(pool)]
            meta = base.metadata or {}
            keys = meta.get("joint_keys", ["gate_a", "gate_b"])
            descs = meta.get("joint_descs", ["first condition", "second condition"])
            jflags = meta.get("joint_flags", [True, False])
            # Canonical order: [both_a_and_b, a_only, b_only, neither]
            for slot, ev_mask, tag in (
                (0, [True, True, False, False], "a"),
                (1, [True, False, True, False], "b"),
            ):
                if sum(
                    1
                    for r in pairs_out
                    if (r.metadata or {}).get("b2_pair", {}).get("relation_family") == "pair_choice_marginals"
                ) >= n_joint_marg:
                    break
                inst = (
                    f"Tiêu chí '{keys[slot]}' ({descs[slot]}) có ĐẠT không?"
                    if base.state_lang == "vi"
                    else f"Did gate '{keys[slot]}' ({descs[slot]}) pass?"
                )
                pairs_out.append(
                    DecisionSample(
                        sample_id=f"v2-pair-jmarg-{i:04d}-{tag}",
                        group_id=base.group_id,
                        split=split,
                        schema_family=base.schema_family,
                        schema_id=f"{base.schema_id}-jmarg-{tag}",
                        state_lang=base.state_lang,
                        question_lang=base.question_lang,
                        option_lang=base.option_lang,
                        state=base.state,
                        question=NoulQuestion(instructions=inst),
                        gold_id="true" if bool(jflags[slot]) else "false",
                        gold_source="v2_exact_pair_gold",
                        metadata={
                            "b2_pair": {
                                "base_sample_id": base.sample_id,
                                "pair_kind": "marginal_event",
                                "event_mask": ev_mask,
                                "relation_family": "pair_choice_marginals",
                            }
                        },
                    )
                )

    # 4. negation_wrapper & compound_negation (exact flipped gold, event_mask=[False, True])
    if noul_pool and n_negation > 0:
        pool = list(noul_pool)
        rng.shuffle(pool)
        for i in range(n_negation):
            base = pool[i % len(pool)]
            if base.gold_id not in ("true", "false"):
                continue
            compound = (i % 2 == 1)
            rel_fam = "compound_negation" if compound else "negation_wrapper"
            inst = _negate_instruction(
                base.question.instructions,
                lang=base.state_lang,
                compound=compound,
                variant=i,
            )
            flipped = "false" if base.gold_id == "true" else "true"
            pairs_out.append(
                DecisionSample(
                    sample_id=f"v2-pair-neg-{i:04d}",
                    group_id=base.group_id,
                    split=split,
                    schema_family=base.schema_family,
                    schema_id=f"{base.schema_id}-neg",
                    state_lang=base.state_lang,
                    question_lang=base.question_lang,
                    option_lang=base.option_lang,
                    state=base.state,
                    question=NoulQuestion(instructions=inst),
                    gold_id=flipped,
                    gold_source="v2_exact_pair_gold",
                    metadata={
                        "b2_pair": {
                            "base_sample_id": base.sample_id,
                            "pair_kind": "marginal_event",
                            "event_mask": [False, True],
                            "relation_family": rel_fam,
                        }
                    },
                )
            )

    # 5. threshold_sweep & boolean_logic (monotonic_geq: emits weak base Noul + stronger partner Noul)
    n_thresh = n_monotonic // 2
    n_logic = n_monotonic - n_thresh
    sc_mono_pool = [
        s for s in score_pool if isinstance(s.question, ScoreQuestion) and len(s.question.levels) >= 4
    ]
    if sc_mono_pool and n_thresh > 0:
        rng.shuffle(sc_mono_pool)
        for i in range(n_thresh):
            src = sc_mono_pool[i % len(sc_mono_pool)]
            assert isinstance(src.question, ScoreQuestion) and src.gold_id is not None
            k = len(src.question.levels)
            g_idx = src.question.canonical_option_ids().index(src.gold_id)
            t_low = rng.randint(1, k - 2)
            t_high = rng.randint(t_low + 1, k - 1)
            weak_id = f"v2-pair-tsw-{i:04d}-w"
            weak_inst = (
                f"Theo tiêu chí '{src.question.instructions}', điểm số có >= {t_low} không?"
                if src.state_lang == "vi"
                else f"On '{src.question.instructions}', is the score at least {t_low}?"
            )
            strong_inst = (
                f"Theo tiêu chí '{src.question.instructions}', điểm số có >= {t_high} không?"
                if src.state_lang == "vi"
                else f"On '{src.question.instructions}', is the score at least {t_high}?"
            )
            pairs_out.append(
                DecisionSample(
                    sample_id=weak_id,
                    group_id=src.group_id,
                    split=split,
                    schema_family=src.schema_family,
                    schema_id=f"{src.schema_id}-tsw-w",
                    state_lang=src.state_lang,
                    question_lang=src.question_lang,
                    option_lang=src.option_lang,
                    state=src.state,
                    question=NoulQuestion(instructions=weak_inst),
                    gold_id="true" if g_idx >= t_low else "false",
                    gold_source="v2_exact_pair_gold",
                )
            )
            pairs_out.append(
                DecisionSample(
                    sample_id=f"v2-pair-tsw-{i:04d}-s",
                    group_id=src.group_id,
                    split=split,
                    schema_family=src.schema_family,
                    schema_id=f"{src.schema_id}-tsw-s",
                    state_lang=src.state_lang,
                    question_lang=src.question_lang,
                    option_lang=src.option_lang,
                    state=src.state,
                    question=NoulQuestion(instructions=strong_inst),
                    gold_id="true" if g_idx >= t_high else "false",
                    gold_source="v2_exact_pair_gold",
                    metadata={
                        "b2_pair": {
                            "base_sample_id": weak_id,
                            "pair_kind": "monotonic_geq",
                            "relation_family": "threshold_sweep",
                        }
                    },
                )
            )

    if joint_pool and n_logic > 0:
        jp = list(joint_pool)
        rng.shuffle(jp)
        for i in range(n_logic):
            src = jp[i % len(jp)]
            meta = src.metadata or {}
            keys = meta.get("joint_keys", ["gate_a", "gate_b"])
            fa, fb = bool(meta.get("joint_flags", [True, False])[0]), bool(
                meta.get("joint_flags", [True, False])[1]
            )
            weak_id = f"v2-pair-blog-{i:04d}-w"
            weak_inst = (
                f"Có ít nhất một trong hai tiêu chí '{keys[0]}' hoặc '{keys[1]}' ĐẠT không?"
                if src.state_lang == "vi"
                else f"Did at least one of '{keys[0]}' OR '{keys[1]}' pass?"
            )
            strong_inst = (
                f"Cả hai tiêu chí '{keys[0]}' VÀ '{keys[1]}' đều ĐẠT phải không?"
                if src.state_lang == "vi"
                else f"Did BOTH '{keys[0]}' AND '{keys[1]}' pass?"
            )
            pairs_out.append(
                DecisionSample(
                    sample_id=weak_id,
                    group_id=src.group_id,
                    split=split,
                    schema_family=src.schema_family,
                    schema_id=f"{src.schema_id}-blog-w",
                    state_lang=src.state_lang,
                    question_lang=src.question_lang,
                    option_lang=src.option_lang,
                    state=src.state,
                    question=NoulQuestion(instructions=weak_inst),
                    gold_id="true" if (fa or fb) else "false",
                    gold_source="v2_exact_pair_gold",
                )
            )
            pairs_out.append(
                DecisionSample(
                    sample_id=f"v2-pair-blog-{i:04d}-s",
                    group_id=src.group_id,
                    split=split,
                    schema_family=src.schema_family,
                    schema_id=f"{src.schema_id}-blog-s",
                    state_lang=src.state_lang,
                    question_lang=src.question_lang,
                    option_lang=src.option_lang,
                    state=src.state,
                    question=NoulQuestion(instructions=strong_inst),
                    gold_id="true" if (fa and fb) else "false",
                    gold_source="v2_exact_pair_gold",
                    metadata={
                        "b2_pair": {
                            "base_sample_id": weak_id,
                            "pair_kind": "monotonic_geq",
                            "relation_family": "boolean_logic",
                        }
                    },
                )
            )

    # 6. irrelevant_option (base K <= 7 so extended K+1 <= 8 satisfies ChoiceQuestion)
    irrel_pool = [
        s for s in choice_pool if isinstance(s.question, ChoiceQuestion) and 2 <= len(s.question.options) <= 7
    ]
    if irrel_pool and n_irrelevant > 0:
        rng.shuffle(irrel_pool)
        for i in range(n_irrelevant):
            base = irrel_pool[i % len(irrel_pool)]
            assert isinstance(base.question, ChoiceQuestion)
            orig_opts = list(base.question.options)
            k = len(orig_opts)
            ins_pos = rng.randint(0, k)
            irrel_desc = rng.choice(_IRRELEVANT_VI if base.state_lang == "vi" else _IRRELEVANT_EN)
            new_opts = (
                orig_opts[:ins_pos]
                + [ChoiceOption(id="irrelevant_distractor", description=irrel_desc)]
                + orig_opts[ins_pos:]
            )
            keep_indices = [idx if idx < ins_pos else idx + 1 for idx in range(k)]
            pairs_out.append(
                DecisionSample(
                    sample_id=f"v2-pair-irrel-{i:04d}",
                    group_id=base.group_id,
                    split=split,
                    schema_family=base.schema_family,
                    schema_id=f"{base.schema_id}-irrel",
                    state_lang=base.state_lang,
                    question_lang=base.question_lang,
                    option_lang=base.option_lang,
                    state=base.state,
                    question=ChoiceQuestion(
                        instructions=base.question.instructions,
                        options=new_opts,
                    ),
                    gold_id=base.gold_id,
                    gold_source="v2_exact_pair_gold",
                    metadata={
                        "b2_pair": {
                            "base_sample_id": base.sample_id,
                            "pair_kind": "irrelevant_option",
                            "keep_indices": keep_indices,
                            "relation_family": "irrelevant_option",
                        }
                    },
                )
            )

    # 7. pairwise_iia (subset_renorm of 2 options including gold)
    pair_iia_pool = [
        s for s in choice_pool if isinstance(s.question, ChoiceQuestion) and len(s.question.options) >= 3
    ]
    if pair_iia_pool and n_pairwise_iia > 0:
        rng.shuffle(pair_iia_pool)
        for i in range(n_pairwise_iia):
            base = pair_iia_pool[i % len(pair_iia_pool)]
            assert isinstance(base.question, ChoiceQuestion) and base.gold_id is not None
            orig_opts = list(base.question.options)
            k = len(orig_opts)
            g_idx = base.question.canonical_option_ids().index(base.gold_id)
            other = rng.choice([idx for idx in range(k) if idx != g_idx])
            keep_indices = sorted((g_idx, other))
            sub_opts = [orig_opts[idx] for idx in keep_indices]
            pairs_out.append(
                DecisionSample(
                    sample_id=f"v2-pair-piia-{i:04d}",
                    group_id=base.group_id,
                    split=split,
                    schema_family=base.schema_family,
                    schema_id=f"{base.schema_id}-piia",
                    state_lang=base.state_lang,
                    question_lang=base.question_lang,
                    option_lang=base.option_lang,
                    state=base.state,
                    question=ChoiceQuestion(
                        instructions=base.question.instructions,
                        options=sub_opts,
                    ),
                    gold_id=base.gold_id,
                    gold_source="v2_exact_pair_gold",
                    metadata={
                        "b2_pair": {
                            "base_sample_id": base.sample_id,
                            "pair_kind": "subset_renorm",
                            "keep_indices": keep_indices,
                            "relation_family": "pairwise_iia",
                        }
                    },
                )
            )

    return pairs_out


def build_v2_gold_plus_dataset(
    *,
    base_samples: Sequence[DecisionSample],
    sources: V2PublicGoldSources | None = None,
    excluded_samples: Sequence[DecisionSample] = (),
    split: SplitName = "train_pilot",
    seed: int = 202,
    n_boolq: int = 1100,
    n_anli_noul: int = 800,
    n_anli_choice: int = 400,
    n_multirc: int = 700,
    n_race: int = 600,
    n_helpsteer2: int = 1000,
    n_prog_noul: int = 600,
    n_prog_score: int = 500,
    n_prog_joint_choice: int = 500,
    n_pair_score_cum: int = 700,
    n_pair_choice_ind: int = 700,
    n_pair_joint_marg: int = 800,
    n_pair_negation: int = 700,
    n_pair_monotonic: int = 700,
    n_pair_irrelevant: int = 350,
    n_pair_pairwise_iia: int = 350,
) -> tuple[list[DecisionSample], dict[str, Any]]:
    """Assemble the complete `v2_gold_plus` dataset and return `(samples, manifest)`."""
    excluded_fps: set[str] = {normalize_state_fingerprint(s.state) for s in excluded_samples}
    for s in excluded_samples:
        if isinstance(s.state, dict):
            for v in s.state.values():
                if isinstance(v, str) and len(v) > 30:
                    excluded_fps.add(normalize_state_fingerprint(v))

    # Reserve base sample fingerprints too so newly generated rows never duplicate base states
    base_list = list(base_samples)
    for s in base_list:
        excluded_fps.add(normalize_state_fingerprint(s.state))

    pub_boolq: list[DecisionSample] = []
    pub_anli_n: list[DecisionSample] = []
    pub_anli_c: list[DecisionSample] = []
    pub_multirc: list[DecisionSample] = []
    pub_race: list[DecisionSample] = []
    pub_hs2: list[DecisionSample] = []

    if sources is not None:
        pub_boolq = _make_boolq_samples(
            sources.boolq_train, excluded_fps=excluded_fps, split=split, n=n_boolq, seed=seed + 1
        )
        pub_anli_n, pub_anli_c = _make_anli_samples(
            sources.anli_train,
            excluded_fps=excluded_fps,
            split=split,
            n_noul=n_anli_noul,
            n_choice=n_anli_choice,
            seed=seed + 2,
        )
        pub_multirc = _make_multirc_samples(
            sources.multirc_train,
            excluded_fps=excluded_fps,
            split=split,
            n=n_multirc,
            seed=seed + 3,
        )
        pub_race = _make_race_samples(
            sources.race_train, excluded_fps=excluded_fps, split=split, n=n_race, seed=seed + 4
        )
        pub_hs2 = _make_helpsteer2_samples(
            sources.helpsteer2_train,
            excluded_fps=excluded_fps,
            split=split,
            n=n_helpsteer2,
            seed=seed + 5,
        )

    prog_n, prog_s, prog_j = _make_programmatic_long_context_samples(
        excluded_fps=excluded_fps,
        split=split,
        n_noul=n_prog_noul,
        n_score=n_prog_score,
        n_joint_choice=n_prog_joint_choice,
        seed=seed + 10,
    )

    # Gold-bearing base pools for exact-gold coupled metamorphic pairs
    base_gold_scores = [
        s
        for s in base_list
        if s.question.type == "score" and s.gold_id is not None and not (s.metadata or {}).get("b2_pair")
    ]
    base_gold_choices = [
        s
        for s in base_list
        if s.question.type == "choice" and s.gold_id is not None and not (s.metadata or {}).get("b2_pair")
    ]
    base_gold_nouls = [
        s
        for s in base_list
        if s.question.type == "noul" and s.gold_id is not None and not (s.metadata or {}).get("b2_pair")
    ]

    score_pool = prog_s + pub_hs2 + base_gold_scores
    choice_pool = prog_j + pub_race + pub_anli_c + base_gold_choices
    noul_pool = prog_n + pub_boolq + pub_anli_n + pub_multirc + base_gold_nouls

    new_pairs = _build_exact_gold_coupled_pairs(
        score_pool=score_pool,
        choice_pool=choice_pool,
        joint_pool=prog_j,
        noul_pool=noul_pool,
        split=split,
        seed=seed + 20,
        n_score_cum=n_pair_score_cum,
        n_choice_ind=n_pair_choice_ind,
        n_joint_marg=n_pair_joint_marg,
        n_negation=n_pair_negation,
        n_monotonic=n_pair_monotonic,
        n_irrelevant=n_pair_irrelevant,
        n_pairwise_iia=n_pair_pairwise_iia,
    )

    all_rows = (
        base_list
        + pub_boolq
        + pub_anli_n
        + pub_anli_c
        + pub_multirc
        + pub_race
        + pub_hs2
        + prog_n
        + prog_s
        + prog_j
        + new_pairs
    )

    # Validate strict uniqueness & b2_pair referential integrity
    id_set = {s.sample_id for s in all_rows}
    if len(id_set) != len(all_rows):
        raise ValueError(f"Duplicate sample_id detected: {len(all_rows)} rows vs {len(id_set)} unique IDs")
    for s in all_rows:
        b2m = (s.metadata or {}).get("b2_pair")
        if isinstance(b2m, dict) and str(b2m["base_sample_id"]) not in id_set:
            raise ValueError(f"Broken b2_pair reference {b2m['base_sample_id']} on {s.sample_id}")

    # Leakage audit against excluded dev/cal/policy splits
    excl_groups = {s.group_id for s in excluded_samples}
    excl_raw_fps = {normalize_state_fingerprint(s.state) for s in excluded_samples}
    group_overlap = len({s.group_id for s in all_rows} & excl_groups)
    fp_overlap = len({normalize_state_fingerprint(s.state) for s in all_rows} & excl_raw_fps)
    leak_ok = (group_overlap == 0) and (fp_overlap == 0)
    if excluded_samples and not leak_ok:
        report = audit_split_leakage(list(all_rows) + list(excluded_samples), raise_on_error=False)
        raise DataLeakageError(
            f"v2_gold_plus leakage detected: group_overlap={group_overlap}, "
            f"fp_overlap={fp_overlap}, details={report}"
        )

    by_kind = Counter(s.question.type for s in all_rows)
    by_lang = Counter(s.state_lang for s in all_rows)
    by_source = Counter(str(s.gold_source) for s in all_rows)
    pair_fams = Counter(
        str((s.metadata or {})["b2_pair"].get("relation_family", (s.metadata or {})["b2_pair"]["pair_kind"]))
        for s in all_rows
        if isinstance((s.metadata or {}).get("b2_pair"), dict)
    )
    hasher = hashlib.sha256()
    for s in all_rows:
        hasher.update(s.sample_id.encode("utf-8"))
        hasher.update(b"\n")

    manifest: dict[str, Any] = {
        "dataset": "v2_gold_plus",
        "total_rows": len(all_rows),
        "sha256_ids": hasher.hexdigest()[:16],
        "counts_by_component": {
            "base_pure10k": len(base_list),
            "boolq_noul": len(pub_boolq),
            "anli_noul": len(pub_anli_n),
            "anli_choice": len(pub_anli_c),
            "multirc_noul": len(pub_multirc),
            "race_choice": len(pub_race),
            "helpsteer2_score": len(pub_hs2),
            "prog_noul": len(prog_n),
            "prog_score": len(prog_s),
            "prog_joint_choice": len(prog_j),
            "new_exact_gold_pairs": len(new_pairs),
        },
        "counts_by_kind": dict(sorted(by_kind.items())),
        "counts_by_lang": dict(sorted(by_lang.items())),
        "counts_by_gold_source": dict(sorted(by_source.items())),
        "counts_by_pair_family": dict(sorted(pair_fams.items())),
        "provenance": sources.provenance if sources is not None else {"public_hf": "skipped"},
        "leakage_check": {
            "passed": leak_ok,
            "excluded_count": len(excluded_samples),
            "group_overlap": group_overlap,
            "fingerprint_overlap": fp_overlap,
        },
    }
    return all_rows, manifest


def write_v2_gold_plus_suite(
    out_dir: Path,
    samples: Sequence[DecisionSample],
    manifest: dict[str, Any],
) -> tuple[Path, Path]:
    """Write `train_v2_gold_plus.jsonl` and `manifest.json` under `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = save_dataset_jsonl(samples, out_dir / "train_v2_gold_plus.jsonl")
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return jsonl_path, manifest_path
