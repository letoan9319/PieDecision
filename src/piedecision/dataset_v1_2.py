"""PieDecision v1.2 extension dataset builder (qualitative prose Score + coupled b2 metamorphic pairs).

Strictly disjoint from all OOD evaluation benchmarks:
- JevBench/jevbench (240 cases)
- typesafeAI/evalsafe-* (all 5 suites)
- facebook/xnli, facebook/belebele
- v1/dev, v1/cal_fit, v1/policy, v1/test_locked
"""

from __future__ import annotations

import json
import random
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from piedecision.data import audit_split_leakage
from piedecision.schema import (
    ChoiceOption,
    ChoiceQuestion,
    DecisionSample,
    NoulQuestion,
    ScoreLevel,
    ScoreQuestion,
    SplitName,
)


@dataclass
class V12ExternalSources:
    """Public non-gated HF corpora for qualitative natural-language Score and rich NLI Choice/Noul."""

    sst5_train: list[dict[str, Any]]
    sst5_val: list[dict[str, Any]]
    stsb_train: list[dict[str, Any]]
    stsb_val: list[dict[str, Any]]
    yelp_train: list[dict[str, Any]]
    mnli_train: list[dict[str, Any]]
    mnli_val: list[dict[str, Any]]
    provenance: dict[str, Any]


def fetch_v1_2_external_sources(cache_dir: Path | None = None) -> V12ExternalSources:
    """Download public non-gated HF splits for v1.2 qualitative prose Score & NLI Choice/Noul."""
    from huggingface_hub import hf_hub_download

    cache_str = str(cache_dir) if cache_dir else None

    def _read_jsonl(repo: str, filename: str) -> list[dict[str, Any]]:
        p = Path(hf_hub_download(repo, filename, repo_type="dataset", cache_dir=cache_str))
        with p.open("r", encoding="utf-8") as fh:
            return [json.loads(line) for line in fh if line.strip()]

    def _read_parquet(repo: str, filename: str, max_rows: int | None = None) -> list[dict[str, Any]]:
        p = hf_hub_download(repo, filename, repo_type="dataset", cache_dir=cache_str)
        tbl = pq.read_table(p)
        if max_rows is not None and tbl.num_rows > max_rows:
            tbl = tbl.slice(0, max_rows)
        return tbl.to_pylist()

    sst5_tr = _read_jsonl("SetFit/sst5", "train.jsonl")
    sst5_va = _read_jsonl("SetFit/sst5", "dev.jsonl")
    stsb_tr = _read_parquet("sentence-transformers/stsb", "data/train-00000-of-00001.parquet")
    stsb_va = _read_parquet("sentence-transformers/stsb", "data/validation-00000-of-00001.parquet")
    yelp_tr = _read_parquet(
        "Yelp/yelp_review_full", "yelp_review_full/train-00000-of-00001.parquet", max_rows=20000
    )
    mnli_tr = _read_parquet(
        "nyu-mll/multi_nli", "data/train-00000-of-00001.parquet", max_rows=20000
    )
    mnli_va = _read_parquet(
        "nyu-mll/multi_nli", "data/validation_matched-00000-of-00001.parquet", max_rows=5000
    )

    return V12ExternalSources(
        sst5_train=sst5_tr,
        sst5_val=sst5_va,
        stsb_train=stsb_tr,
        stsb_val=stsb_va,
        yelp_train=yelp_tr,
        mnli_train=mnli_tr,
        mnli_val=mnli_va,
        provenance={
            "SetFit/sst5": {"train": len(sst5_tr), "val": len(sst5_va)},
            "sentence-transformers/stsb": {"train": len(stsb_tr), "val": len(stsb_va)},
            "Yelp/yelp_review_full": {"train_slice": len(yelp_tr)},
            "nyu-mll/multi_nli": {"train_slice": len(mnli_tr), "val_slice": len(mnli_va)},
            "excluded_ood_benchmarks": [
                "JevBench/jevbench",
                "typesafeAI/evalsafe-*",
                "facebook/xnli",
                "facebook/belebele",
            ],
        },
    )


def _normalize_text(txt: str, max_chars: int = 1200) -> str:
    cleaned = " ".join(str(txt).replace("\\n", "\n").split())
    return cleaned[:max_chars].strip()


def _stratified_pick(
    rows: Sequence[dict[str, Any]],
    key_fn: Any,
    n: int,
    rng: random.Random,
) -> list[dict[str, Any]]:
    buckets: dict[Any, list[dict[str, Any]]] = {}
    for r in rows:
        k = key_fn(r)
        buckets.setdefault(k, []).append(r)
    for k in buckets:
        rng.shuffle(buckets[k])
    keys = sorted(buckets.keys())
    out: list[dict[str, Any]] = []
    idx = 0
    while len(out) < n and any(buckets[k] for k in keys):
        k = keys[idx % len(keys)]
        if buckets[k]:
            out.append(buckets[k].pop())
        idx += 1
    return out


def _make_sst5_samples(
    rows: Sequence[dict[str, Any]],
    *,
    split: SplitName,
    n: int,
    seed: int,
    id_prefix: str,
) -> list[DecisionSample]:
    rng = random.Random(seed)
    picked = _stratified_pick(rows, lambda r: int(r["label"]), n, rng)
    pos_levels = [
        ScoreLevel(value=0, description="Strongly negative tone or harsh criticism"),
        ScoreLevel(value=1, description="Somewhat negative or disappointed tone"),
        ScoreLevel(value=2, description="Neutral, mixed, or ambivalent sentiment"),
        ScoreLevel(value=3, description="Somewhat positive or approving tone"),
        ScoreLevel(value=4, description="Strongly positive or enthusiastic praise"),
    ]
    neg_levels = [
        ScoreLevel(value=0, description="No criticism; strongly enthusiastic and approving"),
        ScoreLevel(value=1, description="Mostly favorable with minor or no complaints"),
        ScoreLevel(value=2, description="Balanced, neutral, or mixed assessment"),
        ScoreLevel(value=3, description="Noticeable dissatisfaction or criticism"),
        ScoreLevel(value=4, description="Severe criticism or strong disapproval"),
    ]
    samples: list[DecisionSample] = []
    for i, r in enumerate(picked):
        text = _normalize_text(r["text"])
        if not text:
            continue
        label = int(r["label"])
        invert = (i % 2 == 1)
        use_str = (i % 2 == 0)
        if invert:
            q = ScoreQuestion(
                instructions="Rate the level of dissatisfaction or negative criticism expressed in this text.",
                levels=neg_levels,
            )
            gold = str(4 - label)
            fam = "v12_sst5_criticism_5"
        else:
            q = ScoreQuestion(
                instructions="Rate the overall positive sentiment intensity expressed in this text.",
                levels=pos_levels,
            )
            gold = str(label)
            fam = "v12_sst5_sentiment_5"
        state: Any = text if use_str else {"review_excerpt": text}
        samples.append(
            DecisionSample(
                sample_id=f"{id_prefix}-sst5-{i:04d}",
                group_id=f"v12-sst5-{id_prefix}-{i:04d}",
                split=split,
                schema_family=fam,
                schema_id=f"{fam}-en",
                state_lang="en",
                question_lang="en",
                option_lang="en",
                state=state,
                question=q,
                gold_id=gold,
                gold_source="sst5_gold",
            )
        )
    return samples


def _make_stsb_samples(
    rows: Sequence[dict[str, Any]],
    *,
    split: SplitName,
    n: int,
    seed: int,
    id_prefix: str,
) -> list[DecisionSample]:
    rng = random.Random(seed)

    def _bin4(r: dict[str, Any]) -> int:
        return min(3, max(0, int(float(r["score"]) * 4.0)))

    picked = _stratified_pick(rows, _bin4, n, rng)
    levels_4 = [
        ScoreLevel(value=0, description="Completely unrelated topics or different events"),
        ScoreLevel(value=1, description="Loosely related topic but different core meaning"),
        ScoreLevel(value=2, description="Mostly equivalent meaning with notable detail differences"),
        ScoreLevel(value=3, description="Essentially equivalent meaning and factual content"),
    ]
    levels_5 = [
        ScoreLevel(value=0, description="Completely different topics with no shared meaning"),
        ScoreLevel(value=1, description="Different meaning with minor topical overlap"),
        ScoreLevel(value=2, description="Partially equivalent; shares key subject but diverges"),
        ScoreLevel(value=3, description="Mostly equivalent with only minor nuance differences"),
        ScoreLevel(value=4, description="Fully equivalent paraphrases with the same meaning"),
    ]
    samples: list[DecisionSample] = []
    for i, r in enumerate(picked):
        s1 = _normalize_text(r["sentence1"], 500)
        s2 = _normalize_text(r["sentence2"], 500)
        if not s1 or not s2:
            continue
        score = float(r["score"])
        use_4 = (i % 2 == 0)
        use_str = (i % 3 != 0)
        state: Any = f"Statement 1: {s1}\nStatement 2: {s2}" if use_str else {
            "statement_1": s1,
            "statement_2": s2,
        }
        if use_4:
            gold = str(min(3, max(0, int(score * 4.0))))
            q = ScoreQuestion(
                instructions="Rate how semantically equivalent Statement 1 and Statement 2 are.",
                levels=levels_4,
            )
            fam = "v12_stsb_equiv_4"
        else:
            gold = str(min(4, max(0, int(score * 5.0))))
            q = ScoreQuestion(
                instructions="Score the degree of meaning overlap between Statement 1 and Statement 2.",
                levels=levels_5,
            )
            fam = "v12_stsb_equiv_5"
        samples.append(
            DecisionSample(
                sample_id=f"{id_prefix}-stsb-{i:04d}",
                group_id=f"v12-stsb-{id_prefix}-{i:04d}",
                split=split,
                schema_family=fam,
                schema_id=f"{fam}-en",
                state_lang="en",
                question_lang="en",
                option_lang="en",
                state=state,
                question=q,
                gold_id=gold,
                gold_source="stsb_gold",
            )
        )
    return samples


def _make_yelp_samples(
    rows: Sequence[dict[str, Any]],
    *,
    split: SplitName,
    n: int,
    seed: int,
    id_prefix: str,
) -> list[DecisionSample]:
    rng = random.Random(seed)
    valid_rows = [r for r in rows if 40 <= len(str(r.get("text", ""))) <= 1600]
    if len(valid_rows) < n:
        valid_rows = list(rows)
    picked = _stratified_pick(valid_rows, lambda r: int(r["label"]), n, rng)

    sat_5 = [
        ScoreLevel(value=0, description="Extremely dissatisfied; terrible experience"),
        ScoreLevel(value=1, description="Dissatisfied; notable problems outweighed positives"),
        ScoreLevel(value=2, description="Mixed or average experience; neither great nor awful"),
        ScoreLevel(value=3, description="Satisfied; good experience with minor caveats"),
        ScoreLevel(value=4, description="Delighted; outstanding experience with strong praise"),
    ]
    risk_4 = [
        ScoreLevel(value=0, description="No dissatisfaction; likely loyal repeat customer"),
        ScoreLevel(value=1, description="Mild friction or mixed feelings; moderate retention"),
        ScoreLevel(value=2, description="Clear dissatisfaction; likely to switch to competitor"),
        ScoreLevel(value=3, description="Severe frustration; definitely lost or warning others away"),
    ]
    samples: list[DecisionSample] = []
    for i, r in enumerate(picked):
        text = _normalize_text(r["text"], 1400)
        if not text:
            continue
        stars = int(r["label"])  # 0..4
        use_risk_4 = (i % 2 == 0)
        use_str = (i % 2 == 0)
        state: Any = text if use_str else {"customer_feedback": text}
        if use_risk_4:
            # Map 0->3 (severe), 1->2 (clear), 2->1 (mild), 3/4->0 (no dissatisfaction)
            gold_int = 3 if stars == 0 else (2 if stars == 1 else (1 if stars == 2 else 0))
            q = ScoreQuestion(
                instructions="How high is the customer's dissatisfaction and risk of not returning?",
                levels=risk_4,
            )
            fam = "v12_yelp_dissatisfaction_4"
            gold = str(gold_int)
        else:
            q = ScoreQuestion(
                instructions="Rate the customer's overall satisfaction with the business.",
                levels=sat_5,
            )
            fam = "v12_yelp_satisfaction_5"
            gold = str(stars)
        samples.append(
            DecisionSample(
                sample_id=f"{id_prefix}-yelp-{i:04d}",
                group_id=f"v12-yelp-{id_prefix}-{i:04d}",
                split=split,
                schema_family=fam,
                schema_id=f"{fam}-en",
                state_lang="en",
                question_lang="en",
                option_lang="en",
                state=state,
                question=q,
                gold_id=gold,
                gold_source="yelp_gold",
            )
        )
    return samples


def _make_mnli_samples(
    rows: Sequence[dict[str, Any]],
    *,
    split: SplitName,
    n: int,
    seed: int,
    id_prefix: str,
) -> list[DecisionSample]:
    rng = random.Random(seed)
    clean_rows = [r for r in rows if int(r["label"]) in (0, 1, 2)]
    picked = _stratified_pick(clean_rows, lambda r: int(r["label"]), n, rng)
    label_id_map = {0: "entails", 1: "neutral", 2: "contradicts"}
    options = [
        ChoiceOption(
            id="entails",
            description="The premise logically confirms and guarantees that the hypothesis is true",
        ),
        ChoiceOption(
            id="neutral",
            description="The premise neither confirms nor contradicts the hypothesis; insufficient evidence",
        ),
        ChoiceOption(
            id="contradicts",
            description="The premise directly conflicts with or disproves the hypothesis",
        ),
    ]
    samples: list[DecisionSample] = []
    for i, r in enumerate(picked):
        prem = _normalize_text(r["premise"], 700)
        hyp = _normalize_text(r["hypothesis"], 350)
        if not prem or not hyp:
            continue
        lbl = int(r["label"])
        use_str = (i % 2 == 0)
        state: Any = f"Context: {prem}\nClaim: {hyp}" if use_str else {
            "premise": prem,
            "claim": hyp,
        }
        make_choice = (i % 2 == 0)
        if make_choice:
            q: Any = ChoiceQuestion(
                instructions="What is the logical relationship between the Context and the Claim?",
                options=options,
            )
            gold = label_id_map[lbl]
            fam = "v12_mnli_relation_choice"
        else:
            q = NoulQuestion(
                instructions=f"Does the Context logically entail the Claim ('{hyp}')?",
            )
            gold = "true" if lbl == 0 else "false"
            fam = "v12_mnli_entail_noul"
        samples.append(
            DecisionSample(
                sample_id=f"{id_prefix}-mnli-{i:04d}",
                group_id=f"v12-mnli-{id_prefix}-{i:04d}",
                split=split,
                schema_family=fam,
                schema_id=f"{fam}-en",
                state_lang="en",
                question_lang="en",
                option_lang="en",
                state=state,
                question=q,
                gold_id=gold,
                gold_source="mnli_gold",
            )
        )
    return samples


# --- 10 Disjoint Bilingual Qualitative Narrative Prose Score Domains (pure Qwen3.8 KD on train) ---

_PROSE_SCORE_SPECS: list[dict[str, Any]] = [
    {
        "family": "v12_prose_code_review_risk",
        "en_inst": "Rate the production deployment risk of this pull request based on the review note.",
        "vi_inst": "Đánh giá mức rủi ro triển khai production của pull request này dựa trên ghi chú review.",
        "en_levels": [
            "Negligible risk; safe documentation or isolated refactor with full tests",
            "Low risk; minor logic change covered by unit tests and easy rollback",
            "Moderate risk; touches core request path with partial test coverage",
            "High risk; unverified schema or concurrency change without rollback plan",
        ],
        "vi_levels": [
            "Rủi ro không đáng kể; chỉ chỉnh tài liệu hoặc refactor nhỏ có đủ test",
            "Rủi ro thấp; thay đổi logic nhỏ, có unit test và rollback dễ dàng",
            "Rủi ro trung bình; chạm luồng xử lý lõi nhưng mới phủ test một phần",
            "Rủi ro cao; thay đổi schema hoặc đồng bộ hóa chưa kiểm thử và thiếu kế hoạch rollback",
        ],
        "en_texts": [
            "PR #{id} updates README typos and adds docstring examples for the CSV helper. All 112 unit tests pass and no runtime code paths were touched.",
            "PR #{id} adjusts pagination defaults in the search endpoint from 20 to 25 items. New boundary unit tests were added, and feature flag `search_page_v2` can revert it immediately.",
            "PR #{id} rewrites the checkout retry middleware to pool HTTP connections. Happy-path integration tests pass, but timeout behavior under upstream 503 bursts has not been load-tested yet.",
            "PR #{id} alters the live billing ledger primary key and removes the idempotency lock without a dual-write migration or rollback script. CI integration tests were skipped due to flaky fixtures.",
        ],
        "vi_texts": [
            "PR #{id} chỉ sửa lỗi chính tả trong README và bổ sung ví dụ docstring cho hàm đọc CSV. Toàn bộ 112 unit test đều xanh và không đụng mã chạy thực tế.",
            "PR #{id} chỉnh số phần tử mặc định của API tìm kiếm từ 20 lên 25. Đã thêm unit test biên và có feature flag `search_page_v2` để tắt ngay lập tức nếu cần.",
            "PR #{id} viết lại middleware retry thanh toán để tái sử dụng kết nối HTTP. Test luồng chính đạt nhưng chưa kiểm tải tình huống upstream trả 503 hàng loạt.",
            "PR #{id} đổi khóa chính bảng sổ cái thanh toán trực tiếp và gỡ khóa idempotency mà không có dual-write hay script rollback. Bộ test tích hợp bị bỏ qua trên CI.",
        ],
    },
    {
        "family": "v12_prose_hr_interview_fit",
        "en_inst": "Score the candidate's overall readiness for the senior backend role from the interview summary.",
        "vi_inst": "Chấm mức độ sẵn sàng của ứng viên cho vị trí Senior Backend theo tóm tắt phỏng vấn.",
        "en_levels": [
            "Not ready; major gaps in fundamentals and unable to complete core tasks",
            "Developing; solid basics but needs substantial guidance on system design",
            "Strong fit; meets all role expectations independently with clear ownership",
        ],
        "vi_levels": [
            "Chưa đạt; thiếu hụt kiến thức nền tảng và không hoàn thành bài tập cốt lõi",
            "Đang phát triển; nắm cơ bản tốt nhưng còn cần nhiều hướng dẫn về thiết kế hệ thống",
            "Phù hợp rõ rệt; đáp ứng độc lập toàn bộ yêu cầu vị trí và làm chủ tốt",
        ],
        "en_texts": [
            "Candidate #{id} struggled to explain HTTP status codes or write a working SQL join during the live session. Even with hints, the coding exercise remained incomplete after 45 minutes.",
            "Candidate #{id} solved the data-structure problem cleanly and communicated well, though their distributed cache design missed cache-stampede mitigation and required interviewer prompting.",
            "Candidate #{id} delivered clean, well-tested code ahead of time, proactively analyzed failure modes in the queue design, and shared concrete postmortems from systems they led in production.",
        ],
        "vi_texts": [
            "Ứng viên #{id} lúng túng khi giải thích mã trạng thái HTTP và không viết được câu truy vấn SQL join chạy đúng. Dù được gợi ý nhiều lần, bài code vẫn bỏ dở sau 45 phút.",
            "Ứng viên #{id} giải gọn bài cấu trúc dữ liệu và giao tiếp mạch lạc, nhưng phần thiết kế cache phân tán còn bỏ sót cơ chế chống cache stampede và cần người phỏng vấn gợi mở.",
            "Ứng viên #{id} hoàn thành code sạch kèm test trước giờ, chủ động phân tích lỗi tiềm ẩn trong thiết kế hàng đợi và chia sẻ kinh nghiệm xử lý sự cố thực tế từng trực tiếp dẫn dắt.",
        ],
    },
    {
        "family": "v12_prose_medical_triage",
        "en_inst": "Rate the outpatient urgency level described in this nurse intake note.",
        "vi_inst": "Đánh giá mức độ khẩn cấp khám ngoại trú trong ghi chú tiếp nhận y tá sau.",
        "en_levels": [
            "Routine; mild self-limiting symptom suitable for standard scheduled visit",
            "Soon; uncomfortable persistent symptom needing appointment within 48 hours",
            "Urgent; escalating symptoms requiring same-day clinical evaluation",
            "Emergent; red-flag warning signs requiring immediate emergency department care",
        ],
        "vi_levels": [
            "Thường quy; triệu chứng nhẹ tự giới hạn, phù hợp lịch khám định kỳ",
            "Sớm; triệu chứng khó chịu kéo dài, cần khám trong vòng 48 giờ",
            "Khẩn trong ngày; triệu chứng tăng nặng cần bác sĩ đánh giá ngay hôm nay",
            "Cấp cứu; có dấu hiệu báo động đỏ, cần chuyển phòng cấp cứu ngay lập tức",
        ],
        "en_texts": [
            "Intake #{id}: Adult caller reports two days of mild seasonal sneezing and clear nasal congestion. Afebrile, normal breathing, requesting routine allergy refill next week.",
            "Intake #{id}: Patient notes localized right earache for three days with low-grade fever of 37.8C, eating and drinking normally, no dizziness or neck stiffness.",
            "Intake #{id}: Patient with asthma reports worsening wheezing since morning and needed rescue inhaler three times in four hours, still speaking in full sentences.",
            "Intake #{id}: 62-year-old reports sudden crushing substernal chest pain radiating to the left arm with profuse sweating and shortness of breath starting 15 minutes ago.",
        ],
        "vi_texts": [
            "Tiếp nhận #{id}: Bệnh nhân trưởng thành hắt hơi nhẹ theo mùa và nghẹt mũi dịch trong 2 ngày. Không sốt, thở bình thường, xin hẹn khám cấp thuốc dị ứng tuần sau.",
            "Tiếp nhận #{id}: Bệnh nhân đau tai phải khu trú 3 ngày kèm sốt nhẹ 37.8°C, ăn uống bình thường, không chóng mặt hay cứng cổ.",
            "Tiếp nhận #{id}: Bệnh nhân tiền sử hen phế quản khò khè tăng dần từ sáng, đã phải xịt thuốc cắt cơn 3 lần trong 4 giờ nhưng vẫn nói được cả câu.",
            "Tiếp nhận #{id}: Bệnh nhân 62 tuổi đột ngột đau thắt ngực dữ dội sau xương ức lan tay trái kèm vã mồ hôi lạnh và khó thở từ 15 phút trước.",
        ],
    },
    {
        "family": "v12_prose_food_hygiene_audit",
        "en_inst": "Score the kitchen food-safety compliance level from this health inspection note (0=critical violations, 4=exemplary).",
        "vi_inst": "Chấm mức độ tuân thủ an toàn thực phẩm của bếp ăn theo biên bản kiểm tra (0=vi phạm nghiêm trọng, 4=xuất sắc).",
        "en_levels": [
            "Critical failure; active contamination hazards requiring immediate closure",
            "Poor; multiple repeat temperature or sanitation infractions",
            "Fair; acceptable baseline with several minor housekeeping corrections needed",
            "Good; clean facility meeting all core safety standards with one trivial note",
            "Exemplary; spotless kitchen, verified temperature logs, and zero violations",
        ],
        "vi_levels": [
            "Vi phạm nghiêm trọng; nguy cơ nhiễm bẩn trực tiếp cần đình chỉ ngay",
            "Kém; tái phạm nhiều lỗi nhiệt độ bảo quản và vệ sinh",
            "Trung bình; đạt mức tối thiểu nhưng cần khắc phục vài lỗi vệ sinh nhỏ",
            "Tốt; bếp sạch đạt chuẩn an toàn chính, chỉ có một lưu ý rất nhỏ",
            "Xuất sắc; bếp sạch hoàn hảo, sổ nhật ký nhiệt độ đầy đủ và 0 vi phạm",
        ],
        "en_texts": [
            "Inspection #{id}: Raw poultry stored directly above uncovered salad greens at 14C, active rodent droppings near dry storage, and handwashing sink inoperable.",
            "Inspection #{id}: Walk-in cooler measured 9C for the second consecutive inspection, unlabeled sauce containers past date, and sanitizer bucket below minimum concentration.",
            "Inspection #{id}: Cold holding temperatures met code and staff wore gloves properly, though floor grout near the dish pit had grease buildup and two dry bins lacked lids.",
            "Inspection #{id}: All refrigeration units held 2–3C, allergen boards up to date, clean prep surfaces; only minor item was a chipped tile in the mop closet.",
            "Inspection #{id}: Zero infractions recorded. Digital temperature logs verified twice daily, immaculate food-prep stations, color-coded cutting boards, and current staff certificates.",
        ],
        "vi_texts": [
            "Biên bản #{id}: Thịt gia cầm sống đặt ngay trên khay rau sống không đậy ở 14°C, phát hiện phân chuột ở kho khô và bồn rửa tay hỏng không có nước.",
            "Biên bản #{id}: Tủ mát đo 9°C lần thứ hai liên tiếp, nhiều hộp nước sốt không nhãn hạn sử dụng và dung dịch khử trùng thấp hơn nồng độ quy định.",
            "Biên bản #{id}: Nhiệt độ tủ lạnh đạt chuẩn và nhân viên đeo găng đúng quy trình, tuy nhiên ron gạch khu rửa bát bám dầu mỡ và hai thùng đồ khô thiếu nắp.",
            "Biên bản #{id}: Mọi tủ mát duy trì 2–3°C, khu sơ chế sạch sẽ, bảng cảnh báo dị ứng cập nhật đủ; ghi chú nhỏ duy nhất là một viên gạch sứt góc trong kho dụng cụ.",
            "Biên bản #{id}: Không ghi nhận vi phạm nào. Nhật ký nhiệt độ kiểm tra 2 lần/ngày đầy đủ, bề mặt bếp sạch bong, thớt phân màu rõ ràng và chứng chỉ nhân viên còn hạn.",
        ],
    },
    {
        "family": "v12_prose_essay_clarity",
        "en_inst": "Rate the structural clarity and argument quality of this student abstract.",
        "vi_inst": "Đánh giá độ mạch lạc và chất lượng lập luận của đoạn tóm tắt bài viết sau.",
        "en_levels": [
            "Unclear; off-topic or fragmented sentences with no identifiable thesis",
            "Weak; basic idea is visible but reasoning jumps without supporting evidence",
            "Clear; coherent thesis with organized supporting points and minor polish needed",
            "Compelling; sharp thesis, tight logical flow, and concrete empirical support",
        ],
        "vi_levels": [
            "Mơ hồ; câu rời rạc hoặc lạc đề, không xác định được luận điểm chính",
            "Yếu; có ý chính sơ khai nhưng lập luận nhảy cóc và thiếu dẫn chứng",
            "Rõ ràng; luận điểm mạch lạc, bố cục hợp lý, chỉ cần trau chuốt nhẹ",
            "Thuyết phục; luận điểm sắc bén, mạch logic chặt chẽ và có số liệu chứng minh cụ thể",
        ],
        "en_texts": [
            "Draft #{id}: Technology changes society a lot nowadays and many people use phones every day. Also cities are getting warmer which is another big thing to think about.",
            "Draft #{id}: Remote work saves commute time so companies should definitely switch forever. Everyone I know likes working from home more than going to the office.",
            "Draft #{id}: Urban bike lanes reduce short car trips and lower local emissions. Drawing on municipal counts from two cities, we examine ridership gains while noting winter usage drops.",
            "Draft #{id}: Across 14 European municipalities (2018–2024), protected bike-lane expansion increased daily cycling mode share by 4.8 percentage points (p < 0.01) while reducing corridor collisions by 21%.",
        ],
        "vi_texts": [
            "Bản nháp #{id}: Công nghệ ngày nay thay đổi xã hội rất nhiều và mọi người dùng điện thoại suốt ngày. Ngoài ra thành phố cũng nóng lên là chuyện đáng suy nghĩ.",
            "Bản nháp #{id}: Làm việc từ xa đỡ tốn thời gian đi lại nên công ty nào cũng nên áp dụng vĩnh viễn. Ai tôi quen cũng thích ở nhà hơn lên văn phòng.",
            "Bản nháp #{id}: Làn xe đạp đô thị giúp giảm các chuyến xe hơi ngắn và hạ phát thải cục bộ. Dựa trên thống kê từ hai thành phố, bài viết phân tích tăng trưởng lượt đi kèm hạn chế mùa mưa.",
            "Bản nháp #{id}: Trên 14 đô thị giai đoạn 2018–2024, mở rộng làn xe đạp có dải phân cách làm tăng tỷ trọng đi xe đạp thêm 4,8 điểm phần trăm (p < 0,01) và giảm 21% va chạm giao thông trên tuyến.",
        ],
    },
    {
        "family": "v12_prose_logistics_disruption",
        "en_inst": "Rate the shipment delay risk described in this freight dispatch update.",
        "vi_inst": "Đánh giá mức rủi ro trễ chuyến hàng theo cập nhật điều vận sau.",
        "en_levels": [
            "No risk; cargo cleared customs early and moving on schedule",
            "Low risk; minor terminal congestion likely causing under 6 hours variance",
            "Elevated risk; port weather hold or carrier reroute threatening 1–3 day slip",
            "Severe risk; vessel mechanical halt or customs seizure blocking delivery indefinitely",
        ],
        "vi_levels": [
            "Không rủi ro; lô hàng đã thông quan sớm và chạy đúng lịch trình",
            "Rủi ro thấp; ùn nhẹ tại bến bãi, dự kiến chênh lệch dưới 6 giờ",
            "Rủi ro tăng cao; thời tiết xấu tại cảng hoặc đổi tuyến có thể trễ 1–3 ngày",
            "Rủi ro nghiêm trọng; tàu gặp sự cố máy hoặc bị giữ hải quan chưa rõ ngày giao",
        ],
        "en_texts": [
            "Dispatch #{id}: Container MSKU-402 cleared destination customs 4 hours ahead of plan and is already loaded on the drayage truck bound for the warehouse.",
            "Dispatch #{id}: Gate turnaround at Terminal B is running 90 minutes slower than average due to shift handover; carrier expects arrival within the same evening window.",
            "Dispatch #{id}: Tropical storm warnings forced port cranes to halt overnight and the feeder vessel was reassigned to an alternate berth, adding an estimated 48 hours to transit.",
            "Dispatch #{id}: Customs flagged missing phytosanitary certificates and placed an indefinite inspection hold on the container while the shipper awaits re-issuance from origin.",
        ],
        "vi_texts": [
            "Điều vận #{id}: Container MSKU-402 đã thông quan sớm 4 tiếng so với kế hoạch và đã lên xe đầu kéo trên đường về kho.",
            "Điều vận #{id}: Thời gian quay đầu cổng Bến B chậm hơn trung bình 90 phút do giao ca; nhà xe dự kiến vẫn kịp khung giao buổi tối.",
            "Điều vận #{id}: Cảnh báo bão khiến cẩu cảng tạm ngừng qua đêm và tàu trung chuyển phải đổi cầu bến, ước tính kéo dài hành trình thêm 48 giờ.",
            "Điều vận #{id}: Hải quan phát hiện thiếu chứng thư kiểm dịch thực vật và giữ container vô thời hạn để kiểm hóa trong khi đầu gửi xin cấp lại hồ sơ.",
        ],
    },
    {
        "family": "v12_prose_project_slip_risk",
        "en_inst": "Rate the milestone slip risk for this engineering sprint update (0=on track, 4=certain major delay).",
        "vi_inst": "Chấm mức rủi ro trễ mốc bàn giao theo báo cáo sprint kỹ thuật sau (0=đúng tiến độ, 4=chắc chắn trễ lớn).",
        "en_levels": [
            "On track; all critical tasks complete or ahead of schedule with zero blockers",
            "Watch; minor non-critical carryover but release date remains comfortably intact",
            "At risk; one critical-path dependency is sliding and needs active mitigation",
            "High risk; multiple unresolved blockers threaten to push launch past target week",
            "Certain slip; core deliverable is blocked indefinitely and launch must be rescheduled",
        ],
        "vi_levels": [
            "Đúng tiến độ; các hạng mục lõi xong đúng hoặc sớm hơn hẹn, không có điểm nghẽn",
            "Theo dõi; còn tồn vài việc phụ không trọng yếu nhưng ngày phát hành vẫn an toàn",
            "Có nguy cơ; một phụ thuộc trên đường găng đang chậm và cần phương án xử lý",
            "Rủi ro cao; nhiều điểm nghẽn chưa gỡ đe dọa đẩy ngày ra mắt qua tuần mục tiêu",
            "Chắc chắn trễ; phần lõi bị chặn vô thời hạn và buộc phải dời lịch phát hành",
        ],
        "en_texts": [
            "Sprint #{id}: 100% of release-blocking tickets are merged and verified in staging 3 days ahead of code freeze. QA sign-off is already complete.",
            "Sprint #{id}: Core API and UI flows are done; one cosmetic dark-mode tooltip polish moved to next sprint with no impact on Thursday's launch.",
            "Sprint #{id}: Payment webhook integration is waiting on sandbox credentials from the partner bank; if credentials don't arrive by tomorrow noon, QA window shrinks to 1 day.",
            "Sprint #{id}: Two senior engineers are out sick, load testing uncovered a memory leak in the worker pool, and security review has not yet started with 48 hours to release.",
            "Sprint #{id}: The upstream identity vendor deprecated our auth flow unexpectedly and legal blocked fallback storage; the milestone cannot ship this month and requires replanning.",
        ],
        "vi_texts": [
            "Sprint #{id}: 100% hạng mục chặn phát hành đã merge và kiểm thử xanh trên staging trước hạn đóng code 3 ngày. QA đã ký duyệt xong.",
            "Sprint #{id}: Luồng API và giao diện lõi đã hoàn tất; chỉ còn chỉnh nhẹ tooltip chế độ tối chuyển sang sprint sau, không ảnh hưởng lịch ra mắt thứ Năm.",
            "Sprint #{id}: Phần tích hợp webhook thanh toán đang chờ tài khoản sandbox từ ngân hàng đối tác; nếu trưa mai chưa có thì thời gian QA chỉ còn 1 ngày.",
            "Sprint #{id}: Hai kỹ sư chính nghỉ ốm, kiểm tải phát hiện rò rỉ bộ nhớ ở worker pool và đánh giá bảo mật chưa bắt đầu trong khi chỉ còn 48 giờ tới lịch phát hành.",
            "Sprint #{id}: Nhà cung cấp định danh bên thứ ba đột ngột dừng API cũ còn pháp chế chặn lưu dự phòng; mốc bàn giao không thể ra mắt tháng này và phải lập lại kế hoạch.",
        ],
    },
    {
        "family": "v12_prose_realestate_listing",
        "en_inst": "Score the completeness and trustworthiness of this apartment rental listing.",
        "vi_inst": "Chấm mức độ đầy đủ và đáng tin cậy của tin đăng cho thuê căn hộ sau.",
        "en_levels": [
            "Incomplete or suspicious; missing core details like price, address, or real photos",
            "Partial; basic rent and area listed, but omits deposit terms or utility fees",
            "Complete; transparent rent, exact floorplan, deposit terms, and verified amenities",
        ],
        "vi_levels": [
            "Thiếu thông tin hoặc đáng ngờ; thiếu giá, địa chỉ hoặc ảnh thực tế",
            "Đạt một phần; có giá thuê và diện tích nhưng thiếu điều khoản cọc hoặc phí dịch vụ",
            "Đầy đủ; minh bạch giá thuê, diện tích, tiền cọc, phí quản lý và tiện ích xác thực",
        ],
        "en_texts": [
            "Listing #{id}: Nice luxury room in city center! DM for price and exact street, stock photo used, must transfer deposit before viewing.",
            "Listing #{id}: 2BR apartment near District 7 park, 68 sqm, $750/month, furnished with AC and washer. Contact agent for deposit policy and monthly management fees.",
            "Listing #{id}: 2BR corner unit, 72 sqm on Floor 14, Block B Sunrise Towers. Rent $820/month, 2-month refundable deposit, management fee $45/mo, electricity at state tariff, actual unit photos attached.",
        ],
        "vi_texts": [
            "Tin đăng #{id}: Phòng đẹp sang trọng trung tâm! Nhắn tin hỏi giá và địa chỉ cụ thể, dùng ảnh minh họa, cần chuyển cọc giữ chỗ trước khi xem.",
            "Tin đăng #{id}: Căn hộ 2PN gần công viên Quận 7, 68m², giá 16 triệu/tháng, đủ máy lạnh và máy giặt. Liên hệ môi giới để biết mức cọc và phí quản lý.",
            "Tin đăng #{id}: Căn góc 2PN 72m² tầng 14 Block B. Giá thuê 17,5 triệu/tháng, cọc 2 tháng hoàn lại, phí quản lý 1,1 triệu/tháng, điện nước giá nhà nước, đính kèm ảnh chụp thực tế căn hộ.",
        ],
    },
]


def _make_bilingual_prose_score_samples(
    *,
    split: SplitName,
    n: int,
    seed: int,
    id_prefix: str,
    include_gold: bool = False,
) -> list[DecisionSample]:
    rng = random.Random(seed)
    samples: list[DecisionSample] = []
    for i in range(n):
        spec = _PROSE_SCORE_SPECS[i % len(_PROSE_SCORE_SPECS)]
        lang = "vi" if (i // len(_PROSE_SCORE_SPECS)) % 2 == 1 else "en"
        texts = spec["vi_texts"] if lang == "vi" else spec["en_texts"]
        lvl_descs = spec["vi_levels"] if lang == "vi" else spec["en_levels"]
        inst = spec["vi_inst"] if lang == "vi" else spec["en_inst"]
        lvl_idx = (i // (2 * len(_PROSE_SCORE_SPECS))) % len(texts)
        case_num = 10000 + rng.randint(1, 89999) + i
        body = texts[lvl_idx].format(id=case_num)
        use_str = (i % 2 == 0)
        state: Any = body if use_str else {"record_id": f"REC-{case_num}", "summary": body}
        levels = [ScoreLevel(value=j, description=d) for j, d in enumerate(lvl_descs)]
        samples.append(
            DecisionSample(
                sample_id=f"{id_prefix}-prose-{i:04d}",
                group_id=f"v12-prose-{id_prefix}-{i:04d}",
                split=split,
                schema_family=spec["family"],
                schema_id=f"{spec['family']}-{lang}",
                state_lang=lang,
                question_lang=lang,
                option_lang=lang,
                state=state,
                question=ScoreQuestion(instructions=inst, levels=levels),
                gold_id=str(lvl_idx) if include_gold else None,
                gold_source="prose_anchor" if include_gold else "teacher_only_kd",
            )
        )
    return samples


def build_v1_2_extension_suite(
    sources: V12ExternalSources,
    *,
    sst5_train_n: int = 800,
    stsb_train_n: int = 600,
    yelp_train_n: int = 600,
    mnli_train_n: int = 400,
    bilingual_prose_train_n: int = 600,
    dev_ext_n: int = 400,
    cal_ext_n: int = 300,
    seed: int = 17,
) -> dict[str, list[DecisionSample]]:
    """Build strictly disjoint v1.2 extension splits (train_base_new, dev_ext, cal_fit_ext)."""
    # Partition yelp_train cleanly into train vs val/cal slices (zero overlap!)
    yelp_n_tr_pool = max(yelp_train_n + 10, int(len(sources.yelp_train) * 0.75))
    yelp_tr_pool = sources.yelp_train[:yelp_n_tr_pool]
    yelp_va_pool = sources.yelp_train[yelp_n_tr_pool:]
    yelp_half = max(1, len(yelp_va_pool) // 2)

    train_new: list[DecisionSample] = []
    train_new.extend(
        _make_sst5_samples(sources.sst5_train, split="train_pilot", n=sst5_train_n, seed=seed + 1, id_prefix="v12tr")
    )
    train_new.extend(
        _make_stsb_samples(sources.stsb_train, split="train_pilot", n=stsb_train_n, seed=seed + 2, id_prefix="v12tr")
    )
    train_new.extend(
        _make_yelp_samples(yelp_tr_pool, split="train_pilot", n=yelp_train_n, seed=seed + 3, id_prefix="v12tr")
    )
    train_new.extend(
        _make_mnli_samples(sources.mnli_train, split="train_pilot", n=mnli_train_n, seed=seed + 4, id_prefix="v12tr")
    )
    train_new.extend(
        _make_bilingual_prose_score_samples(
            split="train_pilot",
            n=bilingual_prose_train_n,
            seed=seed + 5,
            id_prefix="v12tr",
            include_gold=False,
        )
    )

    # Split validation pools cleanly into disjoint dev_ext (first half) and cal_fit_ext (second half)
    sst5_mid = len(sources.sst5_val) // 2
    stsb_mid = len(sources.stsb_val) // 2
    mnli_mid = len(sources.mnli_val) // 2

    def _quarter_counts(total: int) -> tuple[int, int, int, int]:
        q = total // 4
        return q, q, q, total - 3 * q

    d1, d2, d3, d4 = _quarter_counts(dev_ext_n)
    dev_ext: list[DecisionSample] = []
    dev_ext.extend(
        _make_sst5_samples(sources.sst5_val[:sst5_mid], split="dev", n=d1, seed=seed + 11, id_prefix="v12dev")
    )
    dev_ext.extend(
        _make_stsb_samples(sources.stsb_val[:stsb_mid], split="dev", n=d2, seed=seed + 12, id_prefix="v12dev")
    )
    dev_ext.extend(
        _make_yelp_samples(yelp_va_pool[:yelp_half], split="dev", n=d3, seed=seed + 13, id_prefix="v12dev")
    )
    dev_ext.extend(
        _make_mnli_samples(sources.mnli_val[:mnli_mid], split="dev", n=d4, seed=seed + 14, id_prefix="v12dev")
    )

    c1, c2, c3, c4 = _quarter_counts(cal_ext_n)
    cal_ext: list[DecisionSample] = []
    cal_ext.extend(
        _make_sst5_samples(sources.sst5_val[sst5_mid:], split="cal_fit", n=c1, seed=seed + 21, id_prefix="v12cal")
    )
    cal_ext.extend(
        _make_stsb_samples(sources.stsb_val[stsb_mid:], split="cal_fit", n=c2, seed=seed + 22, id_prefix="v12cal")
    )
    cal_ext.extend(
        _make_yelp_samples(yelp_va_pool[yelp_half:], split="cal_fit", n=c3, seed=seed + 23, id_prefix="v12cal")
    )
    cal_ext.extend(
        _make_mnli_samples(sources.mnli_val[mnli_mid:], split="cal_fit", n=c4, seed=seed + 24, id_prefix="v12cal")
    )

    audit_split_leakage(train_new + dev_ext + cal_ext, raise_on_error=True)
    return {
        "train_base_new": train_new,
        "dev_ext": dev_ext,
        "cal_fit_ext": cal_ext,
    }


_EN_NEG_TEMPLATES = (
    "Is it NOT the case that the answer to the following question is yes: {inst}",
    "Is the following statement FALSE based on the provided state: {inst}",
    "Does the provided state fail to confirm or contradict the following: {inst}",
)

_VI_NEG_TEMPLATES = (
    "Có phải KHÔNG đúng rằng câu trả lời cho câu hỏi sau là Đúng: {inst}",
    "Phát biểu sau có SAI hoặc không được xác nhận theo dữ liệu đã cho không: {inst}",
)


def generate_metamorphic_partners(
    base_samples: Sequence[DecisionSample],
    *,
    n_noul_neg: int = 1000,
    n_choice_iia: int = 800,
    n_choice_bridge: int = 700,
    n_score_bridge: int = 700,
    seed: int = 17,
) -> list[DecisionSample]:
    """Generate coupled b2 metamorphic partner rows sharing base `group_id` and `state`.

    Every partner embeds `metadata["b2_pair"]` specifying `base_sample_id`, `pair_kind`
    (`marginal_event` or `subset_renorm`), `event_mask` / `keep_indices`, and `relation_family`.
    Each base sample is linked to at most one partner so paired micro-batching stays 1-to-1 atomic.
    """
    rng = random.Random(seed)
    used_base_ids: set[str] = set()
    partners: list[DecisionSample] = []

    noul_pool = [s for s in base_samples if s.question.type == "noul"]
    choice_k3_pool = [
        s for s in base_samples if s.question.type == "choice" and len(s.question.options) >= 3
    ]
    choice_all_pool = [s for s in base_samples if s.question.type == "choice"]
    score_pool = [
        s for s in base_samples if s.question.type == "score" and len(s.question.levels) >= 3
    ]
    rng.shuffle(noul_pool)
    rng.shuffle(choice_k3_pool)
    rng.shuffle(choice_all_pool)
    rng.shuffle(score_pool)

    # 1. Noul negation pairs
    cnt = 0
    for idx, s in enumerate(noul_pool):
        if cnt >= n_noul_neg:
            break
        if s.sample_id in used_base_ids:
            continue
        used_base_ids.add(s.sample_id)
        templates = _VI_NEG_TEMPLATES if s.question_lang == "vi" else _EN_NEG_TEMPLATES
        neg_inst = templates[idx % len(templates)].format(inst=s.question.instructions)
        flipped_gold = None
        if s.gold_id == "true":
            flipped_gold = "false"
        elif s.gold_id == "false":
            flipped_gold = "true"
        partners.append(
            DecisionSample(
                sample_id=f"{s.sample_id}__b2neg",
                group_id=s.group_id,
                split=s.split,
                schema_family=f"{s.schema_family}_b2_neg",
                schema_id=f"{s.schema_id}-neg",
                state_lang=s.state_lang,
                question_lang=s.question_lang,
                option_lang=s.option_lang,
                state=s.state,
                question=NoulQuestion(instructions=neg_inst),
                gold_id=flipped_gold,
                gold_source=f"{s.gold_source}_b2_neg",
                metadata={
                    **s.metadata,
                    "b2_pair": {
                        "base_sample_id": s.sample_id,
                        "pair_kind": "marginal_event",
                        "event_mask": [False, True],
                        "relation_family": "noul_negation",
                    },
                },
            )
        )
        cnt += 1

    # 2. Choice IIA (option-drop conditioning) pairs
    cnt = 0
    for s in choice_k3_pool:
        if cnt >= n_choice_iia:
            break
        if s.sample_id in used_base_ids:
            continue
        assert isinstance(s.question, ChoiceQuestion)
        k = len(s.question.options)
        # Prefer dropping a non-gold option so conditional distribution stays well-conditioned
        non_gold = [i for i, o in enumerate(s.question.options) if o.id != s.gold_id]
        drop_idx = rng.choice(non_gold) if non_gold else rng.randrange(k)
        keep_indices = [i for i in range(k) if i != drop_idx]
        sub_opts = [s.question.options[i] for i in keep_indices]
        used_base_ids.add(s.sample_id)
        kept_gold = s.gold_id if any(o.id == s.gold_id for o in sub_opts) else None
        partners.append(
            DecisionSample(
                sample_id=f"{s.sample_id}__b2iia",
                group_id=s.group_id,
                split=s.split,
                schema_family=f"{s.schema_family}_b2_iia",
                schema_id=f"{s.schema_id}-iia",
                state_lang=s.state_lang,
                question_lang=s.question_lang,
                option_lang=s.option_lang,
                state=s.state,
                question=ChoiceQuestion(instructions=s.question.instructions, options=sub_opts),
                gold_id=kept_gold,
                gold_source=f"{s.gold_source}_b2_iia",
                metadata={
                    **s.metadata,
                    "b2_pair": {
                        "base_sample_id": s.sample_id,
                        "pair_kind": "subset_renorm",
                        "keep_indices": keep_indices,
                        "relation_family": "choice_iia",
                    },
                },
            )
        )
        cnt += 1

    # 3. Choice indicator & complement Noul bridge pairs
    cnt = 0
    for idx, s in enumerate(choice_all_pool):
        if cnt >= n_choice_bridge:
            break
        if s.sample_id in used_base_ids:
            continue
        assert isinstance(s.question, ChoiceQuestion)
        k = len(s.question.options)
        # Pick gold option half the time and a non-gold option half the time for balanced T/F
        gold_idxs = [i for i, o in enumerate(s.question.options) if o.id == s.gold_id]
        non_gold_idxs = [i for i, o in enumerate(s.question.options) if o.id != s.gold_id]
        if idx % 2 == 0 and gold_idxs:
            target_i = gold_idxs[0]
        elif non_gold_idxs:
            target_i = rng.choice(non_gold_idxs)
        else:
            target_i = rng.randrange(k)
        opt = s.question.options[target_i]
        is_comp = (cnt % 2 == 1)
        if is_comp:
            event_mask = [j != target_i for j in range(k)]
            rel = "choice_complement"
            if s.question_lang == "vi":
                inst = f"Với câu hỏi '{s.question.instructions}', đáp án đúng có phải là lựa chọn KHÁC '{opt.description}' không?"
            else:
                inst = f"For the question '{s.question.instructions}', is the correct option something OTHER than '{opt.description}'?"
        else:
            event_mask = [j == target_i for j in range(k)]
            rel = "choice_indicator"
            if s.question_lang == "vi":
                inst = f"Với câu hỏi '{s.question.instructions}', lựa chọn '{opt.description}' có phải đáp án đúng không?"
            else:
                inst = f"For the question '{s.question.instructions}', is '{opt.description}' the correct option?"
        gold_noul: str | None = None
        if s.gold_id is not None:
            gold_match = (opt.id == s.gold_id)
            gold_noul = ("false" if gold_match else "true") if is_comp else ("true" if gold_match else "false")
        used_base_ids.add(s.sample_id)
        partners.append(
            DecisionSample(
                sample_id=f"{s.sample_id}__b2{rel[:4]}",
                group_id=s.group_id,
                split=s.split,
                schema_family=f"{s.schema_family}_b2_{rel}",
                schema_id=f"{s.schema_id}-{rel}",
                state_lang=s.state_lang,
                question_lang=s.question_lang,
                option_lang=s.option_lang,
                state=s.state,
                question=NoulQuestion(instructions=inst),
                gold_id=gold_noul,
                gold_source=f"{s.gold_source}_b2_{rel}",
                metadata={
                    **s.metadata,
                    "b2_pair": {
                        "base_sample_id": s.sample_id,
                        "pair_kind": "marginal_event",
                        "event_mask": event_mask,
                        "relation_family": rel,
                    },
                },
            )
        )
        cnt += 1

    # 4. Score cumulative (>= t) & complement (!= t) Noul bridge pairs
    cnt = 0
    for s in score_pool:
        if cnt >= n_score_bridge:
            break
        if s.sample_id in used_base_ids:
            continue
        assert isinstance(s.question, ScoreQuestion)
        k = len(s.question.levels)
        is_comp = (cnt % 2 == 1)
        if is_comp:
            t = rng.randrange(k)
            lvl = s.question.levels[t]
            event_mask = [j != t for j in range(k)]
            rel = "score_complement"
            if s.question_lang == "vi":
                inst = f"Trên thang đánh giá '{s.question.instructions}', mức điểm có phải KHÁC mức {lvl.value} ('{lvl.description}') không?"
            else:
                inst = f"On the scale '{s.question.instructions}', is the rating anything OTHER than level {lvl.value} ('{lvl.description}')?"
        else:
            t = rng.randrange(1, k)
            lvl = s.question.levels[t]
            event_mask = [j >= t for j in range(k)]
            rel = "score_cumulative"
            if s.question_lang == "vi":
                inst = f"Trên thang đánh giá '{s.question.instructions}', mức điểm có đạt TỪ mức {lvl.value} ('{lvl.description}') TRỞ LÊN không?"
            else:
                inst = f"On the scale '{s.question.instructions}', is the rating at least level {lvl.value} ('{lvl.description}') or higher?"
        gold_noul = None
        if s.gold_id is not None:
            canon = s.question.canonical_option_ids()
            if s.gold_id in canon:
                g_idx = canon.index(s.gold_id)
                gold_noul = "true" if event_mask[g_idx] else "false"
        used_base_ids.add(s.sample_id)
        partners.append(
            DecisionSample(
                sample_id=f"{s.sample_id}__b2{rel[:4]}",
                group_id=s.group_id,
                split=s.split,
                schema_family=f"{s.schema_family}_b2_{rel}",
                schema_id=f"{s.schema_id}-{rel}",
                state_lang=s.state_lang,
                question_lang=s.question_lang,
                option_lang=s.option_lang,
                state=s.state,
                question=NoulQuestion(instructions=inst),
                gold_id=gold_noul,
                gold_source=f"{s.gold_source}_b2_{rel}",
                metadata={
                    **s.metadata,
                    "b2_pair": {
                        "base_sample_id": s.sample_id,
                        "pair_kind": "marginal_event",
                        "event_mask": event_mask,
                        "relation_family": rel,
                    },
                },
            )
        )
        cnt += 1

    return partners
