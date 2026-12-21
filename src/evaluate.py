"""Gold 라벨링 시트 만들기/가져오기 + 태스크 A(주제 분류) 평가.

사용법 (프로젝트 폴더에서):
    python -m src.evaluate export   # 라벨링 시트 CSV 만들기
    python -m src.evaluate import   # 채운 시트를 DB gold_topic에 저장 + 재라벨 일치도(kappa)
    python -m src.evaluate run      # 층화 5-fold로 M1/M2 평가

확정안 기준: 층화 5-fold, seed 42, 평균±표준편차, 입력 = 원문 + 링크 본문(2000자), LLM 요약 입력 금지.
"""
import csv
import json
import random
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import get_args

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline

from src.db import get_items_for_labeling, get_labeled_items, get_llm_topics, set_gold_topics
from src.processor import build_raw_text
from src.schemas import TopicCategory

SEED = 42
N_SPLITS = 5
MIN_PER_CLASS = 5  # 확정안: 5건 미만 카테고리는 병합
MERGE_INTO = "일상/기타"
RELABEL_SIZE = 20  # 혼자 진행: 며칠 뒤 본인이 다시 라벨링할 건수 (intra-rater 일치도)
KAPPA_TARGET = 0.7

CATEGORIES = list(get_args(TopicCategory))
LABEL_DIR = Path("data/labels")
RESULT_DIR = Path("data/results")
MAIN_SHEET = LABEL_DIR / "labels_jemma.csv"
RELABEL_SHEET = LABEL_DIR / "labels_relabel_20.csv"
SHEET_COLUMNS = ["id", "url", "tweet_text", "link_text_preview", "gold_topic", "memo"]


# ---------- 라벨링 시트 ----------

def _write_sheet(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    # utf-8-sig: 엑셀에서 열어도 한글이 깨지지 않게
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SHEET_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def _read_sheet(path: Path) -> list[dict]:
    # 엑셀에서 일반 CSV로 다시 저장하면 cp949가 되므로 둘 다 시도
    for enc in ("utf-8-sig", "cp949"):
        try:
            with path.open("r", encoding=enc, newline="") as f:
                return list(csv.DictReader(f))
        except UnicodeDecodeError:
            continue
    raise ValueError(f"{path} 인코딩을 읽을 수 없습니다. 'CSV UTF-8'로 저장해 주세요.")


def export_sheets(force: bool = False):
    if MAIN_SHEET.exists() and not force:
        print(f"[중단] {MAIN_SHEET} 가 이미 있습니다. 작업한 라벨을 덮어쓰지 않으려고 멈췄어요.")
        print("       정말 새로 만들려면: python -m src.evaluate export --force")
        return

    items = get_items_for_labeling()
    rows = [
        {
            "id": item_id,
            "url": url,
            "tweet_text": (text or "").replace("\r", " "),
            "link_text_preview": (link_text or "")[:300].replace("\r", " "),
            "gold_topic": gold or "",
            "memo": "",
        }
        for item_id, url, text, link_text, gold in items
    ]
    _write_sheet(MAIN_SHEET, rows)

    # 재라벨링용 20건: seed 42로 무작위 추출. gold_topic은 비우고, 순서도 섞어서 1차 라벨이 기억나지 않게
    sample = random.Random(SEED).sample(rows, min(RELABEL_SIZE, len(rows)))
    _write_sheet(RELABEL_SHEET, [{**r, "gold_topic": "", "memo": ""} for r in sample])

    print(f"라벨링 시트 {len(rows)}건: {MAIN_SHEET}")
    print(f"재라벨링 시트 {len(sample)}건: {RELABEL_SHEET}")
    print("  → 1차 라벨링을 마치고 며칠 뒤, labels_jemma.csv를 보지 말고 이 시트만 다시 라벨링하세요.")
    print("gold_topic 칸에 아래 9개 중 하나를 그대로 적어 주세요:")
    for c in CATEGORIES:
        print(f"  - {c}")


def _valid_labels(rows: list[dict], sheet: Path) -> dict[int, str]:
    labels, bad = {}, []
    for r in rows:
        g = (r.get("gold_topic") or "").strip()
        if not g:
            continue
        if g not in CATEGORIES:
            bad.append((r["id"], g))
            continue
        labels[int(r["id"])] = g
    for item_id, g in bad:
        print(f"[무시] {sheet.name} id={item_id}: '{g}' 는 9개 카테고리에 없습니다.")
    return labels


def import_sheets():
    if not MAIN_SHEET.exists():
        print(f"{MAIN_SHEET} 가 없습니다. 먼저 python -m src.evaluate export 를 실행하세요.")
        return

    main_labels = _valid_labels(_read_sheet(MAIN_SHEET), MAIN_SHEET)
    set_gold_topics(list(main_labels.items()))
    print(f"gold_topic 저장: {len(main_labels)}건")
    print("라벨 분포:", dict(Counter(main_labels.values()).most_common()))

    # 1) 본인 재라벨 일치도 (intra-rater): 1차 라벨 vs 며칠 뒤 2차 라벨
    if RELABEL_SHEET.exists():
        relabel = _valid_labels(_read_sheet(RELABEL_SHEET), RELABEL_SHEET)
        common = sorted(set(relabel) & set(main_labels))
        if len(common) < 2:
            print("\n재라벨링 시트가 아직 비어 있어 일치도는 계산하지 않았어요.")
        else:
            a = [main_labels[i] for i in common]
            b = [relabel[i] for i in common]
            kappa = cohen_kappa_score(a, b)
            agree = sum(x == y for x, y in zip(a, b))
            status = "통과" if kappa >= KAPPA_TARGET else "미달 → 카테고리 기준을 글로 정리한 뒤 다시 라벨링해 보세요"
            print(f"\n[본인 재라벨 일치도] {len(common)}건: 일치 {agree}건, Cohen's kappa = {kappa:.3f} ({status})")
            for i, x, y in zip(common, a, b):
                if x != y:
                    print(f"  불일치 id={i}: 1차={x} / 2차={y}")

    # 2) 참고값: 내 라벨 vs LLM이 붙인 topic
    llm = get_llm_topics()
    common = sorted(set(llm) & set(main_labels))
    if len(common) >= 2:
        a = [main_labels[i] for i in common]
        b = [llm[i] for i in common]
        agree = sum(x == y for x, y in zip(a, b))
        print(
            f"\n[참고: 내 라벨 vs LLM 분류] {len(common)}건: 일치 {agree}건, "
            f"Cohen's kappa = {cohen_kappa_score(a, b):.3f}"
        )


# ---------- 태스크 A 평가 ----------

def _merge_small_classes(labels: list[str]) -> tuple[list[str], dict[str, str]]:
    counts = Counter(labels)
    mapping = {c: MERGE_INTO for c, n in counts.items() if n < MIN_PER_CLASS and c != MERGE_INTO}
    return [mapping.get(l, l) for l in labels], mapping


def _models() -> dict:
    return {
        "M1 TF-IDF(char 2-4)+LR": (
            "text",
            lambda: make_pipeline(
                TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True),
                LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SEED),
            ),
        ),
        "M2a 임베딩+LR": (
            "emb",
            lambda: LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SEED),
        ),
        "M2b 임베딩+kNN(k=5, cosine)": (
            "emb",
            lambda: KNeighborsClassifier(n_neighbors=5, metric="cosine", weights="distance"),
        ),
    }


def run_evaluation():
    rows = get_labeled_items()
    rows = [r for r in rows if r[5] is not None]  # 원문 임베딩 없는 글은 제외 (main 실행 시 채워짐)
    if len(rows) < 10:
        print(f"gold_topic이 있는 글이 {len(rows)}건뿐이라 평가하기엔 적어요. 라벨링 후 import 하세요.")
        return

    texts = [build_raw_text(t or "", lt or "") for _, t, lt, _, _, _ in rows]
    X_emb = np.array([json.loads(e) for *_, e in rows], dtype=np.float32)
    y_raw = [g for _, _, _, g, _, _ in rows]
    llm_raw = [topic for _, _, _, _, topic, _ in rows]

    y, mapping = _merge_small_classes(y_raw)
    llm_pred = [mapping.get(t, t) for t in llm_raw]
    counts = Counter(y)
    y = np.array(y)

    print(f"평가 대상 {len(y)}건")
    if mapping:
        print(f"{MIN_PER_CLASS}건 미만이라 '{MERGE_INTO}'로 합친 카테고리: {', '.join(mapping)}")
    print("최종 클래스 분포:", dict(counts.most_common()))

    n_splits = min(N_SPLITS, min(counts.values()))
    if n_splits < 2:
        print("한 클래스에 1건뿐이라 교차검증을 할 수 없어요. 데이터를 더 모은 뒤 다시 실행하세요.")
        return
    if n_splits < N_SPLITS:
        print(f"[주의] 가장 작은 클래스가 {n_splits}건이라 {n_splits}-fold로 줄여서 진행해요.")

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    models = _models()
    scores: dict[str, dict[str, list[float]]] = {name: {"acc": [], "f1": []} for name in models}
    llm_name = "참고: 저장된 LLM topic (학습 없음)"
    scores[llm_name] = {"acc": [], "f1": []}

    for fold, (tr, te) in enumerate(skf.split(texts, y), start=1):
        for name, (kind, build) in models.items():
            model = build()
            if kind == "text":
                model.fit([texts[i] for i in tr], y[tr])
                pred = model.predict([texts[i] for i in te])
            else:
                model.fit(X_emb[tr], y[tr])
                pred = model.predict(X_emb[te])
            scores[name]["acc"].append(accuracy_score(y[te], pred))
            scores[name]["f1"].append(f1_score(y[te], pred, average="macro", zero_division=0))
        llm_te = [llm_pred[i] for i in te]
        scores[llm_name]["acc"].append(accuracy_score(y[te], llm_te))
        scores[llm_name]["f1"].append(f1_score(y[te], llm_te, average="macro", zero_division=0))

    print(f"\n=== 태스크 A 결과 ({n_splits}-fold, seed {SEED}, 평균 ± 표준편차) ===")
    print(f"{'모델':<34}{'Accuracy':>18}{'Macro-F1':>18}")
    out_rows = []
    for name, s in scores.items():
        acc, f1 = np.array(s["acc"]), np.array(s["f1"])
        print(f"{name:<34}{acc.mean():>10.3f} ± {acc.std():.3f}{f1.mean():>10.3f} ± {f1.std():.3f}")
        out_rows.append(
            {
                "model": name,
                "acc_mean": round(acc.mean(), 4),
                "acc_std": round(acc.std(), 4),
                "f1_mean": round(f1.mean(), 4),
                "f1_std": round(f1.std(), 4),
                "n_items": len(y),
                "n_splits": n_splits,
                "merged": "|".join(mapping),
            }
        )

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULT_DIR / f"task_a_{datetime.now():%y%m%d_%H%M}.csv"
    with out_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(out_rows[0]))
        writer.writeheader()
        writer.writerows(out_rows)
    print(f"\n결과 저장: {out_path}")


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "export":
        export_sheets(force="--force" in sys.argv)
    elif command == "import":
        import_sheets()
    elif command == "run":
        run_evaluation()
    else:
        print(__doc__)
