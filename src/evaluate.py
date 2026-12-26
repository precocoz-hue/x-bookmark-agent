"""Gold 라벨링 시트 만들기/가져오기 + 태스크 A(주제 분류) 평가.

사용법 (프로젝트 폴더에서):
    python -m src.evaluate export   # 라벨링 시트 CSV 만들기
    python -m src.evaluate import   # 채운 시트를 DB gold_topic에 저장 + 재라벨 일치도(kappa)
    python -m src.evaluate run        # 층화 5-fold로 OpenAI 임베딩+LR 평가 + DB에 저장된 LLM 분류 채점
    python -m src.evaluate run --e5   # 위 평가 + 무료 공개 모델 E5 임베딩+LR 비교 (sentence-transformers 필요)
    python -m src.evaluate run --lstm # 위 평가 + LSTM 직접 학습 + epoch 학습 곡선 그림 (torch, matplotlib 필요)
    python -m src.evaluate run --llm  # 위 평가 + LLM을 기준서 적용 전/후 지시문으로 새로 불러 비교 (OpenAI 비용 발생, DB는 안 바뀜)
    (--e5 --lstm --llm 은 같이 쓸 수 있음)
    python -m src.evaluate review        # 태스크 B 정답 확인용 검토 시트 만들기
    python -m src.evaluate review-apply  # 검토 시트의 정답(Y)을 질문 시트 answer_ids에 반영
    python -m src.evaluate rag      # 태스크 B: 질문셋으로 검색 Hit@3/5, MRR 비교

확정안 기준: 층화 5-fold, seed 42, 평균±표준편차, 입력 = 원문 + 링크 본문(2000자), LLM 요약 입력 금지.
"""
import copy
import csv
import json
import random
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import get_args

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from src.db import (
    get_items_for_labeling,
    get_items_for_reclassify,
    get_labeled_items,
    get_llm_topics,
    get_retrieval_items,
    set_gold_topics,
)
from src.processor import build_raw_text, classify_and_summarize, embed_texts
from src.schemas import RawTweetItem, TopicCategory

SEED = 42
N_SPLITS = 5
MIN_PER_CLASS = 5  # 확정안: 5건 미만 카테고리는 병합
MERGE_INTO = "일상/기타"
RELABEL_SIZE = 20  # 혼자 진행: 며칠 뒤 본인이 다시 라벨링할 건수 (intra-rater 일치도)
KAPPA_TARGET = 0.7
E5_MODEL = "intfloat/multilingual-e5-small"  # 수업(Day23)에서 쓴 384차원 임베딩 모델
M2A_NAME = "M2a 임베딩+LR"
E5_NAME = "M2c E5 임베딩+LR"
LSTM_NAME = "M5 LSTM(글자 단위)"
LLM_SAVED_NAME = "참고: 저장된 LLM topic (학습 없음)"
LLM_BEFORE_NAME = "LLM (기준서 적용 전)"
LLM_AFTER_NAME = "LLM (기준서 적용 후)"
LLM_TRIES = 3  # LLM 호출이 실패하면 다시 해 보는 횟수

# LSTM 설정. 내 글의 점수를 보고 고른 값이 아니라, 작은 데이터에 맞춰 미리 정해 둔 값이다.
LSTM_EPOCHS = 60  # 과적합을 보려고 중간에 멈추지 않고 끝까지 학습한다
LSTM_MAX_LEN = 300  # 글마다 앞 300글자만 읽는다 (길수록 느리고, LSTM이 앞 내용을 잊기 쉽다)
LSTM_EMBED = 64  # 글자 하나를 숫자 64개로 표현
LSTM_HIDDEN = 64  # LSTM이 글을 읽으며 적는 메모(hidden state)의 칸 수
LSTM_DROPOUT = 0.3
LSTM_LR = 1e-3  # 수업 Day10 예시 코드와 같은 학습률
LSTM_BATCH = 16
LSTM_VALID_RATIO = 0.2  # 학습 글의 20%는 배우지 않고 검증용으로 남긴다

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


def _load_e5():
    """E5 모델을 불러온다. 라이브러리가 없으면 안내만 하고 None을 돌려준다.

    import를 함수 안에서 하는 이유: 라이브러리가 없어도 기존 평가(run)는 그대로 돌아가게 하려고.
    """
    try:
        from sentence_transformers import SentenceTransformer
    except ModuleNotFoundError as e:
        print(f"[중단] E5 비교에 필요한 라이브러리가 없어요: {e.name}")
        print("       설치: python -m pip install sentence-transformers")
        return None
    print(f"E5 모델 불러오는 중: {E5_MODEL} (처음 한 번은 약 500MB를 내려받아요)")
    return SentenceTransformer(E5_MODEL, device="cpu")


def _embed_e5(model, texts: list[str]) -> np.ndarray:
    """글을 E5 벡터(384차원)로 바꾼다. DB에는 저장하지 않는다."""
    # 모델 카드: 분류용 특징으로 쓸 때는 모든 글 앞에 "query: "를 붙인다.
    inputs = [f"query: {t}" for t in texts]

    # E5는 512토큰까지만 읽고 뒤는 버린다. 몇 건이 잘리는지 미리 센다.
    limit = model.max_seq_length
    token_ids = model.tokenizer(inputs, truncation=False, verbose=False)["input_ids"]
    lengths = [len(ids) for ids in token_ids]
    n_cut = sum(n > limit for n in lengths)
    print(f"E5 입력 {len(inputs)}건 중 {limit}토큰을 넘어 뒷부분이 잘린 글: {n_cut}건 (가장 긴 글 {max(lengths)}토큰)")

    # normalize_embeddings=True: 벡터 길이를 1로 맞춘다 (OpenAI 임베딩도 길이가 1이라 조건이 같아짐)
    vectors = model.encode(inputs, normalize_embeddings=True, batch_size=16, show_progress_bar=False)
    print(f"E5 벡터 완성: {vectors.shape[0]}건 × {vectors.shape[1]}차원")
    return np.asarray(vectors, dtype=np.float32)


# ---------- LLM 기준서 적용 전/후 (선택 옵션 --llm) ----------

def _classify_with_llm(ids: list[int], use_guide: bool) -> list[str] | None:
    """평가할 글을 LLM으로 새로 분류해 topic만 돌려준다. DB에는 저장하지 않는다.

    끝까지 실패한 글이 있으면 점수가 왜곡되므로 None을 돌려주고 평가를 멈춘다.
    """
    name = LLM_AFTER_NAME if use_guide else LLM_BEFORE_NAME
    saved = {r[0]: r for r in get_items_for_reclassify()}
    topics = []
    for n, item_id in enumerate(ids, start=1):
        _, url, source_type, text, link_text, created_at = saved[item_id]
        item = RawTweetItem(source_type=source_type, url=url, created_at=created_at, text=text or "")
        for attempt in range(1, LLM_TRIES + 1):
            try:
                topics.append(classify_and_summarize(item, link_text or "", use_guide=use_guide).topic)
                break
            except Exception as e:
                if attempt == LLM_TRIES:
                    print(f"[중단] {name}: {n}번째 글 분류가 {LLM_TRIES}번 실패했어요. 원인: {type(e).__name__}")
                    return None
        if n % 10 == 0 or n == len(ids):
            print(f"{name} 분류 {n}/{len(ids)}", flush=True)
    return topics


# ---------- LSTM (선택 옵션 --lstm) ----------

def _lstm_ready() -> bool:
    """필요한 라이브러리가 있는지 먼저 확인한다. 없으면 안내만 하고 False."""
    for module, package in [("torch", "torch"), ("matplotlib", "matplotlib")]:
        try:
            __import__(module)
        except ModuleNotFoundError:
            print(f"[중단] LSTM 비교에 필요한 라이브러리가 없어요: {module}")
            print(f"       설치: python -m pip install {package}")
            return False
    return True


def _build_lstm(vocab_size: int, n_classes: int):
    """글자 번호 → Embedding → LSTM → 마지막 글자까지 읽은 기억 → 카테고리 점수."""
    import torch
    from torch import nn

    class LstmNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = nn.Embedding(vocab_size, LSTM_EMBED, padding_idx=0)
            self.lstm = nn.LSTM(LSTM_EMBED, LSTM_HIDDEN, batch_first=True)
            self.dropout = nn.Dropout(LSTM_DROPOUT)
            self.linear = nn.Linear(LSTM_HIDDEN, n_classes)

        def forward(self, x, lengths):  # x: [B, T] 글자 번호
            emb = self.dropout(self.embedding(x))  # [B, T, 64]
            output, _ = self.lstm(emb)  # [B, T, 64] 글자마다의 기억
            # 뒤쪽은 길이를 맞추려고 채운 빈칸(Padding)이라, 글마다 실제 마지막 글자 자리의 기억을 꺼낸다.
            # pack_padded_sequence로 얻는 h_n[-1]과 같은 값이고 CPU에서 더 빠르다.
            last = output[torch.arange(len(x)), lengths - 1]
            return self.linear(self.dropout(last))  # [B, 카테고리 수]

    return LstmNet()


class LstmClassifier:
    """scikit-learn 모델처럼 fit / predict로 쓰는 작은 LSTM 분류기.

    fit에는 학습 fold의 글만 들어온다. 그 안에서 다시 검증 글을 떼어 내므로
    시험 fold는 글자 사전에도, 멈출 epoch를 고르는 데에도 쓰이지 않는다.
    """

    def __init__(self):
        self.history: list[dict] = []  # epoch마다 학습/검증 loss, Accuracy, Macro-F1
        self.best_epoch = 0

    def _encode(self, texts: list[str]):
        """글을 글자 번호로 바꾼다. 0 = 빈칸(Padding), 1 = 사전에 없는 글자."""
        import torch

        ids = [[self.vocab.get(ch, 1) for ch in t[:LSTM_MAX_LEN]] or [1] for t in texts]
        lengths = torch.tensor([len(row) for row in ids])
        x = torch.zeros(len(ids), int(lengths.max()), dtype=torch.long)
        for i, row in enumerate(ids):
            x[i, : len(row)] = torch.tensor(row)
        return x, lengths

    def _measure(self, x, lengths, target) -> tuple[float, float, float]:
        """dropout을 끄고(eval) loss, Accuracy, Macro-F1을 잰다. 여기서는 배우지 않는다."""
        import torch

        self.net.eval()
        with torch.no_grad():
            logits = self.net(x, lengths)
            loss = torch.nn.functional.cross_entropy(logits, target).item()
        pred = logits.argmax(dim=1)
        return loss, accuracy_score(target, pred), f1_score(target, pred, average="macro", zero_division=0)

    def fit(self, texts: list[str], y):
        import torch

        torch.manual_seed(SEED)  # 같은 컴퓨터에서 다시 돌리면 같은 결과가 나오게
        self.classes = sorted(set(y))
        target = np.array([self.classes.index(label) for label in y])

        # 1) 학습 fold를 학습 글 80%와 검증 글 20%로 나눈다 (카테고리 비율 유지)
        n_valid = round(len(y) * LSTM_VALID_RATIO)
        can_stratify = min(Counter(y).values()) >= 2 and n_valid >= len(self.classes)
        tr, va = train_test_split(
            np.arange(len(y)), test_size=n_valid, random_state=SEED, stratify=target if can_stratify else None
        )

        # 2) 글자 사전은 학습 글로만 만든다. 한 번만 나온 글자는 '모르는 글자'로 둔다
        counts = Counter(ch for i in tr for ch in texts[i][:LSTM_MAX_LEN])
        self.vocab = {ch: k for k, ch in enumerate(sorted(c for c, n in counts.items() if n >= 2), start=2)}

        x_tr, len_tr = self._encode([texts[i] for i in tr])
        x_va, len_va = self._encode([texts[i] for i in va])
        y_tr, y_va = torch.tensor(target[tr]), torch.tensor(target[va])
        self.n_train, self.n_valid = len(tr), len(va)

        self.net = _build_lstm(len(self.vocab) + 2, len(self.classes))
        optimizer = torch.optim.AdamW(self.net.parameters(), lr=LSTM_LR, weight_decay=0.01)
        best_loss, best_state = float("inf"), None

        # 3) epoch = 학습 글을 한 바퀴 다 보는 것. 한 바퀴 돌 때마다 점수를 적어 둔다
        for epoch in range(1, LSTM_EPOCHS + 1):
            self.net.train()
            for batch in torch.randperm(len(tr)).split(LSTM_BATCH):
                optimizer.zero_grad()
                loss = torch.nn.functional.cross_entropy(self.net(x_tr[batch], len_tr[batch]), y_tr[batch])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)  # 한 번에 너무 크게 바뀌지 않게
                optimizer.step()

            train, valid = self._measure(x_tr, len_tr, y_tr), self._measure(x_va, len_va, y_va)
            self.history.append(
                {
                    "epoch": epoch,
                    "train_loss": train[0], "valid_loss": valid[0],
                    "train_acc": train[1], "valid_acc": valid[1],
                    "train_f1": train[2], "valid_f1": valid[2],
                }
            )
            if valid[0] < best_loss:
                best_loss, self.best_epoch = valid[0], epoch
                best_state = copy.deepcopy(self.net.state_dict())

        # 4) 마지막이 아니라 검증 loss가 가장 낮았던 때의 모델로 되돌린다
        self.net.load_state_dict(best_state)
        return self

    def predict(self, texts: list[str]):
        import torch

        self.net.eval()
        with torch.no_grad():
            pred = self.net(*self._encode(texts)).argmax(dim=1)
        return np.array([self.classes[k] for k in pred.tolist()], dtype=object)


def _report_lstm(fitted: list[LstmClassifier], y, stem: str):
    """LSTM의 epoch별 기록을 화면 요약, CSV, 그림 2장으로 남긴다. 글별 내용은 넣지 않는다."""
    print(f"\n[LSTM 학습 곡선] fold마다 {LSTM_EPOCHS} epoch, 학습 약 {fitted[0].n_train}건 / 검증 약 {fitted[0].n_valid}건")
    print(f"{'fold':>4}{'최저 epoch':>10} | {'그때 학습 loss':>10}{'검증 loss':>8} | {'마지막 학습 loss':>10}{'검증 loss':>8}")
    for k, m in enumerate(fitted, start=1):
        best, last = m.history[m.best_epoch - 1], m.history[-1]
        print(
            f"{k:>4}{m.best_epoch:>12} | {best['train_loss']:>14.3f}{best['valid_loss']:>11.3f}"
            f" | {last['train_loss']:>15.3f}{last['valid_loss']:>11.3f}"
        )
    keys = [key for key in fitted[0].history[0] if key != "epoch"]
    curves = {key: np.array([[h[key] for h in m.history] for m in fitted]) for key in keys}  # [fold, epoch]
    mean_best = int(curves["valid_loss"].mean(axis=0).argmin()) + 1
    print(f"{len(fitted)}개 fold 평균 곡선에서 검증 loss가 가장 낮은 epoch: {mean_best}")
    print(
        f"참고: 배우지 않고 찍을 때의 loss는 약 {np.log(len(set(y))):.2f}, "
        f"가장 많은 카테고리로만 답할 때의 Accuracy는 {max(Counter(y).values()) / len(y):.3f}"
    )
    if mean_best > LSTM_EPOCHS * 0.8:
        print("[주의] 검증 loss가 거의 끝까지 내려갔어요. 아직 과적합 전일 수 있으니 결과를 알려 주세요.")

    history_path = RESULT_DIR / f"{stem}_lstm_history.csv"
    with history_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["fold", "epoch", *keys])
        writer.writeheader()
        for k, m in enumerate(fitted, start=1):
            writer.writerows({"fold": k, **h} for h in m.history)
    mean_path = RESULT_DIR / f"{stem}_lstm_curve.png"
    fold_path = RESULT_DIR / f"{stem}_lstm_folds.png"
    _plot_lstm(curves, mean_best, [m.best_epoch for m in fitted], mean_path, fold_path)
    print(f"학습 곡선(평균): {mean_path}")
    print(f"학습 곡선(fold별 loss): {fold_path}")
    print(f"epoch별 숫자: {history_path}")


def _plot_lstm(curves: dict, mean_best: int, fold_best: list[int], mean_path: Path, fold_path: Path):
    import matplotlib

    matplotlib.use("Agg")  # 창을 띄우지 않고 파일로만 저장
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    installed = {f.name for f in font_manager.fontManager.ttflist}
    korean = [n for n in ("Malgun Gothic", "AppleGothic", "NanumGothic") if n in installed]
    ink, muted, grid = "#191919", "#666666", "#e6e6e6"
    blue, orange = "#257de0", "#f47230"
    style = {
        "font.family": [*korean, "DejaVu Sans"], "axes.unicode_minus": False,
        "text.color": ink, "axes.labelcolor": muted, "xtick.color": muted, "ytick.color": muted,
        "axes.edgecolor": grid, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": grid, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "axes.titlesize": 12, "axes.titlelocation": "left", "legend.frameon": False,
    }
    epochs = np.arange(1, curves["train_loss"].shape[1] + 1)

    def mark_best(ax, epoch):
        ax.axvline(epoch, color=muted, linewidth=1.2, linestyle="--")
        right = epoch > len(epochs) * 0.6  # 글자가 그림 밖으로 나가지 않게 반대쪽에 쓴다
        ax.annotate(
            f"{epoch} epoch", (epoch, 1), xycoords=("data", "axes fraction"),
            xytext=(-5 if right else 5, -4), textcoords="offset points",
            ha="right" if right else "left", va="top", color=ink, fontsize=10,
        )

    with plt.rc_context(style):
        # 그림 1: fold 평균(굵은 선)과 각 fold(흐린 선)
        fig, axes = plt.subplots(1, 3, figsize=(14, 4.8), layout="constrained")
        for ax, metric, title in zip(axes, ("loss", "acc", "f1"), ("Loss (낮을수록 좋음)", "Accuracy", "Macro-F1")):
            for part, color, label in (("train", blue, "학습 글"), ("valid", orange, "검증 글")):
                data = curves[f"{part}_{metric}"]
                ax.plot(epochs, data.T, color=color, linewidth=0.8, alpha=0.25)
                ax.plot(epochs, data.mean(axis=0), color=color, linewidth=2, label=label)
            ax.set(title=title, xlabel="epoch", xlim=(1, len(epochs)))
            ax.set_ylim(0, None if metric == "loss" else 1.12)
            mark_best(ax, mean_best)
        fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2)
        fig.suptitle(
            "LSTM 학습 곡선: 굵은 선은 fold 평균, 흐린 선은 각 fold, 점선은 평균 검증 loss가 가장 낮은 epoch",
            fontsize=12,
        )
        fig.savefig(mean_path, dpi=150)
        plt.close(fig)

        # 그림 2: fold마다 따로 본 loss
        n = len(fold_best)
        fig, axes = plt.subplots(1, n, figsize=(3.4 * n, 4), sharey=True, layout="constrained")
        for k, ax in enumerate(axes):
            ax.plot(epochs, curves["train_loss"][k], color=blue, linewidth=2, label="학습 글")
            ax.plot(epochs, curves["valid_loss"][k], color=orange, linewidth=2, label="검증 글")
            ax.set(title=f"fold {k + 1}", xlabel="epoch", xlim=(1, len(epochs)))
            ax.set_ylim(0, curves["valid_loss"].max() * 1.12)
            mark_best(ax, fold_best[k])
        axes[0].set_ylabel("loss")
        fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2)
        fig.suptitle("fold별 loss: 점선은 그 fold에서 검증 loss가 가장 낮은 epoch", fontsize=12)
        fig.savefig(fold_path, dpi=150)
        plt.close(fig)


def _models(use_e5: bool = False, use_lstm: bool = False) -> dict:
    models = {
        M2A_NAME: (
            "emb",
            lambda: LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SEED),
        ),
    }
    if use_e5:
        # M2a와 LR 설정까지 똑같고 임베딩만 다르다
        models[E5_NAME] = ("e5", models[M2A_NAME][1])
    if use_lstm:
        models[LSTM_NAME] = ("text", LstmClassifier)
    return models


def run_evaluation(use_e5: bool = False, use_lstm: bool = False, use_llm: bool = False):
    if use_lstm and not _lstm_ready():
        return
    e5_model = _load_e5() if use_e5 else None
    if use_e5 and e5_model is None:
        return

    rows = get_labeled_items()
    rows = [r for r in rows if r[5] is not None]  # 원문 임베딩 없는 글은 제외 (main 실행 시 채워짐)
    if len(rows) < 10:
        print(f"gold_topic이 있는 글이 {len(rows)}건뿐이라 평가하기엔 적어요. 라벨링 후 import 하세요.")
        return

    texts = [build_raw_text(t or "", lt or "") for _, t, lt, _, _, _ in rows]
    X_emb = np.array([json.loads(e) for *_, e in rows], dtype=np.float32)
    y_raw = [g for _, _, _, g, _, _ in rows]

    y, mapping = _merge_small_classes(y_raw)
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

    # LLM은 학습하지 않으므로 글마다 분류를 한 번만 구해 두고, 아래에서 같은 시험 fold로 채점한다
    llm_raw = {LLM_SAVED_NAME: [r[4] for r in rows]}
    if use_llm:
        ids = [r[0] for r in rows]
        print(f"LLM을 {len(ids) * 2}번 불러요 (기준서 적용 전/후 각 {len(ids)}건)")
        for name, use_guide in [(LLM_BEFORE_NAME, False), (LLM_AFTER_NAME, True)]:
            topics = _classify_with_llm(ids, use_guide)
            if topics is None:
                return
            llm_raw[name] = topics

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    models = _models(use_e5, use_lstm)
    vectors = {"emb": X_emb}
    if use_e5:
        vectors["e5"] = _embed_e5(e5_model, texts)
    lstm_fitted: list[LstmClassifier] = []  # fold마다 학습한 LSTM (학습 곡선용)
    if use_lstm:
        n_cut = sum(len(t) > LSTM_MAX_LEN for t in texts)
        print(f"LSTM 입력 {len(texts)}건 중 {LSTM_MAX_LEN}글자를 넘어 뒷부분을 읽지 않는 글: {n_cut}건")
    scores: dict[str, dict[str, list[float]]] = {name: {"acc": [], "f1": []} for name in [*models, *llm_raw]}
    # 혼동 행렬용: 각 글이 테스트 fold에 들어갔을 때의 예측 (out-of-fold)
    oof: dict[str, np.ndarray] = {name: np.empty(len(y), dtype=object) for name in models}
    for name, topics in llm_raw.items():
        oof[name] = np.array([mapping.get(t, t) for t in topics], dtype=object)

    for fold, (tr, te) in enumerate(skf.split(texts, y), start=1):
        for name, (kind, build) in models.items():
            model = build()
            if name == LSTM_NAME:
                print(f"LSTM 학습 중: fold {fold}/{n_splits}", flush=True)
                lstm_fitted.append(model)
            if kind == "text":
                model.fit([texts[i] for i in tr], y[tr])
                pred = model.predict([texts[i] for i in te])
            else:
                model.fit(vectors[kind][tr], y[tr])
                pred = model.predict(vectors[kind][te])
            oof[name][te] = pred
            scores[name]["acc"].append(accuracy_score(y[te], pred))
            scores[name]["f1"].append(f1_score(y[te], pred, average="macro", zero_division=0))
        for name in llm_raw:
            pred = oof[name][te]
            scores[name]["acc"].append(accuracy_score(y[te], pred))
            scores[name]["f1"].append(f1_score(y[te], pred, average="macro", zero_division=0))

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

    if use_e5:
        # 같은 글을 두 모델이 각각 맞혔는지 건수만 비교 (글별 내용은 출력하지 않음)
        ok_a, ok_e5 = oof[M2A_NAME] == y, oof[E5_NAME] == y
        print(
            f"\n[M2a(OpenAI) vs M2c(E5)] 둘 다 맞힘 {(ok_a & ok_e5).sum()}건, "
            f"OpenAI만 맞힘 {(ok_a & ~ok_e5).sum()}건, E5만 맞힘 {(~ok_a & ok_e5).sum()}건, "
            f"둘 다 틀림 {(~ok_a & ~ok_e5).sum()}건"
        )

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULT_DIR / f"task_a_{datetime.now():%y%m%d_%H%M}.csv"
    with out_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(out_rows[0]))
        writer.writeheader()
        writer.writerows(out_rows)
    print(f"\n결과 저장: {out_path}")

    if lstm_fitted:
        _report_lstm(lstm_fitted, y, out_path.stem)

    _save_confusion(rows, y_raw, y, oof, llm_raw, out_path.stem)


def _short(label: str) -> str:
    return label.split("/")[0]


def _print_confusion(title: str, gold: list[str], pred: list[str]):
    labels = [c for c in CATEGORIES if c in set(gold) | set(pred)]
    cm = confusion_matrix(gold, pred, labels=labels)
    print(f"\n[{title}] 행 = 정답(gold), 열 = 예측")
    print(" " * 8 + "".join(f"{_short(l):>6}" for l in labels))
    for l, row in zip(labels, cm):
        print(f"{_short(l):>8}" + "".join(f"{v:>6}" for v in row))


def _save_confusion(rows, y_raw, y, oof: dict, llm_raw: dict, stem: str):
    """혼동 행렬 출력 + CSV 저장, 틀린 글 목록 저장."""
    _print_confusion(f"{M2A_NAME} (병합 후 클래스)", list(y), list(oof[M2A_NAME]))
    # LLM은 학습을 안 하니 병합 전 원래 9개 카테고리 기준으로도 보여준다
    for name, topics in llm_raw.items():
        _print_confusion(f"{name} (병합 전 원래 카테고리)", list(y_raw), topics)

    cm_rows = []
    for name, pred in oof.items():
        for (g, p), n in Counter(zip(y, pred)).items():
            cm_rows.append({"model": name, "gold": g, "pred": p, "count": n, "correct": "Y" if g == p else ""})
    for name, topics in llm_raw.items():
        for (g, p), n in Counter(zip(y_raw, topics)).items():
            row = {"model": f"{name} (병합 전)", "gold": g, "pred": p, "count": n, "correct": "Y" if g == p else ""}
            cm_rows.append(row)

    wrong_rows = []
    for k, r in enumerate(rows):
        preds = {name: oof[name][k] for name in oof}
        if any(p != y[k] for p in preds.values()) or any(topics[k] != y_raw[k] for topics in llm_raw.values()):
            wrong_rows.append(
                {
                    "id": r[0],
                    "본문 미리보기": ((r[1] or "") + " " + (r[2] or ""))[:120].replace("\n", " "),
                    "gold (원래)": y_raw[k],
                    "gold (평가용)": y[k],
                    **{f"{name} (원래)": topics[k] for name, topics in llm_raw.items()},
                    **{f"{name} 예측": p for name, p in preds.items() if name not in llm_raw},
                }
            )

    for path, data in [
        (RESULT_DIR / f"{stem}_confusion.csv", cm_rows),
        (RESULT_DIR / f"{stem}_errors.csv", wrong_rows),
    ]:
        if not data:
            continue
        with path.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    print(f"\n혼동 행렬: {RESULT_DIR / (stem + '_confusion.csv')}")
    print(f"한 모델이라도 틀린 글 {len(wrong_rows)}건: {RESULT_DIR / (stem + '_errors.csv')}")


# ---------- 태스크 B 검색 평가 ----------

QUESTION_SHEET = LABEL_DIR / "task_b_questions.csv"


REVIEW_SHEET = LABEL_DIR / "task_b_review.csv"
REVIEW_COLUMNS = ["qid", "question", "정답", "구분", "id", "gold_topic", "본문 미리보기", "url"]


def export_review_sheet(force: bool = False):
    """질문마다 '현재 정답 글 + 같은 gold 주제의 다른 글'을 한 줄씩 펼친 검토 시트.

    후보는 검색 결과가 아니라 Jemma가 붙인 gold_topic으로만 고른다.
    (검색 모델이 찾은 글로 정답을 고르면 평가가 그 모델 쪽으로 기울기 때문)
    """
    if REVIEW_SHEET.exists() and not force:
        print(f"[중단] {REVIEW_SHEET} 가 이미 있습니다. 새로 만들려면 --force 를 붙이세요.")
        return
    items = _read_sheet(MAIN_SHEET)
    by_id = {int(r["id"]): r for r in items}
    questions = _read_sheet(QUESTION_SHEET)
    if any((q.get("use") or "").strip().upper() == "Y" for q in questions):
        questions = [q for q in questions if (q.get("use") or "").strip().upper() == "Y"]

    rows = []
    for q in questions:
        answers = [int(a) for a in q["answer_ids"].replace(",", ";").split(";") if a.strip()]
        topics = {(q.get("topic") or "").strip()} | {by_id[a]["gold_topic"].strip() for a in answers if a in by_id}
        candidates = [i for i, r in by_id.items() if r["gold_topic"].strip() in topics and i not in answers]
        for kind, id_list in [("현재 정답", answers), ("같은 주제 후보", sorted(candidates))]:
            for i in id_list:
                r = by_id.get(i, {})
                preview = ((r.get("tweet_text") or "") + " " + (r.get("link_text_preview") or "")).strip()
                rows.append(
                    {
                        "qid": q["qid"],
                        "question": q["question"],
                        "정답": "Y" if kind == "현재 정답" else "",
                        "구분": kind,
                        "id": i,
                        "gold_topic": r.get("gold_topic", ""),
                        "본문 미리보기": preview.replace("\n", " ")[:150] or "(본문 없음)",
                        "url": r.get("url", ""),
                    }
                )
    REVIEW_SHEET.parent.mkdir(parents=True, exist_ok=True)
    with REVIEW_SHEET.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=REVIEW_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"검토 시트 {len(rows)}줄 ({len(questions)}개 질문): {REVIEW_SHEET}")
    print("정답 칸: 맞는 글은 Y, 아닌 글은 비우기. 후보에 없는 글이 정답이면 그 질문 아래에 줄을 추가해 id와 Y만 적어도 돼요.")


def apply_review_sheet():
    if not REVIEW_SHEET.exists():
        print(f"{REVIEW_SHEET} 가 없습니다. 먼저 python -m src.evaluate review 를 실행하세요.")
        return
    answers: dict[str, list[int]] = {}
    for r in _read_sheet(REVIEW_SHEET):
        qid = (r.get("qid") or "").strip()
        if qid and (r.get("정답") or "").strip().upper() == "Y" and (r.get("id") or "").strip():
            answers.setdefault(qid, [])
            if int(r["id"]) not in answers[qid]:
                answers[qid].append(int(r["id"]))

    questions = _read_sheet(QUESTION_SHEET)
    backup = QUESTION_SHEET.with_name("task_b_questions_backup.csv")
    backup.write_bytes(QUESTION_SHEET.read_bytes())
    changed = 0
    for q in questions:
        if q["qid"] in answers:
            new = ";".join(str(i) for i in sorted(answers[q["qid"]]))
            if new != q["answer_ids"]:
                print(f"  {q['qid']} {q['question']}: {q['answer_ids']} → {new}")
                q["answer_ids"] = new
                changed += 1
    reviewed = {(r.get("qid") or "").strip() for r in _read_sheet(REVIEW_SHEET)}
    for q in questions:
        if q["qid"] in reviewed and q["qid"] not in answers:
            print(f"[주의] {q['qid']} {q['question']}: 정답 Y가 하나도 없어 기존 answer_ids를 그대로 뒀어요.")
    with QUESTION_SHEET.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(questions[0]))
        writer.writeheader()
        writer.writerows(questions)
    print(f"answer_ids 변경 {changed}개 질문. 이전 시트는 {backup} 에 백업했어요.")


def _cosine_rank(query: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """query와 가까운 순서대로 matrix의 행 번호를 돌려준다."""
    q = query / np.linalg.norm(query)
    m = matrix / np.linalg.norm(matrix, axis=1, keepdims=True)
    return np.argsort(-(m @ q))


def run_retrieval_eval():
    if not QUESTION_SHEET.exists():
        print(f"{QUESTION_SHEET} 가 없습니다.")
        return
    questions = _read_sheet(QUESTION_SHEET)
    if any((q.get("use") or "").strip().upper() == "Y" for q in questions):
        questions = [q for q in questions if (q.get("use") or "").strip().upper() == "Y"]
    print(f"질문 {len(questions)}개 사용 (use 칸에 Y가 하나도 없으면 전체 사용)")

    rows = get_retrieval_items()
    ids = [r[0] for r in rows]
    id_set = set(ids)
    llm_topics = np.array([r[1] for r in rows])
    emb_tagged = np.array([json.loads(r[4]) for r in rows], dtype=np.float32)
    emb_raw = np.array([json.loads(r[5]) for r in rows], dtype=np.float32)
    # '요약만' 임베딩은 DB에 없어서 평가할 때 제목+요약으로 새로 만든다 (글 수만큼 임베딩 1회 호출)
    emb_summary = np.array(embed_texts([f"제목: {r[2]}\n요약: {r[3]}" for r in rows]), dtype=np.float32)

    variants = {
        "원문(원문+링크 본문)": (emb_raw, False),
        "요약(제목+요약)": (emb_summary, False),
        "요약+태그(주제·키워드 포함)": (emb_tagged, False),
        "요약+태그+주제 필터": (emb_tagged, True),
    }

    q_embs = np.array(embed_texts([q["question"] for q in questions]), dtype=np.float32)
    results = {name: {"hit3": [], "hit5": [], "rr": []} for name in variants}
    detail_rows = []

    for q, q_emb in zip(questions, q_embs):
        answers = {int(a) for a in q["answer_ids"].replace(",", ";").split(";") if a.strip()}
        missing = answers - id_set
        if missing:
            print(f"[주의] {q['qid']}: 정답 id {sorted(missing)} 는 검색 대상에 없어 빼고 계산해요.")
        answers &= id_set
        if not answers:
            print(f"[건너뜀] {q['qid']}: 검색 대상에 정답 글이 없습니다.")
            continue

        detail = {"qid": q["qid"], "question": q["question"], "type": q.get("type", "")}
        for name, (matrix, use_filter) in variants.items():
            order = _cosine_rank(q_emb, matrix)
            if use_filter:
                topic = (q.get("topic") or "").strip()
                order = np.array([i for i in order if llm_topics[i] == topic])
            ranked_ids = [ids[i] for i in order]
            first = next((rank for rank, i in enumerate(ranked_ids, start=1) if i in answers), None)
            results[name]["hit3"].append(1.0 if first and first <= 3 else 0.0)
            results[name]["hit5"].append(1.0 if first and first <= 5 else 0.0)
            results[name]["rr"].append(1.0 / first if first else 0.0)
            detail[f"{name} 첫 정답 순위"] = first or "없음"
        detail_rows.append(detail)

    n = len(detail_rows)
    print(f"\n=== 태스크 B 결과 (질문 {n}개, 검색 대상 {len(ids)}건) ===")
    print(f"{'방식':<28}{'Hit@3':>8}{'Hit@5':>8}{'MRR':>8}")
    out_rows = []
    for name, r in results.items():
        h3, h5, mrr = np.mean(r["hit3"]), np.mean(r["hit5"]), np.mean(r["rr"])
        print(f"{name:<28}{h3:>8.3f}{h5:>8.3f}{mrr:>8.3f}")
        out_rows.append({"variant": name, "hit3": round(h3, 4), "hit5": round(h5, 4), "mrr": round(mrr, 4), "n_questions": n})

    # 질문 유형별 MRR (어떤 질문에서 약한지 보기용)
    print("\n질문 유형별 MRR:")
    types = sorted({d["type"] for d in detail_rows})
    for t in types:
        idx = [k for k, d in enumerate(detail_rows) if d["type"] == t]
        parts = ", ".join(f"{name.split('(')[0]} {np.mean([results[name]['rr'][k] for k in idx]):.2f}" for name in variants)
        print(f"  {t} ({len(idx)}개): {parts}")

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = f"{datetime.now():%y%m%d_%H%M}"
    for path, data in [
        (RESULT_DIR / f"task_b_{stamp}.csv", out_rows),
        (RESULT_DIR / f"task_b_{stamp}_by_question.csv", detail_rows),
    ]:
        with path.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    print(f"\n결과 저장: {RESULT_DIR / f'task_b_{stamp}.csv'} (질문별 순위: *_by_question.csv)")


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "export":
        export_sheets(force="--force" in sys.argv)
    elif command == "import":
        import_sheets()
    elif command == "run":
        run_evaluation(use_e5="--e5" in sys.argv, use_lstm="--lstm" in sys.argv, use_llm="--llm" in sys.argv)
    elif command == "review":
        export_review_sheet(force="--force" in sys.argv)
    elif command == "review-apply":
        apply_review_sheet()
    elif command == "rag":
        run_retrieval_eval()
    else:
        print(__doc__)
