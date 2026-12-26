import sys
from datetime import datetime
from pathlib import Path

from src.db import (
    backfill_item,
    backup_table,
    get_items_for_reclassify,
    get_topic_summary,
    init_db,
    item_exists,
    needs_backfill,
    save_item,
    search_similar,
    update_classification,
)
from src.loader import load_all_archives
from src.schemas import RawTweetItem
from src.processor import (
    classify_and_summarize,
    create_embedding,
    create_raw_embedding,
    embed_text,
    fetch_link_context,
)

MAX_ITEMS = None  # None = 전체. 테스트할 때는 3 같은 숫자로 바꿔서 일부만 돌려 보세요


def run():
    init_db()
    items = load_all_archives("data")
    if MAX_ITEMS:
        items = items[:MAX_ITEMS]

    counts = {"saved": 0, "backfilled": 0, "skipped": 0, "media_only": 0, "failed": 0}
    failed_urls: list[str] = []

    for idx, item in enumerate(items, start=1):
        prefix = f"[{idx}/{len(items)}]"

        # text와 external_links가 모두 비어 있으면 LLM 호출 없이 건너뛰기
        if not item.text.strip() and not item.external_links:
            print(f"{prefix} 이미지/미디어 전용 게시물, 건너뜀: {item.url}")
            counts["media_only"] += 1
            continue

        # 게시물 하나가 실패해도 나머지는 계속 진행
        try:
            if item_exists(item.url):
                if needs_backfill(item.url):
                    # 예전에 저장된 글: LLM 호출 없이 링크 본문과 원문 임베딩만 채움
                    _, link_text = fetch_link_context(item.external_links)
                    backfill_item(item, link_text, create_raw_embedding(item.text, link_text))
                    print(f"{prefix} 기존 글에 새 컬럼 채움: {item.url}")
                    counts["backfilled"] += 1
                else:
                    print(f"{prefix} 이미 저장됨, 건너뜀: {item.url}")
                    counts["skipped"] += 1
                continue

            ext_url, link_text = fetch_link_context(item.external_links)
            classified = classify_and_summarize(item, link_text)
            embedding = create_embedding(classified)
            embedding_raw = create_raw_embedding(item.text, link_text)
            save_item(item, ext_url, link_text, classified, embedding, embedding_raw)
            deadline = f" (마감 {classified.deadline_date})" if classified.deadline_date else ""
            print(f"{prefix} 저장 완료 -> [{classified.topic}] {classified.title}{deadline}")
            counts["saved"] += 1
        except Exception as e:
            print(f"{prefix} 실패, 다음 글로 넘어감: {item.url}\n    원인: {type(e).__name__}: {e}")
            counts["failed"] += 1
            failed_urls.append(item.url)

    print(
        f"\n=== 실행 결과 ===\n새로 저장 {counts['saved']} / 기존 글 보강 {counts['backfilled']} / "
        f"이미 있음 {counts['skipped']} / 미디어 전용 {counts['media_only']} / 실패 {counts['failed']}"
    )
    for url in failed_urls:
        print(f"  실패: {url}")

    print("\n=== 주제별 저장 현황 ===")
    for topic, count in get_topic_summary():
        print(f"- {topic}: {count}건")

    # 내 데이터에 맞는 주제로 검색 테스트
    test_query = "뉴욕"
    results = search_similar(embed_text(test_query), limit=5, min_similarity=0.40)

    print(f"\n=== '{test_query}' 검색 결과 ===")
    if not results:
        print("관련된 저장글을 찾지 못했습니다.")
    else:
        for topic, title, summary, url, sim in results:
            print(f"[{topic}] {title} (유사도: {sim:.3f})\n  요약: {summary}\n  링크: {url}")


def reclassify_all():
    """이미 저장된 글을 지금의 9개 카테고리 프롬프트로 다시 분류한다.

    - 시작 전에 x_items_backup_날짜_시각 테이블로 전체 백업
    - 입력은 DB에 저장된 원문 + 링크 본문 (크롤링 다시 안 함)
    - topic/title/summary/keywords/deadline_date/embedding(요약 임베딩)만 갱신
    - 글별 분류는 화면에 안 보이고 로그 파일에만 남는다 (재라벨링 전에 보지 않기 위해)
    """
    init_db()
    backup = backup_table()
    print(f"백업 완료: {backup} (문제가 생기면 이 테이블에서 되살릴 수 있어요)")

    rows = get_items_for_reclassify()
    ok, failed = 0, []
    log_path = Path("data/results") / f"reclassify_{datetime.now():%y%m%d_%H%M%S}_log.txt"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log = log_path.open("w", encoding="utf-8")
    print(f"{len(rows)}건 재분류 시작 (글별 결과는 {log_path} 에만 저장)")
    for idx, (item_id, url, source_type, text, link_text, created_at) in enumerate(rows, start=1):
        prefix = f"[{idx}/{len(rows)}]"
        try:
            item = RawTweetItem(source_type=source_type, url=url, created_at=created_at, text=text or "")
            classified = classify_and_summarize(item, link_text or "")
            update_classification(item_id, classified, create_embedding(classified))
            log.write(f"{prefix} id={item_id} -> [{classified.topic}] {classified.title}\n")
            ok += 1
        except Exception as e:
            log.write(f"{prefix} 실패 id={item_id}: {type(e).__name__}: {e}\n")
            print(f"{prefix} 실패: {type(e).__name__}")
            failed.append(item_id)
        log.flush()
        if idx % 10 == 0 or idx == len(rows):
            print(f"진행 {idx}/{len(rows)} (성공 {ok} / 실패 {len(failed)})", flush=True)
    log.close()

    print(f"\n재분류 완료 {ok}건 / 실패 {len(failed)}건")
    print("\n=== 주제별 저장 현황 ===")
    for topic, count in get_topic_summary():
        print(f"- {topic}: {count}건")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "reclassify":
        reclassify_all()
    elif len(sys.argv) > 1 and sys.argv[1] == "remind":
        from src.reminder import main as remind_main

        remind_main(sys.argv[2:])
    else:
        run()
