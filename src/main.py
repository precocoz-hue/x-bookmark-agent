from src.config import settings
from src.db import get_topic_summary, init_db, item_exists, save_item, search_similar
from src.loader import load_all_archives
from src.processor import classify_and_summarize, client, create_embedding, fetch_link_context

MAX_ITEMS = None


def run():
    init_db()
    items = load_all_archives("data")
    if MAX_ITEMS:
        items = items[:MAX_ITEMS]

    for idx, item in enumerate(items, start=1):
        # text와 external_links가 모두 비어 있으면 LLM 호출 없이 건너뛰기
        if not item.text.strip() and not item.external_links:
            print(f"[{idx}/{len(items)}] 이미지/미디어 전용 게시물, 건너뜀: {item.url}")
            continue

        if item_exists(item.url):
            print(f"[{idx}/{len(items)}] 이미 저장됨, 건너뜀: {item.url}")
            continue

        ext_url, link_context = fetch_link_context(item.external_links)
        classified = classify_and_summarize(item, link_context)
        embedding = create_embedding(classified)
        save_item(item, ext_url, classified, embedding)
        print(f"[{idx}/{len(items)}] 저장 완료 -> [{classified.topic}] {classified.title}")

    print("\n=== 주제별 저장 현황 ===")
    for topic, count in get_topic_summary():
        print(f"- {topic}: {count}건")

    # 내 데이터에 맞는 주제로 검색 테스트
    test_query = "뉴욕"
    q_emb = client.embeddings.create(model=settings.EMBEDDING_MODEL, input=test_query).data[0].embedding
    results = search_similar(q_emb, limit=5, min_similarity=0.40)

    print(f"\n=== '{test_query}' 검색 결과 ===")
    if not results:
        print("관련된 저장글을 찾지 못했습니다.")
    else:
        for topic, title, summary, url, sim in results:
            print(f"[{topic}] {title} (유사도: {sim:.3f})\n  요약: {summary}\n  링크: {url}")


if __name__ == "__main__":
    run()