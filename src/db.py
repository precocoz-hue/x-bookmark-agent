from datetime import date, datetime

import psycopg
from pgvector.psycopg import register_vector
from src.config import settings
from src.schemas import ClassifiedTweet, RawTweetItem

# 기존 테이블에 나중에 추가한 컬럼들. ADD COLUMN IF NOT EXISTS라서 기존 데이터는 그대로 남는다.
NEW_COLUMNS = {
    "source_types": "TEXT[]",
    "quoted_url": "TEXT",
    "link_text": "TEXT",  # 링크 본문 최대 2000자 ('' = 읽을 본문 없음, NULL = 아직 안 읽음)
    "embedding_raw": f"VECTOR({settings.EMBEDDING_DIM})",  # 원문+링크 본문 임베딩
    "deadline_date": "DATE",  # 리마인더: 마감 1일 전 알림
    "remind_count": "INTEGER DEFAULT 0",
    "last_reminded_at": "TIMESTAMPTZ",
    "snoozed_until": "TIMESTAMPTZ",  # 리마인더: [다음 주 재알림] = 7일 뒤
    "gold_topic": "TEXT",  # 평가용 사람이 직접 붙인 정답 카테고리
}


def get_connection():
    conn = psycopg.connect(settings.DATABASE_URL)
    register_vector(conn)
    return conn


def init_db():
    with psycopg.connect(settings.DATABASE_URL) as conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector;")
        conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS x_items (
                id SERIAL PRIMARY KEY,
                url TEXT UNIQUE NOT NULL,
                source_type TEXT NOT NULL,
                tweet_text TEXT,
                external_url TEXT,
                topic TEXT NOT NULL,
                title TEXT NOT NULL,
                summary TEXT NOT NULL,
                keywords TEXT[],
                embedding VECTOR({settings.EMBEDDING_DIM}),
                status TEXT DEFAULT 'unread',
                created_at TIMESTAMPTZ,
                saved_at TIMESTAMPTZ DEFAULT NOW()
            );
            """
        )
        for name, col_type in NEW_COLUMNS.items():
            conn.execute(f"ALTER TABLE x_items ADD COLUMN IF NOT EXISTS {name} {col_type};")
        conn.commit()
    print("DB 테이블 및 pgvector 초기화 완료. (새 컬럼 확인 완료, 기존 데이터 유지)")


def _parse_deadline(value: str | None) -> date | None:
    """LLM이 준 'YYYY-MM-DD' 문자열을 날짜로. 형식이 틀리면 None."""
    if not value:
        return None
    try:
        return date.fromisoformat(value.strip()[:10])
    except ValueError:
        return None


def item_exists(url: str) -> bool:
    with get_connection() as conn:
        row = conn.execute("SELECT 1 FROM x_items WHERE url = %s;", (url,)).fetchone()
        return row is not None


def needs_backfill(url: str) -> bool:
    """예전에 저장돼서 링크 본문이나 원문 임베딩이 비어 있는 글인지."""
    with get_connection() as conn:
        row = conn.execute(
            "SELECT 1 FROM x_items WHERE url = %s AND (link_text IS NULL OR embedding_raw IS NULL);",
            (url,),
        ).fetchone()
        return row is not None


def backfill_item(item: RawTweetItem, link_text: str, embedding_raw: list[float]):
    """기존 글에 새 컬럼 값만 채운다. topic/title/summary 등 기존 값은 건드리지 않는다."""
    with get_connection() as conn:
        conn.execute(
            """
            UPDATE x_items
            SET link_text = %s,
                embedding_raw = %s,
                source_types = %s,
                quoted_url = COALESCE(quoted_url, %s)
            WHERE url = %s;
            """,
            (link_text, embedding_raw, item.source_types, item.quoted_url, item.url),
        )
        conn.commit()


def save_item(
    item: RawTweetItem,
    external_url: str | None,
    link_text: str,
    classified: ClassifiedTweet,
    embedding: list[float],
    embedding_raw: list[float],
):
    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO x_items (
                url, source_type, source_types, tweet_text, external_url, quoted_url, link_text,
                topic, title, summary, keywords, deadline_date, embedding, embedding_raw, created_at
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (url) DO NOTHING;
            """,
            (
                item.url,
                item.source_type,
                item.source_types,
                item.text,
                external_url,
                item.quoted_url,
                link_text,
                classified.topic,
                classified.title,
                classified.summary,
                classified.keywords,
                _parse_deadline(classified.deadline_date),
                embedding,
                embedding_raw,
                item.created_at,
            ),
        )
        conn.commit()


def get_topic_summary():
    with get_connection() as conn:
        return conn.execute(
            "SELECT topic, COUNT(*) FROM x_items GROUP BY topic ORDER BY COUNT(*) DESC;"
        ).fetchall()


def search_similar(query_embedding: list[float], limit: int = 5, min_similarity: float = 0.40):
    with get_connection() as conn:
        return conn.execute(
            """
            SELECT topic, title, summary, url, 1 - (embedding <=> %s::vector) AS similarity
            FROM x_items
            WHERE 1 - (embedding <=> %s::vector) >= %s
            ORDER BY embedding <=> %s::vector
            LIMIT %s;
            """,
            (query_embedding, query_embedding, min_similarity, query_embedding, limit),
        ).fetchall()


# ---------- 라벨링·평가용 ----------

def get_items_for_labeling():
    """라벨링 시트용. LLM이 붙인 topic은 일부러 가져오지 않는다 (블라인드 라벨링)."""
    with get_connection() as conn:
        return conn.execute(
            "SELECT id, url, tweet_text, link_text, gold_topic FROM x_items ORDER BY id;"
        ).fetchall()


def set_gold_topics(pairs: list[tuple[int, str]]):
    """(id, gold_topic) 목록을 DB에 저장. 기존 글 내용은 건드리지 않고 gold_topic만 바꾼다."""
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.executemany("UPDATE x_items SET gold_topic = %s WHERE id = %s;", [(g, i) for i, g in pairs])
        conn.commit()


def get_labeled_items():
    """평가용. gold_topic이 있는 글만. 임베딩은 '[0.1, ...]' 텍스트로 받아서 파싱한다."""
    with get_connection() as conn:
        return conn.execute(
            """
            SELECT id, tweet_text, link_text, gold_topic, topic, embedding_raw::text
            FROM x_items
            WHERE gold_topic IS NOT NULL
            ORDER BY id;
            """
        ).fetchall()


def get_llm_topics() -> dict[int, str]:
    """LLM이 붙인 topic (gold 라벨과의 일치도 참고값 계산용)."""
    with get_connection() as conn:
        return dict(conn.execute("SELECT id, topic FROM x_items;").fetchall())


# ---------- 재분류용 ----------

def backup_table() -> str:
    """재분류 전에 x_items 전체를 복사해 둔다. 이름에 시각까지 넣어 실행할 때마다 따로 남긴다."""
    name = f"x_items_backup_{datetime.now():%y%m%d_%H%M%S}"
    with psycopg.connect(settings.DATABASE_URL) as conn:
        conn.execute(f"CREATE TABLE {name} AS SELECT * FROM x_items;")
        conn.commit()
    return name


def get_items_for_reclassify():
    """본문이나 링크 본문이 있는 글만 (이미지 전용 글은 제외)."""
    with get_connection() as conn:
        return conn.execute(
            """
            SELECT id, url, source_type, tweet_text, link_text, created_at::text
            FROM x_items
            WHERE COALESCE(tweet_text, '') <> '' OR COALESCE(link_text, '') <> ''
            ORDER BY id;
            """
        ).fetchall()


def update_classification(item_id: int, classified: ClassifiedTweet, embedding: list[float]):
    """LLM 결과 컬럼만 새로 덮어쓴다. 원문·링크 본문·gold_topic·원문 임베딩은 그대로."""
    with get_connection() as conn:
        conn.execute(
            """
            UPDATE x_items
            SET topic = %s, title = %s, summary = %s, keywords = %s,
                deadline_date = %s, embedding = %s
            WHERE id = %s;
            """,
            (
                classified.topic,
                classified.title,
                classified.summary,
                classified.keywords,
                _parse_deadline(classified.deadline_date),
                embedding,
                item_id,
            ),
        )
        conn.commit()


def get_retrieval_items():
    """태스크 B 검색 평가용. 원문 임베딩이 있는 글(이미지 전용 제외)만."""
    with get_connection() as conn:
        return conn.execute(
            """
            SELECT id, topic, title, summary, embedding::text, embedding_raw::text
            FROM x_items
            WHERE embedding_raw IS NOT NULL AND embedding IS NOT NULL
            ORDER BY id;
            """
        ).fetchall()


# ---------- 텔레그램 리마인드용 ----------
# 날짜는 모두 한국 날짜로 바꿔서 비교한다.

def get_reminder_candidates() -> list[dict]:
    """아직 안 읽은 글(unread)과 미룬 글(snoozed)을 오래된 순서로. 읽기만 하고 DB는 바꾸지 않는다."""
    with get_connection() as conn:
        cur = conn.execute(
            """
            SELECT id, url, COALESCE(NULLIF(gold_topic, ''), topic) AS topic, title, summary, status, deadline_date,
                   (COALESCE(created_at, saved_at) AT TIME ZONE 'Asia/Seoul')::date AS posted_on,
                   COALESCE(remind_count, 0) AS remind_count,
                   (last_reminded_at AT TIME ZONE 'Asia/Seoul')::date AS last_reminded_on,
                   (snoozed_until AT TIME ZONE 'Asia/Seoul')::date AS snoozed_until_on
            FROM x_items
            WHERE COALESCE(status, 'unread') IN ('unread', 'snoozed')
            ORDER BY COALESCE(created_at, saved_at), id;
            """
        )
        names = [c.name for c in cur.description]
        return [dict(zip(names, row)) for row in cur.fetchall()]


def count_daily_sent(today: date) -> int:
    """오늘 이미 보낸 글 수. 마감 알림(오늘·내일 마감)은 하루 3개에 넣지 않으므로 뺀다."""
    with get_connection() as conn:
        return conn.execute(
            """
            SELECT COUNT(*) FROM x_items
            WHERE (last_reminded_at AT TIME ZONE 'Asia/Seoul')::date = %s
              AND (deadline_date IS NULL OR deadline_date NOT BETWEEN %s AND %s + 1);
            """,
            (today, today, today),
        ).fetchone()[0]


def get_topic_history(today: date) -> tuple[dict[str, date], str | None]:
    """(카테고리별 마지막 발송일, 오늘 이미 정해진 카테고리). 마감 알림은 카테고리 순서와 상관없어서 뺀다."""
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT topic, MAX(sent_on), COUNT(*) FILTER (WHERE sent_on = %s AND remind_count = 1)
            FROM (
                SELECT COALESCE(NULLIF(gold_topic, ''), topic) AS topic, remind_count, deadline_date,
                       (last_reminded_at AT TIME ZONE 'Asia/Seoul')::date AS sent_on
                FROM x_items
                WHERE last_reminded_at IS NOT NULL
            ) AS sent
            WHERE deadline_date IS NULL OR sent_on NOT BETWEEN deadline_date - 1 AND deadline_date
            GROUP BY topic
            ORDER BY 3 DESC;
            """,
            (today,),
        ).fetchall()
    todays = rows[0][0] if rows and rows[0][2] > 0 else None
    return {topic: sent_on for topic, sent_on, _ in rows}, todays


def mark_reminded(item_id: int):
    """텔레그램 전송에 성공한 글만 '보냄'으로 기록한다."""
    with get_connection() as conn:
        conn.execute(
            """
            UPDATE x_items
            SET remind_count = COALESCE(remind_count, 0) + 1, last_reminded_at = NOW(),
                status = 'unread', snoozed_until = NULL
            WHERE id = %s;
            """,
            (item_id,),
        )
        conn.commit()


def set_item_status(item_id: int, status: str, snooze_days: int | None = None) -> bool:
    """버튼 결과 저장. 글은 지우지 않고 상태만 바꾼다. 해당 글이 없으면 False."""
    with get_connection() as conn:
        cur = conn.execute(
            "UPDATE x_items SET status = %s, snoozed_until = NOW() + %s * INTERVAL '1 day' WHERE id = %s;",
            (status, snooze_days, item_id),
        )
        conn.commit()
        return cur.rowcount == 1


def get_archived_items() -> list[tuple[int, str]]:
    """알림을 멈춘 글의 (id, 제목)."""
    with get_connection() as conn:
        return conn.execute("SELECT id, title FROM x_items WHERE status = 'archived' ORDER BY id;").fetchall()


def restore_item(item_id: int) -> bool:
    """알림을 멈춘 글만 다시 받기로 되돌린다. 읽음 완료한 글은 건드리지 않는다."""
    with get_connection() as conn:
        cur = conn.execute(
            "UPDATE x_items SET status = 'unread' WHERE id = %s AND status = 'archived';", (item_id,)
        )
        conn.commit()
        return cur.rowcount == 1
