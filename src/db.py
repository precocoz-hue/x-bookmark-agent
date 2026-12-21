import psycopg
from pgvector.psycopg import register_vector
from src.config import settings
from src.schemas import ClassifiedTweet, RawTweetItem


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
        conn.commit()
    print("DB 테이블 및 pgvector 초기화 완료.")


def item_exists(url: str) -> bool:
    with get_connection() as conn:
        row = conn.execute("SELECT 1 FROM x_items WHERE url = %s;", (url,)).fetchone()
        return row is not None


def save_item(
    item: RawTweetItem,
    external_url: str | None,
    classified: ClassifiedTweet,
    embedding: list[float],
):
    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO x_items (url, source_type, tweet_text, external_url, topic, title, summary, keywords, embedding, created_at)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (url) DO NOTHING;
            """,
            (
                item.url,
                item.source_type,
                item.text,
                external_url,
                classified.topic,
                classified.title,
                classified.summary,
                classified.keywords,
                embedding,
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