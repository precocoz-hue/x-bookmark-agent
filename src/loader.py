import json
from pathlib import Path
from src.schemas import RawTweetItem

FILE_MAP = {
    "bookmark": "bookmarks.json",
    "like": "likes.json",
    "retweet": "retweets.json",
}


def load_all_archives(data_dir: str = "data") -> list[RawTweetItem]:
    base = Path(data_dir)
    seen_urls: dict[str, RawTweetItem] = {}

    for source_type, filename in FILE_MAP.items():
        path = base / filename
        if not path.exists():
            print(f"[건너뜀] 파일 없음: {path}")
            continue

        with path.open("r", encoding="utf-8") as f:
            records = json.load(f)

        for row in records:
            url = row.get("url")
            if not url or url in seen_urls:
                continue

            seen_urls[url] = RawTweetItem(
                source_type=source_type,
                url=url,
                created_at=row.get("createdAt") or row.get("created_at"),
                text=row.get("text", ""),
                external_links=row.get("externalLinks") or row.get("external_links") or [],
            )

    items = list(seen_urls.values())
    print(f"총 {len(items)}개의 고유 게시물을 불러왔습니다.")
    return items