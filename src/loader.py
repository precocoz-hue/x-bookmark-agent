import json
import re
from pathlib import Path
from src.schemas import RawTweetItem

# 기존 파일(likes.json)과 새로 모은 파일(likes_261223_1530.json)을 모두 읽는다
FILE_MAP = {
    "bookmark": "bookmarks*.json",
    "like": "likes*.json",
    "retweet": "retweets*.json",
}

URL_PATTERN = re.compile(r"https?://\S+")
STATUS_PATTERN = re.compile(r"/status/(\d+)")


def extract_links(row: dict) -> list[str]:
    """externalLinks 필드가 있으면 그대로 쓰고, 없으면(bookmarks.json) 본문에서 URL을 뽑는다."""
    links = row.get("externalLinks") or row.get("external_links")
    if links:
        return links
    text = row.get("text") or ""
    return [u.rstrip(".,)]}>\"'") for u in URL_PATTERN.findall(text)]


def tweet_key(url: str) -> str:
    """같은 글인지 비교할 키. 작성자가 아이디를 바꾸면 URL이 달라지므로 글 번호로 비교한다."""
    match = STATUS_PATTERN.search(url)
    return match.group(1) if match else url


def find_archive_files(base: Path) -> list[tuple[str, Path]]:
    """(출처, 파일) 목록. DB에 저장된 URL이 유지되도록 기존 파일(likes.json 등)을 먼저 읽는다."""
    files = []
    for source_type, pattern in FILE_MAP.items():
        paths = sorted(base.glob(pattern))
        if not paths:
            print(f"[건너뜀] 파일 없음: {base / pattern}")
        files.extend((source_type, path) for path in paths)
    return sorted(files, key=lambda f: f[1].name != FILE_MAP[f[0]].replace("*", ""))


def load_all_archives(data_dir: str = "data") -> list[RawTweetItem]:
    seen: dict[str, RawTweetItem] = {}

    for source_type, path in find_archive_files(Path(data_dir)):
        with path.open("r", encoding="utf-8") as f:
            records = json.load(f)
        print(f"[읽음] {path.name}: {len(records)}건")

        for row in records:
            url = row.get("url")
            if not url:
                continue

            existing = seen.get(tweet_key(url))
            if existing:
                # 이미 본 글이면 출처만 추가 (예: 마음 + 리트윗)
                if source_type not in existing.source_types:
                    existing.source_types.append(source_type)
                # 잘린 본문과 전체 본문이 둘 다 있으면 긴 쪽을 쓰고, 링크는 비어 있을 때만 채운다
                links = extract_links(row)
                if len(row.get("text") or "") > len(existing.text):
                    existing.text = row["text"]
                    existing.external_links = links or existing.external_links
                elif not existing.external_links:
                    existing.external_links = links
                continue

            seen[tweet_key(url)] = RawTweetItem(
                source_type=source_type,
                source_types=[source_type],
                url=url,
                created_at=row.get("createdAt") or row.get("created_at"),
                text=row.get("text") or "",
                external_links=extract_links(row),
                quoted_url=row.get("quotedUrl") or row.get("quoted_url"),
            )

    items = list(seen.values())
    multi = sum(1 for it in items if len(it.source_types) > 1)
    print(f"총 {len(items)}개의 고유 게시물을 불러왔습니다. (여러 출처에 겹친 글: {multi}개)")
    return items
