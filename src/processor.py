import httpx
from bs4 import BeautifulSoup
from openai import OpenAI
from src.config import settings
from src.schemas import ClassifiedTweet, RawTweetItem

client = OpenAI(api_key=settings.OPENAI_API_KEY)


def fetch_link_context(links: list[str]) -> tuple[str | None, str]:
    if not links:
        return None, ""

    target_url = links[0]
    try:
        with httpx.Client(follow_redirects=True, timeout=5.0) as http:
            resp = http.get(target_url, headers={"User-Agent": "Mozilla/5.0"})
            final_url = str(resp.url)
            if "text/html" not in resp.headers.get("content-type", ""):
                return final_url, ""

            soup = BeautifulSoup(resp.text, "html.parser")
            title = soup.title.string.strip() if soup.title and soup.title.string else ""
            desc_tag = soup.find("meta", attrs={"name": "description"})
            desc = desc_tag.get("content", "").strip() if desc_tag else ""
            paragraphs = " ".join(p.get_text(" ", strip=True) for p in soup.find_all("p")[:5])
            context = f"제목: {title}\n설명: {desc}\n본문 일부: {paragraphs[:800]}"
            return final_url, context
    except Exception:
        return target_url, ""


def classify_and_summarize(item: RawTweetItem, link_context: str) -> ClassifiedTweet:
    prompt = (
        "다음은 X(트위터)에서 저장한 게시물과 포함된 외부 링크 정보입니다.\n"
        "내용을 분석해 일관된 대표 주제(topic), 한국어 제목(title), 요약(summary), 키워드(keywords)를 추출하세요.\n\n"
        f"[트윗 본문]\n{item.text or '(본문 없음)'}\n\n"
        f"[외부 링크 정보]\n{link_context or '(외부 링크 없음)'}"
    )

    completion = client.beta.chat.completions.parse(
        model=settings.LLM_MODEL,
        messages=[
            {"role": "system", "content": "당신은 정보를 주제별로 정확하게 분류하고 요약하는 지식 정리 전문가입니다."},
            {"role": "user", "content": prompt},
        ],
        response_format=ClassifiedTweet,
    )
    return completion.choices[0].message.parsed


def create_embedding(classified: ClassifiedTweet) -> list[float]:
    embed_text = f"주제: {classified.topic}\n제목: {classified.title}\n요약: {classified.summary}\n키워드: {', '.join(classified.keywords)}"
    resp = client.embeddings.create(
        model=settings.EMBEDDING_MODEL,
        input=embed_text,
    )
    return resp.data[0].embedding