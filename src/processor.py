from urllib.parse import urlparse

import httpx
from bs4 import BeautifulSoup
from openai import OpenAI
from src.config import settings
from src.schemas import ClassifiedTweet, RawTweetItem

client = OpenAI(api_key=settings.OPENAI_API_KEY)

LINK_TEXT_MAX_CHARS = 2000  # 확정안: 모든 모델 입력 = 원문 + 링크 본문(2000자)
X_DOMAINS = {"x.com", "twitter.com", "www.x.com", "www.twitter.com", "mobile.twitter.com"}


def _is_x_url(url: str) -> bool:
    return urlparse(url).netloc.lower() in X_DOMAINS


def fetch_link_context(links: list[str]) -> tuple[str | None, str]:
    """첫 번째 외부 링크를 열어 (최종 URL, 링크 본문 텍스트 최대 2000자)를 돌려준다.

    - t.co 단축 주소는 follow_redirects로 최종 주소까지 따라간다.
    - 최종 주소가 x.com/twitter.com(사진·영상·다른 트윗)이면 본문을 읽을 수 없으므로 다음 링크를 시도한다.
    - 실패하면 본문은 빈 문자열로 둔다.
    """
    if not links:
        return None, ""

    first_url: str | None = None
    with httpx.Client(follow_redirects=True, timeout=5.0) as http:
        for target_url in links:
            try:
                resp = http.get(target_url, headers={"User-Agent": "Mozilla/5.0"})
            except Exception:
                first_url = first_url or target_url
                continue

            final_url = str(resp.url)
            first_url = first_url or final_url
            if _is_x_url(final_url):
                continue
            if "text/html" not in resp.headers.get("content-type", ""):
                return final_url, ""

            soup = BeautifulSoup(resp.text, "html.parser")
            title = soup.title.string.strip() if soup.title and soup.title.string else ""
            desc_tag = soup.find("meta", attrs={"name": "description"}) or soup.find(
                "meta", attrs={"property": "og:description"}
            )
            desc = (desc_tag.get("content") or "").strip() if desc_tag else ""
            paragraphs = " ".join(p.get_text(" ", strip=True) for p in soup.find_all("p"))
            link_text = f"제목: {title}\n설명: {desc}\n본문: {paragraphs}"
            return final_url, link_text[:LINK_TEXT_MAX_CHARS]

    return first_url, ""


# 라벨링 기준서(2026-12-23)의 카테고리 정의와 규칙. 기준서를 고치면 여기도 같이 고친다.
# 평가할 글의 정답이 새지 않도록 실제 글 내용, 글 id, 예시는 넣지 않는다.
CLASSIFICATION_GUIDE = """[주제(topic) 분류 기준]
저장한 사람이 "나중에 무엇을 하려고 이 글을 다시 찾을까?"를 기준으로 topic을 하나만 고르세요.
분위기나 말투가 아니라 글이 다루는 대상을 보세요.

카테고리 정의
- 맛집/카페/요리: 먹고 마시는 것이 핵심인 글. 가게, 메뉴, 디저트, 레시피 포함.
- 여행/장소: 먹는 것 말고 다른 이유로 가 보고 싶은 곳에 관한 글. 도시, 풍경, 명소, 계절 행사 포함.
- 디자인/영감: 모양, 색, 분위기를 참고하려고 저장한 글. 소품, 코디, 사진, 폰트, 배경화면, 영감을 떠올리는 사고법 포함.
- 건강/운동: 내 몸을 관리하는 방법에 관한 글. 운동, 스트레칭, 자세, 수면 포함.
- 경제/투자: 돈을 모으거나 불리거나 아끼는 일, 그리고 경제 소식에 관한 글.
- 생산성/툴: 일이나 생활을 더 쉽게 해 주는 도구와 방법에 관한 글. 휴대폰 기능 같은 생활 팁과 가전 후기 포함.
- 문화/콘텐츠: 보고, 읽고, 듣고, 응원하는 것에 관한 글. 영화, 책, 음악, 스포츠 경기와 선수 소식, 캐릭터, 밈, 공부 자료 포함.
- AI/개발: AI 모델과 기술, 프로그래밍에 관한 글. AI의 영향과 활용 뉴스 포함.
- 일상/기타: 위 8개에 들어가지 않는 글. 경품·설문 이벤트, 개인적인 이야기, 명언·마음가짐 글, 스킨케어·화장품 포함.

헷갈릴 때의 규칙
- 카페나 식당 방문이 목적이면 분위기나 전망이 좋아도 맛집/카페/요리.
- 직접 가서 보는 계절 행사나 장식은 여행/장소.
- 음식은 맛집/카페/요리, 그릇이나 잔은 디자인/영감.
- 예쁘거나 귀여워서 저장한 소품은 디자인/영감.
- 경기를 보는 글은 문화/콘텐츠, 내가 따라 하는 운동은 건강/운동.
- 캐릭터나 밈이 주인공인 웃긴 글은 문화/콘텐츠.
- 응모해서 경품을 받는 것이 목적이면 주최자나 주제와 상관없이(AI가 나와도) 일상/기타.
- 카드나 금융 상품의 혜택이면 여행용이어도 경제/투자.
- 여러 일에 쓰는 도구는 생산성/툴, 폰트 같은 디자인 재료는 디자인/영감.
- 사진을 예쁘게 찍거나 보정하는 법은 생산성/툴.
- 디자인을 만드는 도구나 코드는 AI/개발, 참고할 결과물이나 폰트는 디자인/영감.
- AI로 문서, 엑셀, 발표 자료 같은 일을 처리하는 법은 생산성/툴.
- AI의 영향, 걱정, 활용 뉴스는 AI가 이야기의 중심이면 AI/개발.
- 공부 자료와 공부법은 과목과 상관없이 문화/콘텐츠.
- 아이디어나 영감을 떠올리는 데 쓸 사고법은 디자인/영감, 명언이나 마음가짐 글은 일상/기타.
- 두 카테고리 사이에서 헷갈리면 더 가까운 쪽을 고르세요. 헷갈린다는 이유로 일상/기타를 고르지 마세요."""


def classify_and_summarize(item: RawTweetItem, link_text: str, use_guide: bool = True) -> ClassifiedTweet:
    """LLM으로 글을 분류하고 요약한다.

    use_guide=True: 라벨링 기준서를 지시문에 넣는다 (평소에 쓰는 방식).
    use_guide=False: 기준서를 뺀 예전 지시문. 기준서 적용 전과 후의 점수를 비교할 때만 쓴다.
    """
    guide = f"{CLASSIFICATION_GUIDE}\n\n" if use_guide else ""
    prompt = (
        "다음은 X(트위터)에서 저장한 게시물과 포함된 외부 링크 정보입니다.\n"
        "내용을 분석해 일관된 대표 주제(topic), 한국어 제목(title), 요약(summary), 키워드(keywords)를 추출하세요.\n"
        "신청·응모·예약 등 마감일이 적혀 있으면 deadline_date에 넣으세요. "
        "연도가 없으면 게시 날짜를 기준으로 가장 가까운 미래의 날짜로 판단하세요.\n\n"
        f"{guide}"
        f"[게시 날짜]\n{item.created_at or '(알 수 없음)'}\n\n"
        f"[트윗 본문]\n{item.text or '(본문 없음)'}\n\n"
        f"[외부 링크 정보]\n{link_text or '(외부 링크 없음)'}"
    )

    completion = client.chat.completions.parse(
        model=settings.LLM_MODEL,
        messages=[
            {"role": "system", "content": "당신은 정보를 주제별로 정확하게 분류하고 요약하는 지식 정리 전문가입니다."},
            {"role": "user", "content": prompt},
        ],
        response_format=ClassifiedTweet,
    )
    return completion.choices[0].message.parsed


def embed_text(text: str) -> list[float]:
    resp = client.embeddings.create(model=settings.EMBEDDING_MODEL, input=text)
    return resp.data[0].embedding


def embed_texts(texts: list[str]) -> list[list[float]]:
    """여러 문장을 한 번의 API 호출로 임베딩 (평가용)."""
    resp = client.embeddings.create(model=settings.EMBEDDING_MODEL, input=texts)
    return [d.embedding for d in sorted(resp.data, key=lambda d: d.index)]


def create_embedding(classified: ClassifiedTweet) -> list[float]:
    """LLM 요약 기반 임베딩 (기존 embedding 컬럼)."""
    embed_input = (
        f"주제: {classified.topic}\n제목: {classified.title}\n"
        f"요약: {classified.summary}\n키워드: {', '.join(classified.keywords)}"
    )
    return embed_text(embed_input)


def build_raw_text(tweet_text: str, link_text: str) -> str:
    """원문 + 링크 본문. 평가·원문 임베딩에서 공통으로 쓰는 입력."""
    return f"{tweet_text}\n\n{link_text}".strip()


def create_raw_embedding(tweet_text: str, link_text: str) -> list[float]:
    """원문 기반 임베딩 (embedding_raw 컬럼, 태스크 B의 원문 vs 요약 비교용)."""
    return embed_text(build_raw_text(tweet_text, link_text) or "(내용 없음)")
