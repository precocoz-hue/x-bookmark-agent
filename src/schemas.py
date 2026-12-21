from typing import Literal, Optional
from pydantic import BaseModel, Field

TopicCategory = Literal[
    "맛집/카페/요리",
    "여행/장소",
    "디자인/영감",
    "건강/운동",
    "경제/투자",
    "생산성/툴",
    "문화/콘텐츠",
    "AI/개발",
    "일상/기타",
]


class RawTweetItem(BaseModel):
    source_type: Literal["bookmark", "like", "retweet"]
    url: str
    created_at: Optional[str] = None
    text: str = ""
    external_links: list[str] = Field(default_factory=list)


class ClassifiedTweet(BaseModel):
    topic: TopicCategory = Field(
        ...,
        description="반드시 지정된 카테고리 목록 중 가장 알맞은 1개를 선택하세요.",
    )
    title: str = Field(..., max_length=80, description="핵심 내용을 한눈에 알 수 있는 한국어 제목")
    summary: str = Field(..., description="트윗과 외부 링크 내용을 종합한 2~3줄 한국어 요약")
    keywords: list[str] = Field(default_factory=list, description="핵심 키워드 3~5개")