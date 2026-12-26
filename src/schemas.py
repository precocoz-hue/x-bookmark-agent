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

SourceType = Literal["bookmark", "like", "retweet"]


class RawTweetItem(BaseModel):
    source_type: SourceType  # 처음 발견된 출처 (DB의 source_type 컬럼)
    source_types: list[SourceType] = Field(default_factory=list)  # 이 글이 들어 있던 모든 출처
    url: str
    created_at: Optional[str] = None
    text: str = ""
    external_links: list[str] = Field(default_factory=list)
    quoted_url: Optional[str] = None  # 인용한 X 게시물 주소 (bookmarks.json에만 있음)


class ClassifiedTweet(BaseModel):
    topic: TopicCategory = Field(
        ...,
        description="반드시 지정된 카테고리 목록 중 가장 알맞은 1개를 선택하세요.",
    )
    title: str = Field(..., max_length=80, description="핵심 내용을 한눈에 알 수 있는 한국어 제목")
    summary: str = Field(..., description="트윗과 외부 링크 내용을 종합한 2~3줄 한국어 요약")
    keywords: list[str] = Field(default_factory=list, description="핵심 키워드 3~5개")
    deadline_date: Optional[str] = Field(
        None,
        description=(
            "신청·응모·예약·할인 등 행동 마감일이 있으면 YYYY-MM-DD 형식. "
            "마감일이 여러 개면 가장 늦은 날짜. 마감이 없으면 null."
        ),
    )
