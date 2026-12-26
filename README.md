# x-bookmark-agent

X(트위터)에서 저장한 북마크·마음·리트윗을 모아 주제별로 분류하고, 나중에 다시 꺼내 볼 수 있게 돕는 개인 프로젝트입니다.

- **수집**: 브라우저 콘솔 스크립트로 화면에 보이는 글을 JSON으로 저장
- **분류·요약**: LLM이 9개 카테고리 중 하나를 고르고 제목, 요약, 키워드, 마감일을 추출
- **저장·검색**: PostgreSQL + pgvector에 임베딩과 함께 저장하고 유사도로 검색
- **리마인드**: 텔레그램으로 하루에 글을 최대 3개 보내기 (마감 알림은 별도)

## 폴더 구조

```
src/
  config.py      .env 설정 읽기
  schemas.py     카테고리 9개와 데이터 형식
  loader.py      data/의 JSON 읽기, 중복 제거
  processor.py   링크 본문 읽기, LLM 분류(기준서 포함), 임베딩
  db.py          PostgreSQL 저장과 조회
  main.py        실행 시작점 (저장, 재분류, 리마인드)
  evaluate.py    라벨링 시트, 분류 모델 비교, 검색 평가
  reminder.py    텔레그램 리마인드
scripts/
  x_collect.js          X 글 수집기 (브라우저 콘솔용)
  register_remind.ps1   매일 오전 8시 자동 실행 등록 (Windows)
docs/
  lstm_curve.png        LSTM 학습 곡선
data/                   글 본문, 라벨, 결과 (개인 데이터라 올리지 않음)
```

## 준비

1. PostgreSQL에 `x_bookmark_agent` 데이터베이스를 만들고 pgvector를 설치합니다.
2. 가상환경을 만들고 라이브러리를 설치합니다. (Windows bash 기준)

   ```bash
   python -m venv .venv
   source .venv/Scripts/activate
   python -m pip install -r requirements.txt
   ```

3. 프로젝트 폴더에 `.env` 파일을 만듭니다.

   ```
   DATABASE_URL=postgresql://사용자:비밀번호@localhost:5432/x_bookmark_agent
   OPENAI_API_KEY=
   TELEGRAM_BOT_TOKEN=
   TELEGRAM_CHAT_ID=
   ```

   텔레그램 두 줄은 리마인드를 쓸 때만 필요합니다.

4. `scripts/x_collect.js`로 모은 JSON을 `data/`에 넣습니다. 파일 이름은 `bookmarks`, `likes`, `retweets`로 시작해야 합니다.

## 실행

```bash
python -m src.main                  # 새 글 분류하고 DB에 저장
python -m src.main reclassify       # 저장된 글을 지금 지시문으로 다시 분류
python -m src.main remind preview   # 텔레그램으로 보낼 글 미리 보기
```

모델 비교는 라벨링을 마친 뒤 실행합니다.

```bash
python -m src.evaluate export       # 라벨링 시트 만들기
python -m src.evaluate import       # 채운 라벨을 DB에 저장
python -m src.evaluate run          # OpenAI 임베딩+LR, DB에 저장된 LLM 분류 채점
python -m src.evaluate run --e5     # + E5 임베딩+LR
python -m src.evaluate run --lstm   # + LSTM, 학습 곡선 그림
python -m src.evaluate run --llm    # + LLM 기준서 적용 전/후 (OpenAI 비용 발생)
python -m src.evaluate rag          # 검색 평가 (질문 시트 data/labels/task_b_questions.csv 필요)
```

## 분류 모델 비교

직접 라벨링한 글 144건을 층화 5-fold(seed 42)로 나눠 잰 결과입니다. 5건 미만인 카테고리(건강/운동, 경제/투자)는 일상/기타로 합쳤습니다.

| 모델 | Accuracy | Macro-F1 |
|---|---|---|
| LLM (기준서 적용 후) | 0.903 ± 0.034 | 0.899 ± 0.025 |
| LLM (기준서 적용 전) | 0.764 ± 0.095 | 0.771 ± 0.079 |
| OpenAI 임베딩 + LR | 0.625 ± 0.062 | 0.567 ± 0.094 |
| E5 임베딩 + LR | 0.556 ± 0.048 | 0.493 ± 0.087 |
| LSTM (글자 단위) | 0.236 ± 0.033 | 0.126 ± 0.043 |

- 기준서는 라벨링 기준을 글로 정리한 것으로, `processor.py`의 `CLASSIFICATION_GUIDE`에 있습니다.
- 기준서 규칙을 이 데이터를 보면서 다듬었기 때문에 적용 후 점수는 실제보다 높게 나왔을 수 있습니다. 새로 모은 글로 다시 확인해야 합니다.
- LLM은 전과 후를 한 번씩만 실행한 결과라, 다시 실행하면 조금 달라질 수 있습니다.
- LSTM은 글마다 앞 300글자만 읽고 학습 글의 20%를 검증용으로 떼어 두어, 다른 모델보다 적은 글로 배웠습니다.

### LSTM 학습 곡선

평균 검증 loss는 16 epoch에서 가장 낮았고, 그 뒤로는 학습 loss만 줄어드는 과적합이 나타났습니다.

![LSTM 학습 곡선](docs/lstm_curve.png)
