"""텔레그램 리마인드.

python -m src.main remind preview         보낼 글 미리 보기 (전송도 DB 변경도 없음)
python -m src.main remind chat-id         내 채팅 번호 알아내기 (처음 한 번)
python -m src.main remind send --limit 1  최대 1건만 보내기 (테스트)
python -m src.main remind send            오늘 보낼 글 모두 보내기
python -m src.main remind listen          버튼 누름을 바로 처리 (Ctrl+C로 끄기)
python -m src.main remind list            앞으로 받을 글의 번호와 제목 보기 (전송도 DB 변경도 없음)
python -m src.main remind skip 12 34      받고 싶지 않은 글 빼기 (글과 라벨은 DB에 남음)
python -m src.main remind unskip 12       뺀 글을 다시 받기
python -m src.main remind daily           매일 자동 실행용 (결과는 data/logs/remind_log.txt에 기록)
"""

import argparse
import csv
import io
import logging
import secrets
import sys
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import httpx

from src.config import settings
from src.db import (
    count_daily_sent,
    get_archived_items,
    get_reminder_candidates,
    get_topic_history,
    mark_reminded,
    restore_item,
    set_item_status,
)

KST = timezone(timedelta(hours=9))
API_BASE = "https://api.telegram.org"

DAILY_LIMIT = 3  # 마감 알림을 뺀 하루 최대 개수
SNOOZE_DAYS = 7  # "나중에"를 누르면 며칠 뒤에 다시 보낼지
RESEND_AFTER_DAYS = 7  # 버튼을 안 누른 글을 다시 보내기까지 최소 간격
MAX_REMIND_COUNT = 3  # 버튼을 안 누른 글은 최대 3번까지만 보냄
SUMMARY_MAX_CHARS = 700

# 재라벨링할 글은 카테고리가 미리 보이지 않게, 이 시트의 gold_topic 칸이 다 채워질 때까지 보내지 않는다
RELABEL_SHEET = Path("data/labels/labels_relabel_20.csv")

# 매일 자동 실행(daily) 설정
LOG_PATH = Path("data/logs/remind_log.txt")
EARLIEST_HOUR = 7  # 한국 시간으로 이 시각 전에는 보내지 않고 목록만 기록
DAILY_TRIES = 3  # 인터넷이나 DB가 아직 준비되지 않았을 때 다시 해 보는 횟수
RETRY_WAIT_SECONDS = 300

# 버튼 이름표: 코드 -> (버튼 글자, DB에 저장할 status, 미룰 날수)
BUTTONS = {
    "read": ("읽음 완료", "read", None),
    "snooze": ("나중에", "snoozed", SNOOZE_DAYS),
    "archive": ("그만 받기", "archived", None),
}

# httpx 기록에는 토큰이 든 주소가 찍힐 수 있어서 꺼 둔다
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)


# ---------- 1. 보낼 글 고르기 ----------

def held_ids() -> set[int]:
    """재라벨링이 끝나지 않았으면 그 시트의 글 번호들, 끝났으면 빈 집합."""
    if not RELABEL_SHEET.exists():
        return set()
    try:
        raw = RELABEL_SHEET.read_bytes()
    except OSError:
        raise TelegramError(f"{RELABEL_SHEET}를 읽지 못했어요. 엑셀에서 열려 있으면 닫아 주세요.") from None
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:  # 엑셀에서 일반 CSV로 저장하면 cp949가 된다
        text = raw.decode("cp949")
    rows = [row for row in csv.DictReader(io.StringIO(text)) if (row.get("id") or "").strip()]
    if all((row.get("gold_topic") or "").strip() for row in rows):
        return set()
    return {int(row["id"]) for row in rows}


def choose_topic(fresh: list[dict], repeat: list[dict], history: dict[str, date], todays: str | None) -> str | None:
    """오늘의 카테고리. 보낸 지 가장 오래된 카테고리를 고르고, 같으면 더 오래된 글이 있는 쪽."""
    if todays:  # 오늘 이미 보낸 카테고리가 있으면 하루 동안 그대로
        return todays
    order = list(dict.fromkeys(it["topic"] for it in (fresh or repeat)))
    return min(order, key=lambda t: history.get(t, date.min), default=None)


def select_items(
    items: list[dict], today: date, daily_sent: int, history: dict[str, date], todays: str | None
) -> tuple[list[tuple[str, dict]], dict]:
    """(머리말, 글) 목록과 참고용 정보를 돌려준다. items는 오래된 순서여야 한다."""
    tomorrow = today + timedelta(days=1)
    deadline, snoozed, fresh, repeat = [], [], [], []
    info = {"expired": 0, "later_deadline": 0}

    for it in items:
        due = it["deadline_date"]
        last = it["last_reminded_on"]

        # 마감 1일 전. 어제 PC가 꺼져 있어 놓쳤으면 마감 당일에라도 보낸다. 마감 알림은 한 번만.
        if due and today <= due <= tomorrow:
            if last is None or last < due - timedelta(days=1):
                deadline.append((f"⏰ {'오늘' if due == today else '내일'} 마감 ({due:%m/%d})", it))
            continue

        # 내가 "나중에"를 누른 글은 약속한 날이 되면 보낸다 (마감이 지났어도 알려 준다)
        if it["status"] == "snoozed":
            if it["snoozed_until_on"] and it["snoozed_until_on"] <= today:
                head = "🔁 다시 알려드려요"
                snoozed.append((f"{head} (마감 지남 {due:%m/%d})" if due and due < today else head, it))
            continue

        if due:
            info["expired" if due < today else "later_deadline"] += 1
            continue

        if it["remind_count"] == 0:
            fresh.append(it)
        elif it["remind_count"] < MAX_REMIND_COUNT and (
            last is None or (today - last).days >= RESEND_AFTER_DAYS
        ):
            repeat.append(it)

    deadline.sort(key=lambda x: x[1]["deadline_date"])
    snoozed.sort(key=lambda x: x[1]["snoozed_until_on"])
    repeat.sort(key=lambda it: it["remind_count"])  # 덜 보낸 글 먼저 (같으면 오래된 순서 유지)

    # 하루에 한 카테고리: 새 글을 먼저, 모자라면 같은 카테고리의 아직 확인 안 한 글로 채운다
    topic = info["topic"] = choose_topic(fresh, repeat, history, todays)
    same_topic = [("📌 저장해 둔 글", it) for it in fresh if it["topic"] == topic]
    same_topic += [("📌 아직 확인 안 한 글", it) for it in repeat if it["topic"] == topic]

    room = max(0, DAILY_LIMIT - daily_sent)
    return deadline + (snoozed + same_topic)[:room], info


def build_text(head: str, item: dict) -> str:
    summary = item["summary"] or ""
    if len(summary) > SUMMARY_MAX_CHARS:
        summary = summary[:SUMMARY_MAX_CHARS] + "…"
    return "\n".join([f"📂 {item['topic']}", head, "", item["title"], "", summary, "", item["url"]])


def pick_today(limit: int | None) -> tuple[list[tuple[str, dict]], dict, int]:
    today = datetime.now(KST).date()
    daily_sent = count_daily_sent(today)
    held = held_ids()
    items = [it for it in get_reminder_candidates() if it["id"] not in held]
    picked, info = select_items(items, today, daily_sent, *get_topic_history(today))
    info["held"] = len(held)
    return (picked if limit is None else picked[:limit]), info, daily_sent


# ---------- 2. 텔레그램과 통신 ----------

class TelegramError(Exception):
    """화면에 보여도 되는 내용만 담는다 (토큰이 든 주소는 넣지 않는다)."""

    def __init__(self, message: str, code: int = 0):
        super().__init__(message)
        self.code = code


def call(method: str, http_timeout: float = 20.0, **params):
    token = settings.TELEGRAM_BOT_TOKEN.get_secret_value().strip()
    if not token:
        raise TelegramError(".env에 TELEGRAM_BOT_TOKEN이 없어요. 이름의 철자와 저장 여부를 확인해 주세요.", 401)

    for attempt in range(2):
        try:
            resp = httpx.post(f"{API_BASE}/bot{token}/{method}", json=params, timeout=http_timeout)
            data = resp.json()
        except Exception as e:
            # 원래 오류에는 토큰이 든 주소가 있을 수 있어 종류만 남긴다 (from None = 원래 오류 숨김)
            raise TelegramError(f"텔레그램에 연결하지 못했어요 ({type(e).__name__})") from None

        if data.get("ok"):
            return data["result"]
        code = data.get("error_code", resp.status_code)
        wait = (data.get("parameters") or {}).get("retry_after", 0)
        if code == 429 and attempt == 0 and wait <= 60:
            time.sleep(wait + 1)  # 너무 빨리 보냈다는 뜻. 기다렸다가 한 번만 다시
            continue
        hint = {
            401: "토큰이 맞지 않아요. .env의 TELEGRAM_BOT_TOKEN을 확인해 주세요.",
            403: "봇이 나에게 보낼 수 없어요. 텔레그램에서 봇을 열고 '시작'을 눌러 주세요.",
            404: "토큰이 맞지 않아요. .env의 TELEGRAM_BOT_TOKEN을 확인해 주세요.",
            409: "같은 봇으로 버튼을 받는 프로그램이 또 켜져 있어요.",
        }.get(code, data.get("description", "알 수 없는 오류").replace(token, "****"))
        raise TelegramError(f"{hint} (오류 {code})", code)


def my_chat_id() -> int:
    value = settings.TELEGRAM_CHAT_ID.strip()
    if not value.isdigit():
        raise TelegramError(".env에 TELEGRAM_CHAT_ID를 숫자로 넣어 주세요. (remind chat-id로 확인)", 400)
    return int(value)


def keyboard(item_id: int, chosen: str | None = None) -> dict:
    """버튼 3개. 누른 버튼에는 ✅가 붙고, 잘못 눌렀으면 다른 버튼을 다시 누르면 된다."""
    row = [
        {"text": ("✅ " if key == chosen else "") + label, "callback_data": f"{key}:{item_id}"}
        for key, (label, _, _) in BUTTONS.items()
    ]
    return {"inline_keyboard": [row]}


def get_updates(offset: int | None, wait: int) -> list[dict]:
    params = {"timeout": wait, "allowed_updates": ["message", "callback_query"]}
    if offset is not None:
        params["offset"] = offset
    return call("getUpdates", http_timeout=wait + 15, **params)


# ---------- 3. 버튼 처리 ----------

def handle_button(query: dict, chat_id: int) -> bool:
    """내 채팅에서 내가 누른 버튼만 DB에 저장한다."""
    message = query.get("message") or {}
    if query["from"]["id"] != chat_id or (message.get("chat") or {}).get("id") != chat_id:
        print("다른 사람의 버튼은 무시했어요.")
        return False

    key, _, raw_id = (query.get("data") or "").partition(":")
    if key not in BUTTONS or not raw_id.isdigit():
        return False
    label, status, days = BUTTONS[key]
    found = set_item_status(int(raw_id), status, days)
    note = f"{label} 저장했어요" if found else "글을 찾지 못했어요"
    print(f"[버튼] id={raw_id} -> {note}")

    # DB 저장은 끝났으므로, 아래 화면 표시가 실패해도 괜찮다 (오래된 버튼이거나 같은 버튼을 두 번 누른 경우)
    for method, params in (
        ("answerCallbackQuery", {"callback_query_id": query["id"], "text": note}),
        ("editMessageReplyMarkup", {
            "chat_id": chat_id,
            "message_id": message["message_id"],
            "reply_markup": keyboard(int(raw_id), key if found else None),
        }),
    ):
        try:
            call(method, **params)
        except TelegramError:
            pass
    return found


def process_updates(offset: int | None, wait: int, chat_id: int) -> tuple[int | None, int, int]:
    """밀린 소식을 한 묶음 처리. (다음 위치, 받은 수, 저장한 버튼 수)를 돌려준다."""
    updates = get_updates(offset, wait)
    saved = 0
    for update in updates:
        if "callback_query" in update:
            saved += handle_button(update["callback_query"], chat_id)
        offset = update["update_id"] + 1
    return offset, len(updates), saved


def sync_buttons(chat_id: int):
    """보내기 전에, 꺼져 있던 동안 누른 버튼(최근 24시간)을 먼저 반영한다."""
    offset, received, saved = None, 1, 0
    try:
        while received:
            offset, received, n = process_updates(offset, 0, chat_id)
            saved += n
    except TelegramError as e:
        if e.code != 409:  # 409 = listen이 이미 켜져 있어서 그쪽이 처리하는 중
            raise
    if saved:
        print(f"밀린 버튼 {saved}건을 반영했어요.")


# ---------- 4. 명령 ----------

def cmd_preview(limit: int | None):
    picked, info, daily_sent = pick_today(limit)
    print("=== 미리보기 (전송 안 함, DB 변경 없음) ===")
    print(f"오늘의 카테고리: {info['topic'] or '없음'}")
    print(f"보낼 글 {len(picked)}건 / 오늘 이미 보낸 글 {daily_sent}건 (마감 알림 제외)")
    for n, (head, item) in enumerate(picked, start=1):
        print(f"\n--- {n}번째 (id={item['id']}, 게시 {item['posted_on']}) ---\n{build_text(head, item)}")
    if info["held"]:
        print(f"\n재라벨링이 끝날 때까지 쉬는 글 {info['held']}건")
    print(f"\n참고: 마감이 지나서 뺀 글 {info['expired']}건 / 마감 1일 전까지 기다리는 글 {info['later_deadline']}건")


def cmd_send(limit: int | None) -> int:
    chat_id = my_chat_id()
    sync_buttons(chat_id)
    picked, _, _ = pick_today(limit)
    if not picked:
        print("오늘 보낼 글이 없어요.")
        return 0

    sent = failed = 0
    for head, item in picked:
        try:
            call("sendMessage", chat_id=chat_id, text=build_text(head, item), reply_markup=keyboard(item["id"]))
        except TelegramError as e:
            failed += 1
            print(f"전송 실패 id={item['id']}: {e}\n  보낸 것으로 기록하지 않았어요. 다음 실행 때 다시 고릅니다.")
            if e.code != 400:  # 400은 이 글만의 문제. 그 밖에는 나머지도 실패하므로 멈춘다
                break
            continue
        mark_reminded(item["id"])
        sent += 1
        print(f"전송 완료 id={item['id']}")
        time.sleep(1)
    print(f"\n=== 결과 === 보냄 {sent}건 / 실패 {failed}건")
    return 1 if failed else 0


def cmd_listen():
    chat_id = my_chat_id()
    print("버튼을 기다리는 중이에요. 끄려면 Ctrl+C를 누르세요.")
    offset, errors = None, 0
    while True:
        try:
            offset, _, _ = process_updates(offset, 30, chat_id)
            errors = 0
        except TelegramError as e:
            errors += 1
            if e.code in (400, 401, 403, 404) or errors >= 10:
                raise
            print(f"{e} 잠시 뒤 다시 시도합니다.")
            time.sleep(min(5 * errors, 60))


def cmd_chat_id() -> int:
    """화면에 나온 숫자를 봇에게 보낸 사람 = 나. 다른 사람이 봇에 말을 걸어도 섞이지 않는다."""
    bot = call("getMe")
    code = f"{secrets.randbelow(1_000_000):06d}"
    print(f"텔레그램에서 @{bot['username']} 을 열고 '시작'을 누른 뒤, 이 숫자를 보내세요: {code}")
    print("3분 동안 기다릴게요...")
    offset, end = None, time.monotonic() + 180
    while time.monotonic() < end:
        for update in get_updates(offset, 20):
            offset = update["update_id"] + 1
            message = update.get("message") or {}
            if message.get("text", "").strip() == code and message["chat"]["type"] == "private":
                get_updates(offset, 0)  # 읽은 메시지 정리
                print("\n찾았어요. 아래 한 줄을 .env에 넣고 저장하세요.")
                print(f"TELEGRAM_CHAT_ID={message['chat']['id']}")
                return 0
    print("숫자를 받지 못했어요. 명령을 다시 실행해 주세요.")
    return 1


def cmd_list():
    today = datetime.now(KST).date()
    waiting: dict[str, list[str]] = {}
    deadline, snoozed = [], []
    held = held_ids()
    for it in get_reminder_candidates():
        if it["id"] in held:
            continue
        due = it["deadline_date"]
        line = f"id={it['id']:<4} {it['title']}"
        if it["status"] == "snoozed":
            snoozed.append(f"{line} ({it['snoozed_until_on']:%m/%d}에 다시)")
        elif due:
            if due >= today:
                deadline.append(f"{line} (마감 {due:%m/%d})")
        elif it["remind_count"] == 0:
            waiting.setdefault(it["topic"], []).append(line)
    archived = [f"id={i:<4} {title}" for i, title in get_archived_items() if i not in held]
    for name, lines in (
        *((topic, lines) for topic, lines in waiting.items()),
        ("마감이 있는 글", deadline),
        ("나중에 다시 받을 글", snoozed),
        ("그만 받기로 한 글", archived),
    ):
        print(f"\n=== {name}: {len(lines)}건 ===")
        print("\n".join(lines) or "(없음)")
    if held:
        print(f"\n재라벨링이 끝날 때까지 쉬는 글 {len(held)}건은 여기에 나오지 않아요.")


def cmd_skip(ids: list[int], restore: bool) -> int:
    missing = 0
    for item_id in ids:
        ok = restore_item(item_id) if restore else set_item_status(item_id, "archived")
        missing += not ok
        if restore:
            print(f"id={item_id}: " + ("다시 받을게요" if ok else "그만 받기로 한 글이 아니에요"))
        else:
            print(f"id={item_id}: " + ("이제 보내지 않아요 (글은 DB에 남아 있어요)" if ok else "글을 찾지 못했어요"))
    return 1 if missing else 0


def cmd_daily() -> int:
    """작업 스케줄러가 실행하는 명령. 화면이 없으므로 결과를 로그 파일에 남긴다."""
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    old_out, old_err = sys.stdout, sys.stderr
    with LOG_PATH.open("a", encoding="utf-8", buffering=1) as log:
        sys.stdout = sys.stderr = log
        try:
            for attempt in range(1, DAILY_TRIES + 1):
                now = datetime.now(KST)
                print(f"\n##### {now:%Y-%m-%d %H:%M:%S} 자동 실행 ({attempt}/{DAILY_TRIES}) #####")
                try:
                    if now.hour < EARLIEST_HOUR:
                        print(f"아직 오전 {EARLIEST_HOUR}시 전이라 보내지 않고 목록만 확인해요.")
                        cmd_preview(None)
                        return 0
                    # 이미 보낸 글은 오늘 다시 고르지 않으므로, 다시 시도해도 중복으로 보내지 않는다
                    if cmd_send(None) == 0:
                        return 0
                except TelegramError as e:
                    print(f"멈췄어요: {e}")
                except Exception as e:
                    # 비밀번호 같은 값이 로그에 남지 않게 오류 종류만 적는다
                    print(f"멈췄어요: {type(e).__name__} (OperationalError면 PostgreSQL이 켜져 있는지 확인)")
                if attempt < DAILY_TRIES:
                    time.sleep(RETRY_WAIT_SECONDS)
            return 1
        finally:
            sys.stdout, sys.stderr = old_out, old_err


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("1 이상의 숫자를 넣어 주세요")
    return number


def main(argv: list[str]):
    # 이모지가 있어도 터미널이나 로그 파일에서 멈추지 않게
    if sys.stdout is not None:  # 창 없이 실행(pythonw)하면 화면이 없어서 None
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(prog="python -m src.main remind", description="텔레그램 리마인드")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("preview", "send"):
        sub.add_parser(name).add_argument("--limit", type=positive_int, help="이번에 다룰 최대 글 수")
    sub.add_parser("listen")
    sub.add_parser("chat-id")
    sub.add_parser("daily")
    sub.add_parser("list")
    for name in ("skip", "unskip"):
        sub.add_parser(name).add_argument("ids", type=positive_int, nargs="+", help="글 번호 (여러 개 가능)")
    args = parser.parse_args(argv)

    try:
        if args.command == "preview":
            cmd_preview(args.limit)
            code = 0
        elif args.command == "send":
            code = cmd_send(args.limit)
        elif args.command == "listen":
            code = cmd_listen()
        elif args.command == "list":
            cmd_list()
            code = 0
        elif args.command in ("skip", "unskip"):
            code = cmd_skip(args.ids, restore=args.command == "unskip")
        elif args.command == "daily":
            code = cmd_daily()
        else:
            code = cmd_chat_id()
    except TelegramError as e:
        print(f"멈췄어요: {e}")
        code = 1
    except KeyboardInterrupt:
        print("\n껐어요.")
        code = 0
    sys.exit(code)
