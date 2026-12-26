// X 글 수집기 (브라우저 콘솔용)
// - 기본: 내가 직접 스크롤하면 화면에 나타난 글을 모은다.
// - 새 글이 30초 동안 안 나오거나 다른 페이지로 이동하면, 아직 저장 안 한 글을 JSON으로 자동 저장한다.
// - 선택: "자동 스크롤 켜기"를 누르면 대신 스크롤한다. 페이지 끝이나 LIMIT건에서 멈추고 저장한다.
// - 화면에 보이는 내용만 읽고, 별도의 서버 요청은 보내지 않는다.
// - 자동 스크롤 중에는 이 탭을 화면에 띄워 둔다. (가려진 탭은 브라우저가 느리게 돌린다)
(() => {
  if (window.__xCollect) window.__xCollect.stop();

  const SAVE_IDLE_MS = 30000; // 새 글이 이 시간 동안 없으면 자동 저장
  const LIMIT = 200; // 자동 스크롤 한 번에 새로 모을 최대 글 수
  const STEP_MS = 2500; // 스크롤 간격 (밀리초)
  const END_CHECKS = 8; // 맨 아래에서 이 횟수만큼 새 글이 안 나오면 끝으로 본다

  const LABELS = { bookmarks: "북마크", likes: "마음", retweets: "리트윗" };
  const store = { bookmarks: new Map(), likes: new Map(), retweets: new Map() };

  let auto = null; // 자동 스크롤 중이면 { type, startCount, idle, height, path }
  let message = "";
  let canExpand = true;
  let savedHandle = null;
  let picked = null; // 패널에서 직접 고른 종류
  let pickedPath = null; // 직접 고른 때의 주소
  let lastScan = { articles: 0, read: 0 }; // 진단용
  const unsaved = { bookmarks: new Set(), likes: new Set(), retweets: new Set() }; // 아직 저장 안 한 글 id
  let lastNewAt = Date.now();
  let lastPage = null; // 주소 + 종류
  let movedAt = 0; // 페이지를 옮긴 직후에는 이전 페이지의 글이 남아 있을 수 있어 2초 기다린다
  const expanded = new Set(); // "더 보기"를 이미 눌러 본 글

  function myHandle() {
    const link = document.querySelector('a[data-testid="AppTabBar_Profile_Link"]');
    if (link) savedHandle = link.getAttribute("href").split("/")[1].toLowerCase();
    // 창이 좁으면 메뉴에 프로필 링크가 없다. "프로필 수정" 버튼이 보이면 지금 주소가 내 프로필이다.
    else if (!savedHandle && document.querySelector('[data-testid="editProfileButton"], a[href="/settings/profile"]')) {
      savedHandle = location.pathname.split("/")[1].toLowerCase();
    }
    return savedHandle;
  }

  // X의 "기록" 화면(/i/history)은 북마크·마음·동영상·아티클 탭을 한곳에 모아 둔다.
  // 동영상·아티클 탭에는 그냥 본 글도 섞일 수 있으므로 모으지 않는다.
  const TAB_NAMES = [
    ["bookmarks", /북마크|bookmark/i],
    ["likes", /마음|좋아요|like/i],
    ["other", /동영상|비디오|video|아티클|기사|article/i],
  ];
  const REPOST_TAB = /재게시|리포스트|리트윗|repost|retweet/i;
  const tabKind = (text) => (TAB_NAMES.find(([, re]) => re.test(text)) || [null])[0];
  const tabText = (t) => `${t.getAttribute("href") || ""} ${t.textContent}`;

  function selectedTabs() {
    return [...document.querySelectorAll('[role="tab"][aria-selected="true"]')];
  }

  function historyType(sub) {
    if (sub) {
      const kind = tabKind(sub); // 예: /i/history/likes
      return kind === "other" ? null : kind;
    }
    const kinds = new Set(selectedTabs().map((t) => tabKind(tabText(t))).filter(Boolean));
    if (kinds.size === 1) {
      const [kind] = kinds;
      return kind === "other" ? null : kind;
    }
    return picked === "retweets" ? null : picked; // 자동으로 알 수 없으면 패널에서 직접 고른 종류
  }

  // 내 프로필의 "재게시(Reposts)" 탭인지. 이 탭의 글은 "재게시함" 표시가 없어도 리트윗이다.
  function inRepostTab() {
    const parts = location.pathname.toLowerCase().split("/").filter(Boolean);
    const me = myHandle();
    if (!me || parts[0] !== me) return false;
    if (parts[1]) return REPOST_TAB.test(parts[1]) || picked === "retweets"; // 예: /<내 계정>/reposts
    return picked === "retweets" || selectedTabs().some((t) => REPOST_TAB.test(tabText(t)));
  }

  // 지금 열린 페이지가 북마크/마음/내 프로필(리트윗) 중 무엇인지
  function pageType() {
    const parts = location.pathname.toLowerCase().split("/").filter(Boolean);
    if (parts[0] === "i" && parts[1] === "bookmarks") return "bookmarks";
    if (parts[0] === "i" && parts[1] === "history") return historyType(parts[2]);
    const me = myHandle();
    // 마음 탭은 본인에게만 보이므로 내 계정을 못 찾아도 인정한다
    if (!me && parts.length === 2 && parts[1] === "likes") return "likes";
    if (!me || parts[0] !== me) return null;
    if (parts.length === 1 || inRepostTab()) return "retweets";
    if (parts.length === 2 && parts[1] === "likes") return "likes";
    return null;
  }

  // 이모지는 이미지의 alt, 링크는 실제 주소(t.co)로 바꿔 본문을 읽는다
  function readText(node) {
    if (node.nodeType === 3) return node.nodeValue;
    if (node.nodeName === "IMG") return node.getAttribute("alt") || "";
    if (node.nodeName === "BR") return "\n";
    if (node.nodeName === "A" && /^https?:\/\/t\.co\//.test(node.getAttribute("href") || "")) {
      return node.getAttribute("href");
    }
    return [...node.childNodes].map(readText).join("");
  }

  function readArticle(article, type) {
    // 글 안에 인용된 다른 글 영역은 구분한다
    const inQuote = (el) => {
      const box = el.closest('div[role="link"]');
      return !!box && article.contains(box);
    };
    const time = [...article.querySelectorAll("time")].find((t) => t.closest("a") && !inQuote(t));
    if (!time) return null; // 광고 등
    const match = (time.closest("a").getAttribute("href") || "").match(/\/([^/]+)\/status\/(\d+)/);
    if (!match) return null;
    const [, handle, id] = match;

    if (type === "retweets") {
      const isMine = handle.toLowerCase() === myHandle();
      const marked = !!article.querySelector('[data-testid="socialContext"]');
      if (isMine || !(marked || inRepostTab())) return null;
    }

    const texts = [...article.querySelectorAll('[data-testid="tweetText"]')];
    const main = texts.find((t) => !inQuote(t));
    const quoted = texts.find(inQuote);
    const links = [
      ...(main ? main.querySelectorAll("a[href]") : []),
      ...article.querySelectorAll('[data-testid="card.wrapper"] a[href]'),
    ].filter((a) => !inQuote(a)).map((a) => a.getAttribute("href")).filter((h) => /^https?:\/\/t\.co\//.test(h));
    const media = [...article.querySelectorAll('[data-testid="tweetPhoto"] img')]
      .filter((i) => !inQuote(i)).map((i) => i.src);
    const more = [...article.querySelectorAll('[data-testid="tweet-text-show-more-link"]')];

    return {
      id,
      url: `https://x.com/${handle}/status/${id}`,
      authorHandle: handle,
      createdAt: time.getAttribute("datetime"),
      text: main ? readText(main).trim() : "",
      externalLinks: [...new Set(links)],
      media: [...new Set(media)],
      quotedText: quoted ? readText(quoted).trim() : null,
      truncated: more.some((m) => !inQuote(m)), // "더 보기"가 남아 있으면 true
    };
  }

  // ---------- 화면 오른쪽 아래 패널 ----------
  const panel = document.createElement("div");
  panel.id = "x-collect-panel";
  panel.style.cssText =
    "position:fixed;right:16px;bottom:16px;z-index:99999;background:#fff;color:#111;" +
    "border:2px solid #1d9bf0;border-radius:12px;padding:12px;font:14px sans-serif;width:230px";
  const status = document.createElement("div");
  panel.append(status);
  const debug = document.createElement("div");
  debug.style.cssText = "margin-top:6px;font-size:12px;color:#555;word-break:break-all";
  const buttons = {};
  for (const type of Object.keys(LABELS)) {
    const b = document.createElement("button");
    b.style.cssText = "display:block;width:100%;margin-top:6px;padding:6px;cursor:pointer;color:#111;background:#eee;border:0";
    b.addEventListener("click", () => save(type));
    buttons[type] = b;
    panel.append(b);
  }
  const autoButton = document.createElement("button");
  autoButton.style.cssText = "display:block;width:100%;margin-top:6px;padding:8px;cursor:pointer;color:#fff;background:#1d9bf0;border:0";
  autoButton.addEventListener("click", () => (auto ? finish("직접 멈춤") : start()));
  status.after(autoButton);
  const pickBox = document.createElement("div");
  pickBox.style.cssText = "margin-top:6px;";
  const pickButtons = {};
  for (const type of Object.keys(LABELS)) {
    const b = document.createElement("button");
    b.textContent = `지금 보는 탭은 ${LABELS[type]}`;
    b.style.cssText = "display:block;width:100%;margin-top:4px;padding:6px;cursor:pointer;color:#111;background:#ffe9a8;border:0";
    b.addEventListener("click", () => { picked = type; pickedPath = location.pathname; scan(); });
    pickButtons[type] = b;
    pickBox.append(b);
  }
  autoButton.after(pickBox);
  // 탭을 바꾸면 직접 고른 종류를 지운다 (마음과 북마크가 섞이지 않게)
  const resetPick = (e) => {
    if (e.target.closest && e.target.closest('[role="tab"], [role="tablist"]')) picked = null;
  };
  document.addEventListener("click", resetPick, true);
  panel.append(debug);
  document.body.append(panel);

  function render() {
    const type = pageType();
    if (auto) status.textContent = `자동 스크롤 중: ${LABELS[auto.type]}`;
    else if (type) status.textContent = `수집 중: ${LABELS[type]} (직접 스크롤)${message ? ` · ${message}` : ""}`;
    else status.textContent = `북마크·마음·내 프로필 페이지로 이동하세요${message ? ` · ${message}` : ""}`;
    autoButton.textContent = auto ? "멈추고 저장" : "자동 스크롤 켜기";
    const inHistory = /^\/i\/history\/?$/.test(location.pathname);
    const inProfile = !!myHandle() && location.pathname.toLowerCase().split("/")[1] === myHandle();
    const tabs = selectedTabs();
    const askHistory = inHistory && !type && !tabs.some((t) => tabKind(tabText(t)));
    const askReposts = inProfile && type !== "likes" && !inRepostTab();
    pickButtons.bookmarks.style.display = pickButtons.likes.style.display = askHistory ? "block" : "none";
    pickButtons.retweets.style.display = askReposts ? "block" : "none";
    debug.textContent =
      `진단: ${location.pathname} · 내 계정 ${myHandle() ? "찾음" : "못 찾음"}` +
      ` · 화면의 글 ${lastScan.articles} · 읽은 글 ${lastScan.read}` +
      ` · 선택된 탭 ${tabs.map((t) => t.textContent.trim()).join(", ") || "못 찾음"}` +
      (type && lastScan.noTime ? ` · 날짜 링크 없는 글 ${lastScan.noTime}` : "");
    for (const t of Object.keys(LABELS)) {
      const rows = [...store[t].values()];
      const cut = rows.filter((r) => r.truncated).length;
      buttons[t].textContent = `${LABELS[t]} ${rows.length}건 저장` + (cut ? ` (잘린 글 ${cut})` : "");
    }
  }

  function scan() {
    if (location.pathname !== pickedPath) picked = null;
    const type = pageType();
    const page = `${location.pathname}|${type}|${inRepostTab()}`;
    if (page !== lastPage) {
      if (lastPage !== null) movedAt = Date.now();
      lastPage = page;
    }
    const articles = [...document.querySelectorAll('article[data-testid="tweet"]')];
    lastScan = {
      articles: articles.length,
      read: 0,
      noTime: articles.filter((a) => ![...a.querySelectorAll("time")].some((t) => t.closest("a"))).length,
    };
    if (type && Date.now() - movedAt >= 2000) {
      for (const article of articles) {
        try {
          const row = readArticle(article, type);
          if (!row) continue;
          lastScan.read += 1;
          const old = store[type].get(row.id);
          // "더 보기"를 눌러 본문이 길어졌으면 긴 쪽으로 바꾼다
          if (!old || row.text.length > old.text.length) {
            store[type].set(row.id, row);
            unsaved[type].add(row.id);
            lastNewAt = Date.now();
          }
        } catch (e) {
          console.warn("[수집기] 글 하나를 읽지 못했어요:", e);
        }
      }
    }
    autoSave(type);
    render();
  }

  // 직접 스크롤할 때의 자동 저장. 페이지를 떠났으면 바로, 아니면 30초 쉬었을 때 저장한다.
  function autoSave(current) {
    if (auto) return; // 자동 스크롤은 끝날 때 한 번에 저장
    for (const type of Object.keys(LABELS)) {
      if (!unsaved[type].size) continue;
      if (type !== current || Date.now() - lastNewAt >= SAVE_IDLE_MS) save(type, true);
    }
  }

  // onlyNew=true면 아직 저장 안 한 글만, 버튼으로 누르면 지금까지 모은 전체를 저장
  function save(type, onlyNew = false) {
    const rows = [...store[type].values()].filter((r) => !onlyNew || unsaved[type].has(r.id));
    if (!rows.length) return console.log(`[수집기] ${LABELS[type]}: 아직 모은 글이 없어요.`);
    const d = new Date();
    const p = (n) => String(n).padStart(2, "0");
    const stamp = `${p(d.getFullYear() % 100)}${p(d.getMonth() + 1)}${p(d.getDate())}_${p(d.getHours())}${p(d.getMinutes())}${p(d.getSeconds())}`;
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([JSON.stringify(rows, null, 2)], { type: "application/json" }));
    a.download = `${type}_${stamp}.json`;
    a.click();
    unsaved[type].clear();
    setTimeout(() => URL.revokeObjectURL(a.href), 10000);
    console.log(`[수집기] ${a.download} 저장 (${rows.length}건)`);
  }

  // ---------- 자동 스크롤 (선택) ----------
  function start() {
    const type = pageType();
    if (!type) return console.log("[수집기] 북마크·마음·내 프로필 페이지에서 시작해 주세요.");
    message = "";
    auto = { type, startCount: store[type].size, idle: 0, height: 0, path: location.pathname };
    render();
  }

  function finish(reason) {
    const { type } = auto;
    auto = null;
    message = reason;
    console.log(`[수집기] ${LABELS[type]} 자동 스크롤 끝: ${reason}`);
    if (unsaved[type].size) save(type, true);
    render();
  }

  // 화면에 있는 긴 글의 "더 보기"를 하나 누른다. 링크 형태면 다른 페이지로 가므로 누르지 않는다.
  function expandOne() {
    if (!canExpand) return false;
    for (const article of document.querySelectorAll('article[data-testid="tweet"]')) {
      const row = readArticle(article, auto.type);
      if (!row || !row.truncated || expanded.has(row.id)) continue;
      const button = [...article.querySelectorAll('button[data-testid="tweet-text-show-more-link"]')]
        .find((b) => !b.closest('div[role="link"]') || !article.contains(b.closest('div[role="link"]')));
      expanded.add(row.id);
      if (!button) continue;
      button.click();
      return true;
    }
    return false;
  }

  function step() {
    if (!auto) return; // 버튼으로 켰을 때만 동작
    if (location.pathname !== auto.path) {
      // "더 보기"가 글 상세 페이지를 열었다면 돌아가고, 이후로는 누르지 않는다
      if (auto.expanding) {
        auto.expanding = false;
        canExpand = false;
        history.back();
        return;
      }
      if (canExpand || pageType()) return finish("다른 페이지로 이동함");
      auto.away = (auto.away || 0) + 1;
      if (auto.away > 2) finish("다른 페이지로 이동함");
      return;
    }
    auto.away = 0;
    if (pageType() !== auto.type) return finish("다른 탭으로 이동함");
    scan();
    if (store[auto.type].size - auto.startCount >= LIMIT) return finish(`${LIMIT}건을 모음`);
    auto.expanding = expandOne();
    if (auto.expanding) return; // 본문이 펼쳐진 뒤 다음 차례에 스크롤

    const height = document.documentElement.scrollHeight;
    const atBottom = window.scrollY + window.innerHeight >= height - 5;
    auto.idle = atBottom && height === auto.height ? auto.idle + 1 : 0;
    auto.height = height;
    if (auto.idle >= END_CHECKS) return finish("더 나오는 글이 없음");
    window.scrollBy(0, window.innerHeight * 0.8);
  }

  const timer = setInterval(scan, 400);
  const stepTimer = setInterval(step, STEP_MS);
  window.__xCollect = {
    store, scan, save, step,
    stop() { clearInterval(timer); clearInterval(stepTimer); document.removeEventListener("click", resetPick, true); panel.remove(); },
  };
  scan();
  console.log("[수집기] 시작! 천천히 스크롤하세요. 완전히 끝내려면 __xCollect.stop()");
})();
