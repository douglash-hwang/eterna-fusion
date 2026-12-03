#!/usr/bin/env python3
"""Daily Nuclear Fusion News Collector, Analyzer, and Slack Notifier."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from difflib import SequenceMatcher
import hashlib
import html
import json
import logging
import os
from pathlib import Path
import re
from typing import Literal

import feedparser
from google import genai
from pydantic import BaseModel, Field
import requests
import trafilatura

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
SENT_ARTICLES_PATH = BASE_DIR / "sent_articles.json"
SENT_STORIES_PATH = BASE_DIR / "sent_stories.json"
LAST_RUN_PATH = BASE_DIR / "last_run_date.txt"
KST = timezone(timedelta(hours=9))

MODEL_NAME = "gemini-3.8-flash"
FALLBACK_MODELS: tuple[str, ...] = ("gemini-3.5-flash-lite", "gemini-3.1-flash-lite")
MAX_SENT_HASHES = 1000
MAX_BODY_CHARS = 2500
# Overseas: 10 stories by default, up to 15 when extra stories are important (>= 4).
# Domestic: 5 stories by default, up to 10 under the same rule.
GLOBAL_BASE, GLOBAL_MAX = 10, 15
DOMESTIC_BASE, DOMESTIC_MAX = 5, 10
EXTRA_MIN_IMPORTANCE = 4
MIN_IMPORTANCE = 2
TITLE_SIMILARITY_THRESHOLD = 0.8
STORY_MEMORY_DAYS = 7
MAX_RELATED_LINKS = 4
REQUEST_TIMEOUT_SECONDS = 15

USER_AGENT = (
    "Mozilla/5.0 (compatible; FusionNewsBot/1.0; +https://github.com)"
)


@dataclass(frozen=True)
class FeedConfig:
    """RSS feed definition: display name, URL, max entries, and domestic flag."""

    name: str
    url: str
    limit: int
    is_domestic: bool = False
    keyword_filter: bool = False


# Domestic (KR) feeds are listed first so they are collected and analyzed first.
RSS_FEEDS: list[FeedConfig] = [
    FeedConfig(
        "Google News (KR - 일반)",
        "https://news.google.com/rss/search?q=핵융합+OR+KSTAR+OR+인공태양+when:1d&hl=ko&gl=KR&ceid=KR:ko",
        limit=15,
        is_domestic=True,
    ),
    FeedConfig(
        "Google News (KR - 기관/정책)",
        "https://news.google.com/rss/search?q=%22한국핵융합에너지연구원%22+OR+%22핵융합에너지%22+OR+%22초전도핵융합%22+when:2d&hl=ko&gl=KR&ceid=KR:ko",
        limit=10,
        is_domestic=True,
    ),
    FeedConfig(
        "Google News (EN)",
        'https://news.google.com/rss/search?q="nuclear+fusion"+OR+"tokamak"+OR+"stellarator"+when:1d&hl=en-US&gl=US&ceid=US:en',
        limit=15,
    ),
    FeedConfig(
        "Google News (EN - 에너지)",
        'https://news.google.com/rss/search?q="fusion+energy"+OR+"fusion+power"+OR+"fusion+reactor"+when:1d&hl=en-US&gl=US&ceid=US:en',
        limit=20,
    ),
    FeedConfig(
        "Google News (EN - 기업)",
        'https://news.google.com/rss/search?q="Commonwealth+Fusion"+OR+"Helion+Energy"+OR+"TAE+Technologies"+OR+"Tokamak+Energy"+OR+"General+Fusion"+OR+"Proxima+Fusion"+OR+"Zap+Energy"+OR+"Type+One+Energy"+when:2d&hl=en-US&gl=US&ceid=US:en',
        limit=15,
    ),
    FeedConfig(
        "World Nuclear News",
        "https://www.world-nuclear-news.org/rss",
        limit=5,
        keyword_filter=True,
    ),
    FeedConfig(
        "ITER News",
        "https://www.iter.org/rss.xml",
        limit=5,
    ),
    FeedConfig(
        "arXiv Plasma Physics",
        "https://rss.arxiv.org/rss/physics.plasm-ph",
        limit=5,
        keyword_filter=True,
    ),
]

ARXIV_KEYWORD_PATTERN = re.compile(
    r"\b(?:fusion|tokamaks?|stellarators?|iter|divertors?|tritium)\b",
    re.IGNORECASE,
)
EXCLUDE_PATTERN = re.compile(
    r"(?:퓨전\s*요리|퓨전\s*레스토랑|드래곤볼|게임|애니메이션)",
    re.IGNORECASE,
)
HTML_TAG_PATTERN = re.compile(r"<[^>]+>")
TITLE_BRACKET_PATTERN = re.compile(r"\[[^\]]*\]|\([^)]*\)|【[^】]*】")
TITLE_PUNCT_PATTERN = re.compile(r"[^\w\s]")
WHITESPACE_PATTERN = re.compile(r"\s+")

SYSTEM_INSTRUCTION = (
    "당신은 핵융합 에너지 연구·기술·산업·투자·정책 분야의 전문 애널리스트입니다. "
    "주어진 기사가 실제 핵융합 에너지(자기/관성 가둠 핵융합, 토카막, 스텔라레이터, "
    "ITER, KSTAR, 민간 핵융합 스타트업, 관련 정책 및 연구 논문 등)와 관련이 있는지 "
    "엄격히 판별하고, 한국어로 정확하게 제목을 번역·정제하고 2~3줄로 요약하세요. "
    "Tokamak, Stellarator, Q값, 삼중수소(Tritium), 플라즈마, 디버터(Divertor) 등 "
    "핵심 전문 용어는 원어 또는 표준 한국어 기술 용어를 살려 작성하세요. "
    "is_domestic은 기사의 주인공이 한국 기관·기업·대학·정부 정책(예: KSTAR, "
    "한국핵융합에너지연구원, 과기정통부, 국내 기업의 핵융합 사업)일 때만 True입니다. "
    "한국 언론이 보도했더라도 해외 기관·기업·정책이 중심이면 False로 표시하세요. "
    "핵융합이 테마로만 언급된 주가·특징주·종목 상담 기사는 importance=1로 매기세요."
)


class ArticleAnalysis(BaseModel):
    """Structured LLM analysis schema for a candidate fusion article."""

    is_relevant: bool = Field(
        description="실제 핵융합 에너지 연구·기술·산업·투자·정책 관련 여부"
    )
    is_domestic: bool = Field(
        description="한국 기관/기업/대학/정부 정책이 기사의 중심인지 여부 (한국 언론 보도 여부와 무관)"
    )
    category: Literal[
        "연구/기술",
        "민간투자/스타트업",
        "정책/국제협력",
        "산업/인프라",
        "기타",
    ] = Field(description="기사 카테고리")
    importance: int = Field(
        ge=1,
        le=5,
        description="중요도 점수 (1: 매우 낮음 ~ 5: 획기적 돌파구/대규모 투자/주요 정책)",
    )
    title_ko: str = Field(description="자연스러운 한국어 기사 제목")
    summary_ko: str = Field(
        description="핵심 용어(Tokamak, Q값, 삼중수소 등)를 살린 한국어 2~3줄 요약"
    )


class StoryGroup(BaseModel):
    """One real-world event, possibly reported by several articles."""

    ids: list[int] = Field(description="같은 사건을 다룬 기사 번호들")
    repeats_previous: bool = Field(
        description="최근 이미 보낸 소식과 같은 사건이고 새로운 진전이 없으면 True"
    )


class StoryGrouping(BaseModel):
    """LLM output: articles grouped by underlying event."""

    groups: list[StoryGroup]


GROUPING_INSTRUCTION = (
    "당신은 핵융합 뉴스 편집자입니다. 기사 목록에서 같은 사건(같은 발표·실험·투자·정책)을 "
    "다룬 기사들을 한 그룹으로 묶으세요. 언어나 매체가 달라도 같은 사건이면 같은 그룹입니다. "
    "같은 주제라도 서로 다른 사건이면 다른 그룹입니다. 모든 기사 번호는 정확히 한 그룹에 "
    "들어가야 합니다. '최근 보낸 소식' 목록과 같은 사건이고 새 진전(새 수치, 새 결정, 후속 "
    "발표)이 없는 그룹은 repeats_previous=True로 표시하세요. 확실하지 않으면 False입니다."
)


@dataclass
class CandidateArticle:
    """Represents a fetched and pre-filtered RSS article."""

    url_hash: str
    source: str
    title: str
    url: str
    rss_summary: str
    from_domestic_feed: bool = False
    outlet: str = ""
    content: str = ""


@dataclass
class AnalyzedArticle:
    """Represents a candidate article paired with its LLM analysis."""

    article: CandidateArticle
    analysis: ArticleAnalysis

    @property
    def is_domestic(self) -> bool:
        """True if the story is about Korean institutions/companies/policy."""
        return self.analysis.is_domestic

    @property
    def is_selected(self) -> bool:
        """Relevant articles with importance >= MIN_IMPORTANCE."""
        return self.analysis.is_relevant and self.analysis.importance >= MIN_IMPORTANCE


@dataclass
class Story:
    """One event: the lead article plus other articles covering the same event."""

    lead: AnalyzedArticle
    related: list[AnalyzedArticle]

    @property
    def importance(self) -> int:
        return max(it.analysis.importance for it in [self.lead, *self.related])

    @property
    def coverage(self) -> int:
        return 1 + len(self.related)

    @property
    def is_domestic(self) -> bool:
        return self.lead.is_domestic


def normalize_title(title: str) -> str:
    """Lowercase a title without outlet suffix, brackets, and punctuation."""
    base = title.rsplit(" - ", 1)[0] if " - " in title else title
    base = TITLE_BRACKET_PATTERN.sub(" ", base.lower())
    base = TITLE_PUNCT_PATTERN.sub(" ", base)
    return WHITESPACE_PATTERN.sub(" ", base).strip()


def is_similar_title(a: str, b: str) -> bool:
    """True if two normalized titles are near-identical (same wire story, re-posted)."""
    if not a or not b:
        return False
    if a == b:
        return True
    return SequenceMatcher(None, a, b).ratio() >= TITLE_SIMILARITY_THRESHOLD


def compute_url_hash(url: str) -> str:
    """Return the first 16 hex characters of the SHA-256 hash of a URL."""
    return hashlib.sha256(url.encode("utf-8")).hexdigest()[:16]


def clean_html_text(raw_text: str) -> str:
    """Strip HTML tags and normalize whitespace."""
    unescaped = html.unescape(raw_text or "")
    no_tags = HTML_TAG_PATTERN.sub(" ", unescaped)
    return WHITESPACE_PATTERN.sub(" ", no_tags).strip()


def escape_slack_mrkdwn(text: str) -> str:
    """Escape special characters for Slack mrkdwn links and text."""
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def load_sent_hashes(path: Path = SENT_ARTICLES_PATH) -> list[str]:
    """Load previously processed article hashes from JSON file."""
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return [str(item) for item in data]
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning("Failed to read %s (%s); starting fresh.", path, exc)
    return []


def save_sent_hashes(
    existing_hashes: list[str],
    new_hashes: list[str],
    path: Path = SENT_ARTICLES_PATH,
) -> list[str]:
    """Append unique new hashes, cap at MAX_SENT_HASHES, and persist to disk."""
    seen = set(existing_hashes)
    merged = list(existing_hashes)
    for h in new_hashes:
        if h not in seen:
            seen.add(h)
            merged.append(h)

    trimmed = merged[-MAX_SENT_HASHES:]
    path.write_text(
        json.dumps(trimmed, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return trimmed


def fetch_rss_candidates(
    sent_hashes: set[str],
) -> tuple[list[CandidateArticle], list[str]]:
    """Collect and pre-filter articles from all configured RSS feeds.

    Returns (candidates, duplicate_hashes). Articles whose title is near-identical
    to an earlier candidate are skipped before the LLM; their hashes are returned
    so they are remembered as processed.
    """
    candidates: list[CandidateArticle] = []
    duplicate_hashes: list[str] = []
    seen_titles: list[str] = []
    batch_seen_hashes = set(sent_hashes)

    for feed_cfg in RSS_FEEDS:
        source_name = feed_cfg.name
        logger.info("Fetching RSS feed: %s", source_name)
        taken = 0
        try:
            resp = requests.get(
                feed_cfg.url,
                headers={"User-Agent": USER_AGENT},
                timeout=REQUEST_TIMEOUT_SECONDS,
            )
            resp.raise_for_status()
            feed = feedparser.parse(resp.content)
        except Exception as exc:
            logger.warning("Failed to fetch feed %s: %s", source_name, exc)
            continue

        entries = getattr(feed, "entries", [])
        logger.info("  -> %d entries retrieved from %s", len(entries), source_name)

        for entry in entries:
            if taken >= feed_cfg.limit:
                break
            url = (entry.get("link") or "").strip()
            title = clean_html_text(entry.get("title") or "")
            raw_summary = entry.get("summary") or entry.get("description") or ""
            summary = clean_html_text(raw_summary)

            if not url or not title:
                continue

            if feed_cfg.keyword_filter:
                combined = f"{title} {summary}"
                if not ARXIV_KEYWORD_PATTERN.search(combined):
                    continue

            if EXCLUDE_PATTERN.search(f"{title} {summary}"):
                logger.debug("Excluded noise article: %s", title)
                continue

            url_hash = compute_url_hash(url)
            if url_hash in batch_seen_hashes:
                continue

            batch_seen_hashes.add(url_hash)
            norm = normalize_title(title)
            if any(is_similar_title(norm, seen) for seen in seen_titles):
                logger.info("  duplicate title skipped: %s", title)
                duplicate_hashes.append(url_hash)
                continue
            seen_titles.append(norm)

            source_info = entry.get("source") or {}
            outlet = clean_html_text(source_info.get("title") or "") or source_name
            taken += 1
            candidates.append(
                CandidateArticle(
                    url_hash=url_hash,
                    source=source_name,
                    title=title,
                    url=url,
                    rss_summary=summary,
                    from_domestic_feed=feed_cfg.is_domestic,
                    outlet=outlet,
                )
            )

    logger.info(
        "Total candidate articles after 1st-stage filter: %d (%d duplicate titles skipped)",
        len(candidates),
        len(duplicate_hashes),
    )
    return candidates, duplicate_hashes


def extract_article_body(article: CandidateArticle) -> str:
    """Extract up to MAX_BODY_CHARS using trafilatura, falling back to RSS summary."""
    try:
        resp = requests.get(
            article.url,
            headers={"User-Agent": USER_AGENT},
            timeout=REQUEST_TIMEOUT_SECONDS,
            allow_redirects=True,
        )
        resp.raise_for_status()
        extracted = trafilatura.extract(resp.text, url=resp.url)
        if extracted and len(extracted.strip()) >= 50:
            return extracted.strip()[:MAX_BODY_CHARS]
    except Exception as exc:
        logger.debug("Trafilatura extraction failed for %s: %s", article.url, exc)

    fallback = article.rss_summary or article.title
    return fallback[:MAX_BODY_CHARS]


def analyze_article(
    client: genai.Client,
    article: CandidateArticle,
    model_candidates: list[str],
) -> ArticleAnalysis | None:
    """Analyze a single article with Gemini Structured Output, falling back on transient errors."""
    prompt = (
        f"출처: {article.source}\n"
        f"원문 제목: {article.title}\n"
        f"URL: {article.url}\n\n"
        f"본문 (또는 요약):\n{article.content}"
    )

    for model_name in list(model_candidates):
        try:
            interaction = client.interactions.create(
                model=model_name,
                system_instruction=SYSTEM_INSTRUCTION,
                input=prompt,
                response_format={
                    "type": "text",
                    "mime_type": "application/json",
                    "schema": ArticleAnalysis.model_json_schema(),
                },
                store=False,
            )
            if not interaction.output_text:
                logger.warning("Empty LLM output for %s (%s)", article.url, model_name)
                continue
            if model_candidates[0] != model_name:
                # Prioritize the responsive model for remaining articles in this run.
                model_candidates.remove(model_name)
                model_candidates.insert(0, model_name)
            return ArticleAnalysis.model_validate_json(interaction.output_text)
        except Exception as exc:
            logger.warning(
                "Gemini analysis failed with %s for '%s': %s",
                model_name,
                article.title,
                exc,
            )

    return None


def load_recent_stories(
    path: Path = SENT_STORIES_PATH, today: date | None = None
) -> list[dict]:
    """Load stories sent within STORY_MEMORY_DAYS (list of {date, title})."""
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning("Failed to read %s (%s); starting fresh.", path, exc)
        return []
    cutoff = ((today or datetime.now(KST).date()) - timedelta(days=STORY_MEMORY_DAYS)).isoformat()
    return [
        s for s in data
        if isinstance(s, dict) and str(s.get("date", "")) > cutoff and s.get("title")
    ]


def save_recent_stories(
    recent: list[dict], sent: list[Story], path: Path = SENT_STORIES_PATH
) -> None:
    """Append today's sent story titles to the story memory."""
    today = datetime.now(KST).date().isoformat()
    merged = recent + [{"date": today, "title": s.lead.analysis.title_ko} for s in sent]
    path.write_text(json.dumps(merged, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def group_stories(
    client: genai.Client | None,
    items: list[AnalyzedArticle],
    recent: list[dict],
    model_candidates: list[str],
) -> list[Story]:
    """Merge articles about the same event into stories and drop repeats of recent stories.

    Falls back to one story per article if the LLM grouping fails.
    """
    if not items:
        return []

    grouping: StoryGrouping | None = None
    if client is not None:
        lines = [
            f"[{i}] ({it.article.outlet}) {it.analysis.title_ko} — {it.analysis.summary_ko[:200]}"
            for i, it in enumerate(items)
        ]
        prev = "\n".join(f"- {s['date']}: {s['title']}" for s in recent) or "(없음)"
        prompt = "기사 목록:\n" + "\n".join(lines) + "\n\n최근 보낸 소식:\n" + prev
        for model_name in list(model_candidates):
            try:
                interaction = client.interactions.create(
                    model=model_name,
                    system_instruction=GROUPING_INSTRUCTION,
                    input=prompt,
                    response_format={
                        "type": "text",
                        "mime_type": "application/json",
                        "schema": StoryGrouping.model_json_schema(),
                    },
                    store=False,
                )
                if interaction.output_text:
                    grouping = StoryGrouping.model_validate_json(interaction.output_text)
                    break
            except Exception as exc:
                logger.warning("Story grouping failed with %s: %s", model_name, exc)

    groups: list[tuple[list[int], bool]] = []
    used: set[int] = set()
    if grouping is not None:
        for g in grouping.groups:
            ids = [i for i in dict.fromkeys(g.ids) if 0 <= i < len(items) and i not in used]
            if ids:
                used.update(ids)
                groups.append((ids, g.repeats_previous))
    groups.extend(([i], False) for i in range(len(items)) if i not in used)

    def lead_key(it: AnalyzedArticle) -> tuple[int, int]:
        return (it.analysis.importance, len(it.article.content))

    stories: list[Story] = []
    for ids, repeats in groups:
        members = sorted((items[i] for i in ids), key=lead_key, reverse=True)
        if repeats:
            logger.info("  repeat of a recent story, dropped: %s", members[0].analysis.title_ko)
            continue
        if len(members) > 1:
            logger.info(
                "  merged %d articles: %s", len(members), members[0].analysis.title_ko
            )
        stories.append(Story(lead=members[0], related=members[1:]))
    return stories


def pick_stories(stories: list[Story], base: int, cap: int) -> list[Story]:
    """Take the top `base` stories, then up to `cap` if the extra ones are important."""
    ordered = sorted(stories, key=lambda s: (s.importance, s.coverage), reverse=True)
    extra = [s for s in ordered[base:] if s.importance >= EXTRA_MIN_IMPORTANCE]
    return ordered[:base] + extra[: cap - base]


def _article_block(idx: int, story: Story) -> dict:
    """Render one story as a Slack mrkdwn section block, with related coverage links."""
    art = story.lead.article
    ana = story.lead.analysis
    importance = story.importance
    stars = "★" * importance + "☆" * (5 - importance)
    safe_title = escape_slack_mrkdwn(ana.title_ko)
    safe_summary = escape_slack_mrkdwn(ana.summary_ko)
    safe_source = escape_slack_mrkdwn(art.outlet or art.source)
    text = (
        f"*{idx}. <{art.url}|{safe_title}>*\n"
        f"`{ana.category}` | 중요도: {stars} ({importance}/5) | 출처: {safe_source}\n"
        f"{safe_summary}"
    )
    if story.related:
        links = ", ".join(
            f"<{it.article.url}|{escape_slack_mrkdwn(it.article.outlet or it.article.source)}>"
            for it in story.related[:MAX_RELATED_LINKS]
        )
        more = len(story.related) - MAX_RELATED_LINKS
        suffix = f" 외 {more}건" if more > 0 else ""
        text += f"\n_관련 보도 {len(story.related)}건: {links}{suffix}_"
    return {"type": "section", "text": {"type": "mrkdwn", "text": text}}


def _section_header(text: str) -> dict:
    return {"type": "section", "text": {"type": "mrkdwn", "text": f"*{text}*"}}


def build_slack_payload(
    domestic: list[Story],
    overseas: list[Story],
) -> dict:
    """Build a Block Kit payload: domestic section first, then global section."""
    kst = timezone(timedelta(hours=9))
    today_str = datetime.now(kst).strftime("%Y-%m-%d %H:%M KST")
    total = len(domestic) + len(overseas)

    blocks: list[dict] = [
        {
            "type": "header",
            "text": {
                "type": "plain_text",
                "text": "☀️ 일일 핵융합 뉴스 브리핑",
                "emoji": True,
            },
        },
        {
            "type": "context",
            "elements": [
                {
                    "type": "mrkdwn",
                    "text": (
                        f"기준 시각: *{today_str}* | 국내 *{len(domestic)}건* · "
                        f"해외 *{len(overseas)}건* (총 {total}건)"
                    ),
                }
            ],
        },
        {"type": "divider"},
        _section_header("🇰🇷 국내 핵융합 주요 뉴스"),
    ]

    if domestic:
        blocks.extend(_article_block(i, s) for i, s in enumerate(domestic, 1))
    else:
        blocks.append(
            {"type": "context", "elements": [{"type": "mrkdwn", "text": "오늘은 선별된 국내 뉴스가 없습니다."}]}
        )

    blocks.append({"type": "divider"})
    blocks.append(_section_header("🌐 해외 핵심 동향"))

    if overseas:
        blocks.extend(_article_block(i, s) for i, s in enumerate(overseas, 1))
    else:
        blocks.append(
            {"type": "context", "elements": [{"type": "mrkdwn", "text": "오늘은 선별된 해외 뉴스가 없습니다."}]}
        )

    return {
        "text": f"일일 핵융합 뉴스 브리핑 (국내 {len(domestic)}건 · 해외 {len(overseas)}건)",
        "blocks": blocks,
    }


def send_slack_message(webhook_url: str, payload: dict) -> None:
    """POST the Block Kit payload to Slack Incoming Webhook."""
    resp = requests.post(
        webhook_url,
        json=payload,
        timeout=REQUEST_TIMEOUT_SECONDS,
    )
    resp.raise_for_status()
    logger.info("Slack notification sent successfully (HTTP %d).", resp.status_code)


def load_dotenv_if_present(dotenv_path: Path = BASE_DIR / ".env") -> None:
    """Load key=value pairs from .env if present without overriding existing env vars."""
    if not dotenv_path.exists():
        return
    for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, value)


def today_kst() -> str:
    """Return today's date in KST as an ISO string."""
    return datetime.now(KST).date().isoformat()


def already_ran_today() -> bool:
    """Return True if a run already completed today (KST)."""
    if not LAST_RUN_PATH.exists():
        return False
    return LAST_RUN_PATH.read_text(encoding="utf-8").strip() == today_kst()


def main() -> int:
    """Run the pipeline once per KST day for scheduled runs; manual runs always run."""
    is_scheduled = os.environ.get("GITHUB_EVENT_NAME") == "schedule"
    if is_scheduled and already_ran_today():
        logger.info("Already ran today (%s); skipping this scheduled run.", today_kst())
        return 0

    exit_code = run_pipeline()
    if exit_code == 0 and not is_dry_run():
        LAST_RUN_PATH.write_text(today_kst() + "\n", encoding="utf-8")
    return exit_code


def is_dry_run() -> bool:
    """DRY_RUN=1 logs the Slack payload instead of sending it and saves no state."""
    return os.environ.get("DRY_RUN", "").strip().lower() in {"1", "true", "yes"}


def run_pipeline() -> int:
    """Run the end-to-end fusion news collection, analysis, and Slack pipeline."""
    load_dotenv_if_present()
    gemini_api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    slack_webhook_url = os.environ.get("SLACK_WEBHOOK_URL", "").strip()

    if not gemini_api_key:
        logger.error("GEMINI_API_KEY environment variable is not set.")
        return 1
    if not slack_webhook_url and not is_dry_run():
        logger.error("SLACK_WEBHOOK_URL environment variable is not set.")
        return 1

    existing_hashes = load_sent_hashes()
    logger.info("Loaded %d previously sent article hashes.", len(existing_hashes))

    candidates, duplicate_hashes = fetch_rss_candidates(set(existing_hashes))
    if not candidates:
        logger.info("No new candidate articles found.")
        return 0

    client = genai.Client(api_key=gemini_api_key)
    model_candidates = [MODEL_NAME, *FALLBACK_MODELS]
    analyzed_items: list[AnalyzedArticle] = []
    processed_hashes: list[str] = list(duplicate_hashes)

    for idx, article in enumerate(candidates, start=1):
        logger.info("[%d/%d] Processing: %s", idx, len(candidates), article.title)
        article.content = extract_article_body(article)
        analysis = analyze_article(client, article, model_candidates)
        if analysis is None:
            continue

        processed_hashes.append(article.url_hash)
        logger.info(
            "  -> relevant=%s, domestic=%s, category=%s, importance=%d",
            analysis.is_relevant,
            analysis.is_domestic,
            analysis.category,
            analysis.importance,
        )
        item = AnalyzedArticle(article=article, analysis=analysis)
        if item.is_selected:
            analyzed_items.append(item)

    recent_stories = load_recent_stories()
    stories = group_stories(client, analyzed_items, recent_stories, model_candidates)
    domestic = pick_stories([s for s in stories if s.is_domestic], DOMESTIC_BASE, DOMESTIC_MAX)
    overseas = pick_stories([s for s in stories if not s.is_domestic], GLOBAL_BASE, GLOBAL_MAX)

    logger.info(
        "Selected %d global + %d domestic stories (from %d articles, %d stories).",
        len(overseas),
        len(domestic),
        len(analyzed_items),
        len(stories),
    )

    if is_dry_run():
        payload = build_slack_payload(domestic, overseas)
        for block in payload["blocks"]:
            text = block.get("text", {}).get("text") or ""
            logger.info("[DRY_RUN] %s", text.replace("\n", " / "))
        logger.info("[DRY_RUN] Slack send and state saving skipped.")
        return 0

    if domestic or overseas:
        payload = build_slack_payload(domestic, overseas)
        try:
            send_slack_message(slack_webhook_url, payload)
        except Exception as exc:
            # Do not persist hashes so the articles are retried on the next run.
            logger.error("Failed to send Slack message: %s", exc)
            return 1
    else:
        logger.info("No articles passed the importance thresholds; skipping Slack send.")

    save_recent_stories(recent_stories, overseas + domestic)

    if processed_hashes:
        updated = save_sent_hashes(existing_hashes, processed_hashes)
        logger.info(
            "Saved %d new hashes to %s (total stored: %d).",
            len(processed_hashes),
            SENT_ARTICLES_PATH.name,
            len(updated),
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
