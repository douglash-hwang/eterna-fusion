#!/usr/bin/env python3
"""Daily Nuclear Fusion News Collector, Analyzer, and Slack Notifier."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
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

MODEL_NAME = "gemini-3.8-flash"
FALLBACK_MODELS: tuple[str, ...] = ("gemini-3.5-flash-lite", "gemini-3.1-flash-lite")
MAX_SENT_HASHES = 1000
MAX_BODY_CHARS = 2500
MAX_ARTICLES_TO_SEND = 10
MIN_IMPORTANCE = 3
REQUEST_TIMEOUT_SECONDS = 15

USER_AGENT = (
    "Mozilla/5.0 (compatible; FusionNewsBot/1.0; +https://github.com)"
)

RSS_FEEDS: list[tuple[str, str]] = [
    (
        "Google News (EN)",
        'https://news.google.com/rss/search?q="nuclear+fusion"+OR+"tokamak"+OR+"stellarator"+when:1d&hl=en-US&gl=US&ceid=US:en',
    ),
    (
        "Google News (KR)",
        "https://news.google.com/rss/search?q=핵융합+OR+KSTAR+OR+인공태양+when:1d&hl=ko&gl=KR&ceid=KR:ko",
    ),
    (
        "ITER News",
        "https://www.iter.org/rss/news",
    ),
    (
        "arXiv Plasma Physics",
        "http://export.arxiv.org/rss/physics.plasm-ph",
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
WHITESPACE_PATTERN = re.compile(r"\s+")

SYSTEM_INSTRUCTION = (
    "당신은 핵융합 에너지 연구·기술·산업·투자·정책 분야의 전문 애널리스트입니다. "
    "주어진 기사가 실제 핵융합 에너지(자기/관성 가둠 핵융합, 토카막, 스텔라레이터, "
    "ITER, KSTAR, 민간 핵융합 스타트업, 관련 정책 및 연구 논문 등)와 관련이 있는지 "
    "엄격히 판별하고, 한국어로 정확하게 제목을 번역·정제하고 3줄로 요약하세요. "
    "Tokamak, Stellarator, Q값, 삼중수소(Tritium), 플라즈마, 디버터(Divertor) 등 "
    "핵심 전문 용어는 원어 또는 표준 한국어 기술 용어를 살려 작성하세요."
)


class ArticleAnalysis(BaseModel):
    """Structured LLM analysis schema for a candidate fusion article."""

    is_relevant: bool = Field(
        description="실제 핵융합 에너지 연구·기술·산업·투자·정책 관련 여부"
    )
    category: Literal[
        "연구/기술",
        "민간투자/스타트업",
        "정책/국제협력",
        "국내동향",
        "기타",
    ] = Field(description="기사 카테고리")
    importance: int = Field(
        ge=1,
        le=5,
        description="중요도 점수 (1: 매우 낮음 ~ 5: 획기적 돌파구/대규모 투자/주요 정책)",
    )
    title_ko: str = Field(description="자연스러운 한국어 기사 제목")
    summary_ko: str = Field(
        description="핵심 용어(Tokamak, Q값, 삼중수소 등)를 살린 한국어 3줄 요약"
    )


@dataclass
class CandidateArticle:
    """Represents a fetched and pre-filtered RSS article."""

    url_hash: str
    source: str
    title: str
    url: str
    rss_summary: str
    content: str = ""


@dataclass
class AnalyzedArticle:
    """Represents a candidate article paired with its LLM analysis."""

    article: CandidateArticle
    analysis: ArticleAnalysis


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


def fetch_rss_candidates(sent_hashes: set[str]) -> list[CandidateArticle]:
    """Collect and pre-filter articles from all configured RSS feeds."""
    candidates: list[CandidateArticle] = []
    batch_seen_hashes = set(sent_hashes)

    for source_name, feed_url in RSS_FEEDS:
        logger.info("Fetching RSS feed: %s", source_name)
        try:
            resp = requests.get(
                feed_url,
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
            url = (entry.get("link") or "").strip()
            title = clean_html_text(entry.get("title") or "")
            raw_summary = entry.get("summary") or entry.get("description") or ""
            summary = clean_html_text(raw_summary)

            if not url or not title:
                continue

            if source_name == "arXiv Plasma Physics":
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
            candidates.append(
                CandidateArticle(
                    url_hash=url_hash,
                    source=source_name,
                    title=title,
                    url=url,
                    rss_summary=summary,
                )
            )

    logger.info("Total candidate articles after 1st-stage filter: %d", len(candidates))
    return candidates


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


def build_slack_payload(selected: list[AnalyzedArticle]) -> dict:
    """Build a Slack Block Kit payload for the top selected fusion articles."""
    kst = timezone(timedelta(hours=9))
    today_str = datetime.now(kst).strftime("%Y-%m-%d %H:%M KST")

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
                    "text": f"기준 시각: *{today_str}* | 선별 기사: *{len(selected)}건*",
                }
            ],
        },
        {"type": "divider"},
    ]

    for idx, item in enumerate(selected, start=1):
        art = item.article
        ana = item.analysis
        stars = "★" * ana.importance + "☆" * (5 - ana.importance)
        safe_title = escape_slack_mrkdwn(ana.title_ko)
        safe_summary = escape_slack_mrkdwn(ana.summary_ko)
        safe_source = escape_slack_mrkdwn(art.source)

        blocks.append(
            {
                "type": "section",
                "text": {
                    "type": "mrkdwn",
                    "text": (
                        f"*{idx}. <{art.url}|{safe_title}>*\n"
                        f"`{ana.category}` | 중요도: {stars} ({ana.importance}/5) | 출처: {safe_source}\n"
                        f"{safe_summary}"
                    ),
                },
            }
        )
        blocks.append({"type": "divider"})

    return {
        "text": f"일일 핵융합 뉴스 브리핑 ({len(selected)}건)",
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


def main() -> int:
    """Run the end-to-end fusion news collection, analysis, and Slack pipeline."""
    load_dotenv_if_present()
    gemini_api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    slack_webhook_url = os.environ.get("SLACK_WEBHOOK_URL", "").strip()

    if not gemini_api_key:
        logger.error("GEMINI_API_KEY environment variable is not set.")
        return 1
    if not slack_webhook_url:
        logger.error("SLACK_WEBHOOK_URL environment variable is not set.")
        return 1

    existing_hashes = load_sent_hashes()
    logger.info("Loaded %d previously sent article hashes.", len(existing_hashes))

    candidates = fetch_rss_candidates(set(existing_hashes))
    if not candidates:
        logger.info("No new candidate articles found.")
        return 0

    client = genai.Client(api_key=gemini_api_key)
    model_candidates = [MODEL_NAME, *FALLBACK_MODELS]
    analyzed_items: list[AnalyzedArticle] = []
    processed_hashes: list[str] = []

    for idx, article in enumerate(candidates, start=1):
        logger.info("[%d/%d] Processing: %s", idx, len(candidates), article.title)
        article.content = extract_article_body(article)
        analysis = analyze_article(client, article, model_candidates)
        if analysis is None:
            continue

        processed_hashes.append(article.url_hash)
        logger.info(
            "  -> relevant=%s, category=%s, importance=%d",
            analysis.is_relevant,
            analysis.category,
            analysis.importance,
        )
        if analysis.is_relevant and analysis.importance >= MIN_IMPORTANCE:
            analyzed_items.append(AnalyzedArticle(article=article, analysis=analysis))

    selected = sorted(
        analyzed_items,
        key=lambda item: item.analysis.importance,
        reverse=True,
    )[:MAX_ARTICLES_TO_SEND]

    logger.info("Selected %d articles for Slack briefing.", len(selected))

    if selected:
        payload = build_slack_payload(selected)
        try:
            send_slack_message(slack_webhook_url, payload)
        except Exception as exc:
            logger.error("Failed to send Slack message: %s", exc)
            return 1
    else:
        logger.info("No relevant articles with importance >= %d; skipping Slack send.", MIN_IMPORTANCE)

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
