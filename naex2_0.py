#!/usr/bin/env python3
"""
NAEX 2.0 - personal AI agent for content creators.

Every day it:
  1. finds topics in your niche (Google Trends, Google News RSS, YouTube Data API),
  2. keeps only topics that are GROWING FAST (not already at their peak),
  3. asks an AI model (free local Ollama, or an optional paid API) to explain
     each trend and write 3 content ideas (hook, format, caption),
  4. saves a short report you can read in under 2 minutes.

No Instagram scraping. No API keys inside the code - keys come from .env
(on your PC) or GitHub Secrets (in GitHub Actions).
"""
import argparse
import datetime as dt
import json
import os
import sqlite3
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import quote_plus

import requests
from dotenv import load_dotenv

load_dotenv()
ROOT = Path(__file__).resolve().parent

if hasattr(sys.stdout, "reconfigure"):          # Windows console + non-English text
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def env(name, default=""):
    """Read a setting. Empty values fall back to the default."""
    return os.getenv(name, "").strip() or default


NICHE = env("NAEX_NICHE", "fitness")
CFG = {
    "niche": NICHE,
    "content_type": env("NAEX_CONTENT_TYPE", "Reels"),
    "geo": env("NAEX_COUNTRY_CODE", "US").upper(),      # e.g. US, IN, GB
    "lang": env("NAEX_LANGUAGE_CODE", "en").lower(),    # e.g. en, hi
    "lang_name": env("NAEX_LANGUAGE_NAME", "English"),
    "seeds": [s.strip() for s in env("NAEX_SEED_KEYWORDS", NICHE).split(",") if s.strip()],
    "top_n": int(env("NAEX_TOP_N", "5")),
    "ollama_url": env("OLLAMA_URL", "http://localhost:11434"),
    "ollama_model": env("OLLAMA_MODEL", "llama3.2"),
    "youtube_key": env("YOUTUBE_API_KEY"),
    "anthropic_key": env("ANTHROPIC_API_KEY"),
    "anthropic_model": env("ANTHROPIC_MODEL", "claude-sonnet-5-5"),
}

UA = {"User-Agent": "NAEX/2.0 (personal content assistant)"}
YT = "https://www.googleapis.com/youtube/v3"


def log(msg):
    print(msg, flush=True)


def now_utc():
    return dt.datetime.now(dt.timezone.utc)


# --------------------------------------------------------------------------
# 1. DATA SOURCES
# --------------------------------------------------------------------------
def trends_signal(kw):
    """Google Trends (via pytrends). Last 7 days, hourly. Can be rate-limited."""
    try:
        from pytrends.request import TrendReq
        pt = TrendReq(hl=f"{CFG['lang']}-{CFG['geo']}", tz=0, timeout=(10, 25))
        pt.build_payload([kw], timeframe="now 7-d", geo=CFG["geo"])
        df = pt.interest_over_time()
        if df is None or df.empty or kw not in df:
            return None
        s = df[kw].astype(float).rolling(6, min_periods=1).mean()
        cut = s.index.max() - dt.timedelta(days=2)
        recent = float(s[s.index > cut].mean())
        base = float(s[s.index <= cut].mean())
        peak = float(s.max()) or 1.0
        return {
            "recent": round(recent, 1),
            "base": round(base, 1),
            "momentum": round(recent / max(base, 1.0), 2),
            "peak_ratio": round(float(s.iloc[-1]) / peak, 2),
        }
    except Exception as e:
        log(f"  (Google Trends skipped for '{kw}': {type(e).__name__})")
        return None


def rising_queries(seed):
    """Google Trends 'rising' related searches for a seed keyword."""
    try:
        from pytrends.request import TrendReq
        pt = TrendReq(hl=f"{CFG['lang']}-{CFG['geo']}", tz=0, timeout=(10, 25))
        pt.build_payload([seed], timeframe="now 7-d", geo=CFG["geo"])
        rq = pt.related_queries().get(seed, {}).get("rising")
        if rq is None or rq.empty:
            return []
        return [str(q) for q in rq["query"].head(3)]
    except Exception:
        return []


def news_signal(kw):
    """Google News RSS: how many stories today vs the average of the 6 days before."""
    def fetch(period):
        url = ("https://news.google.com/rss/search?q=" + quote_plus(f"{kw} when:{period}")
               + f"&hl={CFG['lang']}&gl={CFG['geo']}&ceid={CFG['geo']}:{CFG['lang']}")
        r = requests.get(url, headers=UA, timeout=20)
        r.raise_for_status()
        items = ET.fromstring(r.content).findall("./channel/item")
        return [i.findtext("title", "") for i in items]
    try:
        d1, d7 = fetch("1d"), fetch("7d")
    except Exception as e:
        log(f"  (Google News skipped for '{kw}': {type(e).__name__})")
        return None
    prior_avg = max((len(d7) - len(d1)) / 6.0, 1.0)
    return {
        "today": len(d1),
        "prior_avg": round(prior_avg, 1),
        "ratio": round(len(d1) / prior_avg, 2),
        "headlines": (d1 or d7)[:4],
    }


def youtube_signal(kw):
    """YouTube Data API: views per hour of the most-viewed videos from the last 48h."""
    key = CFG["youtube_key"]
    if not key:
        return None
    try:
        since = (now_utc() - dt.timedelta(hours=48)).strftime("%Y-%m-%dT%H:%M:%SZ")
        s = requests.get(f"{YT}/search", timeout=20, params={
            "part": "snippet", "q": kw, "type": "video", "order": "viewCount",
            "publishedAfter": since, "regionCode": CFG["geo"],
            "relevanceLanguage": CFG["lang"], "maxResults": 8, "key": key})
        s.raise_for_status()
        ids = [i["id"]["videoId"] for i in s.json().get("items", [])]
        if not ids:
            return {"best_vph": 0, "videos": []}
        v = requests.get(f"{YT}/videos", timeout=20, params={
            "part": "statistics,snippet", "id": ",".join(ids), "key": key})
        v.raise_for_status()
        vids = []
        for it in v.json().get("items", []):
            published = dt.datetime.fromisoformat(it["snippet"]["publishedAt"].replace("Z", "+00:00"))
            hours = max((now_utc() - published).total_seconds() / 3600.0, 1.0)
            views = int(it["statistics"].get("viewCount", 0))
            vids.append({"title": it["snippet"]["title"], "views": views, "vph": int(views / hours)})
        vids.sort(key=lambda x: x["vph"], reverse=True)
        return {"best_vph": vids[0]["vph"] if vids else 0, "videos": vids[:3]}
    except Exception as e:
        log(f"  (YouTube skipped for '{kw}': {type(e).__name__})")
        return None


# --------------------------------------------------------------------------
# 2. FIND ONLY FAST-GROWING TRENDS
# --------------------------------------------------------------------------
def gather_candidates():
    cands = list(dict.fromkeys(CFG["seeds"]))
    for seed in CFG["seeds"][:4]:
        for q in rising_queries(seed):
            if q.lower() not in [c.lower() for c in cands]:
                cands.append(q)
        time.sleep(2)
    return cands[:12]


def is_rising(c):
    """Growing fast, but not already at its peak."""
    t, n, y = c["trends"], c["news"], c["yt"]
    if t:
        return (t["momentum"] >= 1.4        # at least +40% vs the 5 days before
                and t["recent"] >= 5        # ignore tiny noise
                and t["peak_ratio"] >= 0.6  # not already falling after a peak
                and t["recent"] <= 80)      # not saturated (already at the top)
    if n and n["ratio"] >= 2 and n["today"] >= 3:   # fallback if Trends is blocked
        return y is None or y["best_vph"] >= 500
    return False


def score(c):
    t, n, y = c["trends"], c["news"], c["yt"]
    got, total = 0.0, 0.0
    if t:
        total += 40
        got += 40 * min(t["momentum"], 4) / 4
    if n:
        total += 30
        got += 30 * min(n["ratio"], 4) / 4
    if y:
        total += 30
        got += 30 * min(y["best_vph"] / 5000.0, 1)
    return round(got / total * 100) if total else 0


def growth_text(c):
    bits = []
    t, n, y = c["trends"], c["news"], c["yt"]
    if t:
        bits.append(f"search interest {round((t['momentum'] - 1) * 100)}% higher than the 5 days before")
    if n:
        bits.append(f"{n['today']} news stories today vs about {n['prior_avg']}/day before")
    if y and y["best_vph"]:
        bits.append(f"top new video gaining ~{y['best_vph']:,} views/hour")
    return "; ".join(bits) or "growing"


def analyse(topic):
    log(f"- checking: {topic}")
    c = {"topic": topic, "trends": trends_signal(topic), "news": news_signal(topic), "yt": youtube_signal(topic)}
    time.sleep(2)
    c["rising"] = is_rising(c)
    c["score"] = score(c)
    c["growth"] = growth_text(c)
    return c


# --------------------------------------------------------------------------
# 3. AI EXPLANATION + IDEAS
# --------------------------------------------------------------------------
def build_prompt(c):
    heads = "\n".join(f"- {h}" for h in (c["news"] or {}).get("headlines", [])) or "- (none)"
    vids = "\n".join(f"- {v['title']}" for v in (c["yt"] or {}).get("videos", [])) or "- (none)"
    return f"""You are a content strategist for a creator in the "{CFG['niche']}" niche who makes {CFG['content_type']}.
Audience country: {CFG['geo']}. Write ALL text in {CFG['lang_name']}, in very simple words.

Trend: {c['topic']}
Growth data: {c['growth']}
Recent news headlines:
{heads}
Recent popular videos:
{vids}

Return ONLY valid JSON in exactly this shape:
{{"why": "2 short sentences: why it is trending now",
 "lifespan": "one of: a few days / 1-2 weeks / a few months / evergreen - plus 1 short reason",
 "ideas": [
  {{"hook": "first line, max 12 words", "format": "e.g. 30-second Reel, talking head", "caption": "1-2 lines with 3 hashtags"}},
  {{"hook": "...", "format": "...", "caption": "..."}},
  {{"hook": "...", "format": "...", "caption": "..."}}
 ]}}
Rules: exactly 3 ideas, each one different. Do not invent facts or statistics."""


def call_ollama(prompt):
    r = requests.post(f"{CFG['ollama_url']}/api/generate", timeout=300, json={
        "model": CFG["ollama_model"], "prompt": prompt, "stream": False, "format": "json",
        "options": {"num_ctx": 2048, "temperature": 0.7}})
    r.raise_for_status()
    return r.json()["response"]


def call_anthropic(prompt):
    r = requests.post("https://api.anthropic.com/v1/messages", timeout=120, headers={
        "x-api-key": CFG["anthropic_key"], "anthropic-version": "2023-06-01",
        "content-type": "application/json"}, json={
        "model": CFG["anthropic_model"], "max_tokens": 900,
        "messages": [{"role": "user", "content": prompt}]})
    r.raise_for_status()
    return r.json()["content"][0]["text"]


def parse_json(text):
    a, b = text.find("{"), text.rfind("}")
    data = json.loads(text[a:b + 1])
    ideas = data.get("ideas", [])[:3]
    if len(ideas) < 3 or not data.get("why"):
        raise ValueError("incomplete answer")
    return {"why": str(data["why"]), "lifespan": str(data.get("lifespan", "unknown")),
            "ideas": [{k: str(i.get(k, "")) for k in ("hook", "format", "caption")} for i in ideas]}


def fallback(c):
    t = c["topic"]
    return {
        "why": f"'{t}' is getting more searches and coverage than usual. ({c['growth']}). "
               "AI explanation was not available, so this is a basic summary.",
        "lifespan": "unknown - check again tomorrow",
        "ideas": [
            {"hook": f"Everyone is talking about {t} - here is the truth", "format": "30-sec Reel, talking head",
             "caption": f"{t}: what you need to know. #{NICHE.replace(' ', '')}"},
            {"hook": f"3 mistakes people make with {t}", "format": "Carousel / list video",
             "caption": f"Avoid these 3 {t} mistakes. #{NICHE.replace(' ', '')}"},
            {"hook": f"I tried {t} so you do not have to", "format": "Short vlog, 45 sec",
             "caption": f"My honest result with {t}. #{NICHE.replace(' ', '')}"},
        ],
    }


def explain(c, mode):
    prompt = build_prompt(c)
    use_paid = mode == "anthropic" or (mode == "auto" and CFG["anthropic_key"])
    if mode == "none":
        return fallback(c)
    for attempt in (1, 2):
        try:
            return parse_json(call_anthropic(prompt) if use_paid else call_ollama(prompt))
        except Exception as e:
            log(f"  (AI attempt {attempt} failed: {type(e).__name__}: {str(e)[:80]})")
    return fallback(c)


# --------------------------------------------------------------------------
# 4. REPORT + DATABASE
# --------------------------------------------------------------------------
def make_report(date, items):
    lines = [f"# NAEX 2.0 - Daily Trends - {date}", "",
             f"Niche: {CFG['niche']} | Format: {CFG['content_type']} | Country: {CFG['geo']}", ""]
    if not items:
        lines += ["No fast-rising trends found today. This is normal - check again tomorrow.", ""]
    for i, (c, ai) in enumerate(items, 1):
        lines += [f"## {i}. {c['topic']}  (score {c['score']}/100)", "",
                  f"Growth: {c['growth']}", "",
                  f"Why: {ai['why']}", "",
                  f"How long: {ai['lifespan']}", "", "Ideas:"]
        for n, idea in enumerate(ai["ideas"], 1):
            lines += [f"{n}. Hook: {idea['hook']}",
                      f"   Format: {idea['format']}",
                      f"   Caption: {idea['caption']}"]
        lines.append("")
    words = len(" ".join(lines).split())
    lines.append(f"(about {max(1, round(words / 200))} min read)")
    return "\n".join(lines)


def save_db(date, cands):
    con = sqlite3.connect(ROOT / "trends.db")
    con.execute("""CREATE TABLE IF NOT EXISTS observations(
        date TEXT, topic TEXT, rising INTEGER, score INTEGER, growth TEXT)""")
    con.executemany("INSERT INTO observations VALUES (?,?,?,?,?)",
                    [(date, c["topic"], int(c["rising"]), c["score"], c["growth"]) for c in cands])
    con.commit()
    con.close()


def main():
    ap = argparse.ArgumentParser(description="NAEX 2.0 daily trend agent")
    ap.add_argument("--llm", choices=["auto", "ollama", "anthropic", "none"], default="auto",
                    help="auto = paid API if a key exists, otherwise free Ollama")
    ap.add_argument("--publish", metavar="DIR", help="also copy the report to DIR (latest.md + dated file)")
    args = ap.parse_args()

    date = dt.date.today().isoformat()
    log(f"NAEX 2.0 - {date} - niche '{CFG['niche']}' - country {CFG['geo']}")
    if not CFG["youtube_key"]:
        log("Note: YOUTUBE_API_KEY is empty, so YouTube data is skipped.")

    cands = [analyse(t) for t in gather_candidates()]
    rising = sorted([c for c in cands if c["rising"]], key=lambda c: c["score"], reverse=True)
    top = rising[:CFG["top_n"]]
    log(f"{len(rising)} rising trend(s) found; writing ideas for {len(top)}.")

    items = []
    for c in top:
        log(f"- AI ideas for: {c['topic']}")
        items.append((c, explain(c, args.llm)))

    report = make_report(date, items)
    out = ROOT / "reports"
    out.mkdir(exist_ok=True)
    (out / f"{date}.md").write_text(report, encoding="utf-8")
    if args.publish:
        pub = Path(args.publish)
        pub.mkdir(parents=True, exist_ok=True)
        (pub / f"{date}.md").write_text(report, encoding="utf-8")
        (pub / "latest.md").write_text(report, encoding="utf-8")
    save_db(date, cands)
    log(f"\nDone. Report saved: reports/{date}.md\n")
    print(report)


if __name__ == "__main__":
    main()
