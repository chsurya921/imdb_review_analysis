"""
IMDb review extractor.

Two ways to get every review of a movie into a CSV:

  1. From a live link  (clicks "25 more" until all reviews are loaded):
         python imdb_extract.py --url https://www.imdb.com/title/tt33764258/reviews/
         (add --show if IMDb blocks the invisible browser)

  2. From a saved HTML file (reviews that were loaded when the page was saved):
         python imdb_extract.py --html "The_Odyssey_reviews.html"

  3. From your own Chrome (best if IMDb shows "confirm you are human"):
         # start Chrome with debugging (macOS), pass the human check by hand,
         # open the reviews page, then in another terminal run:
         /Applications/Google\\ Chrome.app/Contents/MacOS/Google\\ Chrome \\
             --remote-debugging-port=9222 --user-data-dir=/tmp/chrome-imdb
         python imdb_extract.py --cdp

Setup for options 1 and 3:
    pip install playwright beautifulsoup4 lxml pandas
    playwright install chromium
"""
import argparse
import json
import re
import time

import pandas as pd
from bs4 import BeautifulSoup


# --------------------------------------------------------------------------
# Parsing (works on a saved file or on HTML grabbed from a live page)
# --------------------------------------------------------------------------
def _json_votes(soup):
    """Vote counts exist only in the embedded JSON (first batch of reviews)."""
    tag = soup.find("script", id="__NEXT_DATA__")
    votes = {}
    if not tag:
        return votes
    try:
        data = json.loads(tag.string)
        edges = data["props"]["pageProps"]["contentData"]["data"]["title"]["reviews"]["edges"]
        for e in edges:
            n = e["node"]
            votes[n["id"]] = {
                "helpful_up": n["helpfulness"]["upVotes"],
                "helpful_down": n["helpfulness"]["downVotes"],
                "spoiler": n.get("spoiler"),
                "json_text": n["text"]["originalText"].get("plaidHtml"),
            }
    except (KeyError, TypeError, json.JSONDecodeError):
        pass
    return votes


def parse_html(html):
    soup = BeautifulSoup(html, "lxml")
    votes = _json_votes(soup)
    movie = soup.title.get_text(strip=True) if soup.title else ""
    rows = []
    for card in soup.select("article.user-review-item"):
        link = card.select_one("a[href*='/review/rw']")
        m = re.search(r"/(rw\d+)/", link["href"]) if link else None
        rid = m.group(1) if m else None

        rating = card.select_one("span.ipc-rating-star--rating")
        title = card.select_one("[data-testid=review-summary] h4")
        body = card.select_one("div.ipc-html-content-inner-div")
        author = card.select_one("[data-testid=author-link]")
        date = card.select_one("li.review-date")

        text = body.get_text(" ", strip=True) if body else None
        if not text:  # spoiler reviews: text is hidden until clicked
            raw = votes.get(rid, {}).get("json_text")
            if raw:
                text = BeautifulSoup(raw.replace("<br/>", " "), "lxml").get_text(" ", strip=True)

        rows.append({
            "review_id": rid,
            "title": title.get_text(strip=True) if title else None,
            "text": text,
            "rating": int(rating.get_text(strip=True)) if rating else None,
            "author": author.get_text(strip=True) if author else None,
            "date": date.get_text(strip=True) if date else None,
            "helpful_up": votes.get(rid, {}).get("helpful_up"),
            "helpful_down": votes.get(rid, {}).get("helpful_down"),
            "spoiler": votes.get(rid, {}).get("spoiler"),
        })
    if not rows:
        return pd.DataFrame(columns=[
            "review_id", "title", "text", "rating", "author",
            "date", "helpful_up", "helpful_down", "spoiler", "movie",
        ])
    df = pd.DataFrame(rows).drop_duplicates(subset="review_id")
    df["movie"] = movie
    return df


def normalize_imdb_reviews_url(url: str) -> str:
    """Ensure a pasted IMDb title URL points to its /reviews/ page."""
    cleaned = (url or "").strip()
    if not cleaned:
        raise ValueError("Please enter an IMDb reviews page URL.")
    if not cleaned.startswith(("http://", "https://")):
        cleaned = "https://" + cleaned
    m = re.match(r"^(https?://(?:www\.|m\.)?imdb\.com/title/tt\d+)(?:/.*)?$", cleaned)
    if m and "/reviews" not in cleaned:
        return m.group(1) + "/reviews/"
    return cleaned


def fetch_reviews_from_url(url: str, max_reviews: int | None = 500) -> pd.DataFrame:
    """Fetch reviews directly from an IMDb review page URL up to max_reviews."""
    import requests

    norm_url = normalize_imdb_reviews_url(url)
    if "imdb.com" not in norm_url.lower():
        raise ValueError("URL must be an IMDb review page (e.g., https://www.imdb.com/title/tt33764258/reviews/).")

    # Fast path via requests when <= 25 reviews are requested
    if max_reviews is not None and max_reviews <= 25:
        try:
            resp = requests.get(
                norm_url,
                headers={
                    "User-Agent": (
                        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
                        "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
                    ),
                    "Accept-Language": "en-US,en;q=0.9",
                },
                timeout=15,
            )
            if resp.ok:
                df_fast = parse_html(resp.text)
                if not df_fast.empty:
                    return df_fast.head(max_reviews).reset_index(drop=True)
        except Exception:
            pass

    html = fetch_all_html(
        norm_url,
        max_clicks=400,
        pause=1.0,
        headless=True,
        cdp=False,
        max_reviews=max_reviews,
        save_debug=False,
        exit_on_error=False,
    )
    df = parse_html(html)
    if df.empty:
        raise RuntimeError(
            "No review cards could be parsed from that IMDb URL. "
            "IMDb may have shown a human check; save the page as .html in your browser and upload it instead."
        )
    if max_reviews is not None:
        df = df.head(max_reviews)
    return df.reset_index(drop=True)


# --------------------------------------------------------------------------
# Live extraction (click "25 more" until every review is loaded)
# --------------------------------------------------------------------------
def fetch_all_html(
    url,
    max_clicks=400,
    pause=1.5,
    headless=True,
    cdp=False,
    max_reviews=None,
    save_debug=True,
    exit_on_error=True,
):
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        if cdp:
            # attach to a Chrome you started yourself (see README at the top)
            browser = p.chromium.connect_over_cdp("http://localhost:9222")
            ctx = browser.contexts[0]
            pages = [pg for pg in ctx.pages if "imdb.com" in pg.url]
            page = pages[0] if pages else ctx.pages[0]
            print("Attached to:", page.url)
        else:
            browser = p.chromium.launch(
                headless=headless,
                args=["--disable-blink-features=AutomationControlled"])
            ctx = browser.new_context(
                user_agent=("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
                            "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"),
                viewport={"width": 1366, "height": 900},
                locale="en-US")
            page = ctx.new_page()
            page.goto(url, wait_until="domcontentloaded")
            if not headless:
                input("Browser is open. Complete any human check, wait until "
                      "reviews are visible, then press Enter here... ")

        try:
            page.wait_for_selector("article.user-review-item", timeout=30000)
        except Exception:
            title = page.title()
            if save_debug:
                page.screenshot(path="debug.png", full_page=True)
                open("debug.html", "w", encoding="utf-8").write(page.content())
                print("Page title:", title)
                print("No review cards found. Saved debug.png and debug.html - "
                      "open them to see what IMDb returned.")
            if not cdp:
                browser.close()
            if exit_on_error:
                raise SystemExit(1)
            raise RuntimeError(
                f"No review cards found on IMDb page (page title: '{title}'). "
                "IMDb may have triggered a human-verification check in headless mode. "
                "You can save the page as .html from your browser and upload it, or run `imdb_extract.py --cdp`."
            )

        fails = 0
        try:
            for i in range(max_clicks):
                current_n = page.locator("article.user-review-item").count()
                if max_reviews is not None and current_n >= max_reviews:
                    print(f"Reached max_reviews={max_reviews} ({current_n} loaded).")
                    break
                btn = page.locator("button.ipc-see-more__button:has-text('more')")
                if btn.count() == 0 or not btn.first.is_visible():
                    print("No more 'load more' button: all reviews loaded.")
                    break
                before = page.locator("article.user-review-item").count()
                btn.first.scroll_into_view_if_needed()
                btn.first.click()
                try:
                    page.wait_for_function(
                        "n => document.querySelectorAll('article.user-review-item').length > n",
                        arg=before, timeout=20000)
                    fails = 0
                except Exception:
                    fails += 1
                    print(f"  no new reviews (try {fails}/4), waiting 15s...")
                    if fails >= 4:
                        break  # blocked or finished
                    time.sleep(15)
                    continue
                n = page.locator("article.user-review-item").count()
                print(f"loaded {n} reviews")
                if max_reviews is not None and n >= max_reviews:
                    print(f"Reached max_reviews={max_reviews}.")
                    break
                time.sleep(pause)  # stay polite
                if save_debug and i % 40 == 39:  # safety snapshot so nothing is lost
                    parse_html(page.content()).to_csv("reviews_partial.csv", index=False)
                    print("  (progress saved to reviews_partial.csv)")
        except KeyboardInterrupt:
            print("Stopped by you - saving what was collected so far.")
        except Exception as e:
            print("Error during loading:", repr(e), "- saving what was collected so far.")

        # reveal spoiler-hidden reviews in one go (normal reviews are already in the DOM)
        try:
            page.evaluate("document.querySelectorAll('button.review-spoiler-button')"
                          ".forEach(b => b.click())")
            time.sleep(3)
        except Exception:
            pass
        html = page.content()
        if save_debug:
            open("last_page.html", "w", encoding="utf-8").write(html)
        if not cdp:
            browser.close()
    return html


# --------------------------------------------------------------------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url")
    ap.add_argument("--html")
    ap.add_argument("--out", default="reviews.csv")
    ap.add_argument("--cdp", action="store_true",
                    help="attach to your own Chrome started with --remote-debugging-port=9222")
    ap.add_argument("--show", action="store_true",
                    help="open a visible browser window (use if headless is blocked)")
    ap.add_argument("--max-reviews", type=int, default=None,
                    help="stop scraping after loading at least this many reviews")
    a = ap.parse_args()

    if a.html:
        html = open(a.html, encoding="utf-8", errors="ignore").read()
    elif a.url or a.cdp:
        html = fetch_all_html(a.url, headless=not a.show, cdp=a.cdp, max_reviews=a.max_reviews)
    else:
        ap.error("give --url, --cdp or --html")

    df = parse_html(html)
    if a.max_reviews is not None:
        df = df.head(a.max_reviews)
    df.to_csv(a.out, index=False)
    print(f"saved {len(df)} reviews to {a.out}")
