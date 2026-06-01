"""
One-shot image prefetcher for Nirvana ManyModalQA benchmark.

Downloads all images referenced by the first NUM_SAMPLES rows of
data/ManyModalQAData/official_aaai_split_dev_data.json into the cache
directory used by benchmarks/nirvana_manymodal.py:
    data/ManyModalQAData/images_cache/<md5(url)>.b64

Design notes:
- Wikimedia-compliant User-Agent with contact info (required by policy;
  https://meta.wikimedia.org/wiki/User-Agent_policy).
- Throttled to ~1 request/sec (well under Wikimedia's anonymous rate limit).
- 429 handling: exponential backoff with Retry-After header support.
- Idempotent: skips URLs whose cache file already exists.
- Per-URL summary at the end so you can see which ones still failed.

Usage:
    python prefetch_manymodal_images.py                    # default NUM_SAMPLES=30
    python prefetch_manymodal_images.py --num-samples 100
    python prefetch_manymodal_images.py --retry-failed     # also retry URLs whose cache is empty
"""
import argparse
import base64
import hashlib
import json
import ssl
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_DATA_PATH = _PROJECT_ROOT / "data/ManyModalQAData/official_aaai_split_dev_data.json"
_CACHE_DIR = _PROJECT_ROOT / "data/ManyModalQAData/images_cache"

# Wikimedia requires a compliant UA identifying the tool and providing a way
# to contact the maintainer. Generic browser UAs ("Mozilla/5.0") are blacklisted.
_USER_AGENT = (
    "MASOptimizerResearch/1.0 "
    "(https://github.com/research; contact=research@example.edu) "
    "Python-urllib/3.12"
)

# Throttle: sleep this long between successful requests
_BETWEEN_REQUESTS_SLEEP = 1.0

# Backoff on 429
_MAX_RETRIES = 5
_BASE_BACKOFF = 5.0  # first 429 waits this long


def _cache_path_for_url(url: str) -> Path:
    url_hash = hashlib.md5(url.encode()).hexdigest()
    return _CACHE_DIR / f"{url_hash}.b64"


def _fetch_once(url: str) -> bytes:
    """Single HTTP GET. Raises urllib.error.HTTPError on non-2xx."""
    ctx = ssl.create_default_context()
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    with urllib.request.urlopen(req, context=ctx, timeout=30) as resp:
        return resp.read()


def _download_with_backoff(url: str, idx: int, total: int) -> tuple[bool, str]:
    """Download a URL with 429-aware exponential backoff.

    Returns (success, message).
    """
    for attempt in range(_MAX_RETRIES):
        try:
            raw = _fetch_once(url)
            b64 = base64.b64encode(raw).decode("ascii")
            _cache_path_for_url(url).write_text(b64, encoding="ascii")
            return True, f"OK ({len(raw):,} bytes)"
        except urllib.error.HTTPError as e:
            if e.code == 429:
                # Respect Retry-After if provided; else exponential backoff
                retry_after = e.headers.get("Retry-After")
                if retry_after and retry_after.isdigit():
                    sleep_for = int(retry_after)
                else:
                    sleep_for = _BASE_BACKOFF * (2 ** attempt)
                print(
                    f"  [{idx}/{total}] 429 on attempt {attempt + 1}/{_MAX_RETRIES}; "
                    f"sleeping {sleep_for:.0f}s..."
                )
                time.sleep(sleep_for)
                continue
            else:
                return False, f"HTTPError {e.code}: {e.reason}"
        except Exception as e:
            return False, f"{type(e).__name__}: {e}"
    return False, f"Still 429 after {_MAX_RETRIES} retries"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-samples", type=int, default=30,
                        help="Number of dev samples to cover (default: 30)")
    parser.add_argument("--retry-failed", action="store_true",
                        help="Also retry URLs whose cached .b64 file is empty")
    args = parser.parse_args()

    _CACHE_DIR.mkdir(parents=True, exist_ok=True)

    with open(_DATA_PATH, "r", encoding="utf-8") as f:
        dev = json.load(f)

    samples = dev[:args.num_samples]
    # Collect unique (url, sample_idx) pairs
    urls = []
    seen = set()
    for i, s in enumerate(samples):
        img = s.get("image")
        if not img or not isinstance(img, dict):
            continue
        url = img.get("url", "")
        if not url or url in seen:
            continue
        seen.add(url)
        urls.append((i, url))

    print(f"First {args.num_samples} samples reference {len(urls)} unique image URLs")
    print(f"Cache dir: {_CACHE_DIR}")
    print()

    already_cached = 0
    to_download = []
    for sample_idx, url in urls:
        cache_path = _cache_path_for_url(url)
        if cache_path.exists():
            size = cache_path.stat().st_size
            if size > 0 and not args.retry_failed:
                already_cached += 1
                continue
            if size == 0:
                print(f"  [cache] empty file for {url[:80]} — will re-download")
        to_download.append((sample_idx, url))

    print(f"Already cached: {already_cached}")
    print(f"To download:    {len(to_download)}")
    print()

    if not to_download:
        print("Nothing to do.")
        return

    results = {"ok": 0, "fail": 0, "failed_urls": []}
    for n, (sample_idx, url) in enumerate(to_download, start=1):
        print(f"[{n}/{len(to_download)}] sample={sample_idx} {url[:100]}")
        ok, msg = _download_with_backoff(url, n, len(to_download))
        print(f"  → {msg}")
        if ok:
            results["ok"] += 1
        else:
            results["fail"] += 1
            results["failed_urls"].append((url, msg))
        # Throttle between successful requests so we don't trip rate limits again
        if n < len(to_download):
            time.sleep(_BETWEEN_REQUESTS_SLEEP)

    print()
    print("=" * 70)
    print(f"Done. OK={results['ok']}  FAIL={results['fail']}")
    if results["failed_urls"]:
        print("\nFailed URLs:")
        for url, msg in results["failed_urls"]:
            print(f"  [{msg}]")
            print(f"    {url}")
        sys.exit(1)


if __name__ == "__main__":
    main()
