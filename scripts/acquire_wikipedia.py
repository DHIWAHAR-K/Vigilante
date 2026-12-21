"""Acquire and restore the pinned English Wikipedia retrieval benchmark.

Downloads publicly available Wikipedia article text at pinned revisions
through the standard MediaWiki API. No credentials, no paid services, no
model downloads, no publishing: article content and indexes stay outside
Git under data/, and only the provenance manifest, questions and judgments
are committed under benchmarks/wikipedia/.

Three separated modes:

  (default)      Local offline verification of the existing corpus against
                 the local manifest; exit nonzero naming any drifted or
                 missing source.
  --restore      Pinned restoration (network, explicit opt-in): rebuild the
                 local corpus from the read-only tracked manifest
                 benchmarks/wikipedia/manifest.json by fetching the exact
                 recorded revisions only. Never resolves current revisions,
                 never rewrites pins, never calls bootstrap. Both byte
                 hashes are verified before any file is promoted; on any
                 failure the existing corpus is preserved and the affected
                 source is named. A repeat run with valid files fetches
                 nothing.
  --bootstrap    Intentional new benchmark creation: resolve the current
                 revision of every seed article and write the LOCAL manifest
                 only. The tracked benchmarks/wikipedia/manifest.json is
                 never written implicitly; pass --write-tracked-manifest to
                 record the new pins deliberately (this invalidates frozen
                 passage IDs and judgments).

Rights: English Wikipedia text is CC BY-SA 4.0 (attribution: Wikipedia
contributors). The redistribution decision recorded in the manifest is
"restricted": content is used locally for evaluation and kept out of the
repository.

Usage:
  python3 scripts/acquire_wikipedia.py                  # local verification
  python3 scripts/acquire_wikipedia.py --restore       # pinned restoration
  python3 scripts/acquire_wikipedia.py --restore --data-dir EMPTY_DIR
  python3 scripts/acquire_wikipedia.py --bootstrap      # new benchmark, local
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data" / "retrieval-wikipedia"
BENCHMARK_DIR = REPO_ROOT / "benchmarks" / "wikipedia"
API = "https://en.wikipedia.org/w/api.php"
USER_AGENT = "Vigilante-retrieval-benchmark/1.0 (https://github.com/DHIWAHAR-K/Vigilante)"
EXTRACTOR_VERSION = "wikipedia-textextracts-1"
CHUNKER_VERSION = "fixed-800-overlap-120-1"
LICENSE_URL = "https://creativecommons.org/licenses/by-sa/4.0/"
REQUEST_PAUSE_SECONDS = 0.5

# Seed list: 37 articles across three subjects and six families. Families
# are the related-article groups used by the evaluation; each family sits
# entirely in one split.
SEED: list[tuple[str, str, str]] = [
    # subject, family (split), article title
    ("astronomy", "solar-system", "Mercury (planet)"),
    ("astronomy", "solar-system", "Venus"),
    ("astronomy", "solar-system", "Mars"),
    ("astronomy", "solar-system", "Jupiter"),
    ("astronomy", "solar-system", "Saturn"),
    ("astronomy", "solar-system", "Uranus"),
    ("astronomy", "solar-system", "Neptune"),
    ("astronomy", "space-telescopes", "Hubble Space Telescope"),
    ("astronomy", "space-telescopes", "James Webb Space Telescope"),
    ("astronomy", "space-telescopes", "Keck Observatory"),
    ("astronomy", "space-telescopes", "Very Large Telescope"),
    ("astronomy", "space-telescopes", "Atacama Large Millimeter Array"),
    ("astronomy", "space-telescopes", "Arecibo Observatory"),
    ("marine-biology", "coral-reefs", "Coral reef"),
    ("marine-biology", "coral-reefs", "Great Barrier Reef"),
    ("marine-biology", "coral-reefs", "Coral bleaching"),
    ("marine-biology", "coral-reefs", "Fringing reef"),
    ("marine-biology", "coral-reefs", "Coral"),
    ("marine-biology", "coral-reefs", "Parrotfish"),
    ("marine-biology", "marine-mammals", "Whale"),
    ("marine-biology", "marine-mammals", "Dolphin"),
    ("marine-biology", "marine-mammals", "Pinniped"),
    ("marine-biology", "marine-mammals", "Humpback whale"),
    ("marine-biology", "marine-mammals", "Sperm whale"),
    ("marine-biology", "marine-mammals", "Manatee"),
    ("rail-transport", "steam-locomotives", "Steam locomotive"),
    ("rail-transport", "steam-locomotives", "Flying Scotsman (train)"),
    ("rail-transport", "steam-locomotives", "Mallard (locomotive)"),
    ("rail-transport", "steam-locomotives", "Union Pacific Big Boy"),
    ("rail-transport", "steam-locomotives", "LNER Class A4"),
    ("rail-transport", "steam-locomotives", "SR Merchant Navy class"),
    ("rail-transport", "heritage-railways", "Heritage railway"),
    ("rail-transport", "heritage-railways", "Ffestiniog Railway"),
    ("rail-transport", "heritage-railways", "Talyllyn Railway"),
    ("rail-transport", "heritage-railways", "Snowdon Mountain Railway"),
    ("rail-transport", "heritage-railways", "Bluebell Railway"),
    ("rail-transport", "heritage-railways", "Severn Valley Railway"),
]


def _slug(title: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
    if not slug:
        raise ValueError(f"cannot derive a slug from {title!r}")
    return slug


def _get(params: dict[str, str]) -> dict[str, Any]:
    query = urllib.parse.urlencode(params)
    request = urllib.request.Request(
        f"{API}?{query}", headers={"User-Agent": USER_AGENT}
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.loads(response.read().decode("utf-8"))


def _resolve_current_revision(title: str) -> dict[str, Any]:
    document = _get(
        {
            "action": "query",
            "prop": "revisions",
            "titles": title,
            "rvprop": "ids|timestamp",
            "redirects": "1",
            "format": "json",
            "formatversion": "2",
        }
    )
    pages = document.get("query", {}).get("pages", [])
    if len(pages) != 1:
        raise RuntimeError(f"unexpected page count for {title!r}: {len(pages)}")
    page = pages[0]
    if "missing" in page:
        raise RuntimeError(f"article {title!r} is missing")
    revisions = page.get("revisions", [])
    if len(revisions) != 1:
        raise RuntimeError(f"unexpected revision count for {title!r}: {len(revisions)}")
    revision = revisions[0]
    return {
        "revid": int(revision["revid"]),
        "timestamp": revision["timestamp"],
        "title": page["title"],
        "pageid": int(page["pageid"]),
    }


def _fetch_wikitext(revid: int) -> str:
    document = _get(
        {
            "action": "parse",
            "oldid": str(revid),
            "prop": "wikitext",
            "format": "json",
            "formatversion": "2",
        }
    )
    parse = document.get("parse", {})
    if parse.get("revid") != revid:
        raise RuntimeError(f"parse returned revision {parse.get('revid')}, expected {revid}")
    return parse["wikitext"]


def _fetch_extract(revid: int) -> str:
    document = _get(
        {
            "action": "query",
            "revids": str(revid),
            "prop": "extracts",
            "explaintext": "1",
            "format": "json",
            "formatversion": "2",
        }
    )
    pages = document.get("query", {}).get("pages", [])
    if len(pages) != 1:
        raise RuntimeError(f"unexpected page count for revid {revid}: {len(pages)}")
    page = pages[0]
    if "missing" in page:
        raise RuntimeError(f"revision {revid} is missing")
    extract = page.get("extract")
    if not isinstance(extract, str) or not extract.strip():
        raise RuntimeError(f"no plain-text extract for revid {revid}")
    return extract


def _write_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)


def bootstrap(data_dir: Path, write_tracked: bool = False) -> int:
    acquired_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    records: list[dict[str, Any]] = []
    for position, (subject, family, title) in enumerate(SEED):
        slug = f"wiki-{_slug(title)}"
        print(f"[{position + 1}/{len(SEED)}] {title} ({family}) ...", flush=True)
        resolved = _resolve_current_revision(title)
        revid = resolved["revid"]
        wikitext = _fetch_wikitext(revid)
        extract = _fetch_extract(revid)
        raw_bytes = wikitext.encode("utf-8")
        extracted_bytes = extract.encode("utf-8")
        _write_bytes(data_dir / "raw" / f"{slug}.wikitext", raw_bytes)
        _write_bytes(data_dir / "extracted" / f"{slug}.txt", extracted_bytes)
        permanent_url = (
            "https://en.wikipedia.org/w/index.php?title="
            + urllib.parse.quote(title.replace(" ", "_"), safe="")
            + f"&oldid={revid}"
        )
        records.append(
            {
                "source_id": slug,
                "title": title,
                "revision": str(revid),
                "source_url": permanent_url,
                "acquisition_method": "wikipedia-api-parse-and-extracts",
                "acquired_at": acquired_at,
                "attribution": f"Wikipedia contributors, '{title}'",
                "license_url": LICENSE_URL,
                "redistribution": "restricted",
                "raw_sha256": hashlib.sha256(raw_bytes).hexdigest(),
                "extracted_sha256": hashlib.sha256(extracted_bytes).hexdigest(),
                "extractor_version": EXTRACTOR_VERSION,
                "chunker_version": CHUNKER_VERSION,
                "extracted_path": f"extracted/{slug}.txt",
                "raw_path": f"raw/{slug}.wikitext",
                "notes": (
                    "Pinned MediaWiki revision; plain text via the TextExtracts "
                    "API (explaintext). CC BY-SA 4.0; content kept out of Git."
                ),
            }
        )
        time.sleep(REQUEST_PAUSE_SECONDS)
    manifest = {
        "manifest_version": "retrieval-corpus-1",
        "name": "vigilante-wikipedia-retrieval-v1",
        "description": (
            "Pinned English Wikipedia benchmark for the Vigilante retrieval "
            "evaluation: 37 articles across three subjects and six families"
        ),
        "sources": records,
    }
    (data_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    if write_tracked:
        BENCHMARK_DIR.mkdir(parents=True, exist_ok=True)
        (BENCHMARK_DIR / "manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(
            f"bootstrap complete: {len(records)} articles pinned in {data_dir}; "
            f"tracked manifest written to {BENCHMARK_DIR / 'manifest.json'} "
            "(frozen passage IDs and judgments are now invalidated)"
        )
    else:
        print(f"bootstrap complete: {len(records)} articles pinned in {data_dir}")
        print(
            "the tracked manifest was NOT written; pass --write-tracked-manifest to "
            "deliberately record new pins (this invalidates the frozen benchmark)"
        )
    return 0


def _promote(staged_file: Path, destination: Path) -> None:
    """Atomically move a fully verified staged file into place.

    The staging area lives inside the destination corpus directory, so the
    rename stays on one filesystem and a destination is only ever the
    complete previous file or the complete verified new file, never a
    partial copy.
    """
    destination.parent.mkdir(parents=True, exist_ok=True)
    os.replace(staged_file, destination)


def _atomic_write(path: Path, payload: bytes) -> None:
    """Atomically write a file via a temporary sibling and rename."""
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_bytes(payload)
    os.replace(temporary, path)


def _local_files_valid(data_dir: Path, record: dict[str, Any]) -> bool:
    raw = data_dir / record["raw_path"]
    extracted = data_dir / record["extracted_path"]
    if not raw.exists() or not extracted.exists():
        return False
    return (
        hashlib.sha256(raw.read_bytes()).hexdigest() == record["raw_sha256"]
        and hashlib.sha256(extracted.read_bytes()).hexdigest() == record["extracted_sha256"]
    )


def verify_local(data_dir: Path) -> int:
    """Offline verification of the local corpus against the local manifest."""
    manifest_path = data_dir / "manifest.json"
    if not manifest_path.exists():
        print(
            f"no local corpus at {manifest_path}; restore it with "
            "'python3 scripts/acquire_wikipedia.py --restore'",
            file=sys.stderr,
        )
        return 1
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    failures = 0
    for record in manifest["sources"]:
        if _local_files_valid(data_dir, record):
            print(f"ok   {record['source_id']} (oldid {record['revision']})")
        else:
            print(
                f"FAIL {record['source_id']}: missing or drifted local files; "
                "restore with --restore",
                file=sys.stderr,
            )
            failures += 1
    if failures:
        print(f"local verification failed for {failures} article(s)", file=sys.stderr)
        return 1
    print(f"local verification passed for all {len(manifest['sources'])} articles")
    return 0


def restore(data_dir: Path, authority_path: Path) -> int:
    """Pinned restoration from the read-only tracked manifest.

    Fetches the exact recorded revisions only, verifies both byte hashes
    before promoting anything, preserves the existing corpus on failure and
    never rewrites the tracked pins.
    """
    if not authority_path.exists():
        print(f"tracked manifest not found at {authority_path}", file=sys.stderr)
        return 1
    tracked_bytes = authority_path.read_bytes()
    manifest = json.loads(tracked_bytes.decode("utf-8"))
    records = sorted(manifest["sources"], key=lambda record: record["source_id"])
    staging = data_dir / ".restore-staging"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    staged: list[tuple[Path, Path]] = []  # (staged file, final destination)
    try:
        for record in records:
            source_id = record["source_id"]
            if _local_files_valid(data_dir, record):
                print(f"keep {source_id} (local files already match the pins)")
                continue
            revid = int(record["revision"])
            print(f"fetch {source_id} at pinned oldid {revid} ...", flush=True)
            try:
                wikitext = _fetch_wikitext(revid)
                extract = _fetch_extract(revid)
            except (RuntimeError, OSError) as error:
                print(
                    f"FAIL {source_id}: cannot fetch pinned revision {revid}: {error}; "
                    "the local corpus is unchanged; if the historical revision is no "
                    "longer recoverable, report blocked and seek approval for a "
                    "deterministic replacement benchmark instead of re-pinning",
                    file=sys.stderr,
                )
                return 1
            raw_bytes = wikitext.encode("utf-8")
            extracted_bytes = extract.encode("utf-8")
            raw_ok = hashlib.sha256(raw_bytes).hexdigest() == record["raw_sha256"]
            extracted_ok = (
                hashlib.sha256(extracted_bytes).hexdigest() == record["extracted_sha256"]
            )
            if not (raw_ok and extracted_ok):
                print(
                    f"FAIL {source_id}: digest drift against the pinned manifest "
                    f"(raw={raw_ok}, extracted={extracted_ok}); the pins were not "
                    "re-written and the local corpus is unchanged",
                    file=sys.stderr,
                )
                return 1
            staged_raw = staging / record["raw_path"]
            staged_extracted = staging / record["extracted_path"]
            staged_raw.parent.mkdir(parents=True, exist_ok=True)
            staged_extracted.parent.mkdir(parents=True, exist_ok=True)
            staged_raw.write_bytes(raw_bytes)
            staged_extracted.write_bytes(extracted_bytes)
            staged.append((staged_raw, data_dir / record["raw_path"]))
            staged.append((staged_extracted, data_dir / record["extracted_path"]))
            time.sleep(REQUEST_PAUSE_SECONDS)

        # Everything verified: promote the staged files atomically, then the
        # manifest. A destination only ever holds the complete previous file
        # or the complete verified new file, never a partial copy.
        promoted = 0
        try:
            for staged_file, destination in staged:
                _promote(staged_file, destination)
                promoted += 1
            _atomic_write(data_dir / "manifest.json", tracked_bytes)
        except OSError as error:
            print(
                f"FAIL promotion interrupted after {promoted} of {len(staged)} "
                f"verified files: {error}; already promoted files are complete "
                "and pin-verified, nothing partial was written; run local "
                "verification (default mode) to see what is missing and run "
                "--restore again to resume",
                file=sys.stderr,
            )
            return 1
    finally:
        shutil.rmtree(staging, ignore_errors=True)

    total = len(records)
    hashes = 2 * total
    print(
        f"restore complete: {total} sources, {hashes} verified files in {data_dir}; "
        "the local manifest is a byte copy of the tracked authority"
    )
    return verify_local(data_dir)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--restore",
        action="store_true",
        help="restore the pinned corpus from the tracked manifest (network)",
    )
    modes.add_argument(
        "--bootstrap",
        action="store_true",
        help="pin CURRENT revisions for a new benchmark (local manifest only)",
    )
    parser.add_argument("--data-dir", default=str(DATA_DIR), help="corpus directory")
    parser.add_argument(
        "--benchmark-manifest",
        default=str(BENCHMARK_DIR / "manifest.json"),
        help="read-only authority for --restore (default: tracked manifest)",
    )
    parser.add_argument(
        "--write-tracked-manifest",
        action="store_true",
        help="with --bootstrap only: deliberately write the tracked manifest",
    )
    args = parser.parse_args(argv)
    data_dir = Path(args.data_dir)
    if args.restore:
        return restore(data_dir, Path(args.benchmark_manifest))
    if args.bootstrap:
        return bootstrap(data_dir, write_tracked=args.write_tracked_manifest)
    return verify_local(data_dir)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
