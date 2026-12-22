#!/usr/bin/env python3
"""Fetch one owner-approved ranking artifact into data/ranking (outside Git).

Refuses anything not marked approved in benchmarks/ranking/artifacts.json.
Downloads are a single attempt: an interrupted large file resumes when the
command is run again. No credentials, gated content or remote code.

    cd services/api && uv run --no-sync python ../../scripts/fetch_ranking_artifacts.py NAME
"""

from __future__ import annotations

import json
import shutil
import sys
import urllib.request
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "services" / "api"))

from app.neural_ranking import RankingError  # noqa: E402
from app.neural_ranking.artifacts import MODEL_ROOT, approved_entry, verify_file  # noqa: E402
from app.neural_ranking.settings import file_sha256, write_json  # noqa: E402

HF_CACHE = Path.home() / ".cache" / "huggingface" / "hub"


def fetch_model(name: str, entry: dict[str, Any]) -> None:
    repo, revision = entry["repo"], entry["revision"]
    cached = HF_CACHE / f"models--{repo.replace('/', '--')}" / "snapshots" / revision
    for record in entry["files"]:
        target = MODEL_ROOT / name / record["name"]
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            partial = target.with_name(target.name + ".part")
            if (cached / record["name"]).is_file():
                shutil.copyfile(cached / record["name"], partial)
                source = "local cache"
            else:
                url = f"https://huggingface.co/{repo}/resolve/{revision}/{record['name']}"
                with urllib.request.urlopen(url, timeout=120) as response:
                    with partial.open("wb") as handle:
                        shutil.copyfileobj(response, handle)
                source = "download"
            verify_file(partial, record)
            partial.replace(target)
            print(f"ok   {name}/{record['name']} ({source})")
        verify_file(target, record)


def fetch_url(entry: dict[str, Any]) -> None:
    directory = MODEL_ROOT / "training"
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / entry["filename"]
    partial = target.with_name(target.name + ".part")
    wanted = entry["range_bytes"] or entry["size"]
    if not target.exists():
        have = partial.stat().st_size if partial.exists() else 0
        if have < wanted:
            etag = entry["revision"].split(",")[0].removeprefix("etag ").strip()
            request = urllib.request.Request(
                entry["url"],
                headers={"Range": f"bytes={have}-{wanted - 1}", "If-Match": f'"{etag}"'},
            )
            with urllib.request.urlopen(request, timeout=120) as response:
                if response.status != 206:
                    raise RankingError("server ignored the byte range; refusing the download")
                with partial.open("ab") as handle:
                    shutil.copyfileobj(response, handle, 1 << 20)
        if partial.stat().st_size != wanted:
            raise RankingError("download is incomplete; run the command again to resume")
        partial.replace(target)
    digest = file_sha256(target)
    if target.stat().st_size != wanted or (entry["sha256"] and digest != entry["sha256"]):
        raise RankingError("training source size or digest drift")
    receipt = {"url": entry["url"], "revision": entry["revision"], "bytes": wanted}
    write_json(directory / "receipt.json", {**receipt, "sha256": digest})
    print(json.dumps({**receipt, "sha256": digest}))


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print("usage: fetch_ranking_artifacts.py NAME", file=sys.stderr)
        return 2
    try:
        entry = approved_entry(argv[0])
        if entry["kind"] == "huggingface":
            fetch_model(argv[0], entry)
        else:
            fetch_url(entry)
    except (RankingError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
