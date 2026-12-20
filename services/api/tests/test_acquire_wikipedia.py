"""Offline tests for the pinned Wikipedia corpus restoration (r02).

All network access is mocked; no test touches the live MediaWiki API, the
tracked benchmark files or the existing local corpus. The acquisition
script is loaded directly from scripts/ so its stdlib-only code stays out
of the typed application package.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPT_PATH = REPO_ROOT / "scripts" / "acquire_wikipedia.py"


@pytest.fixture()
def acquire() -> Any:
    spec = importlib.util.spec_from_file_location("acquire_wikipedia_test", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    module.REQUEST_PAUSE_SECONDS = 0.0
    return module


class FakeResponse:
    def __init__(self, payload: dict[str, Any]) -> None:
        self._payload = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._payload

    def __enter__(self) -> FakeResponse:
        return self

    def __exit__(self, *args: object) -> bool:
        return False


def _record(source_id: str, revid: int, raw: bytes, extract: bytes, title: str) -> dict[str, Any]:
    return {
        "source_id": source_id,
        "title": title,
        "revision": str(revid),
        "source_url": f"https://en.wikipedia.org/w/index.php?title={title}&oldid={revid}",
        "acquisition_method": "wikipedia-api-parse-and-extracts",
        "acquired_at": "2026-12-20T13:00:00Z",
        "attribution": f"Wikipedia contributors, '{title}'",
        "license_url": "https://creativecommons.org/licenses/by-sa/4.0/",
        "redistribution": "restricted",
        "raw_sha256": hashlib.sha256(raw).hexdigest(),
        "extracted_sha256": hashlib.sha256(extract).hexdigest(),
        "extractor_version": "wikipedia-textextracts-1",
        "chunker_version": "fixed-800-overlap-120-1",
        "extracted_path": f"extracted/{source_id}.txt",
        "raw_path": f"raw/{source_id}.wikitext",
        "notes": "test record",
    }


def _authority(tmp_path: Path) -> tuple[Path, dict[str, Any]]:
    """Two-source tracked manifest plus the byte payloads it pins."""
    raw_a = b"raw wikitext A {{planet}}"
    extract_a = b"Article A plain text about planets."
    raw_b = b"raw wikitext B {{reef}}"
    extract_b = b"Article B plain text about reefs."
    manifest = {
        "manifest_version": "retrieval-corpus-1",
        "name": "test-authority",
        "sources": [
            _record("wiki-article-a", 111111, raw_a, extract_a, "Article A"),
            _record("wiki-article-b", 222222, raw_b, extract_b, "Article B"),
        ],
    }
    path = tmp_path / "tracked" / "manifest.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    payloads = {
        "wiki-article-a": {
            "revid": 111111,
            "raw": raw_a,
            "extract": extract_a,
            "title": "Article A",
        },
        "wiki-article-b": {
            "revid": 222222,
            "raw": raw_b,
            "extract": extract_b,
            "title": "Article B",
        },
    }
    return path, payloads


def _install_mock(
    monkeypatch: pytest.MonkeyPatch,
    payloads: dict[str, Any],
    *,
    corrupt: str | None = None,
    fail_on: str | None = None,
) -> list[str]:
    """Mock the MediaWiki API and record every requested URL."""
    requested: list[str] = []

    def fake_urlopen(request: urllib.request.Request, timeout: float = 0) -> FakeResponse:
        url = request.full_url
        requested.append(url)
        query = dict(urllib.parse.parse_qsl(urllib.parse.urlparse(url).query))
        if fail_on is not None and fail_on in url:
            raise OSError("simulated interrupted download")
        if query.get("action") == "parse":
            revid = int(query["oldid"])
            for payload in payloads.values():
                if payload["revid"] == revid:
                    raw = payload["raw"]
                    if corrupt == f"raw-{revid}":
                        raw = raw + b" corrupted"
                    return FakeResponse(
                        {
                            "parse": {
                                "title": payload["title"],
                                "pageid": 1,
                                "revid": revid,
                                "wikitext": raw.decode("utf-8"),
                            }
                        }
                    )
            raise AssertionError(f"unexpected parse for oldid {revid}")
        if query.get("action") == "query":
            revid = int(query["revids"])
            for payload in payloads.values():
                if payload["revid"] == revid:
                    extract = payload["extract"]
                    if corrupt == f"extract-{revid}":
                        extract = extract + b" corrupted"
                    return FakeResponse(
                        {
                            "query": {
                                "pages": [
                                    {
                                        "pageid": 1,
                                        "title": payload["title"],
                                        "extract": extract.decode("utf-8"),
                                    }
                                ]
                            }
                        }
                    )
            raise AssertionError(f"unexpected query for revid {revid}")
        raise AssertionError(f"unexpected request: {url}")

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    return requested


def _assert_only_pinned_requests(requested: list[str]) -> None:
    """Restoration must fetch exact pinned revisions and never resolve latest."""
    assert requested, "expected network requests"
    for url in requested:
        query = dict(urllib.parse.parse_qsl(urllib.parse.urlparse(url).query))
        assert query.get("action") in ("parse", "query")
        if query["action"] == "parse":
            assert "oldid" in query, "restore must use pinned oldids, never titles"
        else:
            assert query.get("revids"), "restore must use pinned revids"
            assert "titles" not in query, "restore must never resolve current revisions"
            assert query.get("prop") != "revisions", "restore must never resolve current revisions"


def test_restore_from_empty_directory_succeeds(
    acquire: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Absent local manifest and files: restore builds the corpus from pins."""
    authority, payloads = _authority(tmp_path)
    data_dir = tmp_path / "fresh" / "retrieval-wikipedia"
    requested = _install_mock(monkeypatch, payloads)
    exit_code = acquire.main(
        ["--restore", "--data-dir", str(data_dir), "--benchmark-manifest", str(authority)]
    )
    assert exit_code == 0
    _assert_only_pinned_requests(requested)
    record_a, record_b = json.loads(authority.read_text(encoding="utf-8"))["sources"]
    raw_a = data_dir / "raw" / "wiki-article-a.wikitext"
    extracted_a = data_dir / "extracted" / "wiki-article-a.txt"
    raw_b = data_dir / "raw" / "wiki-article-b.wikitext"
    extracted_b = data_dir / "extracted" / "wiki-article-b.txt"
    assert raw_a.read_bytes() == payloads["wiki-article-a"]["raw"]
    assert extracted_a.read_bytes() == payloads["wiki-article-a"]["extract"]
    assert raw_b.read_bytes() == payloads["wiki-article-b"]["raw"]
    assert extracted_b.read_bytes() == payloads["wiki-article-b"]["extract"]
    # The local manifest is a byte copy of the read-only tracked authority.
    assert (data_dir / "manifest.json").read_bytes() == authority.read_bytes()
    assert hashlib.sha256(raw_a.read_bytes()).hexdigest() == record_a["raw_sha256"]
    assert hashlib.sha256(extracted_b.read_bytes()).hexdigest() == record_b["extracted_sha256"]
    # No staging leftovers.
    assert not (data_dir / ".restore-staging").exists()


def test_restore_selects_exact_pinned_revisions_despite_newer(
    acquire: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Even with newer revisions advertised by the API, only pinned oldids are fetched."""
    authority, payloads = _authority(tmp_path)
    data_dir = tmp_path / "fresh2"
    requested = _install_mock(monkeypatch, payloads)
    assert (
        acquire.main(
            ["--restore", "--data-dir", str(data_dir), "--benchmark-manifest", str(authority)]
        )
        == 0
    )
    _assert_only_pinned_requests(requested)
    oldids = {
        int(record["revision"])
        for record in json.loads(authority.read_text(encoding="utf-8"))["sources"]
    }
    fetched_oldids = set()
    for url in requested:
        query = dict(urllib.parse.parse_qsl(urllib.parse.urlparse(url).query))
        if query.get("action") == "parse":
            fetched_oldids.add(int(query["oldid"]))
    assert fetched_oldids == oldids


def test_restore_rejects_drift_and_names_the_source(
    acquire: Any,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Corrupt fetched bytes must fail loudly, name the source and preserve the corpus."""
    authority, payloads = _authority(tmp_path)
    data_dir = tmp_path / "preserve"
    # A pre-existing valid corpus for article A must survive the failure.
    (data_dir / "raw").mkdir(parents=True)
    (data_dir / "extracted").mkdir(parents=True)
    existing_raw = data_dir / "raw" / "wiki-article-a.wikitext"
    existing_extract = data_dir / "extracted" / "wiki-article-a.txt"
    existing_raw.write_bytes(payloads["wiki-article-a"]["raw"])
    existing_extract.write_bytes(payloads["wiki-article-a"]["extract"])
    before_raw = existing_raw.read_bytes()
    before_extract = existing_extract.read_bytes()
    _install_mock(monkeypatch, payloads, corrupt="extract-222222")
    exit_code = acquire.main(
        ["--restore", "--data-dir", str(data_dir), "--benchmark-manifest", str(authority)]
    )
    assert exit_code == 1
    error = capsys.readouterr().err
    assert "wiki-article-b" in error
    assert "drift" in error or "digest" in error
    # Existing valid files preserved; nothing promoted; no local manifest written.
    assert existing_raw.read_bytes() == before_raw
    assert existing_extract.read_bytes() == before_extract
    assert not (data_dir / "raw" / "wiki-article-b.wikitext").exists()
    assert not (data_dir / "manifest.json").exists()
    assert not (data_dir / ".restore-staging").exists()


def test_restore_preserves_corpus_on_interrupted_download(
    acquire: Any,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """An interrupted download exits nonzero, names the source, keeps existing data."""
    authority, payloads = _authority(tmp_path)
    data_dir = tmp_path / "interrupted"
    _install_mock(monkeypatch, payloads, fail_on="oldid=222222")
    exit_code = acquire.main(
        ["--restore", "--data-dir", str(data_dir), "--benchmark-manifest", str(authority)]
    )
    assert exit_code == 1
    error = capsys.readouterr().err
    assert "wiki-article-b" in error
    assert not (data_dir / "manifest.json").exists()
    assert not (data_dir / ".restore-staging").exists()
    # Article A may have been fetched and staged, but nothing was promoted.
    assert not (data_dir / "extracted").exists() or not any((data_dir / "extracted").iterdir())


def test_restore_repeat_run_is_idempotent_without_network(
    acquire: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A repeat run with valid files makes no network calls and changes nothing."""
    authority, payloads = _authority(tmp_path)
    data_dir = tmp_path / "repeat"
    _install_mock(monkeypatch, payloads)
    assert (
        acquire.main(
            ["--restore", "--data-dir", str(data_dir), "--benchmark-manifest", str(authority)]
        )
        == 0
    )
    snapshot = {
        path: path.read_bytes()
        for path in sorted(data_dir.rglob("*"))
        if path.is_file() and path.name != "manifest.json"
    }

    def no_network(request: urllib.request.Request, timeout: float = 0) -> FakeResponse:
        raise AssertionError("repeat restore must not fetch anything")

    monkeypatch.setattr(urllib.request, "urlopen", no_network)
    assert (
        acquire.main(
            ["--restore", "--data-dir", str(data_dir), "--benchmark-manifest", str(authority)]
        )
        == 0
    )
    after = {
        path: path.read_bytes()
        for path in sorted(data_dir.rglob("*"))
        if path.is_file() and path.name != "manifest.json"
    }
    assert snapshot == after


def test_restore_leaves_tracked_files_unchanged(
    acquire: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The authority manifest, questions and judgments are never rewritten."""
    authority, payloads = _authority(tmp_path)
    tracked_dir = authority.parent
    questions = tracked_dir / "questions.json"
    judgments = tracked_dir / "judgments.json"
    questions.write_text("{}", encoding="utf-8")
    judgments.write_text("{}", encoding="utf-8")
    before = {path: path.read_bytes() for path in sorted(tracked_dir.iterdir())}
    _install_mock(monkeypatch, payloads)
    data_dir = tmp_path / "tracked-check"
    assert (
        acquire.main(
            ["--restore", "--data-dir", str(data_dir), "--benchmark-manifest", str(authority)]
        )
        == 0
    )
    after = {path: path.read_bytes() for path in sorted(tracked_dir.iterdir())}
    assert before == after


def test_local_verification_reports_missing_corpus(
    acquire: Any, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    data_dir = tmp_path / "empty"
    data_dir.mkdir()
    exit_code = acquire.main(["--data-dir", str(data_dir)])
    assert exit_code == 1
    error = capsys.readouterr().err
    assert "restore" in error


def test_local_verification_detects_drift(
    acquire: Any, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    authority, payloads = _authority(tmp_path)
    data_dir = tmp_path / "drifted"
    _install_mock(pytest.MonkeyPatch(), payloads)
    assert (
        acquire.main(
            ["--restore", "--data-dir", str(data_dir), "--benchmark-manifest", str(authority)]
        )
        == 0
    )
    (data_dir / "raw" / "wiki-article-a.wikitext").write_bytes(b"tampered bytes")
    exit_code = acquire.main(["--data-dir", str(data_dir)])
    assert exit_code == 1
    error = capsys.readouterr().err
    assert "wiki-article-a" in error


def test_restore_promotion_failure_is_atomic_and_resumable(
    acquire: Any,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A disk error mid-promotion leaves complete files, never partial ones."""
    authority, payloads = _authority(tmp_path)
    data_dir = tmp_path / "promotion-failure"
    _install_mock(monkeypatch, payloads)

    real_promote = acquire._promote
    promoted: list[Path] = []

    def failing_promote(staged_file: Path, destination: Path) -> None:
        if promoted:
            raise OSError("simulated disk failure during promotion")
        promoted.append(destination)
        real_promote(staged_file, destination)

    monkeypatch.setattr(acquire, "_promote", failing_promote)
    exit_code = acquire.main(
        ["--restore", "--data-dir", str(data_dir), "--benchmark-manifest", str(authority)]
    )
    assert exit_code == 1
    error = capsys.readouterr().err
    assert "promotion" in error or "interrupted" in error

    # Exactly one file was promoted: it exists, complete and pin-verified.
    promoted_file = promoted[0]
    assert promoted_file.exists()
    manifest = json.loads(authority.read_text(encoding="utf-8"))
    for record in manifest["sources"]:
        for key in ("raw_path", "extracted_path"):
            path = data_dir / record[key]
            if path.exists():
                digest_field = "raw_sha256" if "raw" in key else "extracted_sha256"
                assert hashlib.sha256(path.read_bytes()).hexdigest() == record[digest_field], (
                    f"partial or corrupt promoted file: {path}"
                )
    # No partial destination files: anything not promoted is simply absent.
    expected_files = 4
    existing = [p for p in data_dir.rglob("*") if p.is_file()]
    assert len(existing) == 1  # only the first promoted file
    # The manifest was not written; staging was cleaned.
    assert not (data_dir / "manifest.json").exists()
    assert not (data_dir / ".restore-staging").exists()

    # Verify locally after interruption: names the problem and suggests restore.
    exit_code = acquire.main(["--data-dir", str(data_dir)])
    assert exit_code == 1
    assert "restore" in capsys.readouterr().err

    # Resume: a fresh restore with working promotion completes the corpus.
    monkeypatch.setattr(acquire, "_promote", real_promote)
    exit_code = acquire.main(
        ["--restore", "--data-dir", str(data_dir), "--benchmark-manifest", str(authority)]
    )
    assert exit_code == 0
    assert len([p for p in data_dir.rglob("*") if p.is_file()]) == expected_files + 1
    assert (data_dir / "manifest.json").read_bytes() == authority.read_bytes()


def test_bootstrap_does_not_write_tracked_manifest_without_flag(
    acquire: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Bootstrap (intentional new benchmark) must never touch tracked files implicitly."""
    authority, _ = _authority(tmp_path)
    tracked_dir = authority.parent
    tracked_manifest = tracked_dir / "manifest.json"
    before = tracked_manifest.read_bytes()

    def fake_resolve(title: str) -> dict[str, Any]:
        return {"revid": 999999, "timestamp": "2026-12-20T14:00:00Z", "title": title, "pageid": 1}

    monkeypatch.setattr(acquire, "_resolve_current_revision", fake_resolve)
    monkeypatch.setattr(acquire, "_fetch_wikitext", lambda revid: f"new wikitext {revid}")
    monkeypatch.setattr(acquire, "_fetch_extract", lambda revid: f"new extract {revid}")
    monkeypatch.setattr(acquire, "BENCHMARK_DIR", tracked_dir)
    monkeypatch.setattr(acquire, "SEED", [("astronomy", "test-family", "Article A")])

    data_dir = tmp_path / "bootstrap-local"
    exit_code = acquire.main(["--bootstrap", "--data-dir", str(data_dir)])
    assert exit_code == 0
    # Tracked manifest untouched; local manifest written.
    assert tracked_manifest.read_bytes() == before
    assert (data_dir / "manifest.json").exists()
    assert not (tracked_dir / "manifest.json.new").exists()

    # With the explicit flag, writing the tracked manifest is intentional.
    exit_code = acquire.main(
        ["--bootstrap", "--data-dir", str(data_dir), "--write-tracked-manifest"]
    )
    assert exit_code == 0
    after = tracked_manifest.read_bytes()
    assert after != before
    document = json.loads(after)
    assert document["sources"][0]["revision"] == "999999"
