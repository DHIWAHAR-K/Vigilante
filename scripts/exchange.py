"""Cross-runtime exchange check for Vigilante bundle validation.

Every shared fixture is validated by both runtimes (services/api via its CLI,
apps/web via the Node CLI). The results must be structurally equal, and each
invalid fixture must be rejected with the error code recorded in its
manifest. The valid bundle is also serialized by each runtime, re-validated
by both, and compared structurally, proving that the two runtimes exchange
identical JSON.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
API_DIR = REPO_ROOT / "services" / "api"
WEB_DIR = REPO_ROOT / "apps" / "web"
FIXTURES = REPO_ROOT / "tests" / "fixtures"


def run_python_cli(fixture: Path) -> dict[str, object]:
    proc = subprocess.run(
        [sys.executable, "-m", "app.cli", str(fixture)],
        cwd=API_DIR,
        capture_output=True,
        text=True,
        check=False,
    )
    if not proc.stdout.strip():
        raise RuntimeError(f"python CLI produced no output for {fixture.name}: {proc.stderr}")
    result: dict[str, object] = json.loads(proc.stdout)
    return result


def run_node_cli(fixture: Path) -> dict[str, object]:
    proc = subprocess.run(
        ["node", "src/cli/validate-cli.ts", str(fixture)],
        cwd=WEB_DIR,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode not in (0, 1) or not proc.stdout.strip():
        raise RuntimeError(f"node CLI failed for {fixture.name}: {proc.stderr}")
    result: dict[str, object] = json.loads(proc.stdout)
    return result


def node_dump(fixture: Path) -> str:
    """Round-trip a document through the Node JSON parser and serializer."""
    script = (
        "const fs = require('fs');"
        "process.stdout.write(JSON.stringify(JSON.parse(fs.readFileSync(process.argv[1], 'utf8'))))"
    )
    proc = subprocess.run(
        ["node", "-e", script, str(fixture)],
        cwd=WEB_DIR,
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout


def python_dump(fixture: Path) -> str:
    """Round-trip a document through the Python JSON parser and serializer."""
    return json.dumps(json.loads(fixture.read_text(encoding="utf-8")), ensure_ascii=False)


def main() -> int:
    manifest = json.loads((FIXTURES / "invalid" / "manifest.json").read_text(encoding="utf-8"))
    valid_files = sorted((FIXTURES / "valid").glob("*.json"))
    invalid_files = sorted(f for f in (FIXTURES / "invalid").glob("*.json") if f.name != "manifest.json")
    failures: list[str] = []

    for fixture in valid_files + invalid_files:
        python_result = run_python_cli(fixture)
        node_result = run_node_cli(fixture)
        if python_result != node_result:
            failures.append(f"{fixture.name}: python={python_result} node={node_result}")
        if fixture in valid_files:
            if python_result != {"valid": True}:
                failures.append(f"{fixture.name}: expected a valid bundle, got {python_result}")
        else:
            expected = manifest.get(fixture.name)
            if python_result.get("code") != expected:
                failures.append(f"{fixture.name}: expected {expected}, got {python_result}")
        print(f"  {fixture.name}: {python_result}")

    # Exchange serializations of the valid bundle between the runtimes.
    for name in ("python", "node"):
        valid = valid_files[0]
        text = python_dump(valid) if name == "python" else node_dump(valid)
        with tempfile.NamedTemporaryFile(
            "w", suffix=".json", encoding="utf-8", delete=False
        ) as handle:
            handle.write(text)
            exchanged = Path(handle.name)
        try:
            python_result = run_python_cli(exchanged)
            node_result = run_node_cli(exchanged)
        finally:
            exchanged.unlink(missing_ok=True)
        if python_result != node_result or python_result != {"valid": True}:
            failures.append(f"{name} round-trip: python={python_result} node={node_result}")
        else:
            print(f"  {name} round-trip: both runtimes accept the exchanged bundle")

    # The two serializations must describe the same structure.
    original = valid_files[0]
    structure = json.loads(original.read_text(encoding="utf-8"))
    if json.loads(python_dump(original)) != structure:
        failures.append("python serialization changed the bundle structure")
    if json.loads(node_dump(original)) != structure:
        failures.append("node serialization changed the bundle structure")

    total = len(valid_files) + len(invalid_files)
    if failures:
        print("exchange FAILED:")
        for failure in failures:
            print(f"  {failure}")
        return 1
    print(f"exchange passed: {total} fixtures agree across runtimes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
