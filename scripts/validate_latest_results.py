"""Validate the published gfx1201 latest-results manifest and extracted reports."""

import hashlib
import json
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((root / "results/gfx1201/latest-manifest.json").read_text())
    cases, benchmarks, paths = set(), set(), set()
    for entry in manifest["entries"]:
        case = entry["case_id"]
        assert case not in cases, f"Duplicate case: {case}"
        cases.add(case)
        path = root / entry["path"]
        assert path not in paths, f"Duplicate output: {path}"
        paths.add(path)
        assert hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"], path
        report = json.loads(path.read_text())
        assert len(report["benchmarks"]) == 1, path
        benchmark = report["benchmarks"][0]
        identifier = benchmark["config"]["id_"]
        assert identifier not in benchmarks, f"Duplicate benchmark: {identifier}"
        benchmarks.add(identifier)
        state = benchmark["scheduler_state"]
        assert state["successful_requests"] == entry["successful_requests"] > 0, path
        assert state["successful_requests"] == state["created_requests"], path
        for field in ("errored_requests", "cancelled_requests", "pending_requests",
                      "processing_requests", "queued_requests"):
            assert not state.get(field, 0), (path, field)
        assert not benchmark["requests"].get("errored"), path
        assert not benchmark["requests"].get("incomplete"), path
        assert state["end_time"] == entry["end_time"], path
        assert all(old["end_time"] <= entry["end_time"] for old in entry["superseded"]), path
        for support in entry["support"]:
            assert (root / support).is_file(), support
    print(f"Validated {len(cases)} unique cases: checksums, complete requests, "
          "timestamps, provenance files, and no repeated benchmark IDs.")


if __name__ == "__main__":
    main()
