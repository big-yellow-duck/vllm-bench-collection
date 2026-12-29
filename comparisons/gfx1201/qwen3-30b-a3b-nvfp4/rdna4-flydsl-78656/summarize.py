"""Summarize successful per-turn GuideLLM records across the four reports."""

import json
from collections import Counter
from pathlib import Path
from statistics import mean

root = Path(__file__).parent
rows = {}
for tag in ("dpbase", "dpfly", "tpbase", "tpfly"):
    report = json.loads((root / (tag + ".json")).read_text())
    for b in report["benchmarks"]:
        n = b["config"]["strategy"]["streams"]
        req = b["requests"]["successful"]
        assert n in [1, 2, 4, 8] and (tag, n) not in rows
        assert Counter(r["info"]["turn_index"] for r in req) == {j: n for j in range(8)}
        assert all(r["output_tokens"] > 0 for r in req)
        rows[tag, n] = tuple(
            mean(r[k] for r in req)
            for k in (
                "output_tokens_per_second",
                "time_to_first_token_ms",
                "request_latency",
            )
        )
print(
    "| Layout | Streams | Stock tok/s | FlyDSL tok/s | Ratio | TTFT (ms) | End-to-end (s) |"
)
print("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
for layout in ("dp", "tp"):
    for n in (1, 2, 4, 8):
        a, b, c = rows[layout + "base", n]
        x, y, z = rows[layout + "fly", n]
        print(
            f"| {layout.upper()}2 + EP2 | {n} | {a:.2f} | {x:.2f} | {x / a:.2f}× | {b:.0f} → {y:.0f} | {c:.2f} → {z:.2f} |"
        )
