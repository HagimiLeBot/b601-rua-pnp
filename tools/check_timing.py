"""Recompute the published timing medians offline using only the standard library."""
import json
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from statistics import median

DATA = Path(__file__).resolve().parents[1] / "data"


def load(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"), parse_float=Decimal)


def rounded(value):
    return Decimal(value).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def main():
    timing = load("timing.json")
    batches = load("guided.json")["batches"]
    guided = {b["policy"]: b["rows"] for b in batches}
    if len(batches) != 2 or set(guided) != {"ACT", "SmolVLA"}:
        raise ValueError("Expected one guided batch per policy")

    waits = []
    print("Group               Trials  Pooled chunks   Median ms/chunk   Median Hz")
    for policy in ("ACT", "SmolVLA"):
        cases = {r["case_id"]: r["chunks"] for r in guided[policy]}
        if len(guided[policy]) != 8 or set(cases) != {f"C{i:02}" for i in range(1, 9)}:
            raise ValueError(f"Expected cases C01 to C08 for {policy}")
        waits.extend(r["gpt_latency_ms"] for r in guided[policy])
        for group, label in (("v3", "V3"), ("rua", "RUA")):
            rows = timing[group][policy]
            if group == "v3":
                if len(rows) != 30 or len({r["trial_id"] for r in rows}) != 30:
                    raise ValueError(f"Expected 30 distinct V3 trials for {policy}")
            elif len(rows) != 8 or {r["case_id"]: len(r["chunk_ms"]) for r in rows} != cases:
                raise ValueError(f"Case IDs or prediction counts disagree for {policy}")

            rates = [r["effective_hz"] for r in rows]
            if any(len(r["chunk_ms"]) < 2 for r in rows) or any(
                not Decimal(v).is_finite() or v <= 0
                for r in rows for v in [r["effective_hz"], *r["chunk_ms"]]
            ):
                raise ValueError(f"Invalid timing samples for {label} {policy}")
            chunks = [v for r in rows for v in r["chunk_ms"][1:]]
            print(f"{label + ' ' + policy:<19} {len(rows):>6} {len(chunks):>14}"
                  f" {rounded(median(chunks)):>17} {rounded(median(rates)):>11}")

    print(f"One-time GPT wait before motion ({len(waits)} requests): "
          f"median {rounded(median(waits) / 1000)} s, including client and network time.")


if __name__ == "__main__":
    main()
