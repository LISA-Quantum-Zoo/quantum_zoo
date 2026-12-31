"""Extract the four QZ-8 tables from pdftotext -layout output."""

import csv
import sys
from itertools import product

FIELDS = (
    "engine profile concurrency n success_pct errors timeouts req_s out_tok_s "
    "total_tok_s mean_in mean_out peak_mib ttft_p50_s ttft_p95_s ttft_p99_s "
    "tpot_p50_ms tpot_p95_ms e2e_p50_s e2e_p95_s e2e_p99_s json_pct"
).split()


def extract(lines):
    rows = {}
    profile = None
    for line in lines:
        if line.startswith(("4.1 Throughput", "5.1 Throughput")):
            profile = "A" if line.startswith("4.") else "B"
        fields = line.split()
        if not profile or len(fields) < 2 or fields[0] not in ("vLLM", "Ollama"):
            continue
        if not fields[1].isdigit():
            continue
        engine, level, *values = fields
        key = engine, profile, int(level)
        if "0/0" in values:
            n, success, failures, rate, out, total, inp, slash, gen, peak = values
            if key in rows or slash != "/" or int(n) != max(100, 4 * int(level)):
                raise ValueError(f"Unexpected throughput row: {line}")
            rows[key] = [
                n,
                success,
                *failures.split("/"),
                rate,
                out,
                total,
                inp,
                gen,
                peak,
            ]
        else:
            if len(values) != 8 + (profile == "A") or len(rows.get(key, [])) != 10:
                raise ValueError(f"Unexpected latency row: {line}")
            rows[key].extend(values if profile == "A" else [*values, ""])
    expected = set(product(("vLLM", "Ollama"), "AB", (1, 4, 8, 16, 32, 64, 128)))
    if rows.keys() != expected or any(
        len(row) != len(FIELDS) - 3 for row in rows.values()
    ):
        raise ValueError("Incomplete QZ-8 tables")
    return [[*key, *row] for key, row in rows.items()]


if __name__ == "__main__":
    writer = csv.writer(sys.stdout, lineterminator="\n")
    data = extract(sys.stdin)
    writer.writerow(FIELDS)
    writer.writerows(data)
