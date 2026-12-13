#!/usr/bin/env python3
"""Compare `acemusic profile` report JSON files against a baseline.

    python src/tools/compare_profiles.py --baseline a.json --candidates b.json c.json \
        [--row N] [--out-md out.md] [--out-csv out.csv]

Each file is a profile report (`report.json`, as written by `acemusic profile`):
a `rows` list of measured configurations plus a `device` block. One row is
taken from each report: `--row INDEX` if given, otherwise the first successful
single-request streaming row, then any successful single-request row, then any
successful row. A bare row object (no `rows` key) is also accepted.

Exit code 1 on a missing file, invalid JSON or a report without a usable row.
Standard library only.
"""

import argparse
import csv
import io
import json
import sys
from pathlib import Path
from statistics import mean

NA = "N/A"

COLUMNS = [
    "label",
    "hardware",
    "backend",
    "lm_precision",
    "drafter",
    "ttfa_s",
    "wall_s",
    "rtf",
    "tokens_per_s",
    "peak_device_mib",
    "peak_increase_mib",
    "process_peak_sum_mib",
    "worker_rss_mib",
    "ttfa_delta_s",
    "ttfa_delta_pct",
    "wall_delta_s",
    "wall_delta_pct",
    "rtf_speedup",
    "tokens_per_s_gain_pct",
]


class ProfileError(Exception):
    """A profile file that cannot be read or has no usable data."""


def number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def load(path):
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as error:
        raise ProfileError(f"{path}: cannot read file: {error.strerror or error}") from error
    try:
        data = json.loads(text)
    except json.JSONDecodeError as error:
        raise ProfileError(f"{path}: invalid JSON: {error}") from error
    if not isinstance(data, dict):
        raise ProfileError(f"{path}: expected a JSON object")
    return data


def select_row(data, index=None):
    rows = data.get("rows")
    if rows is None:
        return data
    if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
        raise ProfileError("'rows' must be a list of objects")
    if index is not None:
        for row in rows:
            if row.get("index") == index:
                return row
        raise ProfileError(f"no row with index {index}")
    ok = [r for r in rows if r.get("status") == "ok"]
    for wanted in (
        lambda r: r.get("concurrency", 1) == 1 and r.get("mode") == "stream",
        lambda r: r.get("concurrency", 1) == 1,
        lambda r: True,
    ):
        for row in ok:
            if wanted(row):
                return row
    raise ProfileError("no successful row")


def ok_samples(row):
    samples = row.get("samples")
    if not isinstance(samples, list):
        return []
    return [s for s in samples if isinstance(s, dict) and s.get("status", "ok") == "ok"]


def ratio(numerator, denominator):
    if numerator is None or not denominator:
        return None
    return numerator / denominator


def music_rate(row, samples):
    stage = ((row.get("summary") or {}).get("stages") or {}).get("music") or {}
    rate = number(stage.get("tok_s"))
    if rate is not None:
        return rate
    tokens = seconds = 0.0
    for sample in samples:
        music = (sample.get("stages") or {}).get("music") or {}
        tokens += number(music.get("tokens")) or 0.0
        seconds += number(music.get("seconds")) or 0.0
    return ratio(tokens, seconds)


def first_number(*values):
    for value in values:
        value = number(value)
        if value is not None:
            return value
    return None


def extract(path, data, index=None):
    """Reduce one profile file to the comparable metrics."""
    try:
        row = select_row(data, index)
    except ProfileError as error:
        raise ProfileError(f"{path}: {error}") from error
    samples = ok_samples(row)
    summary = row.get("summary") if isinstance(row.get("summary"), dict) else {}
    memory = row.get("memory") if isinstance(row.get("memory"), dict) else {}
    config = row.get("configuration") if isinstance(row.get("configuration"), dict) else {}
    device = data.get("device") if isinstance(data.get("device"), dict) else {}
    gpu = device.get("gpu") if isinstance(device.get("gpu"), dict) else {}

    firsts = [number(s.get("first_pcm_seconds")) for s in samples]
    firsts = [v for v in firsts if v is not None]
    walls = [number(s.get("generation_seconds")) for s in samples]
    walls = [v for v in walls if v is not None]
    audio = sum(number(s.get("audio_seconds")) or 0.0 for s in samples)

    ttfa = first_number(summary.get("first_pcm_median"), mean(firsts) if firsts else None)
    wall = first_number(summary.get("mean_seconds"), mean(walls) if walls else None)
    rtf = ratio(sum(walls), audio) if walls and audio else None
    if rtf is None:
        rtf = ratio(1.0, number(summary.get("realtime")))

    drafter = row.get("drafter", config.get("drafter"))
    if isinstance(drafter, bool):
        drafter = "on" if drafter else "off"
    elif drafter is not None:
        drafter = str(drafter)

    return {
        "label": Path(path).name,
        "hardware": gpu.get("name") or device.get("name") or data.get("hardware") or NA,
        "backend": row.get("backend") or NA,
        "lm_precision": row.get("precision") or (f"{row['bits']}-bit" if "bits" in row else NA),
        "drafter": drafter or NA,
        "ttfa_s": ttfa,
        "wall_s": wall,
        "rtf": rtf,
        "tokens_per_s": music_rate(row, samples),
        "peak_device_mib": number(memory.get("peak_device_used_mib")),
        "peak_increase_mib": number(memory.get("device_peak_increase_mib")),
        "process_peak_sum_mib": number(memory.get("process_lifetime_peak_sum_mib")),
        "worker_rss_mib": number(memory.get("worker_rss_mib")),
    }


def compare(baseline, candidate):
    """Deltas of `candidate` relative to `baseline`; None where undefined."""
    out = dict.fromkeys(COLUMNS[-6:])
    if baseline["ttfa_s"] is not None and candidate["ttfa_s"] is not None:
        out["ttfa_delta_s"] = candidate["ttfa_s"] - baseline["ttfa_s"]
        pct = ratio(out["ttfa_delta_s"], baseline["ttfa_s"])
        out["ttfa_delta_pct"] = None if pct is None else pct * 100
    if baseline["wall_s"] is not None and candidate["wall_s"] is not None:
        out["wall_delta_s"] = candidate["wall_s"] - baseline["wall_s"]
        pct = ratio(out["wall_delta_s"], baseline["wall_s"])
        out["wall_delta_pct"] = None if pct is None else pct * 100
    if baseline["rtf"] is not None and candidate["rtf"]:
        out["rtf_speedup"] = baseline["rtf"] / candidate["rtf"]
    if baseline["tokens_per_s"] and candidate["tokens_per_s"] is not None:
        out["tokens_per_s_gain_pct"] = (candidate["tokens_per_s"] / baseline["tokens_per_s"] - 1) * 100
    return out


def build_rows(baseline_path, candidate_paths, index=None):
    base = extract(baseline_path, load(baseline_path), index)
    rows = [{**base, **dict.fromkeys(COLUMNS[-6:])}]
    for path in candidate_paths:
        candidate = extract(path, load(path), index)
        rows.append({**candidate, **compare(base, candidate)})
    return rows


def fmt(value, digits=2, signed=False, suffix=""):
    if value is None:
        return NA
    if isinstance(value, str):
        return value
    return f"{value:+.{digits}f}{suffix}" if signed else f"{value:.{digits}f}{suffix}"


def markdown(rows):
    header = [
        "Profile",
        "Hardware",
        "Backend",
        "LM precision",
        "Drafter",
        "TTFA (s)",
        "TTFA Δ (s)",
        "TTFA Δ (%)",
        "Wall (s)",
        "Wall Δ (%)",
        "RTF",
        "RTF speedup",
        "Tokens/s",
        "Tokens/s gain",
        "Peak device (MiB)",
        "Peak increase (MiB)",
        "Process peak sum (MiB)",
    ]
    lines = ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]
    for i, r in enumerate(rows):
        label = r["label"] + (" (baseline)" if i == 0 else "")
        cells = [
            label,
            r["hardware"],
            r["backend"],
            r["lm_precision"],
            r["drafter"],
            fmt(r["ttfa_s"]),
            fmt(r["ttfa_delta_s"], signed=True),
            fmt(r["ttfa_delta_pct"], 1, True, "%"),
            fmt(r["wall_s"]),
            fmt(r["wall_delta_pct"], 1, True, "%"),
            fmt(r["rtf"], 3),
            fmt(r["rtf_speedup"], 2, suffix="x"),
            fmt(r["tokens_per_s"], 1),
            fmt(r["tokens_per_s_gain_pct"], 1, True, "%"),
            fmt(r["peak_device_mib"], 1),
            fmt(r["peak_increase_mib"], 1),
            fmt(r["process_peak_sum_mib"], 1),
        ]
        lines.append("| " + " | ".join(c.replace("|", "\\|") for c in cells) + " |")
    return "\n".join(lines) + "\n"


def csv_text(rows):
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(COLUMNS)
    for r in rows:
        writer.writerow([NA if r[c] is None else r[c] for c in COLUMNS])
    return buffer.getvalue()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--baseline", required=True, metavar="FILE", help="baseline profile JSON")
    parser.add_argument("--candidates", required=True, nargs="+", metavar="FILE", help="profile JSON files to compare")
    parser.add_argument("--row", type=int, default=None, metavar="INDEX", help="row index to use from each report")
    parser.add_argument("--out-md", metavar="FILE", help="also write the Markdown table here")
    parser.add_argument("--out-csv", metavar="FILE", help="also write the comparison as CSV here")
    args = parser.parse_args(argv)
    try:
        rows = build_rows(args.baseline, args.candidates, args.row)
        table = markdown(rows)
        if args.out_md:
            Path(args.out_md).write_text(table, encoding="utf-8")
        if args.out_csv:
            Path(args.out_csv).write_text(csv_text(rows), encoding="utf-8", newline="")
    except (ProfileError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    sys.stdout.write(table)
    return 0


if __name__ == "__main__":
    sys.exit(main())
