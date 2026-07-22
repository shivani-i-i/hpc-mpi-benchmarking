"""
extract_mpi_summary.py

Extracts aggregated MPI call statistics (total count and total duration
per function) from raw per-call trace files.

This is a SEPARATE script from the IPMPI wrapper (ipmpi.cpp). The wrapper's
only job is to produce raw, per-call trace files during execution
(comm_trace-<rank>.txt / comm_trace-<rank>.csv). This script's job is to
read those raw files AFTER a run finishes and compute the aggregated
numbers -- total call count and total duration for every MPI function,
per run, per rank, and summed across ranks.

Nothing here is baked into the C++ wrapper -- this is deliberately kept as
a standalone, auditable step.

INPUT FORMAT EXPECTED (matches the ipmpi.cpp trace format):
    func_name,start,end,src,dest,tag,msg_size,duration,event0,event1,event2,event3

USAGE:
    python extract_mpi_summary.py --runs_dir /content/drive/MyDrive/ipmpi_results/runs \
                                   --out_dir  /content/drive/MyDrive/ipmpi_results/extracted

    Or point --runs_dir at a single run folder (like /content/hpcg_test) to test
    on just one run before running it over everything.

OUTPUTS (written to --out_dir):
    1. mpi_summary_long.csv   -- tidy format, one row per (run, function)
                                 columns: run, app, size, np, rep, rank,
                                          func_name, call_count, total_duration_us,
                                          avg_duration_us, total_msg_bytes
    2. mpi_summary_wide.csv   -- one row per run (all ranks combined), one
                                 column pair per function (count_X, dur_s_X),
                                 matching the style of your existing
                                 step3_all_runs_raw_data.csv
"""

import argparse
import csv
import os
import re
import glob
from collections import defaultdict


TRACE_FILENAME_RE = re.compile(r"comm_trace-(\d+)\.(csv|txt)$")

# Matches folder names like: lammps_small_np2_r1, hpcg_medium_np16_r3, qs_large_np8_r5
RUN_FOLDER_RE = re.compile(
    r"^(?P<app>[a-zA-Z0-9]+)_(?P<size>small|medium|large)_np(?P<np>\d+)_r(?P<rep>\d+)$"
)


def parse_run_folder_name(folder_name):
    """Extract app/size/np/rep from a run folder name. Falls back to raw
    folder name if it doesn't match the expected pattern (e.g. a one-off
    test folder like 'hpcg_test')."""
    m = RUN_FOLDER_RE.match(folder_name)
    if m:
        return m.group("app"), m.group("size"), int(m.group("np")), int(m.group("rep"))
    return folder_name, "unknown", None, None


def find_trace_files(run_dir):
    """Find every comm_trace-<rank>.(csv|txt) file inside a run folder."""
    files = []
    for f in glob.glob(os.path.join(run_dir, "comm_trace-*")):
        m = TRACE_FILENAME_RE.search(os.path.basename(f))
        if m:
            rank = int(m.group(1))
            files.append((rank, f))
    files.sort(key=lambda x: x[0])
    return files


def parse_trace_file(path):
    """Read one rank's trace file and return per-function aggregates.

    Returns dict: func_name -> {"count": int, "duration_us": int, "msg_bytes": int}
    """
    agg = defaultdict(lambda: {"count": 0, "duration_us": 0, "msg_bytes": 0})

    with open(path, "r", newline="") as f:
        reader = csv.reader(f)
        header = next(reader, None)  # skip header row
        for row in reader:
            if not row or len(row) < 8:
                continue
            func_name = row[0]
            try:
                duration_us = int(float(row[7]))
            except (ValueError, IndexError):
                duration_us = 0
            try:
                msg_size = int(float(row[6]))
                if msg_size < 0:
                    msg_size = 0
            except (ValueError, IndexError):
                msg_size = 0

            entry = agg[func_name]
            entry["count"] += 1
            entry["duration_us"] += duration_us
            entry["msg_bytes"] += msg_size

    return agg


def process_run(run_dir):
    """Process a single run folder. Returns a list of long-format rows,
    one per (rank, func_name), plus a combined (all-ranks) aggregate."""
    folder_name = os.path.basename(os.path.normpath(run_dir))
    app, size, np, rep = parse_run_folder_name(folder_name)

    trace_files = find_trace_files(run_dir)
    if not trace_files:
        return [], {}

    long_rows = []
    combined = defaultdict(lambda: {"count": 0, "duration_us": 0, "msg_bytes": 0})

    for rank, path in trace_files:
        per_func = parse_trace_file(path)
        for func_name, stats in per_func.items():
            avg_us = stats["duration_us"] / stats["count"] if stats["count"] else 0
            long_rows.append({
                "run": folder_name,
                "app": app,
                "size": size,
                "np": np,
                "rep": rep,
                "rank": rank,
                "func_name": func_name,
                "call_count": stats["count"],
                "total_duration_us": stats["duration_us"],
                "avg_duration_us": round(avg_us, 3),
                "total_msg_bytes": stats["msg_bytes"],
            })
            combined[func_name]["count"] += stats["count"]
            combined[func_name]["duration_us"] += stats["duration_us"]
            combined[func_name]["msg_bytes"] += stats["msg_bytes"]

    return long_rows, {"app": app, "size": size, "np": np, "rep": rep,
                        "run": folder_name, "combined": combined}


def build_wide_row(run_meta):
    """Turn one run's combined per-function aggregate into a single wide row,
    matching the count_X / dur_s_X column style used in your existing
    step3_all_runs_raw_data.csv (durations converted from microseconds to
    seconds to match that file's units)."""
    row = {
        "app": run_meta["app"],
        "size": run_meta["size"],
        "np": run_meta["np"],
        "rep": run_meta["rep"],
        "run": run_meta["run"],
    }
    for func_name, stats in run_meta["combined"].items():
        row[f"count_{func_name}"] = stats["count"]
        row[f"dur_s_{func_name}"] = round(stats["duration_us"] / 1_000_000, 6)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs_dir", required=True,
                         help="Folder containing one or more run subfolders "
                              "(each with comm_trace-*.csv/txt files), OR a "
                              "single run folder itself.")
    parser.add_argument("--out_dir", required=True,
                         help="Where to write mpi_summary_long.csv and "
                              "mpi_summary_wide.csv")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # Decide if runs_dir IS a run folder (has trace files directly) or a
    # PARENT folder containing many run subfolders.
    if find_trace_files(args.runs_dir):
        run_dirs = [args.runs_dir]
    else:
        run_dirs = sorted([
            os.path.join(args.runs_dir, d)
            for d in os.listdir(args.runs_dir)
            if os.path.isdir(os.path.join(args.runs_dir, d))
        ])

    all_long_rows = []
    all_wide_rows = []
    skipped = []

    for run_dir in run_dirs:
        long_rows, run_meta = process_run(run_dir)
        if not long_rows:
            skipped.append(os.path.basename(run_dir))
            continue
        all_long_rows.extend(long_rows)
        all_wide_rows.append(build_wide_row(run_meta))

    # --- Write long format ---
    long_path = os.path.join(args.out_dir, "mpi_summary_long.csv")
    if all_long_rows:
        fieldnames = ["run", "app", "size", "np", "rep", "rank", "func_name",
                      "call_count", "total_duration_us", "avg_duration_us",
                      "total_msg_bytes"]
        with open(long_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(all_long_rows)

    # --- Write wide format ---
    wide_path = os.path.join(args.out_dir, "mpi_summary_wide.csv")
    if all_wide_rows:
        all_keys = set()
        for row in all_wide_rows:
            all_keys.update(row.keys())
        fixed_cols = ["app", "size", "np", "rep", "run"]
        func_cols = sorted(k for k in all_keys if k not in fixed_cols)
        fieldnames = fixed_cols + func_cols
        with open(wide_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in all_wide_rows:
                writer.writerow(row)

    print(f"Processed {len(all_wide_rows)} run(s).")
    if skipped:
        print(f"Skipped {len(skipped)} folder(s) with no trace files: {skipped[:10]}"
              f"{' ...' if len(skipped) > 10 else ''}")
    print(f"Long-format output:  {long_path}")
    print(f"Wide-format output:  {wide_path}")

    if all_wide_rows:
        print("\nExample -- first run's per-function sums:")
        example = all_wide_rows[0]
        for k, v in example.items():
            print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
