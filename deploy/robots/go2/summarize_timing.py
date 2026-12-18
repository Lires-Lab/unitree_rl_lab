"""Summarize a Go2 Velocity CSV without replaying any commands."""
import csv
import sys
import numpy as np


def summarize(path):
    with open(path) as stream:
        reader = csv.reader(stream)
        fields = next(reader)
        rows = [list(map(float, r)) for r in reader if len(r) == len(fields)]
    if not rows:
        raise SystemExit("No complete Velocity samples")
    data = dict(zip(fields, np.asarray(rows).T))
    for session in np.unique(data["session"]):
        d = {k: v[data["session"] == session] for k, v in data.items()}
        policy = (d["policy_id"] > 0) & (np.diff(d["policy_id"], prepend=-1) != 0)
        ticks = d["tick"] >= 0
        fresh = np.diff(d["tick"][ticks], prepend=-1) != 0
        zeros = d["zero_count"][ticks][fresh]
        print(f"Session {session:g}   {len(zeros)} distinct feedback samples   "
              f"{sum(zeros >= 3)} with >=3 zero torque estimates")
        print("Busy handoffs within session", int(np.ptp(d["busy_total"])),
              "skipped policy periods observed", int(max(d["skipped"])),
              "cumulative lost trace rows", int(max(d["dropped_rows"])))
        print("milliseconds            median       p99       max")
        for key in fields:
            if not key.endswith("_ms"):
                continue
            values = d[key]
            if key in fields[10:17]:
                values = values[policy]
            values = values[values >= 0]
            if key in ("fsm_ms", "policy_ms"):
                values = values[values > 0]
            if values.size:
                print(f"{key:20}", *(f"{x:9.4f}" for x in np.percentile(values, [50, 99, 100])))


if __name__ == "__main__":
    for filename in sys.argv[1:]:
        print(filename)
        summarize(filename)
