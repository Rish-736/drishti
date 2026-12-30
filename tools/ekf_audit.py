"""Primary EKF3 diagnostics from original flight windows. No coordinates exported."""
import json
import sys
from pathlib import Path

from pymavlink import DFReader


def summarize(records, windows):
    rows = [dict(samples=0, sp=0, sv=0, timeout=0, check=0, failsafe=0, used=0, poor=0)
            for _ in windows]
    for m in records:
        for (start, stop), row in zip(windows, rows):
            if not start <= m.TimeUS / 1e6 < stop:
                continue
            if m.get_type() == "XKF4" and m.C == m.PI:
                row["samples"] += 1
                row["sp"] = max(row["sp"], m.SP)
                row["sv"] = max(row["sv"], m.SV)
                row["timeout"] += int(bool(m.TS & 1))
            elif m.get_type() == "ERR" and m.Subsys == 16 and m.ECode == 2:
                row["check"] += 1
            elif m.get_type() == "ERR" and m.Subsys == 17 and m.ECode != 0:
                row["failsafe"] += 1
            elif m.get_type() == "GPS" and m.U:
                row["used"] += 1
                row["poor"] += int(m.Status < 3)
    return rows


def audit(index, folder):
    results = []
    for item in json.loads(Path(index).read_text()):
        windows = [(s["arm_s"], s["disarm_s"]) for s in item["segments"]
                   if s["verdict"] == "flight"]
        if not windows:
            continue
        reader = DFReader.DFReader_binary(str(Path(folder) / item["log"]))
        try:
            records = iter(lambda: reader.recv_match(type=["XKF4", "ERR", "GPS"]), None)
            for (start, _), row in zip(windows, summarize(records, windows)):
                results.append(dict(log=item["log"], arm_s=start, **row))
        finally:
            reader.close()
    return results


if __name__ == "__main__":
    print(json.dumps(audit(*sys.argv[1:]), indent=2))
