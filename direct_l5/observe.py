"""Timestamp independent treatment update counters to bound their actual training overlap."""
import json
import time

from .paths import ROOT


def latest(arm):
    directory=ROOT/arm
    records=list(directory.glob("*-updates.jsonl"))
    if not records: return 0
    path=max(records,key=lambda p:p.stat().st_mtime_ns)
    with path.open("rb") as f:
        f.seek(max(0,path.stat().st_size-8192))
        for line in reversed(f.read().splitlines()):
            try: return int(json.loads(line)["update"])
            except (ValueError,KeyError): pass
    return 0


def main():
    path=ROOT/"treatment_progress.jsonl"
    with path.open("a",buffering=1) as f:
        prev=None
        while True:
            values=[latest(a) for a in ("V1","V2")]
            if values!=prev:
                f.write(json.dumps({"utc_posix":time.time(),"V1":values[0],"V2":values[1]})+"\n")
                prev=values
            if values==[2000,2000]: break
            time.sleep(10)


if __name__=="__main__":
    main()
