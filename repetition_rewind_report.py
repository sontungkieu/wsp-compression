"""Report verified baseline, rewind, and delayed-query cohorts from one queue."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import time
from types import SimpleNamespace

from repetition_baseline import sha
from repetition_delayed_loop_stress import CONDITIONS, summarize as summarize_stress
from repetition_mediation_queue import load, save
from repetition_phase_rewind import summarize as summarize_rewind


def score_receipt(root, jobs, name):
    row = jobs[name]
    output = root / "jobs" / f"{name}.json"
    if (row["stage"] != "completed" or row["output"] != str(output)
            or load(output.with_suffix(".receipt.json")) != row or sha(output) != row["sha256"]):
        raise ValueError(f"Scorer receipt or output changed for {name}")
    if name.endswith("-score"):
        source = jobs[name.removesuffix("-score")]
        if source["stage"] != "completed" or load(output)["raw_sha256"] != source["sha256"]:
            raise ValueError(f"Raw source receipt changed for {name}")
    return output, row["sha256"]


def stress_reports(root, status):
    jobs = status["jobs"]
    groups = {}
    for filename, pin in status["manifest_shas"].items():
        path = root / "plans" / filename
        if path.parent != root / "plans" or sha(path) != pin:
            raise ValueError(f"Campaign manifest changed: {filename}")
        for job in load(path)["jobs"]:
            if job["lane"] == "stress-summary":
                groups[job["id"]] = job

    result = {}
    for name, job in groups.items():
        if name not in jobs:
            continue
        if jobs[name]["stage"] == "completed":
            path, pin = score_receipt(root, jobs, name)
            result[name] = {"state": "complete", "sha256": pin, "result": load(path)}
            continue
        argv = job["argv"]
        start = argv.index("--panels") + 1
        panels = list(map(Path, argv[start:start + len(CONDITIONS)]))
        reports = {condition: [score_receipt(root, jobs, dep) for dep in job["deps"]
                               if dep.startswith(name.removesuffix("-summary") + "-" + condition + "-eval-")
                               and jobs[dep]["stage"] == "completed"] for condition in CONDITIONS}
        state = {"state": "partial", "scored_shards": {c: len(v) for c, v in reports.items()}}
        result[name] = state
        if not all(reports.values()):
            continue
        ids = {}
        for condition, shards in reports.items():
            ids[condition] = {row["id"] for path, _ in shards for row in load(path)["windows"]["512"]}
        if not set.intersection(*ids.values()):
            continue
        args = SimpleNamespace(panels=panels)
        for condition, rows in reports.items():
            setattr(args, condition + "_reports", [p for p, _ in rows])
            setattr(args, condition + "_sha256", [digest for _, digest in rows])
        state["result"] = summarize_stress(args)
    return result


def report(root, status, release=None, release_sha256=None):
    jobs = status["jobs"]
    scored = {name: score_receipt(root, jobs, name) for name, row in jobs.items()
              if name.endswith("-score") and row["stage"] == "completed"}
    baseline = defaultdict(Counter)
    for name, (path, _) in scored.items():
        if not jobs[name]["lane"].startswith("baseline-"):
            continue
        summary = load(path)
        head = summary["header"]
        _, draw, budget = head["scheme"][0]
        prefix = f"{head['dataset']}/{head['model_label']}/{head['split']}/draw{draw}/traincap{budget}"
        for cap, window in summary["windows"].items():
            for arm, counts in window["arms"].items():
                baseline[f"{prefix}/{cap}/{arm}"].update(counts)
    for counts in baseline.values():
        counts["unanswered"] = counts["n"] - counts["answered"]
        counts["tokens_mean"] = counts["cost"] / counts["n"]
    rewind = [receipt for name, receipt in scored.items()
              if jobs[name]["lane"].startswith("rewind-") and jobs[name]["lane"] != "rewind-canary"]
    rewind_data = summarize_rewind(SimpleNamespace(reports=[p for p, _ in rewind],
                                                   fingerprints=[digest for _, digest in rewind]))
    lanes = {}
    for job in jobs.values():
        lane = lanes.setdefault(job["lane"], {"stages": Counter(), "settled_gpu_hours": 0.})
        lane["stages"][job["stage"]] += 1
        if job["kind"] == "gpu":
            lane["settled_gpu_hours"] += job.get("wall_seconds", 0.) / 3600
    return {"state": status["state"], "host": status["host"], "deadline": status["deadline"],
            "access_deadline": status["access_deadline"], "updated": status["updated"], "lanes": lanes,
            "score_receipts": {name: pin for name, (_, pin) in scored.items()},
            "job_counts": dict(Counter(row["stage"] for row in jobs.values())),
            "release": release, "release_sha256": release_sha256,
            "baseline": baseline, "rewind": rewind_data, "stress": stress_reports(root, status)}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--watch", action="store_true")
    args = cli.parse_args()
    latest = None
    while True:
        release_path = args.root / "release.json"
        release_bytes = release_path.read_bytes() if release_path.is_file() else None
        status_path = args.root / "status.json"
        if status_path.is_file():
            status_bytes = status_path.read_bytes()
            status = json.loads(status_bytes)
            release = json.loads(release_bytes) if release_bytes else None
            if release and (release["status_sha256"] != sha256(status_bytes).hexdigest()
                            or release["host"] != status["host"] or release["cutoff_epoch"] != status["deadline"]
                            or release["campaign_compute"]):
                raise ValueError("Campaign release does not prove the same discharged allocation")
            signature = (bool(release), tuple((key, row["stage"]) for key, row in status["jobs"].items()))
            if latest != signature:
                pin = sha256(release_bytes).hexdigest() if release_bytes else None
                result = report(args.root, status, release, pin)
                out = args.output.with_suffix(".partial.json") if args.watch and not release else args.output
                save(out, result)
                print(json.dumps({"output": str(out), "release_sha256": result["release_sha256"],
                                  "score_shards": len(result["score_receipts"])}), flush=True)
                latest = signature
            if release or not args.watch:
                break
        deadline = load(args.root / "config.json")["deadline"]
        if time.time() > deadline + 120:
            raise TimeoutError("No release receipt, preserved the latest partial report")
        time.sleep(45)


if __name__ == "__main__":
    main()
