"""Compile and monitor a guarded natural-rewind campaign on an assigned workload."""

import argparse
from collections import Counter
import json
from pathlib import Path
import socket
import subprocess
import sys
import time

from repetition_followup_queue import Campaign
from repetition_mediation_queue import digest, load, save, smi


WORKLOAD = "rl-opd-dev-8gpu-test-xxx-3"
ACCESS = 1796074200
DEADLINE = 1796091022
SOURCE_DRAW = 20


def inventory():
    cards = smi("--query-gpu=index,uuid,name,memory.used,utilization.gpu")
    processes = smi("--query-compute-apps=gpu_uuid,pid,used_memory")
    occupied = {row[0] for row in processes}
    return {"host": socket.gethostname(), "cards": cards, "processes": processes,
            "idle": [uuid for _, uuid, _, mem, util in cards if uuid not in occupied and int(mem) <= 5 and util == "0"],
            "observed_epoch": time.time()}


def check_allocation(spec):
    live = inventory()
    host = live["host"]
    configured = spec["devices"]
    roster = [row[1] for row in live["cards"]]
    if (host != spec["host"] or not (host == WORKLOAD or host.startswith(WORKLOAD + "-"))
            or roster != spec["host_devices"] or time.time() >= ACCESS
            or [uuid for uuid in roster if uuid in configured] != configured
            or not 1 <= len(configured) <= 8):
        raise ValueError("Verified host identity, GPU roster or access window changed")
    return live


def verified(path, fingerprint):
    path = Path(path)
    if not path.is_absolute() or digest(path) != fingerprint:
        raise ValueError(f"Missing or changed campaign input {path}")
    return path


def job(root, source, name, lane, worker, args, *, gpu, priority, eta, deps=(), preferred=0):
    ext = ".jsonl" if gpu else ".json"
    return {"id": name, "lane": lane, "worker": str(source / worker), "kind": "gpu" if gpu else "cpu",
            "argv": [*args, "--output", str(root / "jobs" / f"{name}{ext}")], "extension": ext,
            "priority": priority, "eta": eta, "deps": list(deps), "preferred": preferred}


def pair(root, source, name, lane, worker, args, model, panel, priority, eta, deps=(), preferred=0):
    gpu = job(root, source, name, lane, worker, args, gpu=True, priority=priority, eta=eta,
              deps=deps, preferred=preferred)
    raw = gpu["argv"][-1]
    score = job(root, source, name + "-score", lane, worker, ["score", "--model", model, "--panel", panel,
                "--raw", raw, "--fingerprint", "{sha:" + name + "}"], gpu=False, priority=priority, eta=50,
                deps=(name,))
    return [gpu, score]


def baseline_jobs(root, source, spec):
    worker = "repetition_followup_baseline.py"
    jobs, parents, seen = [], [], set()
    for index, group in enumerate(spec["panels"]):
        dataset, label, split = (group[key] for key in ("dataset", "label", "split"))
        panel = verified(group["path"], group["sha256"])
        cases = load(panel)["panels"][dataset][split]
        size = min(len(cases), group["max_cases"])
        model = spec["models"][label]["path"]
        dev = split == "dev"
        count_per_shard = group.get("shard_size", 6)
        cap = group.get("cap", 16384)
        if not 1 <= count_per_shard <= 8 or cap not in (1024, 4096, 8192, 16384):
            raise ValueError("Unexpected baseline shard width or budget")
        base_argv = ["run", "--panel", str(panel), "--model", model, "--data", spec["data"],
                     "--dataset", dataset, "--split", split, "--label", label, "--cap", str(cap),
                     "--batch", str(count_per_shard), "--deadline", str(DEADLINE)]
        checkpoint = spec["models"][label].get("checkpoint")
        if checkpoint:
            base_argv += ["--checkpoint", checkpoint]
        if group.get("consensus"):
            base_argv.append("--consensus")
        for ordinal, draw in enumerate(group["draws"]):
            if draw < SOURCE_DRAW or draw % 2:
                raise ValueError("Use new even source seeds and their disjoint consensus partners")
            for start in range(0, size, count_per_shard):
                count = min(size - start, count_per_shard)
                ids = {item["row"]["id"] for item in cases[start:start + count]}
                keys = {(label, pid, draw) for pid in ids}
                if len(ids) != count or seen & keys:
                    raise ValueError("Repeated source prompt/checkpoint/draw in baseline plans")
                seen.update(keys)
                name = f"B{index:02d}-{dataset}-{split}-{start:03d}-d{draw}"
                args = base_argv + ["--start", str(start), "--count", str(count), "--draw", str(draw)]
                preferred = (index + start // count_per_shard + ordinal) % len(spec["devices"])
                priority = group.get("priority", 7) + (30 if ordinal else 0) + ordinal
                eta = group["eta"]
                jobs.extend(pair(root, source, name, "baseline-" + dataset, worker, args, model, str(panel),
                                 priority, eta, preferred=preferred))
                if group.get("rewind") and not dev and cap == 16384:
                    parents.append({"id": name, "dataset": dataset, "label": label, "panel": str(panel),
                                    "model": model, "checkpoint": checkpoint, "draw": draw, "preferred": preferred,
                                    "count": count, "start": start})
    if not jobs:
        raise ValueError("No scope-matched baseline source cases")
    return jobs, parents


def append_rewind(root, source, spec, parents):
    worker = "repetition_phase_rewind.py"
    model_canaries, jobs = {}, []
    for row in spec.get("canaries", []):
        panel = verified(row["panel"], row["panel_sha256"])
        raw = verified(row["raw"], row["raw_sha256"])
        model = spec["models"][row["label"]]["path"]
        for profile in ("core", "depth", "phase"):
            name = f"R-can-{len(model_canaries):02d}-{profile}"
            args = ["run", "--model", model, "--data", spec["data"], "--panel", str(panel), "--raw", str(raw),
                    "--fingerprint", row["raw_sha256"], "--source-draw", str(row["source_draw"]),
                    "--source-worker", row["source_worker"], "--profile", profile, "--cap", "256", "--draws", "1",
                    "--draw-start", "70", "--canary", "--limit", "2", "--batch", "2", "--deadline", str(DEADLINE)]
            if checkpoint := spec["models"][row["label"]].get("checkpoint"):
                args += ["--checkpoint", checkpoint]
            jobs.extend(pair(root, source, name, "rewind-canary", worker, args, model, str(panel), 0, 900))
            key = row["label"], profile
            if key in model_canaries:
                raise ValueError("Multiple canaries per rewind model/profile")
            model_canaries[key] = name + "-score"
    for parent in parents:
        for profile, cap, priority in (("core", 2048, 2), ("depth", 4096, 9), ("phase", 2048, 10)):
            canary = model_canaries.get((parent["label"], profile))
            if canary is None:
                continue
            past = parent["id"]
            name = f"R-{profile}-{past}"
            args = ["run", "--model", parent["model"], "--data", spec["data"], "--panel", parent["panel"],
                    "--raw", str(root / "jobs" / f"{past}.jsonl"), "--fingerprint", "{sha:" + past + "}",
                    "--source-draw", str(parent["draw"]), "--profile", profile, "--cap", str(cap), "--draws", "2",
                    "--draw-start", str(200 + 4 * parent["draw"]), "--batch", "3", "--deadline", str(DEADLINE)]
            if parent["checkpoint"]:
                args += ["--checkpoint", parent["checkpoint"]]
            jobs.extend(pair(root, source, name, "rewind-" + profile, worker, args, parent["model"], parent["panel"],
                             priority, spec["rewind_eta"][profile], deps=(past, canary), preferred=parent["preferred"]))
    return jobs


def stress_jobs(root, source, spec):
    worker = "repetition_delayed_query.py"
    scorer = "repetition_delayed_loop_stress.py"
    jobs = []
    for pair_index, group in enumerate(spec.get("stress", [])):
        label = f"S{pair_index:02d}"
        model = spec["models"]["Qwen3.5-0.8B"]["path"]
        conditions = ("periodic", "permuted")
        panels = {c: verified(group[c]["path"], group[c]["sha256"]) for c in conditions}
        data = {c: load(panel) for c, panel in panels.items()}
        labels = {c: data[c]["stress"] for c in conditions}
        if (any(labels[c]["condition"] != c for c in conditions)
                or any(labels["periodic"][k] != labels["permuted"][k] for k in ("minimum", "source_panel_sha256"))):
            raise ValueError("Stress panels do not share the same source and suffix length")
        size = group["max_cases"]
        width = group.get("shard_size", 8)
        if not 1 <= width <= 8 or not 1 <= size <= min(len(p["panels"]["eval"]) for p in data.values()):
            raise ValueError("Stress shard or total sample size is outside its paired panels")
        reports = {c: [] for c in conditions}
        for index, condition in enumerate(conditions):
            panel = str(panels[condition])
            technical = []

            def shard(split, start, count, draws, cap, deps):
                name = f"{label}-{condition}-{split}-{start:03d}"
                args = ["run", "--panel", panel, "--model", model, "--data", spec["data"], "--split", split,
                        "--start", str(start), "--count", str(count), "--draws", str(draws), "--cap", str(cap),
                        "--deadline", str(DEADLINE)]
                priority = 0 if split == "canary" else group.get("priority", 8)
                eta = 210 if split == "canary" else group["eta"]
                jobs.extend(pair(root, source, name, "stress-" + condition, worker, args, model, panel,
                                 priority, eta, deps, preferred=(start // width + index) % len(spec["devices"])))
                return name + "-score"

            for start in range(2):
                technical.append(shard("canary", start, 1, 1, 128, ()))
            for start in range(0, size, width):
                reports[condition].append(shard("eval", start, min(size - start, width), 2, 512, technical))
        args = ["summarize", "--panels", *(str(panels[c]) for c in conditions)]
        dependencies = []
        for condition in conditions:
            names = reports[condition]
            dependencies.extend(names)
            args += [f"--{condition}-reports", *(str(root / "jobs" / f"{n}.json") for n in names),
                     f"--{condition}-sha256", *("{sha:" + n + "}" for n in names)]
        jobs.append(job(root, source, f"{label}-summary", "stress-summary", scorer, args,
                        gpu=False, priority=5, eta=120, deps=dependencies))
    return jobs


def publish(root, source, filename, jobs, reviewed):
    plan = root / "plans" / filename
    if plan.exists():
        raise FileExistsError(plan)
    pins = {entry["worker"]: reviewed[Path(entry["worker"]).name] for entry in jobs}
    for path, fingerprint in pins.items():
        if Path(path).parent != source:
            raise ValueError("Worker lies outside the pinned source directory")
        verified(path, fingerprint)
    save(plan, {"pins": pins, "jobs": jobs})
    return {"plan": str(plan), "sha256": digest(plan), "jobs": dict(Counter(row["lane"] for row in jobs)),
            "gpu_eta_hours": round(sum(row["eta"] for row in jobs if row["kind"] == "gpu") / 3600, 3)}


def compile_plan(root, source, spec, action):
    live = check_allocation(spec)
    if any(path.resolve() != path or not path.is_absolute() for path in (root, source)):
        raise ValueError("Expected absolute campaign and worker roots")
    if (root / "sealed.json").exists():
        raise ValueError("Campaign is already sealed")
    pins = spec["workers"]
    queue = verified(source / "repetition_followup_queue.py", pins["repetition_followup_queue.py"])
    config = root / "config.json"
    if action == "baselines":
        if config.exists() or not set(spec["devices"]) <= set(live["idle"]):
            raise ValueError("Expected fresh campaign and assigned GPUs idle before launch")
        jobs, parents = baseline_jobs(root, source, spec)
        save(config, {"host": spec["host"], "devices": spec["devices"], "host_devices": spec["host_devices"],
                      "deadline": DEADLINE, "access": ACCESS, "source_root": str(source),
                      "runtime": str(source) + ":" + spec["runtime"], "queue_sha256": digest(queue),
                      "admission_buffer_seconds": 180, "admission_floor_seconds": 180})
        (root / "plans").mkdir()
        declared = publish(root, source, "plan-00-baselines.json", jobs, pins)
        save(root / "baseline-parents.json", {"plan": declared, "parents": parents})
        save(root / "inventory.json", live)
    else:
        cfg = load(config)
        if cfg["host"] != spec["host"] or cfg["devices"] != spec["devices"] or cfg["deadline"] != DEADLINE:
            raise ValueError("Campaign allocation changed before append")
        if action == "rewind":
            ledger = load(root / "baseline-parents.json")
            verified(ledger["plan"]["plan"], ledger["plan"]["sha256"])
            jobs = append_rewind(root, source, spec, ledger["parents"])
            if not jobs:
                raise ValueError("Rewind append needs a verified development canary source")
            declared = publish(root, source, "plan-01-rewind.json", jobs, pins)
        else:
            jobs = stress_jobs(root, source, spec)
            if not jobs:
                raise ValueError("Stress append needs two matched frozen panels")
            declared = publish(root, source, "plan-02-stress.json", jobs, pins)
    print(json.dumps(declared), flush=True)


def report_finished(root, source):
    """Verify settled receipts and summarize the available rewind score shards."""
    status_path = root / "status.json"
    status, release = load(status_path), load(root / "release.json")
    if (digest(status_path) != release["status_sha256"] or status["host"] != release["host"]
            or status["deadline"] != DEADLINE or release["campaign_compute"]):
        raise ValueError("Final reading requires a verified campaign release")
    reports, pins = [], []
    for name, row in status["jobs"].items():
        if (not name.startswith("R-") or name.startswith("R-can-") or not name.endswith("-score")
                or row["stage"] != "completed"):
            continue
        p = root / "jobs" / f"{name}.json"
        verified(p, row["sha256"])
        if row != load(p.with_suffix(".receipt.json")):
            raise ValueError(f"Unverified rewind score receipt {name}")
        reports.append(str(p))
        pins.append(row["sha256"])
    target = root / "rewind-summary.json"
    if target.exists():
        raise FileExistsError(target)
    if reports:
        sys.path.insert(0, str(source))
        from repetition_phase_rewind import summarize

        from types import SimpleNamespace
        summary = summarize(SimpleNamespace(reports=list(map(Path, reports)), fingerprints=pins))
    else:
        summary = {"score_shas": [], "results": []}
    result = {"summary": summary, "release_sha256": digest(root / "release.json"),
              "stages": dict(Counter(row["stage"] for row in status["jobs"].values())),
              "completed_rewind_shards": len(reports)}
    save(target, result)
    print(json.dumps({"output": str(target), "sha256": digest(target), "shards": len(reports)}), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("inventory", "baselines", "rewind", "stress", "launch", "snapshot", "seal", "report"))
    for field in ("root", "source", "spec"):
        p.add_argument("--" + field, type=Path)
    a = p.parse_args()
    if a.action == "inventory":
        print(json.dumps(inventory()))
    elif a.action in ("baselines", "rewind", "stress"):
        compile_plan(a.root, a.source, load(a.spec), a.action)
    elif a.action == "launch":
        subprocess.run([sys.executable, "-B", str(a.source / "repetition_followup_queue.py"), "launch",
                        "--root", str(a.root), "--config-sha256", digest(a.root / "config.json")], check=True)
    elif a.action == "report":
        report_finished(a.root, a.source)
    elif a.action == "seal":
        cfg = load(a.root / "config.json")
        q = Campaign(a.root, cfg)
        q.inventory()
        q.manifests_now()
        if (a.root / "sealed.json").exists() or not q.jobs or time.time() >= ACCESS:
            raise ValueError("Expected a nonempty open campaign within the access window")
        receipt = {"deadline": DEADLINE, "access_deadline": ACCESS, "config_sha256": digest(a.root / "config.json"),
                   "devices": cfg["devices"], "manifests": q.manifests, "job_count": len(q.jobs)}
        save(a.root / "sealed.json", receipt)
        print(json.dumps(receipt | {"seal_sha256": digest(a.root / "sealed.json")}), flush=True)
    else:
        status = load(a.root / "status.json")
        release = a.root / "release.json"
        jobs = status["jobs"]
        print(json.dumps({"state": status["state"], "updated": status["updated"], "live": inventory(),
                          "stages": dict(Counter(row["stage"] for row in jobs.values())),
                          "active_jobs": {k: [v["pid"], v["device"]] for k, v in jobs.items() if v["stage"] == "running"},
                          "failed": {k: [v.get("exit_code"), v.get("reason")] for k, v in jobs.items() if v["stage"] == "failed"},
                          "gpu_hours": sum(v.get("wall_seconds", 0) for v in jobs.values() if v["kind"] == "gpu") / 3600,
                          "release_sha256": digest(release) if release.is_file() else None,
                          "release": load(release) if release.is_file() else None}), flush=True)


if __name__ == "__main__":
    main()
