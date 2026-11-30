"""Select a checksum-verified same-engine development source for rewind canaries."""

import argparse
import json
from pathlib import Path

from repetition_mediation_queue import digest, load, save
from repetition_phase_rewind import selected


def choose(root, spec):
    status = load(root / "status.json")["jobs"]
    plan = load(root / "plans" / "plan-00-baselines.json")
    candidates = []
    for job in plan["jobs"]:
        name, args = job["id"], job["argv"]
        if job["kind"] != "gpu" or "-dev-" not in name:
            continue
        receipt = status.get(name, {})
        if receipt.get("stage") != "completed":
            continue
        raw = root / "jobs" / f"{name}.jsonl"
        if receipt != load(raw.with_suffix(".receipt.json")) or digest(raw) != receipt["sha256"]:
            raise ValueError(f"Unverified development trajectory {name}")

        panel = Path(args[args.index("--panel") + 1])
        draw = int(args[args.index("--draw") + 1])
        # Selection follows only the exact-cycle detector on native dev prefixes.
        header, cases = selected(raw, receipt["sha256"], panel, 2048, None, draw, False, "baseline")
        if header["split"] != "dev" or header["model_label"] != "Qwen3.5-0.8B":
            raise ValueError("Rewind canaries require a fresh 0.8B development trajectory")
        if cases:
            candidates.append((name, len(cases), {
                "label": header["model_label"], "panel": str(panel), "panel_sha256": digest(panel),
                "raw": str(raw), "raw_sha256": receipt["sha256"], "source_draw": draw, "source_worker": "baseline",
            }))
    if not candidates:
        return None
    name, count, top = min(candidates, key=lambda item: (-item[1], item[0]))
    return spec | {"canaries": [top]}, {"source_job": name, "eligible_at_2048": count, "dev_only": True}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("root", "spec", "output"):
        p.add_argument("--" + field, type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    choice = choose(a.root, load(a.spec))
    if choice is None:
        print(json.dumps({"status": "no_eligible_completed_development_shard"}))
    else:
        spec, receipt = choice
        save(a.output, spec)
        print(json.dumps(receipt | {"output_sha256": digest(a.output)}))


if __name__ == "__main__":
    main()
