"""Freeze matched periodic and order-shuffled scratchpads for the delayed READ probe."""

import argparse
from collections import Counter, defaultdict
import math
from pathlib import Path
import random

from repetition_baseline import sha
from repetition_delayed_query import FAMILIES, KEEP, PAD_SPLIT, RESET, THINK_END, encode, interval_by_id, tally
from repetition_delayed_timing import frozen_panel
from repetition_mediation_queue import load, save
from repetition_replay import terminal_cycle


CONDITIONS = ("periodic", "permuted")
MOTIFS = (
    "\nI should check the previous step again to make sure I have not overlooked anything.\n",
    "\nThe intermediate step needs another check. Let me carefully look through the previous work once more.\n",
    "\nWait, I may have misread the instruction. I will verify the reasoning from the previous step again.\n",
    "\nI need to confirm the last part before proceeding. For now the calculation is still under review.\n",
)


def matched_suffix(motif, minimum, ident):
    period = len(motif)
    copies = max(6, math.ceil(minimum / period))
    periodic = list(motif) * copies
    core = periodic[:-period]
    if terminal_cycle(periodic) is None or len(set(motif)) < 4:
        raise ValueError("fixture did not create a sustained token cycle")
    rng = random.Random(f"wsp-delayed-loop-order-v1:{ident}:{minimum}")
    for _ in range(100):
        permuted = core.copy()
        rng.shuffle(permuted)
        permuted += motif
        if terminal_cycle(permuted) is None:
            return periodic, permuted
    raise ValueError("cannot create a nonperiodic control with the same histogram and tail")


def freeze(args):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    source = frozen_panel(args.source, args.source_sha256, tok, sha(args.model / "tokenizer.json"))
    motifs = [encode(tok, s) for s in MOTIFS]
    if any(set(ids) & (set(tok.all_special_ids) | {THINK_END}) for ids in motifs):
        raise ValueError("synthetic distractors must use ordinary tokens")
    paired = {label: {split: [] for split in source["panels"]} for label in CONDITIONS}
    for split, cases in source["panels"].items():
        for case in cases:
            periodic, permuted = matched_suffix(motifs[case["slot"]], args.minimum, case["id"])
            if (Counter(periodic) != Counter(permuted) or len(periodic) != len(permuted)
                    or periodic[-len(motifs[case["slot"]]):] != permuted[-len(motifs[case["slot"]]):]):
                raise ValueError("unmatched distractor token ledger")
            for label, suffix in zip(CONDITIONS, (periodic, permuted), strict=True):
                pair = case | {"retained": [row + suffix for row in case["retained"]]}
                paired[label][split].append(pair)
    for label, out in zip(CONDITIONS, args.outputs, strict=True):
        save(out, source | {"panels": paired[label], "protocol": PAD_SPLIT,
                            "stress": {"condition": label, "minimum": args.minimum,
                                       "source_panel_sha256": args.source_sha256},
                            "scope": "same retained record, query and seed under matched distractor token multiset"})


def summarize(args):
    labels = {}
    headers, cohorts = {}, {}
    for label, paths, pins, panel_path in zip(CONDITIONS, (args.periodic_reports, args.permuted_reports),
                                              (args.periodic_sha256, args.permuted_sha256), args.panels, strict=True):
        panel = load(panel_path)
        if panel["stress"]["condition"] != label:
            raise ValueError("stress panel label disagrees")
        cases = {row["id"]: row for row in panel["panels"]["eval"]}
        reports = {}
        for path, fingerprint in zip(paths, pins, strict=True):
            if sha(path) != fingerprint:
                raise ValueError("matched stress report checksum changed")
            report = load(path)
            head = report["header"]
            if (head["panel_sha256"] != sha(panel_path) or head["split"] != "eval" or head["cap"] != 512
                    or head["draws"] != 2 or tuple(head["arms"]) != (KEEP, RESET)
                    or report["answer_boundary"] != "assistant-turn-v1"):
                raise ValueError("wrong READ stress scorer protocol")
            fingerprint = {k: head[k] for k in ("checkpoint", "runtime", "sampling", "tokenizer_sha256")}
            if label in headers and headers[label] != fingerprint:
                raise ValueError("mixed checkpoint or runtime in READ stress")
            headers[label] = fingerprint
            for cap, entries in report["windows"].items():
                dest = reports.setdefault(cap, {})
                for entry in entries:
                    key = tuple(entry[k] for k in ("id", "draw", "variant", "mode", "arm"))
                    if key in dest or entry["id"] not in cases:
                        raise ValueError("duplicate or unregistered READ stress cell")
                    dest[key] = entry
        cohorts[label] = panel["stress"]
        labels[label] = reports
    if (headers["periodic"] != headers["permuted"] or any(
            cohorts["periodic"][k] != cohorts["permuted"][k] for k in ("minimum", "source_panel_sha256"))):
        raise ValueError("periodic and permuted episodes used a different anchor experiment")

    output = {}
    for cap, a in labels["periodic"].items():
        b = labels["permuted"][cap]
        ids = sorted({key[0] for key in a} & {key[0] for key in b})
        if not ids:
            raise ValueError("periodic and permuted scores have no matched questions")
        modes = {}
        for mode in ("read", "apply"):
            blocks, effect, value_pair = {}, {}, {}
            keys = [(p, d, v) for p in ids for d in (0, 1) for v in (0, 1)]
            for name, cells in (("periodic", a), ("permuted", b)):
                values = {arm: {key: cells[(*key, mode, arm)] for key in keys} for arm in (KEEP, RESET)}
                blocks[name] = {arm: tally(by_id.values()) for arm, by_id in values.items()}
                effect[name] = {key: int(values[RESET][key]["correct_eos"]) - int(values[KEEP][key]["correct_eos"])
                                for key in keys}
                value_pair[name] = {arm: sum(all(values[arm][p, d, v]["correct_eos"] for v in (0, 1))
                                            for p in ids for d in (0, 1)) for arm in (KEEP, RESET)}
            modes[mode] = {"arms": blocks, "both_values_correct_and_eos": value_pair,
                           "reset_minus_keep": {name: interval_by_id(j) for name, j in effect.items()},
                           "periodic_minus_permuted_reset_effect": interval_by_id({
                               k: effect["periodic"][k] - effect["permuted"][k] for k in keys
                           })}
        output[cap] = {"prompts": len(ids), "modes": modes}
    return {"conditions": cohorts, "windows": output,
            "scope": "forced periodic suffix versus an equal-length token permutation with identical final period"}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("freeze", "summarize"))
    for key in ("model", "source", "output"):
        p.add_argument("--" + key, type=Path)
    p.add_argument("--outputs", type=Path, nargs=2)
    p.add_argument("--panels", type=Path, nargs=2)
    p.add_argument("--source-sha256")
    p.add_argument("--minimum", type=int, choices=(256, 768), default=256)
    for label in CONDITIONS:
        p.add_argument("--" + label + "-reports", type=Path, nargs="+")
        p.add_argument("--" + label + "-sha256", nargs="+")
    args = p.parse_args()
    if args.action == "freeze":
        if len(set(args.outputs)) != 2 or any(path.exists() for path in args.outputs):
            raise ValueError("expected two distinct fresh stress panels")
        freeze(args)
    else:
        if args.output.exists():
            raise FileExistsError(args.output)
        save(args.output, summarize(args))


if __name__ == "__main__":
    main()
