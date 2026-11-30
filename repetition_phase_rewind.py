"""Rewind hybrid cache components by complete cycles on natural repetition cases."""

import argparse
from collections import defaultdict
from contextlib import contextmanager
import json
from pathlib import Path
import time
from types import SimpleNamespace

from repetition_baseline import render, sha
from repetition_budget_run import packed_hash, tokens
from repetition_cache_swap import FIELDS, replace_states, state_digest
from repetition_canonical import seed_for
from repetition_followup_aggregate import contrast, tally
from repetition_followup_baseline import runtime_for
from repetition_late_replay import cycle_landmarks
from repetition_mediation_queue import load, save
from repetition_motif_intervention import RESTART, outcome, source_cases
from repetition_sampler_reach import pack_at
from repetition_state_value import inputs_for, post_seed


KEEP = "full_keep"
TRIM = "trim_context"
SPECS = {f"{donor}_{part}": (donor, fields)
         for donor in ("aligned", "question", "one_cycle")
         for part, fields in (("conv", FIELDS[:1]), ("matrix", FIELDS[1:]), ("both", FIELDS))}
PROFILES = {
    "core": (KEEP, "aligned_conv", "aligned_matrix", "aligned_both",
             "question_conv", "question_matrix", "question_both", TRIM),
    "depth": (KEEP, "one_cycle_matrix", "one_cycle_both", "aligned_matrix", "aligned_both", RESTART),
    "phase": (KEEP, "aligned_conv", "aligned_matrix", "aligned_both",
              "question_conv", "question_matrix", "question_both"),
}
CONTRASTS = (
    ("aligned_conv", KEEP), ("aligned_matrix", KEEP), ("aligned_both", KEEP), (TRIM, KEEP),
    ("aligned_conv", "question_conv"), ("aligned_matrix", "question_matrix"), ("aligned_both", "question_both"),
    ("aligned_matrix", "one_cycle_matrix"), ("aligned_both", "one_cycle_both"),
    ("aligned_both", TRIM), ("aligned_both", RESTART),
)
KV = ("key_cache", "value_cache")


def ledger(case):
    prior = case["completion_prefix"]
    if len(prior) != case["prefix_tokens"]:
        raise ValueError("prefix length disagrees with first exact confirmation")
    period = cycle_landmarks(prior, len(prior))
    start, motif = period["whole_period_start"], period["motif"]
    if motif != case["motif"] or len(prior) - start < len(motif) * 5:
        raise ValueError("mismatched phase-aligned motif")
    return {"question": 0, "aligned": start, "one_cycle": len(prior) - len(motif)}


def selected(path, fingerprint, panel, cap, limit, source_draw, canary, worker):
    head, cases = source_cases(path, fingerprint, panel, cap, None, source_draw, canary, worker)
    specials = {*head["eos_ids"], head["marker"], head["turn"], head["pad_id"]}
    eligible = []
    for case in cases:
        if specials.isdisjoint(case["motif"]):
            cuts = ledger(case)
            if cuts["aligned"] > 0:
                eligible.append(case | {"cuts": cuts})
    chosen = eligible if limit is None else eligible[:limit]
    if canary and not chosen:
        raise ValueError("technical check requires one eligible exact token cycle")
    return head, chosen


def donor_states(runtime, shortened, width):
    packed = pack_at(runtime, shortened, width)
    positions = runtime.model._prepare_position_ids_for_generation(packed["input_ids"], dict(packed))
    cache = runtime.model(**packed, position_ids=positions, use_cache=True, logits_to_keep=1).past_key_values
    if cache.get_seq_length() != width or not cache.has_previous_state:
        raise ValueError("rewind donor did not construct a populated cache")
    return SimpleNamespace(**{field: list(getattr(cache, field)) for field in FIELDS})


@contextmanager
def first_cached_token(runtime, width, expected, source, fields, proof, verify_bytes):
    torch = runtime.torch
    started = False

    def pre(_module, _args, kwargs):
        nonlocal started
        cache = kwargs.get("past_key_values")
        if cache is None or cache.get_seq_length() != width:
            return
        ids = kwargs["input_ids"]
        mask, position = kwargs["attention_mask"], kwargs["cache_position"]
        if (started or not cache.has_previous_state or ids.tolist() != [[token] for token in expected]
                or position.tolist() != [width] or mask.shape[1] != width + 1 or not bool(mask[:, -1].all())):
            raise ValueError("rewind did not happen before the agreed cached token")
        started = True
        proof["mask_sha256"] = packed_hash(mask.tolist())
        untouched = {f: tuple(map(id, getattr(cache, f))) for f in (*KV, *FIELDS) if f not in fields}
        kv_pin = state_digest(cache, KV, torch) if verify_bytes else None
        if source is not None:
            proof["layers_changed"] = replace_states(cache, cache if source == "self" else source, torch, fields)
        if (any(ids != tuple(map(id, getattr(cache, f))) for f, ids in untouched.items())
                or (verify_bytes and kv_pin != state_digest(cache, KV, torch))):
            raise ValueError("rewind modified an unrelated part of the receiver cache")
        if verify_bytes:
            proof["kv_sha256"] = kv_pin
        proof["capture"] = True

    def post(_module, _args, _kwargs, output):
        if proof.pop("capture", False):
            proof["logits"] = output.logits[:, -1].float().detach().clone()

    pre_handle = runtime.model.register_forward_pre_hook(pre, with_kwargs=True)
    post_handle = runtime.model.register_forward_hook(post, with_kwargs=True)
    try:
        yield
    finally:
        pre_handle.remove()
        post_handle.remove()
    if not started or "logits" not in proof:
        raise ValueError("rewind missed the first cached token")


def generate_group(runtime, group, args, arms):
    torch = runtime.torch
    group = [item | {"presence_seed_ids": []} for item in group]
    full = [x["native_ids"] for x in group]
    direct = [runtime.tokenizer.encode(render(runtime.tokenizer, x["row"], "no-think"),
                                       add_special_tokens=False) for x in group] if RESTART in arms else []
    width = max(map(len, full + direct))
    shortened = {name: [x["native_ids"][:len(x["native_ids"]) - x["prefix_tokens"] + x["cuts"][name]]
                        for x in group] for name in {SPECS[arm][0] for arm in arms if arm in SPECS}}
    donors = {name: donor_states(runtime, ids, width) for name, ids in shortened.items()}
    packed = pack_at(runtime, full, width)
    phase = args.profile == "phase"
    marker = runtime.groups["think"][0]
    expected = [x["motif"][0] if phase else marker for x in group]

    def shared_first(filtered, _adjusted):
        ids = torch.tensor(expected, device=filtered.device).unsqueeze(-1)
        return torch.zeros_like(filtered).scatter_(1, ids, 1)

    mode = "native" if phase else "e0"
    cap = args.cap if phase else args.cap - 1
    for draw in range(args.draw_start, args.draw_start + args.draws):
        reference = None
        references = []
        for arm in (*arms, *(("self",) if args.canary else ())):
            if time.time() >= args.deadline - 120:
                raise TimeoutError("natural-rewind shard nearing its allocation deadline")
            proof = {}
            if arm in (TRIM, RESTART):
                ids = direct if arm == RESTART else shortened["aligned"]
                traces = runtime.generate(group, RESTART if arm == RESTART else "e0", draw,
                                          args.cap if arm == RESTART else args.cap - 1,
                                          packed=pack_at(runtime, ids, width), start_after_marker=arm == RESTART)
            else:
                name, fields = SPECS.get(arm, (None, FIELDS if arm == "self" else ()))
                source = "self" if arm == "self" else donors.get(name)
                with first_cached_token(runtime, width, expected, source, fields, proof, args.canary):
                    traces = runtime.generate(group, mode, draw, cap, packed=packed,
                                              first_transform=shared_first if phase else None)
                logits = proof.pop("logits")
                if arm == KEEP:
                    reference, references = logits, traces
                    proofs = proof
                elif any(proof[k] != proofs[k] for k in ("mask_sha256", "kv_sha256") if k in proofs):
                    raise ValueError("same-prefix arms disagree before the intervention")
                delta = (reference - logits).abs().amax(-1).tolist()
                if arm == "self":
                    if any(delta) or any(tokens(x) != tokens(y) for x, y in zip(traces, references, strict=True)):
                        raise ValueError("rewind self-copy changed the natural receiver")
                    yield {"kind": "self", "draw": draw, "ids": [x["row"]["id"] for x in group]}
                    continue
            for i, (item, row) in enumerate(zip(group, traces, strict=True)):
                yield row | {"arm": arm, "prefix_sha256": packed_hash(item["completion_prefix"]),
                             "cut_lengths": item["cuts"], "rewind_proof": proof,
                             "marker_or_motif_logit_delta": None if arm in (TRIM, RESTART) else delta[i]}


def run(args):
    head, cases = selected(args.raw, args.fingerprint, args.panel, args.cap, args.limit, args.source_draw,
                           args.canary, args.source_worker)
    runtime = runtime_for(args)
    if (runtime.groups["think"] != [head["marker"]] or any(runtime.manifest[k] != head[k]
            for k in ("checkpoint", "tokenizer_sha256", "sampling", "runtime", "eos_ids", "pad_id"))):
        raise ValueError("natural-rewind runtime differs from the archived source")
    arms = PROFILES[args.profile]
    items = sorted(inputs_for(runtime.tokenizer, cases), key=lambda x: (x["prefix_tokens"], x["row"]["id"]))
    partial = args.output.with_suffix(".partial.jsonl")
    start = time.monotonic()
    with partial.open("x") as stream, runtime.torch.inference_mode():
        def emit(row):
            print(json.dumps(row, allow_nan=False), file=stream, flush=True)

        emit({"kind": "manifest", "worker_sha256_rewind": sha(Path(__file__)), "profile": args.profile,
              "dataset": head["dataset"], "split": head["split"], "marker": head["marker"], "turn": head["turn"],
              "source": str(args.raw), "source_sha256": args.fingerprint, "source_worker": args.source_worker,
              "source_draw": args.source_draw, "panel_sha256": sha(args.panel), "cap": args.cap,
              "draws": args.draws, "draw_start": args.draw_start, "arms": arms, "canary": args.canary,
              "eligible": len(items), "limit": args.limit, **runtime.manifest})
        for i in range(0, len(items), args.batch):
            for row in generate_group(runtime, items[i:i + args.batch], args, arms):
                emit(row)
        emit({"kind": "complete", "seconds": time.monotonic() - start})
    partial.replace(args.output)


def score(args):
    from transformers import AutoTokenizer

    if sha(args.raw) != args.fingerprint:
        raise ValueError("rewind raw checksum changed")
    h, *body, end = map(json.loads, args.raw.read_text().splitlines())
    arms = PROFILES[h["profile"]]
    if (h["worker_sha256_rewind"] != sha(Path(__file__)) or h["panel_sha256"] != sha(args.panel)
            or h["tokenizer_sha256"] != sha(args.model / "tokenizer.json")
            or tuple(h["arms"]) != arms or end["kind"] != "complete"):
        raise ValueError("rewind score provenance changed")
    _, selected_cases = selected(Path(h["source"]), h["source_sha256"], args.panel, h["cap"],
                                 h["limit"], h["source_draw"], h["canary"], h["source_worker"])
    cases = {item["row"]["id"]: item for item in selected_cases}
    raw, checks = {}, set()
    for row in body:
        if row["kind"] == "self":
            for pid in row["ids"]:
                if (pid, row["draw"]) in checks:
                    raise ValueError("duplicate rewind self-check")
                checks.add((pid, row["draw"]))
            continue
        p, d, a = key = (row[k] for k in ("id", "draw", "arm"))
        x = cases[p]
        start = x["motif"][0] if h["profile"] == "phase" else h["marker"]
        if (row["kind"] != "rollout" or key in raw or a not in arms
                or row["prefix_sha256"] != packed_hash(x["completion_prefix"]) or row["cut_lengths"] != x["cuts"]
                or row["seed"] != (post_seed if a == RESTART else seed_for)(p, d) or row["post_seed"] != post_seed(p, d)
                or not tokens(row) or len(tokens(row)) > h["cap"]
                or (row["eos_token"] is None and len(tokens(row)) != h["cap"])
                or (row["eos_token"] is not None and row["eos_token"] not in h["eos_ids"])
                or (a != RESTART and row["tokens"][:1] != [start])):
            raise ValueError("rewind rollout violates the pairing or marker contract")
        raw[key] = row
    draws = range(h["draw_start"], h["draw_start"] + h["draws"])
    expected = {(p, d) for p in cases for d in draws}
    if (len(cases) != h["eligible"] or raw.keys() != {(*key, a) for key in expected for a in arms}
            or checks != (expected if h["canary"] else set())):
        raise ValueError("incomplete natural-rewind score matrix")
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    wins = {}
    for cap in sorted({h["cap"], *(n for n in (512, 1024, 2048, 4096) if n <= h["cap"])}):
        cells = {a: {p: [outcome(case, raw[p, d, a], tok, h, cap) for d in draws]
                     for p, case in cases.items()} for a in arms}
        wins[str(cap)] = {"cells": cells}
    return {"header": h, "raw_sha256": args.fingerprint, "seconds": end["seconds"], "windows": wins}


def summarize(args):
    panels = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(list))))
    seen = set()
    for path, pin in zip(args.reports, args.fingerprints, strict=True):
        if sha(path) != pin:
            raise ValueError("rewind score checksum changed")
        report = load(path)
        h = report["header"]
        scope = (h["dataset"], h["split"], h["profile"], h["cap"], h["source_draw"], h["canary"],
                 json.dumps({k: h[k] for k in ("checkpoint", "runtime", "sampling", "tokenizer_sha256",
                                               "panel_sha256")}, sort_keys=True))
        for cap, block in report["windows"].items():
            for arm, cases in block["cells"].items():
                for p, draws in cases.items():
                    for draw in range(h["draw_start"], h["draw_start"] + h["draws"]):
                        key = (*scope, cap, p, arm, draw)
                        if key in seen:
                            raise ValueError("duplicate rewind report for a prompt and generation stream")
                        seen.add(key)
                    panels[scope][cap][arm][p].extend(draws)
    results = []
    for (dataset, split, profile, max_cap, draw, canary, identity), windows in sorted(panels.items()):
        block = {}
        for cap, cells in windows.items():
            block[cap] = {"arms": {a: tally(y for ys in cases.values() for y in ys) for a, cases in cells.items()},
                          "contrasts": {f"{a}_minus_{b}": {metric: contrast(cells[a], cells[b], metric)
                                        for metric in ("correct_eos", "wrong_eos", "terminal_exact", "generated_close")}
                                        for a, b in CONTRASTS if a in cells and b in cells}}
        results.append({"dataset": dataset, "split": split, "profile": profile, "max_cap": max_cap,
                        "source_draw": draw, "canary": canary, **json.loads(identity), "windows": block})
    return {"score_shas": args.fingerprints, "results": results}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("run", "score", "summarize"))
    for key in ("panel", "raw", "model", "data", "checkpoint", "output"):
        p.add_argument("--" + key, type=Path, required=key == "output")
    p.add_argument("--fingerprint")
    p.add_argument("--profile", choices=tuple(PROFILES), default="core")
    p.add_argument("--source-worker", choices=("baseline", "baseline_extended"), default="baseline")
    p.add_argument("--canary", action="store_true")
    p.add_argument("--reports", type=Path, nargs="+")
    p.add_argument("--fingerprints", nargs="+")
    for key, default in (("cap", 2048), ("source-draw", 0), ("draws", 2), ("draw-start", 0),
                         ("batch", 3), ("limit", None), ("deadline", None)):
        p.add_argument("--" + key, type=int, default=default)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.action == "run":
        if (args.deadline is None or not 128 <= args.cap <= 4096 or min(args.draws, args.batch) <= 0
                or min(args.draw_start, args.source_draw) < 0 or (args.limit is not None and args.limit < 1)):
            p.error("invalid natural-rewind range or cutoff")
        run(args)
    else:
        save(args.output, score(args) if args.action == "score" else summarize(args))


if __name__ == "__main__":
    main()
