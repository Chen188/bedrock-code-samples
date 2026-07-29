#!/usr/bin/env python3
"""
Complete test of prompt-cache TTL behavior on Bedrock GPT-5.6 Sol.

Question under test: do `prompt_cache_options={"ttl":"30m"}` and
`prompt_cache_retention="24h"` actually EXTEND how long a prompt cache entry
survives beyond the default idle window? ("Accepted (200)" is already known;
"takes effect" is what we prove here.)

Design (why it's built this way):
  * Reading a cache entry refreshes its idle timer, so we must NOT poll a lane
    repeatedly — that would keep it alive forever and hide the default expiry.
  * Therefore each "lane" is WRITTEN exactly once at t=0, then READ exactly once
    at its designated elapsed checkpoint. cached_tokens > 0 on that single read
    == "the cache was still alive at T minutes with zero intervening touches".
  * A lane = (config, checkpoint). config in {baseline, ttl30m, ret24h}.
    Each lane has a unique prompt_cache_key so lanes are independent entries.
  * The stable prefix is large (~5k tokens) so it is cacheable; we confirmed
    earlier that identical prefix + same key yields cached_tokens≈4814.

Reading the result:
  * If baseline dies at (say) 10 min but ttl30m is still alive at 22/30 min,
    the TTL knob demonstrably works.
  * If all three configs expire at the same checkpoint, the knob is a no-op
    (accepted-but-ignored, like the `conversation` param).

Runs ~40 min. Writes progress to cache_ttl_log.txt and final cache_ttl_results.json.

Usage:
    python repro_cache_ttl.py                 # full run (default checkpoints)
    python repro_cache_ttl.py --checkpoints 3,7,12   # custom minutes (quick smoke)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import repro_responses_api as R  # noqa: E402  # reuse the signed-call plumbing

HERE = os.path.dirname(os.path.abspath(__file__))
LOG = os.path.join(HERE, "cache_ttl_log.txt")
OUT = os.path.join(HERE, "cache_ttl_results.json")

# ~5k-token stable prefix (same style that cached cleanly before).
PREFIX = ("You are a meticulous assistant. Follow these standing rules carefully "
          "and consistently across every request without exception. ") * 350

CONFIGS = {
    "baseline": {},                                       # no cache options at all
    "ttl30m":   {"prompt_cache_options": {"ttl": "30m"}},
    "ret24h":   {"prompt_cache_retention": "24h"},
}

REGION = "us-east-1"


def log(msg: str) -> None:
    stamp = time.strftime("%H:%M:%S")
    line = f"[{stamp}] {msg}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def cache_call(key: str, config: str) -> dict:
    """One signed create with the big prefix + given cache config. Returns a
    dict with status, input_tokens, cached_tokens, wall time."""
    body = {
        "input": [{"type": "message", "role": "user", "content": [
            {"type": "input_text", "text": PREFIX + "\n\nQ: reply with the single word OK."}]}],
        "max_output_tokens": 16,
        "reasoning": {"effort": "low"},
        "prompt_cache_key": key,
    }
    body.update(CONFIGS[config])
    t = time.time()
    r = R.create(body, REGION)
    j = r.json() if r.status_code == 200 else {}
    u = j.get("usage", {})
    det = u.get("input_tokens_details") or u.get("prompt_tokens_details") or {}
    return {
        "status": r.status_code,
        "input_tokens": u.get("input_tokens"),
        "cached_tokens": det.get("cached_tokens"),
        "wall": t,
        "err": None if r.status_code == 200 else R.err_code(r),
    }


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoints", default="5,10,15,22,30,40",
                   help="comma-separated ELAPSED minutes at which to read each lane once")
    args = p.parse_args()
    checkpoints = [float(x) for x in args.checkpoints.split(",")]

    # fresh log
    open(LOG, "w").close()
    run_id = time.strftime("%Y%m%d-%H%M%S")
    log(f"=== cache TTL test run {run_id} ===")
    log(f"prefix ~len chars={len(PREFIX)}  configs={list(CONFIGS)}  checkpoints(min)={checkpoints}")

    # Build lanes: one unique key per (config, checkpoint).
    lanes = []
    for cfg in CONFIGS:
        for cp in checkpoints:
            lanes.append({
                "config": cfg,
                "checkpoint_min": cp,
                "key": f"ttltest-{run_id}-{cfg}-{int(cp*60)}s",
                "write": None,
                "read": None,
            })

    # --- t=0: WRITE every lane once (populate the cache) ---
    log(f"Writing {len(lanes)} cache lanes at t=0 ...")
    t0 = time.time()
    for ln in lanes:
        w = cache_call(ln["key"], ln["config"])
        ln["write"] = w
        # cached_tokens should be ~0 on a cold write
        log(f"  WRITE {ln['config']:9} cp={ln['checkpoint_min']:>4}m  "
            f"status={w['status']} in={w['input_tokens']} cached={w['cached_tokens']}"
            + (f" ERR={w['err']}" if w['err'] else ""))
        time.sleep(0.3)
    log(f"All writes done in {time.time()-t0:.0f}s. Now reading each lane once at its checkpoint.\n")

    # --- schedule single reads at each checkpoint ---
    # process checkpoints in ascending order
    for cp in sorted(set(checkpoints)):
        target = t0 + cp * 60.0
        wait = target - time.time()
        if wait > 0:
            log(f"... sleeping {wait:.0f}s until checkpoint {cp}m")
            time.sleep(wait)
        due = [ln for ln in lanes if ln["checkpoint_min"] == cp]
        log(f"--- checkpoint {cp}m (elapsed {(time.time()-t0)/60:.1f}m): reading {len(due)} lanes ---")
        for ln in due:
            rd = cache_call(ln["key"], ln["config"])
            elapsed_min = (rd["wall"] - ln["write"]["wall"]) / 60.0
            ln["read"] = rd
            ln["elapsed_min_actual"] = round(elapsed_min, 2)
            alive = (rd["cached_tokens"] or 0) > 0
            log(f"  READ  {ln['config']:9} cp={cp:>4}m (actual {elapsed_min:4.1f}m)  "
                f"status={rd['status']} cached={rd['cached_tokens']}  "
                f"{'ALIVE' if alive else 'EXPIRED/cold'}"
                + (f" ERR={rd['err']}" if rd['err'] else ""))
            time.sleep(0.3)

    # --- summary ---
    log("\n=== RESULT MATRIX (cached_tokens on the single read; >0 = cache survived) ===")
    header = "config    " + "".join(f"{cp:>8.0f}m" for cp in sorted(set(checkpoints)))
    log(header)
    for cfg in CONFIGS:
        row = f"{cfg:9} "
        for cp in sorted(set(checkpoints)):
            ln = next(l for l in lanes if l["config"] == cfg and l["checkpoint_min"] == cp)
            c = (ln.get("read") or {}).get("cached_tokens")
            row += f"{('-' if c is None else c):>9}"
        log(row)

    # verdict
    def alive_at(cfg, cp):
        ln = next(l for l in lanes if l["config"] == cfg and l["checkpoint_min"] == cp)
        return ((ln.get("read") or {}).get("cached_tokens") or 0) > 0

    cps = sorted(set(checkpoints))
    base_last_alive = max([cp for cp in cps if alive_at("baseline", cp)], default=None)
    ttl_last_alive = max([cp for cp in cps if alive_at("ttl30m", cp)], default=None)
    ret_last_alive = max([cp for cp in cps if alive_at("ret24h", cp)], default=None)
    log(f"\nLast checkpoint still ALIVE:  baseline={base_last_alive}m  "
        f"ttl30m={ttl_last_alive}m  ret24h={ret_last_alive}m")

    # The verdict is only meaningful once BASELINE has actually expired within the
    # observed window. If baseline is still alive at the last checkpoint we cannot
    # yet tell the knob apart from the default — that's INCONCLUSIVE, not NO-OP.
    baseline_expired = any(not alive_at("baseline", cp) for cp in cps)
    if not baseline_expired:
        verdict = ("INCONCLUSIVE: baseline never expired within "
                   f"{max(cps)}m — extend checkpoints to observe default-window expiry")
    else:
        extends_ttl = (ttl_last_alive or -1) > (base_last_alive or -1)
        extends_ret = (ret_last_alive or -1) > (base_last_alive or -1)
        if extends_ttl or extends_ret:
            verdict = "TTL/RETENTION EXTENDS CACHE (knob takes effect)"
        else:
            verdict = "NO-OP: ttl/retention expire no later than baseline (accepted-but-ignored)"
    log(f"VERDICT: {verdict}")

    with open(OUT, "w") as f:
        json.dump({"run_id": run_id, "checkpoints": cps, "lanes": lanes,
                   "verdict": verdict,
                   "last_alive": {"baseline": base_last_alive,
                                  "ttl30m": ttl_last_alive, "ret24h": ret_last_alive}},
                  f, indent=2)
    log(f"Wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
