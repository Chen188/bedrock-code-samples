#!/usr/bin/env python3
"""
Binary-search the MINIMUM increment (in tokens) that a 2nd cache breakpoint needs
to take effect, given the first breakpoint has already crossed the 1024 gate.

Setup per trial (positional isolation):
  S0 = ~1100 tok (> 1024 gate)  [breakpoint]
  S1 = <inc> tok                [breakpoint]
  tail "Reply OK."
Warm (identical), then re-send modifying ONLY S1. A hit then requires checkpoint
P1 (end of S0). If P2 (end of S1) is ALSO live, an identical replay reaches P2 and
cached > (P1 alone). We compare:
    cached(identical)  vs  cached(modify S1)
If identical > modify-S1 by ~inc tokens => P2 IS live at this increment.
If identical == modify-S1 => P2 did NOT register (increment too small).

We sweep inc downward (candidate word counts) and record the smallest inc where
P2 still registers. Each trial uses a UNIQUE cache_key to avoid cross-contamination.
"""
import json
import time
import urllib.error
import urllib.request

import boto3
from botocore.auth import SigV4Auth
from botocore.awsrequest import AWSRequest

MODEL = "openai.gpt-5.6-sol"
REGION = "us-east-1"
BIG_WORDS = 360  # ~1100 tok, over the gate

# candidate increment sizes in WORDS (roughly 2 tok/word here). Sweep downward.
# refined around the ~128-tok chunk boundary (2nd pass): 40w~80tok .. 70w~140tok
INC_WORDS_CANDIDATES = [70, 66, 64, 62, 58, 54, 50, 45, 40]


def make_signer(region):
    creds = boto3.Session(region_name=region).get_credentials().get_frozen_credentials()
    url = f"https://bedrock-mantle.{region}.api.aws/openai/v1/responses"

    def post(body):
        data = json.dumps(body).encode()
        req = AWSRequest(method="POST", url=url, data=data,
                         headers={"Content-Type": "application/json"})
        SigV4Auth(creds, "bedrock", region).add_auth(req)
        r = req.prepare()
        try:
            resp = urllib.request.urlopen(
                urllib.request.Request(r.url, data=data, headers=dict(r.headers),
                                       method="POST"), timeout=180)
            return resp.status, json.loads(resp.read())
        except urllib.error.HTTPError as e:
            try:
                return e.code, json.loads(e.read())
            except Exception:
                return e.code, {}
    return post


def build(inc_words, mutate_s1, key):
    blocks = [
        {"type": "input_text", "text": "[S0] " + ("segAword " * BIG_WORDS),
         "prompt_cache_breakpoint": {"mode": "explicit"}},
        {"type": "input_text",
         "text": "[S1] " + ((("altBword " if mutate_s1 else "segBword ") * inc_words)),
         "prompt_cache_breakpoint": {"mode": "explicit"}},
        {"type": "input_text", "text": "Reply OK."},
    ]
    return {"model": MODEL, "max_output_tokens": 20, "prompt_cache_key": key,
            "prompt_cache_options": {"mode": "explicit"},
            "input": [{"role": "user", "content": blocks}]}


def cached_of(out):
    return ((out.get("usage", {}) or {}).get("input_tokens_details", {}) or {}).get("cached_tokens") or 0


def main():
    post = make_signer(REGION)
    print(f"model={MODEL} region={REGION}  S0~{BIG_WORDS}w (>1024 gate)")
    print("Testing: smallest S1 increment at which the 2nd breakpoint (P2) still registers.")
    print("=" * 90)
    print(f"{'inc_words':>9}{'S1_tok≈':>9}{'cached(replay)':>15}{'cached(modS1)':>15}{'ΔP2':>8}  P2 live?")
    print("-" * 90)
    smallest_live = None
    for iw in INC_WORDS_CANDIDATES:
        key = f"gpt56-mininc-iw{iw}-v2refined"
        # warm identical
        st, warm = post(build(iw, False, key))
        if st != 200:
            print(f"{iw:>9}  WARM FAIL {json.dumps(warm)[:120]}"); continue
        time.sleep(7)
        _, rep = post(build(iw, False, key))          # identical replay -> reaches P2
        _, mod = post(build(iw, True, key))           # modify S1 -> only P1
        c_rep, c_mod = cached_of(rep), cached_of(mod)
        delta = c_rep - c_mod
        live = delta > 0
        if live:
            smallest_live = iw
        print(f"{iw:>9}{'~'+str(iw*2):>9}{c_rep:>15}{c_mod:>15}{delta:>8}  {'YES' if live else 'no'}")
        time.sleep(2)
    print("=" * 90)
    if smallest_live is not None:
        print(f"=> Smallest increment where the 2nd breakpoint still registered: "
              f"~{smallest_live} words (~{smallest_live*2} tokens).")
        print("   Below this, adding an extra breakpoint bought no additional cached prefix.")
    else:
        print("=> No increment registered a 2nd breakpoint (unexpected — check setup).")
    print("NOTE: ΔP2 reflects the min cache-chunk granularity, not a 1-token resolution.")


if __name__ == "__main__":
    main()
