#!/usr/bin/env python3
"""
DECISIVE test: what S3 permission does GPT-5.6 need to read an s3:// input?

Question: when you pass input_image.image_url = "s3://bucket/key", does Bedrock
fetch the object using (a) YOUR caller credentials passed through, or (b) its own
service principal — which, in the same account with NO bucket policy, has no
implicit access and would therefore require a bucket policy?

Method (same account, one object, two bucket-policy states):
  Phase 0: create a private bucket, upload a tiny PNG (Content-Type image/png).
  Phase 1: NO bucket policy. Call GPT-5.6 with the s3:// image.
             - success  => Bedrock uses caller creds (pass-through); no bucket policy needed
             - AccessDenied => Bedrock uses its service principal; needs a bucket policy
  Phase 2: attach a bucket policy allowing s3:GetObject to Principal
           Service=bedrock.amazonaws.com (with aws:SourceAccount). Call again.
             - if Phase1 failed and this succeeds => bucket policy IS required, and
               bedrock.amazonaws.com is the correct principal.
  Cleanup: delete policy + object + bucket.

Raw SigV4 (no litellm) so the wire surface is exact. Run in the account whose
creds you hold; the bucket is created there.
"""
from __future__ import annotations

import json
import os
import struct
import sys
import time
import zlib

import boto3
import requests
from botocore.auth import SigV4Auth
from botocore.awsrequest import AWSRequest
from botocore.session import Session

REGION = os.environ.get("AWS_REGION", "us-east-1")
MODEL = os.environ.get("GPT56_MODEL", "openai.gpt-5.6-sol")


def _text_png(word: str = "BEDROCK") -> bytes:
    """A white PNG with `word` rendered in black 5x7 bitmap font — decisive for
    OCR: the model can only echo the word if it truly read the image bytes."""
    font = {
        "B": ["11110", "10001", "10001", "11110", "10001", "10001", "11110"],
        "E": ["11111", "10000", "10000", "11110", "10000", "10000", "11111"],
        "D": ["11110", "10001", "10001", "10001", "10001", "10001", "11110"],
        "R": ["11110", "10001", "10001", "11110", "10100", "10010", "10001"],
        "O": ["01110", "10001", "10001", "10001", "10001", "10001", "01110"],
        "C": ["01111", "10000", "10000", "10000", "10000", "10000", "01111"],
        "K": ["10001", "10010", "10100", "11000", "10100", "10010", "10001"],
    }
    scale, pad, gap = 6, 8, 1
    cw = 5
    grid_w = len(word) * (cw + gap) - gap
    W = grid_w * scale + pad * 2
    H = 7 * scale + pad * 2
    # build pixel matrix (True = black)
    black = [[False] * W for _ in range(H)]
    for ci, ch in enumerate(word):
        glyph = font.get(ch)
        if not glyph:
            continue
        ox = pad + ci * (cw + gap) * scale
        for gy in range(7):
            for gx in range(5):
                if glyph[gy][gx] == "1":
                    for dy in range(scale):
                        for dx in range(scale):
                            black[pad + gy * scale + dy][ox + gx * scale + dx] = True
    rows = bytearray()
    for y in range(H):
        rows.append(0)
        for x in range(W):
            v = 0 if black[y][x] else 255
            rows += bytes((v, v, v))

    def chunk(tag, data):
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))
    sig = b"\x89PNG\r\n\x1a\n"
    ihdr = struct.pack(">IIBBBBB", W, H, 8, 2, 0, 0, 0)
    return sig + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(bytes(rows), 9)) + chunk(b"IEND", b"")


_creds = None


def creds():
    global _creds
    if _creds is None:
        c = Session().get_credentials()
        if c is None:
            raise SystemExit("No AWS credentials.")
        _creds = c.get_frozen_credentials()
    return _creds


OCR_PROMPT = ("What word is written in this image? Reply with ONLY that word, "
              "in uppercase. If you cannot read any word, reply NONE.")


def call_gpt56_image(image_url: str):
    url = f"https://bedrock-mantle.{REGION}.api.aws/openai/v1/responses"
    body = {
        "model": MODEL, "max_output_tokens": 60,
        "input": [{"role": "user", "content": [
            {"type": "input_text", "text": OCR_PROMPT},
            {"type": "input_image", "image_url": image_url}]}],
    }
    data = json.dumps(body)
    req = AWSRequest(method="POST", url=url, data=data,
                     headers={"Content-Type": "application/json"})
    SigV4Auth(creds(), "bedrock", REGION).add_auth(req)
    r = requests.post(url, headers=dict(req.prepare().headers), data=data, timeout=120)
    return r.status_code, r.text


EXPECT_WORD = "BEDROCK"


def _reply_text(text):
    j = json.loads(text)
    out = ""
    for it in j.get("output", []):
        for c in it.get("content", []):
            if c.get("type") in ("output_text", "text"):
                out += c.get("text", "")
    return out.strip()


def summarize(status, text):
    """Returns (label, ocr_ok). ocr_ok True only if the model echoed EXPECT_WORD,
    i.e. it genuinely read the image bytes."""
    low = text.lower()
    if status == 200:
        try:
            out = _reply_text(text)
            ocr_ok = EXPECT_WORD in out.upper()
            return (f"HTTP 200  reply={out[:40]!r}  OCR={'HIT' if ocr_ok else 'MISS'}", ocr_ok)
        except Exception:
            return (f"HTTP 200  (unparsed) {text[:80]}", False)
    tag = ("ACCESS_DENIED" if "accessdenied" in low or "access denied" in low
           or "not authorized" in low or "forbidden" in low
           else "OTHER_ERROR")
    return (f"HTTP {status}  [{tag}]  {text[:200]}", False)


def main():
    acct = boto3.client("sts", region_name=REGION).get_caller_identity()["Account"]
    s3 = boto3.client("s3", region_name=REGION)
    # Unique-ish bucket name without Date/random (use account + fixed suffix)
    bucket = os.environ.get("GPT56_S3_TEST_BUCKET", f"gpt56-s3perm-{acct}-uw2probe")
    key = "s3perm-test.png"
    s3_uri = f"s3://{bucket}/{key}"
    print(f"account={acct} region={REGION} model={MODEL}")
    print(f"bucket={bucket}  key={key}")
    print("=" * 78)

    created = False
    try:
        # Phase 0: create private bucket + upload
        try:
            if REGION == "us-east-1":
                s3.create_bucket(Bucket=bucket)
            else:
                s3.create_bucket(Bucket=bucket,
                                 CreateBucketConfiguration={"LocationConstraint": REGION})
            created = True
            print(f"[0] created bucket {bucket}")
        except s3.exceptions.BucketAlreadyOwnedByYou:
            print(f"[0] bucket already exists (reusing)")
        png = _text_png(EXPECT_WORD)
        s3.put_object(Bucket=bucket, Key=key, Body=png, ContentType="image/png")
        print(f"[0] uploaded {key} (Content-Type image/png, text={EXPECT_WORD!r})")
        # ensure NO bucket policy at start
        try:
            s3.delete_bucket_policy(Bucket=bucket)
        except Exception:
            pass
        time.sleep(3)

        # Baseline: data: URL proves the image + OCR question themselves work,
        # independent of S3. If this MISSes, the test image/prompt is the problem.
        import base64 as _b64
        data_url = "data:image/png;base64," + _b64.b64encode(png).decode()
        print("-" * 78)
        st, txt = call_gpt56_image(data_url)
        pb, pb_ocr = summarize(st, txt)
        print(f"[B] data: baseline        -> {pb}")

        # Phase 1: no bucket policy
        st, txt = call_gpt56_image(s3_uri)
        p1, p1_ocr = summarize(st, txt)
        print(f"[1] NO bucket policy      -> {p1}")

        # Phase 2: bucket policy trusting bedrock.amazonaws.com
        policy = {"Version": "2012-10-17", "Statement": [{
            "Sid": "AllowBedrockRead",
            "Effect": "Allow",
            "Principal": {"Service": "bedrock.amazonaws.com"},
            "Action": "s3:GetObject",
            "Resource": f"arn:aws:s3:::{bucket}/*",
            "Condition": {"StringEquals": {"aws:SourceAccount": acct}},
        }]}
        s3.put_bucket_policy(Bucket=bucket, Policy=json.dumps(policy))
        print(f"[2] attached bucket policy (Principal=bedrock.amazonaws.com, GetObject)")
        time.sleep(6)  # policy propagation
        st, txt = call_gpt56_image(s3_uri)
        p2, p2_ocr = summarize(st, txt)
        print(f"[2] WITH bucket policy    -> {p2}")

        print("=" * 78)
        # Verdict is based on OCR HIT (image truly read), not just HTTP 200.
        if not pb_ocr:
            print("VERDICT: INCONCLUSIVE — the data: baseline itself did not OCR the word,")
            print("         so the test image/prompt is the problem, not S3. Fix baseline first.")
        elif p1_ocr:
            print("VERDICT: s3:// image is truly READ (OCR HIT) with NO bucket policy =>")
            print("         Bedrock fetches S3 using the CALLER's credentials (pass-through).")
            print("         No bucket policy needed; caller identity needs s3:GetObject.")
        elif not p1_ocr and p2_ocr:
            print("VERDICT: s3:// FAILS to read without a bucket policy and SUCCEEDS (OCR HIT)")
            print("         after granting bedrock.amazonaws.com => Bedrock reads via its")
            print("         SERVICE PRINCIPAL; a bucket policy IS REQUIRED.")
        else:
            print(f"VERDICT: inconclusive — baseline_ocr={pb_ocr} p1_ocr={p1_ocr} p2_ocr={p2_ocr}")
            print("         (s3:// may be failing for a non-permission reason; see errors.)")
    finally:
        # Cleanup
        print("-" * 78)
        try:
            s3.delete_bucket_policy(Bucket=bucket)
        except Exception:
            pass
        try:
            s3.delete_object(Bucket=bucket, Key=key)
        except Exception as e:
            print(f"  cleanup delete_object: {e}")
        if created:
            try:
                s3.delete_bucket(Bucket=bucket)
                print(f"  deleted bucket {bucket}")
            except Exception as e:
                print(f"  cleanup delete_bucket: {e} (delete manually if needed)")


if __name__ == "__main__":
    sys.exit(main())
