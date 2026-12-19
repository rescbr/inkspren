#!/usr/bin/env python3
"""HTTP client for a running `inkspren serve`: N concurrent requests, aggregate decode throughput
and per-request token digests. The server is not started here (use tools/run_recipe.py).

usage: serve_bench.py --port P [--n 4] [--tokens 600] [--passes 5] [--greedy | --temp T]
                      [--prompts 0,1,2] [--host 127.0.0.1]

One JSON line per pass on stdout:
  {"pass": p, "n": N, "tokens": T, "window_s": .., "tok_s": .., "round_ms": ..,
   "per_req_tok_s": [..], "gen_tokens": [..], "token_digests": ["<req>:<hex>", ...]}
`window_s` is the span in which all N requests were decoding (last first-token .. first last-token);
`tok_s` is the tokens generated inside it divided by its length; `round_ms` is one decode round
(1000 * n / tok_s). A `token_digests` list is the parity fingerprint tools/run_recipe.py compares.
Prompt k of pass p is PROMPTS[(p * n + k) % len(PROMPTS)], so repeated passes cover different prompts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

PROMPTS = [
    "Write a long, detailed essay about the history of the Roman Empire.",
    "Explain in detail how a modern CPU pipeline works, stage by stage.",
    "Describe the full process of photosynthesis at the molecular level.",
    "Write a detailed guide to sourdough bread baking for beginners.",
    "Give a thorough overview of the causes of the French Revolution.",
    "Explain how the TCP congestion control algorithms work in detail.",
    "Write a detailed comparison of the planets in the solar system.",
    "Explain in depth how vaccines train the immune system.",
    "Describe how a compiler transforms source code into machine code.",
    "Write an essay on the economic history of the Silk Road.",
    "Explain the water cycle in detail, including ocean currents.",
    "Give a detailed account of how the human heart pumps blood.",
]


def post(url: str, prompt: str, max_tokens: int, temperature: float, out: list) -> None:
    body = json.dumps({"model": "inkling-2-mini", "max_tokens": max_tokens, "temperature": temperature, "stream": True,
                       "messages": [{"role": "user", "content": prompt}]}).encode()
    req = urllib.request.Request(url, data=body, headers={"content-type": "application/json"})
    times, pieces = [], []
    with urllib.request.urlopen(req, timeout=3600) as resp:
        for raw in resp:
            line = raw.decode(errors="replace").strip()
            if not line.startswith("data:"):
                continue
            try:
                ev = json.loads(line[5:].strip())
            except ValueError:
                continue
            if ev.get("type") == "content_block_delta":
                piece = (ev.get("delta") or {}).get("text") or (ev.get("delta") or {}).get("thinking")
                if piece:
                    times.append(time.monotonic())
                    pieces.append(piece)
    out.extend((times, "".join(pieces)))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--n", type=int, default=1, help="concurrent requests")
    ap.add_argument("--tokens", type=int, default=600)
    ap.add_argument("--passes", type=int, default=1)
    ap.add_argument("--greedy", action="store_true")
    ap.add_argument("--start-gap", type=float, default=0.0, help="request k starts k*GAP seconds after request 0")
    ap.add_argument("--pass-offset", type=int, default=0, help="first pass number: selects the prompt set")
    ap.add_argument("--save-text", default="", help="directory: write each request's text to pass<P>_req<K>.txt")
    ap.add_argument("--temp", type=float, default=0.0, help="sampling temperature (server seed applies)")
    group = ap.add_mutually_exclusive_group()
    ap.add_argument("--prompts", default="", help="comma-separated PROMPTS indices used in order (default: rotate)")
    args = ap.parse_args()
    url = f"http://{args.host}:{args.port}/v1/messages"
    temperature = 0.0 if args.greedy else args.temp
    fixed = [int(x) for x in args.prompts.split(",") if x.strip()]
    failed = False
    for p in range(args.pass_offset, args.pass_offset + args.passes):
        results: list = [[] for _ in range(args.n)]
        threads = []
        for k in range(args.n):
            idx = fixed[k % len(fixed)] if fixed else (p * args.n + k) % len(PROMPTS)
            threads.append(threading.Thread(target=post, args=(url, PROMPTS[idx], args.tokens, temperature, results[k])))
        t0 = time.monotonic()
        for k, t in enumerate(threads):
            if k and args.start_gap:
                time.sleep(args.start_gap)
            t.start()
        for t in threads:
            t.join()
        wall = time.monotonic() - t0
        if any(len(r) != 2 for r in results):
            print(json.dumps({"pass": p, "error": "a request returned nothing"}), flush=True)
            failed = True
            continue
        times, texts = [r[0] for r in results], [r[1] for r in results]
        start, end = max(t[0] for t in times), min(t[-1] for t in times)
        window = end - start
        inside = [sum(1 for x in t if start <= x <= end) for t in times]
        total = sum(inside)
        if args.save_text:
            Path(args.save_text).mkdir(parents=True, exist_ok=True)
            for k, x in enumerate(texts):
                (Path(args.save_text) / f"pass{p}_req{k}.txt").write_text(x, encoding="utf-8")
        rec = {
            "pass": p, "n": args.n, "tokens": args.tokens, "wall_s": round(wall, 4),
            "window_s": round(window, 4), "window_tokens": total,
            "tok_s": round(total / window, 2) if window > 0 else None,
            "round_ms": round(args.n * window / total * 1e3, 3) if total else None,
            "per_req_tok_s": [round(c / window, 2) if window > 0 else None for c in inside],
            "gen_tokens": [len(t) for t in times],
            "token_digests": [f"req{k}:{hashlib.sha256(x.encode()).hexdigest()[:16]}" for k, x in enumerate(texts)],
        }
        print(json.dumps(rec), flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except urllib.error.URLError as e:
        print(f"serve_bench: cannot reach the server: {e}", file=sys.stderr)
        sys.exit(1)
