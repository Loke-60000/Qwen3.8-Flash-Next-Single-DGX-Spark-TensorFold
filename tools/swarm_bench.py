#!/usr/bin/env python3
"""Sub-agent swarm: N requests that share one long system prompt start together, as agents spawned at once do.

Usage: tools/swarm_bench.py [--agents 1,4,8,14] [--prefix 15000] [--tokens 128] [--seed 7] [--out FILE]
       tools/swarm_bench.py --compare A.json B.json
API_URL / PORT / MODEL as in client.py; thinking off, greedy, streamed.
Each agent sends the same system prompt (~--prefix tokens of prose, new per --seed) and its own question. Per round it
prints the wall time, the median and worst time to first token, the prompt tokens the server prefilled (prompt minus
cached) summed over agents, and the lowest MemAvailable seen while the round ran (read here, so run it on the server).
--out keeps every reply's sha; --compare checks two such files reply by reply: the same seed served two ways
(TF_KV_SHARE off and on) must give the same text, finish reason and token sha.
Exit 0 pass, 1 a reply differs, 2 could not run.
"""
import argparse
import hashlib
import json
import os
import statistics
import sys
import threading
import time

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench  # noqa: E402
import client  # noqa: E402

QUESTIONS = [
    "Summarise the text above in three sentences.", "Which nouns appear most often above? Name five.",
    "Write a haiku about the text above.", "Give the text above a title and explain the choice in one sentence.",
    "List four verbs used above, each with its sentence number if you can tell.",
    "Translate the first sentence above into German.", "Write a Python function that counts words in a string.",
    "Explain what a hash map is in two sentences.", "Name three rivers in Europe and their lengths.",
    "Describe the weather of the text above as a forecast.", "Write a limerick about a lantern.",
    "What is 17 times 23? Show the steps.", "Give two synonyms for 'quiet' and use each in a sentence.",
    "Write a JSON object for a library book with three subject tags.", "Explain recursion to a child.",
    "Rewrite the last sentence above in the passive voice.",
]


def mem_available_gib():
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / (1 << 20)
    return float("nan")


def one(system, question, tokens, out, i):
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": question}]
    r = client.chat(msgs, max_tokens=tokens, stream=True, seed=1)
    out[i] = {
        "question": question, "sha": hashlib.sha256(r.content.encode()).hexdigest()[:12], "token_sha": r.token_sha,
        "finish": r.finish_reason, "ttft": r.first_token_s, "seconds": r.seconds, "prompt": r.prompt_tokens,
        "cached": r.cached_tokens, "prefill_s": r.prefill_seconds,
    }


def round_(n, system, tokens):
    out, low, stop = [None] * n, [mem_available_gib()], threading.Event()

    def watch():
        while not stop.wait(0.2):
            low[0] = min(low[0], mem_available_gib())

    w = threading.Thread(target=watch, daemon=True)
    w.start()
    t0 = time.time()
    ts = [threading.Thread(target=one, args=(system, QUESTIONS[i % len(QUESTIONS)], tokens, out, i)) for i in range(n)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    stop.set()
    w.join()
    if any(o is None for o in out):
        raise client.ApiError(f"{sum(o is None for o in out)} of {n} agents got no reply")
    ttfts = [o["ttft"] or o["seconds"] for o in out]
    prefilled = sum((o["prompt"] or 0) - (o["cached"] or 0) for o in out)
    return {"agents": n, "wall": time.time() - t0, "ttft_median": statistics.median(ttfts), "ttft_max": max(ttfts),
            "prefilled": prefilled, "mem_low_gib": low[0], "replies": out}


def compare(a_path, b_path):
    a, b = (json.load(open(p)) for p in (a_path, b_path))
    bad = 0
    for ra, rb in zip(a["rounds"], b["rounds"], strict=True):
        for i, (x, y) in enumerate(zip(ra["replies"], rb["replies"], strict=True)):
            same = x["sha"] == y["sha"] and x["finish"] == y["finish"] and \
                (x["token_sha"] is None or y["token_sha"] is None or x["token_sha"] == y["token_sha"])
            if not same:
                bad += 1
                print(f"DIFF agents={ra['agents']} #{i}: {x['sha']}/{x['token_sha']} vs {y['sha']}/{y['token_sha']}")
    n = sum(len(r["replies"]) for r in a["rounds"])
    print(f"{n - bad}/{n} replies identical")
    return 1 if bad else 0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--agents", default="1,4,8,14")
    p.add_argument("--prefix", type=int, default=15000)
    p.add_argument("--tokens", type=int, default=128)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--out")
    p.add_argument("--compare", nargs=2)
    a = p.parse_args()
    if a.compare:
        return compare(*a.compare)
    rounds = []
    print(f"{'agents':>6} {'wall s':>7} {'ttft med':>8} {'ttft max':>8} {'prefilled':>9} {'mem low GiB':>11}")
    for k, n in enumerate(int(x) for x in a.agents.split(",")):
        system = bench.prose(a.prefix, a.seed * 1000 + k)   # a fresh prefix per round: nothing left from the last one
        r = round_(n, system, a.tokens)
        rounds.append(r)
        print(f"{n:>6} {r['wall']:>7.1f} {r['ttft_median']:>8.2f} {r['ttft_max']:>8.2f} {r['prefilled']:>9} "
              f"{r['mem_low_gib']:>11.1f}", flush=True)
    if a.out:
        with open(a.out, "w") as f:
            json.dump({"prefix": a.prefix, "seed": a.seed, "rounds": rounds}, f, indent=1)
    return 0


if __name__ == "__main__":
    client.run(main)
