"""Gate 1 scorer (docs/GATE1_SPEC.md). Run on the box from /workspace/gate1.

  python scripts/score_gate1.py --tune-extra   one more lr run for each arm whose best grid lr is at an edge
  python scripts/score_gate1.py --best         "arm lr" per arm (lowest held-out PMC bits/byte at 50M tokens)
  python scripts/score_gate1.py                tables and the pass rule (interim until all 15 test runs are in)
"""
import argparse
import json
import os
import re

OUT = "runs_gate1"
HEALTH = os.environ.get("HEALTH", "/workspace/health/runs_health")
ARMS = ["fsr", "tf", "tfdeep", "bsr", "dns"]
CONTROLS = ["tf", "tfdeep", "bsr", "dns"]
GRID = ["5e-4", "1e-3", "2e-3"]
EDGE = {"5e-4": "2.5e-4", "2e-3": "4e-3"}
SEEDS = ["1234", "2", "3"]
LABEL = {"fsr": "FlyFormer-S (real wiring)", "tf": "transformer 7L x 768", "tfdeep": "transformer 19L x 512 (deep-thin)",
         "bsr": "generic block-sparse recurrence", "dns": "dense recurrence"}


def bpb(name):
    """Held-out bits/byte per corpus of the final checkpoint (the eval command's line), or None."""
    log = os.path.join(OUT, name + ".log")
    if not os.path.exists(os.path.join(OUT, name, "eval.json")) or not os.path.exists(log):
        return None
    text = open(log, encoding="utf-8", errors="replace").read()
    tail = text[text.rfind("evaluating pretrain"):] if "evaluating pretrain" in text else text
    lines = re.findall(r"held-out bits/byte: (.*)", tail)
    if not lines:
        return None
    return {k: float(v) for k, v in re.findall(r"(\w+) ([\d.]+)", lines[-1])}


def tune_results(arm):
    res = {}
    for lr in GRID + list(EDGE.values()):
        b = bpb(f"{arm}-tune-lr{lr}")
        if b:
            res[lr] = b["pmc"]
    return res


def best_lr(arm):
    res = tune_results(arm)
    return min(res, key=res.get) if res else None


def stats(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None, None
    return sum(xs) / len(xs), max(xs) - min(xs)


def task_metrics(name):
    out = []
    for t in range(3):
        for root in (os.path.join(OUT, "tasks"), os.path.join(HEALTH, "tasks")):
            f = os.path.join(root, f"{name}-t{t}", "metrics.json")
            if os.path.exists(f) and (root.startswith(OUT) or name.startswith("fsr")):
                out.append(json.load(open(f)))
                break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tune-extra", action="store_true")
    ap.add_argument("--best", action="store_true")
    a = ap.parse_args()

    if a.tune_extra:
        for arm in ARMS:
            res = {lr: v for lr, v in tune_results(arm).items() if lr in GRID}
            if len(res) == 3:
                b = min(res, key=res.get)
                if b in EDGE:
                    print(f"{arm}-tune-lr{EDGE[b]} {arm} 0 {EDGE[b]} 5e7 5e7")
        return
    if a.best:
        for arm in ARMS:
            b = best_lr(arm)
            if b:
                print(arm, b)
        return

    print("## Phase 1: lr tuning (seed 0, 50M tokens, held-out PMC bits/byte)\n")
    print("| arm | " + " | ".join(GRID + list(EDGE.values())) + " | best |")
    print("|---|" + "---|" * (len(GRID) + len(EDGE) + 1))
    for arm in ARMS:
        r = tune_results(arm)
        print(f"| {arm} | " + " | ".join(f"{r[lr]:.4f}" if lr in r else "-" for lr in GRID + list(EDGE.values()))
              + f" | {best_lr(arm) or '-'} |")

    print("\n## Phase 2: test (300M tokens, held-out bits/byte, lower is better)\n")
    pmc, fw = {}, {}
    print("| arm | lr | PMC s1234 | s2 | s3 | PMC mean | range | FineWeb mean | tok/s | peak GB |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for arm in ARMS:
        bs = [bpb(f"{arm}-s{s}") for s in SEEDS]
        pmc[arm] = [b["pmc"] if b else None for b in bs]
        fw[arm] = [b["fineweb"] if b else None for b in bs]
        m, r = stats(pmc[arm])
        fm, _ = stats(fw[arm])
        ts = []
        for s in SEEDS:
            f = os.path.join(OUT, f"{arm}-s{s}", "pretrain", "train_stats.json")
            if os.path.exists(f):
                ts.append(json.load(open(f)))
        tok = sum(t["tokens_per_s"] for t in ts) / len(ts) if ts else None
        gb = max(t.get("peak_gpu_gb", 0) for t in ts) if ts else None
        f4 = lambda v: f"{v:.4f}" if v is not None else "-"
        print(f"| {arm} | {best_lr(arm) or '-'} | " + " | ".join(f4(v) for v in pmc[arm]) +
              f" | {f4(m)} | {f4(r)} | {f4(fm)} | {f'{tok:,.0f}' if tok else '-'} | {f'{gb:.1f}' if gb else '-'} |")

    n = sum(v is not None for arm in ARMS for v in pmc[arm])
    print(f"\n{n} of 15 test runs in.")
    verdict = {}
    for c in CONTROLS:
        pairs = [(f, x) for f, x in zip(pmc["fsr"], pmc[c]) if f is not None and x is not None]
        if not pairs:
            continue
        wins = sum(f < x for f, x in pairs)
        gap = sum(x - f for f, x in pairs) / len(pairs)
        rng = max(stats([f for f, _ in pairs])[1], stats([x for _, x in pairs])[1])
        ok = len(pairs) == 3 and wins == 3 and gap > rng
        verdict[c] = ok
        mean_c = stats([x for _, x in pairs])[0]
        print(f"fsr vs {c} ({LABEL[c]}): fsr lower on {wins} of {len(pairs)} seeds; mean gap {gap:+.4f} "
              f"({100 * gap / mean_c:+.2f}%), larger seed range {rng:.4f} -> {'PASS' if ok else 'FAIL' if len(pairs) == 3 else 'interim'}")

    print("\n## Fine-tunes (reported, not part of the pass): mean over backbones x 3 task seeds\n")
    print("| arm | ICD micro-F1 | specialty acc | SST-2 acc | runs |")
    print("|---|---|---|---|---|")
    for arm in ARMS:
        ms = [m for s in SEEDS for m in task_metrics(f"{arm}-s{s}")]
        if ms:
            g = lambda k, f: sum(m[k][f] for m in ms) / len(ms)
            print(f"| {arm} | {g('icd', 'micro_f1'):.3f} | {g('specialty', 'accuracy'):.3f} | {g('sentiment', 'accuracy'):.3f} | {len(ms)} |")
    print("| TF-IDF | 0.357 | 0.848 | 0.812 | |")

    if n == 15:
        if all(verdict.get(c) for c in CONTROLS):
            print("\nGATE 1: PASS. FlyFormer-S beats tuned dense and generic sparse models; keep it as the contribution.")
        else:
            failed = [c for c in CONTROLS if not verdict.get(c)]
            print(f"\nGATE 1: FAIL against {', '.join(failed)}. No special FlyFormer advantage; carry the simplest arm "
                  "within the seed range of the best into FlyMind Edge.")
    else:
        print("\nINTERIM: no verdict until all 15 test runs are in.")


if __name__ == "__main__":
    main()
