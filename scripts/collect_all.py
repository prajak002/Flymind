import json, glob, os, re
rows = []
def J(p):
    try: return json.load(open(p))
    except Exception: return None
for d in sorted(glob.glob("runs_*/*/")) + sorted(glob.glob("results/10m-benchmark/v0.1.0/*/")):
    d = d.rstrip("/")
    log = d + ".log"
    st = J(d + "/pretrain/train_stats.json"); bpb = J(d + "/bpb.json"); ev = J(d + "/eval.json"); curve = J(d + "/probe/curve.json")
    r = dict(dir=d, stats=st, bpb=bpb, ppl=(ev or {}).get("perplexity"),
             probe=[{k: c.get(k) for k in ("tag", "tokens", "em", "f1", "answer_nll")} for c in (curve or [])])
    if os.path.exists(log):
        txt = open(log, errors="ignore").read()
        m = re.findall(r"pretrain step (\d+)/(\d+)", txt); r["step"] = m[-1] if m else None
        m = re.search(r"pretrain: ([\d,]+) parameters", txt); r["params_log"] = m.group(1) if m else None
        r["nan"] = bool(re.search(r"loss nan|NaN", txt)); r["traceback"] = "Traceback" in txt
        m = re.search(r"\d\d:\d\d:\d\d preset ([^\n]*)", txt); r["preset_line"] = m.group(1) if m else None
        r["log_mtime"] = os.path.getmtime(log)
    rows.append(r)
tasks = {os.path.basename(os.path.dirname(p)): J(p) for p in glob.glob("tasks/*/metrics.json")}
for t in tasks.values():
    if t and "summarize" in t: t["summarize"].pop("samples", None)
bench = {os.path.basename(os.path.dirname(p)): J(p) for p in glob.glob("tasks/*/bench.json")}
qira = {p: {k: v for k, v in (J(p) or {}).items() if k != "fit"} | {"spearman_learned": (J(p) or {}).get("fit", {}).get("spearman_low_harm_learned")} for p in glob.glob("tasks/*/qira_hop*.json")}
import time
print(json.dumps(dict(now=time.time(), rows=rows, tasks=tasks, bench=bench, qira=qira,
                      status={f: open(f).read() for f in glob.glob("status*.log")})))
