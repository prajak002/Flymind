"""Build the one run tracker workbook: every run that is completed, running, queued or proposed, with its results.

    python collect_all.py > all_runs.json                     # on the training box, in /workspace/Flymind
    python scripts/build_run_tracker.py all_runs.json reports/FlyMind_Run_Tracker.xlsx

Sheets: Runs (one row per run), Summary (seed means, formulas over Runs), Downstream tasks, Cost profile, Legend.
"""
import csv
import datetime
import json
import os
import re
import sys

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter as L

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
src, dst = sys.argv[1], sys.argv[2]
WITH_QIRA = "--qira" in sys.argv          # the QIRA-Fly halting table is left out unless asked for
data = json.load(open(src, encoding="utf-8"))
stamp = datetime.datetime.fromtimestamp(data["now"], datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

TRACK = "Track A: 10M tokens, SmolLM2 49k vocab, bf16, mix FineWeb 26.5 / Dolma 11.8 / PMC 35.3 / Sangraha 26.4"
QWEN = "Qwen 151k vocab, 10M tokens, fp32, same mix as Track A"
M300 = "300M tokens, Qwen 151k vocab, mix PMC 45 / FineWeb 35 / Dolma 12 / Sangraha 8"
V010 = "v0.1.0 benchmark: 10M tokens, Qwen 151k vocab, fp32, same mix as Track A"

F5 = {"real": "Full model, real wiring", "shuf": "Shuffled wiring", "rand": "Random 5-way partition",
      "nohpa": "No cross-brain router (HPA off)", "zero": "Routing prior learned from zero",
      "one": "One brain (no partition)", "fixed": "Fixed synapse gates", "nopred": "No predictive-state loss"}
FS = {"real": "Full model, real wiring", "shuf": "Shuffled wiring", "nostate": "No recurrent state",
      "dense": "Dense state (wiring ignored)", "strict": "Strict encoder / decoder slices",
      "lean": "Lean MLP (stored parameters = transformer)"}
KD = {"fs-real": ("FlyFormer-S", "Real wiring + distillation from SmolLM2-1.7B"),
      "fs-shuf": ("FlyFormer-S", "Shuffled wiring + distillation from SmolLM2-1.7B"),
      "t5": ("Transformer 5L", "Matched baseline + distillation from SmolLM2-1.7B")}
FIXED = {
    "runs_trackA/s49-flyformer-ff": ("FlyFormer benchmark", "FlyFormer-FF", "Real wiring", 1234, TRACK),
    "runs_trackA/s49-flyformer-moe": ("FlyFormer benchmark", "FlyFormer-MoE", "Mixture-of-experts population MLP", 1234, TRACK),
    "runs_trackA/s49-transformer-5L": ("Baselines", "Transformer 5L", "Matched baseline", 1234, TRACK),
    "runs_trackA/s49-transformer-13L": ("Baselines", "Transformer 13L", "Baseline matched to FlyFormer-MoE size", 1234, TRACK),
    "runs_g2/ff-cxmlp-s1234": ("FlyFormer-2", "FlyFormer-2", "Central-complex mixer + MLP", 1234, TRACK),
    "runs_g3/gru-s1234": ("Baselines", "GRU + attention", "Baseline, 88M (not size-matched)", 1234, TRACK),
    "runs_bench/s-flyformer-1": ("FlyFormer first benchmark", "FlyFormer", "Real wiring, 1 brain", 1234, QWEN),
    "runs_bench/s-flyformer-1-shuffled": ("FlyFormer first benchmark", "FlyFormer", "Shuffled wiring, 1 brain", 1234, QWEN),
    "runs_bench/s-flyformer-2": ("FlyFormer first benchmark", "FlyFormer", "Real wiring, 2 brains", 1234, QWEN),
    "runs_bench/s-transformer-5L": ("Baselines", "Transformer 5L", "Matched baseline", 1234, QWEN),
    "runs_300m/s-flyformer-1": ("300M-token scale run", "FlyFormer", "Real wiring, 1 brain", 1234, M300),
    "runs_300m/s-transformer-5L": ("300M-token scale run", "Transformer 5L", "Matched baseline", 1234, M300),
}
PATTERNS = [
    (r"runs_f5/(\w+)-s(\d+)$", lambda m: ("FlyMind-5 gates and ablations", "FlyMind-5", F5[m[1]], int(m[2]), TRACK)),
    (r"runs_fs/(\w+)-s(\d+)$", lambda m: ("FlyFormer-S (sliced stream)", "FlyFormer-S", FS[m[1]], int(m[2]), TRACK)),
    (r"runs_topo/ff-real-s(\d+)$", lambda m: ("Topology control", "FlyFormer-FF", "Real wiring", int(m[1]), TRACK)),
    (r"runs_topo/ff-shuf-s(\d+)$", lambda m: ("Topology control", "FlyFormer-FF", "Shuffled wiring", int(m[1]), TRACK)),
    (r"runs_g2/ff-cx-s(\d+)$", lambda m: ("FlyFormer-2", "FlyFormer-2", "Central-complex mixer", int(m[1]), TRACK)),
    (r"runs_g2/t5-s(\d+)$", lambda m: ("Baselines", "Transformer 5L", "Matched baseline", int(m[1]), TRACK)),
    (r"runs_g2b/cxall-s(\d+)$", lambda m: ("FlyFormer-2", "FlyFormer-2", "Central-complex output broadcast to all populations", int(m[1]), TRACK)),
    (r"runs_g3/ff2-s(\d+)$", lambda m: ("FlyFormer-2", "FlyFormer-2", "Central-complex mixer + mushroom-body memory", int(m[1]), TRACK)),
    (r"runs_kd/(fs-real|fs-shuf|t5)-kd-s(\d+)$", lambda m: ("Pretraining distillation", KD[m[1]][0], KD[m[1]][1], int(m[2]), TRACK)),
]


def meta(d):
    if d in FIXED:
        return FIXED[d]
    for pat, fn in PATTERNS:
        m = re.match(pat, d)
        if m:
            return fn(m)
    return None


rows = []          # dicts, one per run
seen = set()
exitcode = {}      # run folder -> pretrain exit code, from the batch status logs
for log, prefix in (("status_f5.log", "runs_f5"), ("status_fs.log", "runs_fs"), ("status_kd.log", "runs_kd"),
                    ("status_rerun.log", "")):                          # later logs (reruns) override earlier ones
    for name, rc in re.findall(r"done (\S+) pretrain exit (\d+)", data["status"].get(log, "")):
        exitcode[f"{prefix}/{name}" if prefix else name] = int(rc)
FAILED_NOTE = "pretrain stopped when the box disk filled up (2026-12-15 22:23 UTC); any partial numbers are discarded; rerun needed"
for r in data["rows"]:
    mt = meta(r["dir"])
    if mt is None:
        continue
    seen.add(r["dir"])
    st, bpb, ppl, probe = r["stats"] or {}, r["bpb"] or {}, r["ppl"] or {}, r["probe"] or []
    failed = exitcode.get(r["dir"], 0) != 0
    done = bool(st) and bool(ppl) and not failed
    note = [FAILED_NOTE] if failed else []
    if failed:
        bpb, ppl, probe, st = {}, {}, [], {}
    if not done and r.get("step"):
        note.append(f"training step {r['step'][0]} of {r['step'][1]} at {stamp}")
    if r.get("traceback"):
        note.append("log contains a traceback")
    if r.get("nan"):
        note.append("log mentions NaN")
    last = probe[-1] if probe else {}
    rows.append(dict(status="Completed" if done else ("Failed" if failed else "Running"), family=mt[0], model=mt[1], setting=mt[2], seed=mt[3],
                     protocol=mt[4], tokens=(st.get("tokens") or 0) / 1e6 or None, params=(st.get("params") or 0) / 1e6 or None,
                     bpb=[bpb.get(k) for k in ("fineweb", "dolma", "pmc", "sangraha")],
                     ppl=[ppl.get(k) for k in ("fineweb", "dolma", "pmc", "sangraha")],
                     nll=last.get("answer_nll") if done else None, f1=last.get("f1") if done else None,
                     tps=st.get("tokens_per_s"), gpu=st.get("peak_gpu_gb"),
                     hours=(st.get("seconds") or 0) / 3600 or None, folder=r["dir"], note="; ".join(note)))

# queued runs of the two batches that are on the box now (same scripts, not started yet)
for prefix, table, fam, model, order in (("runs_f5", F5, "FlyMind-5 gates and ablations", "FlyMind-5", ["one", "fixed", "nopred"]),
                                        ("runs_fs", FS, "FlyFormer-S (sliced stream)", "FlyFormer-S", list(FS))):
    for v in order:
        for s in (1234, 2, 3):
            d = f"{prefix}/{v}-s{s}"
            if d not in seen:
                bad = exitcode.get(d, 0) != 0
                rows.append(dict(status="Failed" if bad else "Queued", family=fam, model=model, setting=table[v], seed=s, protocol=TRACK, tokens=None,
                                 params=None, bpb=[None] * 4, ppl=[None] * 4, nll=None, f1=None, tps=None, gpu=None, hours=None,
                                 folder=d, note=FAILED_NOTE if bad else "launched script is running; this run starts when its lane reaches it"))

# v0.1.0 benchmark (October plan architectures), from the repository
for c in csv.DictReader(open(os.path.join(ROOT, "results", "10m-benchmark", "v0.1.0", "summary.csv"), encoding="utf-8")):
    f = lambda k: float(c[k]) if c[k] not in ("", None) else None
    rows.append(dict(status="Completed", family="October plan architectures (v0.1.0)", model=c["model"].split(",")[0].split(" (")[0],
                     setting=c["model"], seed=1234, protocol=V010, tokens=f("tokens") / 1e6, params=f("params_M"),
                     bpb=[None] * 4, ppl=[f("ppl_fineweb"), f("ppl_dolma"), f("ppl_pmc"), f("ppl_sangraha")],
                     nll=f("probe_nll_10M"), f1=f("probe_f1_10M"), tps=f("tokens_per_s"), gpu=f("peak_gpu_gb"), hours=f("gpu_hours"),
                     folder="results/10m-benchmark/v0.1.0/" + c["run"], note=f"hardware: {c['hardware']}; bits/byte was not recorded in v0.1.0"))

PROPOSED = [
    ("FlyMind-5", "Shuffled wiring with the real 5-brain partition kept", "3 seeds", "Separates the wiring effect from the partition effect (today's shuffled runs change both)."),
    ("FlyMind-5", "Dense cross-brain routing (proposal model 11)", "3 seeds", "Code not written yet."),
    ("GRU + attention", "Size-matched to 46M parameters", "3 seeds", "Checks the single 88M GRU run (2.064), whose Hindi score looks suspicious."),
    ("Mamba-style state-space model", "Baseline (proposal model 3)", "3 seeds", "Code not written yet."),
    ("Transformer + linear / log-linear attention", "Baseline (proposal model 2)", "3 seeds", "Code not written yet."),
    ("Best new fly model and Transformer 5L", "Track A protocol at 50M and 300M tokens", "1 seed each", "Does the gap to the transformer shrink or grow with data?"),
    ("Transformer 5L, FlyMind-5, FlyFormer-S", "Cost profile on an idle GPU at 512 / 2k / 8k tokens (gate G4)", "no training", "Today's GPU timings were taken on a shared GPU."),
    ("Best new fly model", "Downstream tasks: CodiEsp ICD-10, MTSamples specialty, SST-2, summarization", "1 run", "Same recipe as the Downstream tasks sheet."),
    ("Best new fly model", "On-device closed-form ridge head (QIRA-2) on CodiEsp", "1 run", "Training on the phone without backpropagation; code not written yet."),
]
for model, setting, seeds, why in PROPOSED:
    rows.append(dict(status="Proposed", family="Next runs (proposed, not approved)", model=model, setting=setting, seed=seeds,
                     protocol=TRACK if "300M" not in setting and "Cost" not in setting and "Downstream" not in setting and "ridge" not in setting else "see setting",
                     tokens=None, params=None, bpb=[None] * 4, ppl=[None] * 4, nll=None, f1=None, tps=None, gpu=None, hours=None,
                     folder="", note=why))

order = {"Completed": 0, "Running": 1, "Failed": 2, "Queued": 3, "Proposed": 4}
fam_order = ["Baselines", "FlyFormer-S (sliced stream)", "FlyMind-5 gates and ablations", "Pretraining distillation", "FlyFormer-2", "Topology control",
             "FlyFormer benchmark", "300M-token scale run", "FlyFormer first benchmark", "October plan architectures (v0.1.0)",
             "Next runs (proposed, not approved)"]
rows.sort(key=lambda r: (fam_order.index(r["family"]), r["model"], r["setting"], order[r["status"]], str(r["seed"])))

# ---------------------------------------------------------------- styles
ARIAL = "Arial"
H = Font(name=ARIAL, bold=True, color="FFFFFF", size=10)
B = Font(name=ARIAL, size=10)
BB = Font(name=ARIAL, size=10, bold=True)
HF = PatternFill("solid", fgColor="1F3864")
FILL = {"Completed": "E2EFDA", "Running": "FFF2CC", "Failed": "F8CBAD", "Queued": "DDEBF7", "Proposed": "EDEDED"}
thin = Side(style="thin", color="BFBFBF")
BOX = Border(left=thin, right=thin, top=thin, bottom=thin)
WRAP = Alignment(wrap_text=True, vertical="top")


def header(ws, row, names, widths=None):
    for j, n in enumerate(names, 1):
        c = ws.cell(row, j, n)
        c.font, c.fill, c.border = H, HF, BOX
        c.alignment = Alignment(wrap_text=True, vertical="center", horizontal="center")
        if widths:
            ws.column_dimensions[L(j)].width = widths[j - 1]
    ws.row_dimensions[row].height = 44


def put(ws, row, col, v, fmt=None, font=B, fill=None, wrap=False):
    c = ws.cell(row, col, v)
    c.font, c.border = font, BOX
    if fmt:
        c.number_format = fmt
    if fill:
        c.fill = PatternFill("solid", fgColor=fill)
    c.alignment = WRAP if wrap else Alignment(vertical="top")
    return c


wb = Workbook()
# ---------------------------------------------------------------- Runs
ws = wb.active
ws.title = "Runs"
cols = ["ID", "Status", "Family", "Model", "Setting", "Group key", "Seed", "Protocol", "Train tokens (M)", "Parameters (M)",
        "Bits/byte FineWeb", "Bits/byte Dolma", "Bits/byte PMC", "Bits/byte Sangraha (Hindi)",
        "Perplexity FineWeb", "Perplexity Dolma", "Perplexity PMC", "Perplexity Sangraha (Hindi)",
        "Hindi-QA probe answer NLL (final)", "Hindi-QA probe F1 % (final)", "Tokens/s (training)", "Peak GPU memory (GB)",
        "Wall-clock hours", "Run folder", "Notes"]
widths = [6, 11, 26, 20, 38, 10, 7, 34, 9, 10, 9, 9, 9, 10, 10, 10, 10, 10, 11, 9, 10, 9, 8, 34, 60]
header(ws, 1, cols, widths)
ws.column_dimensions["F"].hidden = True
for i, r in enumerate(rows, 2):
    fill = FILL[r["status"]]
    key = f"{r['model']} | {r['setting']} | {r['protocol']}"
    vals = [i - 1, r["status"], r["family"], r["model"], r["setting"], key, r["seed"], r["protocol"], r["tokens"], r["params"],
            *r["bpb"], *r["ppl"], r["nll"], r["f1"], r["tps"], r["gpu"], r["hours"], r["folder"], r["note"]]
    fmts = [None, None, None, None, None, None, None, None, "0.0", "0.0", "0.000", "0.000", "0.000", "0.000",
            "#,##0.0", "#,##0.0", "#,##0.0", "#,##0.0", "0.000", "0.00", "#,##0", "0.0", "0.00", None, None]
    for j, (v, f) in enumerate(zip(vals, fmts), 1):
        put(ws, i, j, v, f, fill=fill if j == 2 else None, wrap=j in (5, 8, 25))
N = len(rows) + 1
ws.freeze_panes = "F2"
ws.auto_filter.ref = f"A1:{L(len(cols))}{N}"

# ---------------------------------------------------------------- Summary (formulas over Runs)
sm = wb.create_sheet("Summary")
groups = []
for r in rows:
    k = (r["model"], r["setting"], r["protocol"])
    if r["status"] != "Proposed" and r["protocol"] in (TRACK, QWEN, M300) and k not in groups:
        groups.append(k)
sm["A1"] = "Seed means per model and setting (formulas over the Runs sheet; they update when Runs is edited)"
sm["A1"].font = Font(name=ARIAL, bold=True, size=12)
sm["A2"] = f"Data collected {stamp}. Lower bits/byte and lower perplexity are better. Perplexity depends on the tokenizer, so compare it only inside one protocol. Gap is against the Transformer 5L mean of the same protocol."
sm["A2"].font = B
scols = ["Model", "Setting", "Protocol", "Seeds completed", "Seeds not finished", "Mean bits/byte FineWeb", "Mean bits/byte Dolma",
         "Mean bits/byte PMC", "Mean bits/byte Sangraha (Hindi)", "Gap to Transformer 5L on FineWeb", "Mean probe answer NLL",
         "Mean tokens/s", "Mean parameters (M)", "Mean perplexity FineWeb", "Mean perplexity Dolma", "Mean perplexity PMC",
         "Mean perplexity Sangraha (Hindi)", "Perplexity gap to Transformer 5L on FineWeb"]
header(sm, 4, scols, [22, 44, 40, 10, 10, 11, 11, 11, 12, 13, 11, 10, 11, 12, 12, 12, 13, 14])
rng = lambda c: f"Runs!${c}$2:${c}${N}"
ref_row = {}
for i, (model, setting, proto) in enumerate(groups, 5):
    if model == "Transformer 5L":
        ref_row[proto] = i
for i, (model, setting, proto) in enumerate(groups, 5):
    key = f'$A{i}&" | "&$B{i}&" | "&$C{i}'
    put(sm, i, 1, model, font=BB if model == "Transformer 5L" else B)
    put(sm, i, 2, setting, wrap=True)
    put(sm, i, 3, proto, wrap=True)
    put(sm, i, 4, f'=COUNTIFS({rng("F")},{key},{rng("B")},"Completed")', "0")
    put(sm, i, 5, f'=COUNTIFS({rng("F")},{key})-D{i}', "0")
    for j, c in zip((6, 7, 8, 9), "KLMN"):
        put(sm, i, j, f'=IFERROR(AVERAGEIFS({rng(c)},{rng("F")},{key},{rng(c)},">0"),"")', "0.000")
    rr = ref_row.get(proto)
    put(sm, i, 10, f'=IF(OR(F{i}="",F${rr}=""),"",F{i}/F${rr}-1)' if rr else "", "+0.0%;-0.0%;0.0%")
    put(sm, i, 11, f'=IFERROR(AVERAGEIFS({rng("S")},{rng("F")},{key},{rng("S")},">0"),"")', "0.000")
    put(sm, i, 12, f'=IFERROR(AVERAGEIFS({rng("U")},{rng("F")},{key},{rng("U")},">0"),"")', "#,##0")
    put(sm, i, 13, f'=IFERROR(AVERAGEIFS({rng("J")},{rng("F")},{key},{rng("J")},">0"),"")', "0.0")
    for j, c in zip((14, 15, 16, 17), "OPQR"):
        put(sm, i, j, f'=IFERROR(AVERAGEIFS({rng(c)},{rng("F")},{key},{rng(c)},">0"),"")', "#,##0.0")
    put(sm, i, 18, f'=IF(OR(N{i}="",N${rr}=""),"",N{i}/N${rr}-1)' if rr else "", "+0.0%;-0.0%;0.0%")
sm.freeze_panes = "C5"
end = 5 + len(groups) + 1
notes = ["Reading notes",
         "Tokens/s and wall-clock hours of the Dec 15 runs were measured with 3 to 6 jobs sharing one H200, so they are not a speed comparison.",
         "The transformer mean for Track A uses seeds 1234, 2 and 3 from runs_trackA and runs_g2.",
         "FlyFormer-S counts 49.5M stored parameters, of which the wiring masks hold 3.5M at zero (45.9M can change).",
         "FlyFormer-S dense state has no wiring mask, so all 49.5M of its parameters can change (3.3M more than the transformer).",
         "One-brain FlyMind-5 has 47.0M parameters and the no-router model 43.2M, against 47.9M for the full model.",
         "The 88M GRU is one seed and not size-matched; its Hindi bits/byte (0.999) has not been verified."]
for k, t in enumerate(notes):
    sm.cell(end + k, 1, t).font = BB if k == 0 else B

# ---------------------------------------------------------------- Downstream tasks
dt = wb.create_sheet("Downstream tasks")
dt["A1"] = "Downstream tasks (each model fine-tuned from its 300M-token checkpoint; TF-IDF is a non-neural baseline)"
dt["A1"].font = Font(name=ARIAL, bold=True, size=12)
dcols = ["Model", "Status", "Checkpoint", "Fine-tune steps", "ICD-10 micro F1 (CodiEsp, 393 codes, 250 dev cases)", "ICD-10 macro F1",
         "ICD-10 precision@5", "ICD-10 micro F1, top-50 codes", "Specialty accuracy (MTSamples, n = 79)",
         "Sentiment accuracy (SST-2, n = 872)", "Summary ROUGE-1 (n = 200)", "Summary ROUGE-2", "Summary ROUGE-L",
         "GPU ms per 512-token note (fp32)", "CPU ms per 512-token note", "Peak GPU MB", "Source"]
header(dt, 3, dcols, [26, 11, 40, 9, 16, 10, 10, 12, 13, 13, 11, 10, 10, 12, 12, 9, 26])
names = [("tfidf", "TF-IDF + linear baseline"), ("transformer", "Transformer 5L"), ("flyformer", "FlyFormer (1 brain)")]
i = 4
for k, label in names:
    t = data["tasks"].get(k)
    if not t:
        continue
    b = data["bench"].get(k) or {}
    s = t.get("setup", {})
    sm_ = t.get("summarize", {})
    vals = [label, "Completed", s.get("ckpt", "none (not a neural model)"), s.get("steps"), t["icd"]["micro_f1"], t["icd"]["macro_f1"],
            t["icd"]["p_at_5"], t["icd"]["micro_f1_top50"], t["specialty"]["accuracy"], t["sentiment"]["accuracy"],
            sm_.get("rouge1"), sm_.get("rouge2"), sm_.get("rougeL"), (b.get("cuda_float32") or {}).get("ms_per_note_512tok"),
            (b.get("cpu_float32") or {}).get("ms_per_note_512tok"), (b.get("cuda_float32") or {}).get("peak_gpu_mb"), f"tasks/{k}/metrics.json"]
    fm = [None, None, None, "#,##0", "0.000", "0.000", "0.000", "0.000", "0.000", "0.000", "0.000", "0.000", "0.000", "0.0", "0.0", "0", None]
    for j, (v, f) in enumerate(zip(vals, fm), 1):
        put(dt, i, j, v, f, fill=FILL["Completed"] if j == 2 else None, wrap=j == 3)
    i += 1
lead = (data["tasks"].get("tfidf") or {}).get("summarize", {})
put(dt, i, 1, "Lead-1 sentence baseline (summaries only)")
put(dt, i, 2, "Completed", fill=FILL["Completed"])
for j, k in zip((11, 12, 13), ("lead1_rouge1", "lead1_rouge2", "lead1_rougeL")):
    put(dt, i, j, lead.get(k), "0.000")
put(dt, i, 17, "tasks/tfidf/metrics.json")
i += 1
for label, why in (("FlyMind-5 (best variant)", "Proposed: not run yet"), ("FlyFormer-S (best variant)", "Proposed: not run yet")):
    put(dt, i, 1, label)
    put(dt, i, 2, "Proposed", fill=FILL["Proposed"])
    put(dt, i, 3, why)
    i += 1

if WITH_QIRA:
    i += 2
    dt.cell(i, 1, "QIRA-Fly: early halting of tokens on the fine-tuned FlyFormer (retention = score with halting / score without)").font = Font(name=ARIAL, bold=True, size=12)
    i += 1
    qcols = ["Halting hop", "Fraction of tokens halted", "Mode", "Selector", "ICD-10 micro F1", "ICD-10 micro F1 retention", "ICD-10 precision@5",
             "Specialty accuracy", "Specialty accuracy retention", "Source"]
    for j, n in enumerate(qcols, 1):
        c = dt.cell(i, j, n)
        c.font, c.fill, c.border = H, HF, BOX
        c.alignment = Alignment(wrap_text=True, vertical="center", horizontal="center")
    dt.row_dimensions[i].height = 44
    i += 1
for path in sorted(data["qira"]) if WITH_QIRA else []:
    if "/flyformer/" not in path:
        continue
    q = data["qira"][path]
    hop = int(re.search(r"hop(\d+)", path)[1])
    full = q.get("full") or {}
    for j, v in enumerate([hop, 0.0, "no halting", "-", full.get("icd_micro_f1"), 1.0, full.get("icd_p_at_5"), full.get("specialty_acc"), 1.0, path], 1):
        put(dt, i, j, v, [None, "0%", None, None, "0.000", "0%", "0.000", "0.000", "0%", None][j - 1])
    i += 1
    for gr in q.get("grid", []):
        vals = [hop, gr.get("halted"), gr.get("mode"), gr.get("selector"), gr.get("icd_micro_f1"), gr.get("icd_micro_f1_retention"),
                gr.get("icd_p_at_5"), gr.get("specialty_acc"), gr.get("specialty_acc_retention"), path]
        for j, v in enumerate(vals, 1):
            put(dt, i, j, v, [None, "0%", None, None, "0.000", "0%", "0.000", "0.000", "0%", None][j - 1])
        i += 1

# ---------------------------------------------------------------- Cost profile
cp = wb.create_sheet("Cost profile")
cp["A1"] = "Cost profile, batch 1, random weights (scripts/profile_cost.py on the H200 box, 2026-12-15)"
cp["A1"].font = Font(name=ARIAL, bold=True, size=12)
cp["A2"] = "GPU times were taken while other jobs used the same GPU (session A: 3 jobs, session B: 6 jobs); compare models inside one session only. Memory figures are exact."
cp["A2"].font = B
ccols = ["Session", "Model", "Parameters (M)", "Device", "Measurement", "Tokens", "Seconds", "ms per token", "Peak memory (MB)", "Memory is"]
header(cp, 4, ccols, [10, 30, 11, 16, 16, 8, 9, 10, 11, 26])
PROFILE = [  # session, model, params, device, kind, T, sec, peak MB
    ("A", "Transformer 5L", 46.2, "GPU, bf16", "train step", 512, 0.0325, 1112.2), ("A", "Transformer 5L", 46.2, "GPU, bf16", "inference", 512, 0.0083, 471.7),
    ("A", "Transformer 5L", 46.2, "GPU, bf16", "inference", 2048, 0.0089, 507.0), ("A", "Transformer 5L", 46.2, "GPU, bf16", "inference", 8192, 0.0337, 760.1),
    ("A", "FlyMind-5", 47.85, "GPU, bf16", "train step", 512, 0.2983, 3517.3), ("A", "FlyMind-5", 47.85, "GPU, bf16", "inference", 512, 0.1045, 594.5),
    ("A", "FlyMind-5", 47.85, "GPU, bf16", "inference", 2048, 0.2647, 924.3), ("A", "FlyMind-5", 47.85, "GPU, bf16", "inference", 8192, 0.8772, 2289.1),
    ("A", "FlyMind-5, no router", 43.15, "GPU, bf16", "train step", 512, 0.1566, 3118.2), ("A", "FlyMind-5, no router", 43.15, "GPU, bf16", "inference", 512, 0.0596, 550.2),
    ("A", "FlyMind-5, no router", 43.15, "GPU, bf16", "inference", 2048, 0.198, 880.3), ("A", "FlyMind-5, no router", 43.15, "GPU, bf16", "inference", 8192, 0.7329, 2246.6),
    ("A", "FlyFormer-FF", 47.25, "GPU, bf16", "train step", 512, 0.1044, 2882.0), ("A", "FlyFormer-FF", 47.25, "GPU, bf16", "inference", 512, 0.0361, 621.2),
    ("A", "FlyFormer-FF", 47.25, "GPU, bf16", "inference", 2048, 0.1042, 1039.4), ("A", "FlyFormer-FF", 47.25, "GPU, bf16", "inference", 8192, 0.5097, 2754.6),
    ("A", "Transformer 5L", 46.2, "CPU, 4 threads, fp32", "train step", 512, 0.8721, 1817.7), ("A", "Transformer 5L", 46.2, "CPU, 4 threads, fp32", "inference", 512, 0.0925, None),
    ("A", "Transformer 5L", 46.2, "CPU, 4 threads, fp32", "inference", 2048, 0.4441, None),
    ("A", "FlyMind-5, no router", 43.15, "CPU, 4 threads, fp32", "train step", 512, 1.6454, 5239.8), ("A", "FlyMind-5, no router", 43.15, "CPU, 4 threads, fp32", "inference", 512, 0.3649, None),
    ("A", "FlyMind-5, no router", 43.15, "CPU, 4 threads, fp32", "inference", 2048, 1.4833, None),
    ("A", "FlyMind-5", 47.85, "CPU, 4 threads, fp32", "train step", 512, 2.138, 7044.9), ("A", "FlyMind-5", 47.85, "CPU, 4 threads, fp32", "inference", 512, 0.4453, None),
    ("A", "FlyMind-5", 47.85, "CPU, 4 threads, fp32", "inference", 2048, 1.762, None),
    ("B", "Transformer 5L", 46.2, "GPU, bf16", "train step", 512, 0.055, 1112.2), ("B", "Transformer 5L", 46.2, "GPU, bf16", "inference", 512, 0.013, 471.7),
    ("B", "Transformer 5L", 46.2, "GPU, bf16", "inference", 2048, 0.0136, 507.0), ("B", "Transformer 5L", 46.2, "GPU, bf16", "inference", 8192, 0.0579, 760.1),
    ("B", "FlyFormer-S", 49.48, "GPU, bf16", "train step", 512, 0.1507, 1172.3), ("B", "FlyFormer-S", 49.48, "GPU, bf16", "inference", 512, 0.0399, 507.1),
    ("B", "FlyFormer-S", 49.48, "GPU, bf16", "inference", 2048, 0.0977, 544.3), ("B", "FlyFormer-S", 49.48, "GPU, bf16", "inference", 8192, 0.4436, 815.3),
    ("B", "Transformer 5L", 46.2, "CPU, 4 threads, fp32", "train step", 512, 0.903, 1841.4), ("B", "Transformer 5L", 46.2, "CPU, 4 threads, fp32", "inference", 512, 0.0927, None),
    ("B", "Transformer 5L", 46.2, "CPU, 4 threads, fp32", "inference", 2048, 0.4505, None),
    ("B", "FlyFormer-S", 49.48, "CPU, 4 threads, fp32", "train step", 512, 0.9613, 2185.2), ("B", "FlyFormer-S", 49.48, "CPU, 4 threads, fp32", "inference", 512, 0.1183, None),
    ("B", "FlyFormer-S", 49.48, "CPU, 4 threads, fp32", "inference", 2048, 0.5496, None),
]
for i, (ses, model, par, dev, kind, T, sec, mem) in enumerate(PROFILE, 5):
    put(cp, i, 1, ses); put(cp, i, 2, model); put(cp, i, 3, par, "0.0"); put(cp, i, 4, dev); put(cp, i, 5, kind)
    put(cp, i, 6, T, "#,##0"); put(cp, i, 7, sec, "0.0000"); put(cp, i, 8, f"=1000*G{i}/F{i}", "0.000"); put(cp, i, 9, mem, "#,##0")
    put(cp, i, 10, "GPU peak allocated" if dev.startswith("GPU") else ("process peak (set by the train step)" if mem else "not separable from the train step"))
cp.freeze_panes = "A5"

# ---------------------------------------------------------------- Legend
lg = wb.create_sheet("Legend")
lg.column_dimensions["A"].width = 30
lg.column_dimensions["B"].width = 120
items = [("FlyMind run tracker", ""), ("Data collected", stamp + " from /workspace/Flymind on the H200 training box, plus results/10m-benchmark/v0.1.0/summary.csv in the repository."),
         ("How to update", "Run collect_all.py on the box, then scripts/build_run_tracker.py. Hand edits to the Runs sheet flow into Summary through its formulas."),
         ("", ""), ("Status", ""),
         ("Completed", "Training and evaluation finished; results are filled in."),
         ("Running", "Training now; the Notes column gives the step reached when the data was collected."),
         ("Queued", "Part of a script that is already running on the box; starts automatically."),
         ("Proposed", "Suggested next run. Not approved and not scheduled."),
         ("Failed", "Stopped before the end of training; no results are reported for it."),
         ("", ""), ("Columns", ""),
         ("Bits/byte", "Held-out cross-entropy in bits per UTF-8 byte. Lower is better. Comparable across tokenizers."),
         ("Perplexity", "Held-out token perplexity. Depends on the tokenizer, so compare only inside one protocol."),
         ("Datasets", "FineWeb-Edu (English web), Dolma (broad English), PMC Open Access (biomedical), Sangraha Verified (Hindi)."),
         ("Hindi-QA probe", "Fixed teachability probe: 150 training steps on chaii Hindi QA pairs, tested on 300 XQuAD-hi questions; answer NLL (lower is better) and F1."),
         ("Tokens/s, hours", "Training throughput and wall-clock time including probes and evaluation. The Dec 15 runs shared one GPU between 3 to 6 jobs."),
         ("Seed", "Random seed of the run. Summary averages the completed seeds of each model and setting."),
         ("", ""), ("Protocols", ""),
         ("Track A", TRACK + ". Batch 4 x 512 tokens, 4,882 steps, lr 1e-3."),
         ("Qwen 10M", QWEN + "."), ("300M", M300 + "."), ("v0.1.0", V010 + ". Bits/byte was not recorded."),
         ("", ""), ("Colours", "Green = completed, yellow = running, red = failed, blue = queued, grey = proposed.")]
for i, (a, b) in enumerate(items, 1):
    ca, cb = lg.cell(i, 1, a), lg.cell(i, 2, b)
    ca.font = Font(name=ARIAL, bold=True, size=14 if i == 1 else 10)
    cb.font = B
    cb.alignment = WRAP
for i, s in ((6, "Completed"), (7, "Running"), (8, "Queued"), (9, "Proposed"), (10, "Failed")):
    lg.cell(i, 1).fill = PatternFill("solid", fgColor=FILL[s])

os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
wb.save(dst)
print(f"{dst}: {len(rows)} runs ({', '.join(f'{sum(r['status'] == s for r in rows)} {s.lower()}' for s in order)}), {len(groups)} summary groups")
