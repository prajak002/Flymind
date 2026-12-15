#!/usr/bin/env python3
"""
make_workbook.py - one Excel workbook with every FlyMind / FlyFormer result, built from the run directories.

  python src/make_workbook.py --out reports/FlyMind_FlyFormer_Results.xlsx

Measured values are blue; every derived number (gaps, retention, memory) is a live Excel formula in black.
Missing results are written as "pending" so the workbook can be rebuilt at any time.
"""
import argparse
import csv
import glob
import json
import os
import re

import numpy as np
from openpyxl import Workbook
from openpyxl.chart import BarChart, LineChart, Reference
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FONT = "Arial"
BLUE, BLACK, GREEN = "0000FF", "000000", "008000"
HEAD_FILL = PatternFill("solid", fgColor="1F3864")
SUB_FILL = PatternFill("solid", fgColor="D9E1F2")
KEY_FILL = PatternFill("solid", fgColor="FFF2CC")
THIN = Side(style="thin", color="BFBFBF")
BOX = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)


def load(path, default=None):
    try:
        return json.load(open(path))
    except Exception:
        return default


def heldout_curve(log):
    """step -> {corpus: ppl} from a training log (the eval printed after each 'step N/' line)."""
    out, step = {}, None
    if not os.path.exists(log):
        return out
    for line in open(log, errors="ignore"):
        m = re.search(r"step (\d+)/\d+", line)
        if m:
            step = int(m.group(1))
        if "held-out perplexity:" in line and step is not None:
            out[step] = {k: float(v) for k, v in re.findall(r"(\w+) ([\d.]+)", line.split("held-out perplexity:")[1])}
    return out


class Sheet:
    def __init__(self, wb, title, first=False):
        self.ws = wb.active if first else wb.create_sheet(title)
        self.ws.title = title
        self.ws.sheet_view.showGridLines = False
        self.r = 1

    def title(self, text, sub=None):
        c = self.ws.cell(self.r, 1, text)
        c.font = Font(name=FONT, size=14, bold=True, color="1F3864")
        self.r += 1
        if sub:
            c = self.ws.cell(self.r, 1, sub)
            c.font = Font(name=FONT, size=9, italic=True, color="595959")
            self.r += 1
        self.r += 1

    def header(self, cols, row=None):
        r = row or self.r
        for j, h in enumerate(cols, 1):
            c = self.ws.cell(r, j, h)
            c.font = Font(name=FONT, size=10, bold=True, color="FFFFFF")
            c.fill = HEAD_FILL
            c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            c.border = BOX
        self.ws.row_dimensions[r].height = 30
        self.r = r + 1
        return r

    def row(self, vals, fmts=None, kinds=None):
        """kinds: 'in' (measured, blue), 'f' (formula, black), 'link' (other sheet, green), 't' (text)."""
        r = self.r
        for j, v in enumerate(vals, 1):
            c = self.ws.cell(r, j, "pending" if v is None else v)
            k = (kinds or [])[j - 1] if kinds and j - 1 < len(kinds) else ("f" if isinstance(v, str) and v.startswith("=") else
                                                                          ("in" if isinstance(v, (int, float)) else "t"))
            color = {"in": BLUE, "f": BLACK, "link": GREEN, "t": BLACK}[k]
            c.font = Font(name=FONT, size=10, color="808080" if v is None else color, italic=v is None)
            c.border = BOX
            if fmts and j - 1 < len(fmts) and fmts[j - 1]:
                c.number_format = fmts[j - 1]
        self.r += 1
        return r

    def note(self, text):
        c = self.ws.cell(self.r, 1, text)
        c.font = Font(name=FONT, size=9, italic=True, color="595959")
        self.r += 1

    def widths(self, ws_):
        for j, w in enumerate(ws_, 1):
            self.ws.column_dimensions[get_column_letter(j)].width = w

    def skip(self, n=1):
        self.r += n


def style_chart(ch, title, xt, yt):
    ch.title, ch.x_axis.title, ch.y_axis.title = title, xt, yt
    ch.roundedCorners = False
    ch.legend.overlay = False
    ch.x_axis.delete = False
    ch.y_axis.delete = False
    ch.height, ch.width = 9, 18


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "reports", "FlyMind_FlyFormer_Results.xlsx"))
    ap.add_argument("--bench", default=os.path.join(ROOT, "runs_bench"))
    ap.add_argument("--runs300", default=os.path.join(ROOT, "runs_300m"))
    ap.add_argument("--tasks", default=os.path.join(ROOT, "tasks"))
    ap.add_argument("--data-dir", default=os.path.join(ROOT, "data", "male_cns"))
    a = ap.parse_args()
    wb = Workbook()

    # ------------------------------------------------------------------ README
    s = Sheet(wb, "README", first=True)
    s.title("FlyMind × FlyFormer: results workbook",
            "Connectome-constrained language models on the male Drosophila CNS (MaleCNS v1.0) for clinical NLP")
    for line in [
        "What is inside",
        "  Summary: headline numbers, each linked to the sheet that measured it",
        "  Bench_10M: v0.1.0 published runs + the new FlyFormer runs, same 10M-token protocol",
        "  Curves_10M: held-out FineWeb perplexity during training, every 250 steps",
        "  Pretrain_300M: the clinical backbones (FlyFormer-1 and transformer-5L, 300M tokens, medical-heavy mix)",
        "  Clinical_Tasks: ICD-10 coding, specialty triage, sentiment, summarization vs a TF-IDF reference",
        "  QIRA_Fly: 'Frozen but Not Forgotten' token halting inside FlyFormer: quality retention, transport error, speed",
        "  Inference_Cost: parameters, memory and latency per note",
        "  Architecture: how FlyFormer fuses the six FlyMind neuron architectures",
        "  Population_Graph: the coarse-grained connectome FlyFormer runs on (populations and projections)",
        "  Data_Licenses, Commands: provenance and exact reproduction commands",
        "",
        "Colour code: blue = measured value from a run file · black = Excel formula · green = link to another sheet · "
        "grey italic 'pending' = run not finished when the workbook was built",
        "Disclaimer: research prototype, not a medical device. ICD suggestions must be reviewed by a certified coder.",
    ]:
        c = s.ws.cell(s.r, 1, line)
        c.font = Font(name=FONT, size=10, bold=line == "What is inside")
        s.r += 1
    s.widths([120])

    # ------------------------------------------------------------------ Bench_10M
    b = Sheet(wb, "Bench_10M")
    b.title("10M-token benchmark (identical protocol for every run)",
            "FineWeb-Edu / PMC / Dolma / Sangraha held-out perplexity after 9,998,336 tokens, one seed per run. "
            "v0.1.0 rows from results/10m-benchmark/v0.1.0/summary.csv; v0.2 rows measured on 1x H200 NVL.")
    cols = ["Run", "Release", "Model", "Params (M)", "FineWeb ppl", "PMC ppl", "Dolma ppl", "Sangraha ppl",
            "Probe NLL @10M", "Train tok/s", "FineWeb vs transformer-5L (same release)", "Bits per token (FineWeb)"]
    hr = b.header(cols)
    rows = []
    pub = os.path.join(ROOT, "results", "10m-benchmark", "v0.1.0", "summary.csv")
    if os.path.exists(pub):
        for r in csv.DictReader(open(pub)):
            rows.append([r["run"], "v0.1.0", r["model"], float(r["params_M"]), float(r["ppl_fineweb"]), float(r["ppl_pmc"]),
                         float(r["ppl_dolma"]), float(r["ppl_sangraha"]), float(r["probe_nll_10M"]), float(r["tokens_per_s"])])
    desc = {"s-flyformer-1": "FlyFormer, 1 brain (64 populations, 9 hops)", "s-flyformer-2": "FlyFormer, 2 connected brains",
            "s-flyformer-1-shuffled": "FlyFormer, 1 brain, SHUFFLED wiring (topology control)",
            "s-transformer-5L": "Transformer, 5 layers (control, rerun on H200)"}
    for run in ("s-flyformer-1", "s-flyformer-2", "s-flyformer-1-shuffled", "s-transformer-5L"):
        ev = load(os.path.join(a.bench, run, "eval.json"), {})
        tsj = load(os.path.join(a.bench, run, "pretrain", "train_stats.json"), {})
        pc = load(os.path.join(a.bench, run, "probe", "curve.json"), None)
        nll = None
        if isinstance(pc, list) and pc:
            nll = pc[-1].get("answer_nll")
        elif isinstance(pc, dict):
            nll = (pc.get("10M") or {}).get("answer_nll")
        p = ev.get("perplexity", {})
        rows.append([run, "v0.2 (this work)", desc[run], tsj.get("params", 0) / 1e6 if tsj else None, p.get("fineweb"),
                     p.get("pmc"), p.get("dolma"), p.get("sangraha"), nll, tsj.get("tokens_per_s") if tsj else None])
    first = b.r
    ref = {}
    for r in rows:
        rr = b.r
        ref[(r[0], r[1])] = rr
        b.row(r + [None, None], fmts=[None, None, None, "0.0", "#,##0.0", "#,##0.0", "#,##0.0", "0.00", "0.000", "#,##0", "+0.0%;-0.0%;0.0%", "0.00"])
    last = b.r - 1
    for rr in range(first, last + 1):
        rel = b.ws.cell(rr, 2).value
        tr = ref.get(("s-transformer-5L", rel))
        c = b.ws.cell(rr, 11)
        c.value = f'=IF(ISNUMBER(E{rr}),E{rr}/E{tr}-1,"pending")' if tr else "n/a"
        c.font = Font(name=FONT, size=10)
        c = b.ws.cell(rr, 12)
        c.value = f'=IF(ISNUMBER(E{rr}),LOG(E{rr},2),"pending")'
        c.font = Font(name=FONT, size=10)
    b.skip()
    b.note("FineWeb vs transformer-5L: perplexity ratio minus 1 against the transformer of the SAME release (negative = better than the transformer).")
    b.note("Bits per token = log2(perplexity). Perplexity is tokenizer-dependent (Qwen2.5, 151,665 tokens).")
    b.widths([24, 16, 50, 11, 12, 11, 11, 12, 13, 12, 22, 14])
    bench_ref = ref

    # ------------------------------------------------------------------ Curves_10M
    cv = Sheet(wb, "Curves_10M")
    cv.title("Held-out FineWeb-Edu perplexity during 10M-token training", "Quick evaluation every 250 steps (a quarter of the held-out docs).")
    runs = ["s-transformer-5L", "s-flyformer-1", "s-flyformer-2", "s-flyformer-1-shuffled"]
    curves = {r: heldout_curve(os.path.join(a.bench, f"{r}.log")) for r in runs}
    steps = sorted({s_ for c in curves.values() for s_ in c})
    h = cv.header(["Step", "Tokens (M)"] + runs + ["FlyFormer-1 vs transformer", "Real vs shuffled wiring"])
    f0 = cv.r
    for st in steps:
        rr = cv.r
        cv.row([st, f"=A{rr}*4*512/1e6"] + [curves[r].get(st, {}).get("fineweb") for r in runs] +
               [f'=IF(AND(ISNUMBER(D{rr}),ISNUMBER(C{rr})),D{rr}/C{rr}-1,"")', f'=IF(AND(ISNUMBER(D{rr}),ISNUMBER(F{rr})),D{rr}/F{rr}-1,"")'],
               fmts=["#,##0", "0.00"] + ["#,##0"] * 4 + ["+0.0%;-0.0%", "+0.0%;-0.0%"])
    if steps:
        ch = LineChart()
        style_chart(ch, "Held-out FineWeb perplexity (log scale)", "training step", "perplexity")
        ch.y_axis.scaling.logBase = 10
        ch.add_data(Reference(cv.ws, min_col=3, max_col=6, min_row=h, max_row=cv.r - 1), titles_from_data=True)
        ch.set_categories(Reference(cv.ws, min_col=1, min_row=f0, max_row=cv.r - 1))
        cv.ws.add_chart(ch, "J4")
    cv.widths([9, 11, 16, 15, 15, 20, 18, 18])

    # ------------------------------------------------------------------ Pretrain_300M
    pt = Sheet(wb, "Pretrain_300M")
    pt.title("Clinical backbones: 300M-token pretraining",
             "Mix PMC 45% / FineWeb-Edu 35% / Dolma 12% / Sangraha 8%, batch 16 x 512, bf16 autocast, lr 1e-3 cosine. Same data and schedule for both models.")
    pt.header(["Run", "Params (M)", "FineWeb ppl", "PMC ppl", "Dolma ppl", "Sangraha ppl", "Train tok/s", "GPU hours", "FineWeb vs transformer"])
    r300 = {}
    for run in ("s-transformer-5L", "s-flyformer-1"):
        ev = load(os.path.join(a.runs300, run, "eval.json"), {})
        tsj = load(os.path.join(a.runs300, run, "pretrain", "train_stats.json"), {})
        p = ev.get("perplexity", {})
        rr = pt.r
        r300[run] = rr
        pt.row([run, tsj.get("params", 0) / 1e6 if tsj else None, p.get("fineweb"), p.get("pmc"), p.get("dolma"), p.get("sangraha"),
                tsj.get("tokens_per_s") if tsj else None, tsj.get("seconds", 0) / 3600 if tsj else None, None],
               fmts=[None, "0.0", "#,##0.0", "#,##0.0", "#,##0.0", "0.00", "#,##0", "0.00", "+0.0%;-0.0%"])
    rt = r300["s-transformer-5L"]
    for run, rr in r300.items():
        c = pt.ws.cell(rr, 9, f'=IF(ISNUMBER(C{rr}),C{rr}/C{rt}-1,"pending")'); c.font = Font(name=FONT, size=10)
    pt.skip()
    c3 = {r: heldout_curve(os.path.join(a.runs300, f"{r}.log")) for r in ("s-transformer-5L", "s-flyformer-1")}
    st3 = sorted({s_ for c in c3.values() for s_ in c})
    h = pt.header(["Step", "Tokens (M)", "transformer-5L FineWeb", "FlyFormer-1 FineWeb", "transformer-5L PMC", "FlyFormer-1 PMC"])
    f0 = pt.r
    for st in st3:
        rr = pt.r
        pt.row([st, f"=A{rr}*16*512/1e6", c3["s-transformer-5L"].get(st, {}).get("fineweb"), c3["s-flyformer-1"].get(st, {}).get("fineweb"),
                c3["s-transformer-5L"].get(st, {}).get("pmc"), c3["s-flyformer-1"].get(st, {}).get("pmc")],
               fmts=["#,##0", "#,##0.0", "#,##0.0", "#,##0.0", "#,##0.0", "#,##0.0"])
    if st3:
        ch = LineChart()
        style_chart(ch, "300M pretraining: held-out FineWeb perplexity", "training step", "perplexity")
        ch.add_data(Reference(pt.ws, min_col=3, max_col=4, min_row=h, max_row=pt.r - 1), titles_from_data=True)
        ch.set_categories(Reference(pt.ws, min_col=1, min_row=f0, max_row=pt.r - 1))
        pt.ws.add_chart(ch, "K4")
    pt.widths([20, 11, 18, 18, 18, 18, 12, 11, 20])

    # ------------------------------------------------------------------ Clinical_Tasks
    ct = Sheet(wb, "Clinical_Tasks")
    ct.title("Clinical NLP tasks on one shared backbone",
             "ICD-10-CM category coding on CodiEsp-en dev (250 real cases); specialty triage on MTSamples test; SST-2 validation; "
             "summaries on 200 MTSamples test notes (ROUGE F1, no stemming).")
    metrics = [("ICD micro-F1", "icd", "micro_f1"), ("ICD macro-F1", "icd", "macro_f1"), ("ICD micro-F1, top-50 categories", "icd", "micro_f1_top50"),
               ("ICD precision@5", "icd", "p_at_5"), ("Specialty accuracy", "specialty", "accuracy"), ("Specialty macro-F1", "specialty", "macro_f1"),
               ("Sentiment accuracy", "sentiment", "accuracy"), ("Summary ROUGE-1", "summarize", "rouge1"), ("Summary ROUGE-2", "summarize", "rouge2"),
               ("Summary ROUGE-L", "summarize", "rougeL"), ("First-sentence baseline ROUGE-L", "summarize", "lead1_rougeL")]
    models = [("FlyFormer-1 (300M tokens)", "flyformer"), ("Transformer-5L (300M tokens)", "transformer"), ("TF-IDF + logistic regression", "tfidf")]
    tm = {k: load(os.path.join(a.tasks, k, "metrics.json"), {}) for _, k in models}
    ct.header(["Metric"] + [m for m, _ in models] + ["FlyFormer − Transformer", "FlyFormer − TF-IDF"])
    task_rows = {}
    for lab, t, k in metrics:
        rr = ct.r
        task_rows[lab] = rr
        vals = [(tm[key].get(t) or {}).get(k) for _, key in models]
        ct.row([lab] + vals + [f'=IF(AND(ISNUMBER(B{rr}),ISNUMBER(C{rr})),B{rr}-C{rr},"pending")',
                               f'=IF(AND(ISNUMBER(B{rr}),ISNUMBER(D{rr})),B{rr}-D{rr},"pending")'],
               fmts=[None, "0.000", "0.000", "0.000", "+0.000;-0.000", "+0.000;-0.000"])
    ct.skip()
    ct.note("Labels: ICD = 393 ICD-10-CM categories seen in >= 3 of the 500 training cases; threshold tuned on dev (reported optimistic by that tuning).")
    ct.note("TF-IDF reference is a strong classical baseline on small data; summarization has no TF-IDF model (generation).")
    samples = (tm["flyformer"].get("summarize") or {}).get("samples") or []
    if samples:
        ct.skip()
        ct.header(["Note (first 400 characters)", "Reference summary", "FlyFormer summary"])
        for smp in samples:
            rr = ct.row([smp["note"], smp["reference"], smp["generated"]], kinds=["t", "t", "t"])
            for j in (1, 2, 3):
                ct.ws.cell(rr, j).alignment = Alignment(wrap_text=True, vertical="top")
    ct.widths([60, 26, 26, 26, 22, 20])

    # ------------------------------------------------------------------ QIRA_Fly
    q = Sheet(wb, "QIRA_Fly")
    q.title("QIRA-Fly: 'Frozen but Not Forgotten' token halting inside FlyFormer",
            "Tokens run hops 1..d, a fraction halts and is carried to every later hop by one closed-form ridge map per hop and population "
            "(W = (G + lam I)^-1 (C + lam W0)). Retention = metric under halting / metric of the full model.")
    qr = None
    for f in sorted(glob.glob(os.path.join(a.tasks, "flyformer", "qira_hop*.json"))):
        qr = load(f)
    if qr:
        info = qr["fit"]
        q.header(["Fit setting", "Value"])
        for k_, v_ in [("halting hop d", info["hop"]), ("ridge lambda (relative)", info["lambda"]), ("calibration tokens", info["tokens"]),
                       ("fit time (s)", info["fit_seconds"]), ("Spearman with low harm, learned selector", info["spearman_low_harm_learned"]),
                       ("Spearman with low harm, fixed purity score", info["spearman_low_harm_fixed"])]:
            q.row([k_, v_], fmts=[None, "0.000"])
        q.skip()
        fr = q.r
        q.header(["Full model", "ICD micro-F1", "ICD P@5", "Specialty accuracy"])
        full_r = q.row(["no halting", qr["full"]["icd_micro_f1"], qr["full"]["icd_p_at_5"], qr["full"]["specialty_acc"]], fmts=[None, "0.000", "0.000", "0.000"])
        q.skip()
        gh = q.header(["Halted fraction", "Mode", "Selector", "ICD micro-F1", "ICD P@5", "Specialty accuracy",
                       "ICD retention", "Specialty retention", "Hops computed (share of full)"])
        L = 9
        q.ws.cell(fr, 6, "hops L"); q.ws.cell(fr, 7, L).font = Font(name=FONT, color=BLUE)
        q.ws.cell(fr, 8, "hop d"); q.ws.cell(fr, 9, info["hop"]).font = Font(name=FONT, color=BLUE)
        g0 = q.r
        for g in qr["grid"]:
            rr = q.r
            q.row([g["halted"], g["mode"], g["selector"], g["icd_micro_f1"], g["icd_p_at_5"], g["specialty_acc"],
                   f"=D{rr}/$B${full_r}", f"=F{rr}/$D${full_r}", f"=1-A{rr}*($G${fr}-$I${fr})/$G${fr}"],
                  fmts=["0%", None, None, "0.000", "0.000", "0.000", "0.0%", "0.0%", "0%"])
        g1 = q.r - 1
        q.skip()
        th = q.header(["Later hop", "stale K/V input", "re-project", "closed-form transport"])
        t0_ = q.r
        te = qr["transport_error"]
        for i in range(len(te["transport"])):
            q.row([f"hop {info['hop'] + 2 + i}", te["stale"][i], te["reproject"][i], te["transport"][i]], fmts=[None, "0.000", "0.000", "0.000"])
        ch = LineChart()
        style_chart(ch, "Relative state error of halted tokens", "hop", "||h_hat - h|| / ||h||")
        ch.add_data(Reference(q.ws, min_col=2, max_col=4, min_row=th, max_row=q.r - 1), titles_from_data=True)
        ch.set_categories(Reference(q.ws, min_col=1, min_row=t0_, max_row=q.r - 1))
        q.ws.add_chart(ch, "L4")
        q.skip()
        q.header(["Learned selector cue (QIRA-L)", "Weight (standardised)"])
        for k_, v_ in info["learned_weights"].items():
            q.row([k_, v_], fmts=[None, "+0.000;-0.000"])
        q.skip()
        sh = q.header(["Prefill speed (2,048-token chart)", "Full (ms)", "QIRA-Fly (ms)", "Speed-up"])
        for k_, v_ in qr["speed"].items():
            rr = q.r
            q.row([f"{float(k_[1:]):.0%} halted", v_["full"], v_["qira"], f"=B{rr}/C{rr}"], fmts=[None, "0.0", "0.0", "0.00\"x\""])
    else:
        q.note("pending: run `python src/flyqira.py fit/eval --tasks tasks/flyformer`")
    q.widths([34, 14, 12, 13, 11, 14, 13, 15, 16])

    # ------------------------------------------------------------------ Inference_Cost
    ic = Sheet(wb, "Inference_Cost")
    ic.title("Inference cost per clinical note", "Latency of one ICD request (512-token note, batch 1). Memory = weights only.")
    ic.header(["Model", "Params (M)", "Params without vocabulary (M)", "Weights fp32 (MB)", "Weights bf16 (MB)",
               "GPU fp32 ms/note", "GPU bf16 ms/note", "CPU fp32 ms/note"])
    for lab, key in models[:2]:
        bj = load(os.path.join(a.tasks, key, "bench.json"), {})
        rr = ic.r
        ic.row([lab, bj.get("params_total", 0) / 1e6 if bj else None, bj.get("params_without_embedding", 0) / 1e6 if bj else None,
                f'=IF(ISNUMBER(B{rr}),B{rr}*1e6*4/2^20,"pending")', f'=IF(ISNUMBER(B{rr}),B{rr}*1e6*2/2^20,"pending")',
                (bj.get("cuda_float32") or {}).get("ms_per_note_512tok"), (bj.get("cuda_bfloat16") or {}).get("ms_per_note_512tok"),
                (bj.get("cpu_float32") or {}).get("ms_per_note_512tok")],
               fmts=[None, "0.0", "0.0", "#,##0", "#,##0", "0.0", "0.0", "0.0"])
    ic.skip()
    ic.note("About 78% of the parameters are the 151,665-token vocabulary; a 32k tokenizer would cut weights to ~45 MB in bf16.")
    ic.widths([30, 11, 16, 14, 14, 14, 14, 14])

    # ------------------------------------------------------------------ Architecture
    ar = Sheet(wb, "Architecture")
    ar.title("FlyFormer: the brain IS the residual stream", "How the six FlyMind neuron architectures are fused into one GPU-dense block (one block = one synaptic hop).")
    ar.header(["FlyMind architecture (v0.1.0)", "Original mechanism", "Its role inside a FlyFormer block", "Why it changed"])
    for r_ in [
        ("1 state (GNCA)", "recurrent rate neuron, selective retention gamma", "membrane integration: leaky causal kernel over the last 3 tokens + neuromodulatory gain from DA/SER/OCT populations",
         "recurrence was sequential (7-24x cost); the kernel is parallel"),
        ("2 attn (recurrent)", "softmax over presynaptic partners, with state", "temporal attention: causal attention over tokens inside every population",
         "token memory now comes from attention, parallel over tokens"),
        ("3 spiking (LIF)", "0/1 spikes, surrogate gradients", "spike-sparse population MLP: ReLU^2 (or exact 0/1 with straight-through)",
         "sparse activations without per-token micro-steps"),
        ("4 ff", "3 fixed-weight hops through 6.24M synapses", "population MLP (per-population weights, block-diagonal)",
         "vector-valued populations instead of scalar neurons; dense batched matmuls"),
        ("5 moe", "expert fly brains, top-2 routing", "K connected brains with commissural links between homologous populations; router picks which brains hear each token",
         "brains share one graph; communication along real-like homologous links"),
        ("6 attnff", "softmax over each neuron's presynaptic partners", "SYNAPTIC ATTENTION: each population attends over its real presynaptic populations; "
         "Dale-signed values, learned strength in [0.1, 5], anatomy prior + dopamine gain", "the only cross-population operation (bypass test = exact 0)"),
    ]:
        rr = ar.row(list(r_), kinds=["t"] * 4)
        for j in range(1, 5):
            ar.ws.cell(rr, j).alignment = Alignment(wrap_text=True, vertical="top")
        ar.ws.row_dimensions[rr].height = 45
    ar.skip()
    ar.header(["Hyper-parameter (s-flyformer-1)", "Value"])
    for k_, v_ in [("populations per brain", 64), ("sensory / descending / modulatory / intrinsic", "10 / 8 / 2 / 44"), ("state per population", 48),
                   ("blocks (synaptic hops)", 9), ("synaptic heads", 4), ("strongest presynaptic populations kept", 8),
                   ("population MLP expansion", 4), ("membrane kernel (tokens)", 3), ("stream width d_emb", 512),
                   ("total parameters", 99836630), ("verified", "all params get gradient · bypass test 0 · no causal or cross-document leak")]:
        ar.row([k_, v_], fmts=[None, "#,##0"])
    ar.widths([30, 40, 70, 45])

    # ------------------------------------------------------------------ Population_Graph
    pg = Sheet(wb, "Population_Graph")
    pg.title("Coarse-grained male CNS used by FlyFormer",
             "166,700 neurons -> 64 role-pure populations (spectral embedding + weighted k-means over cell types). Projections = the 8 strongest inputs of every population "
             "+ the 2 strongest targets of every population.")
    fs = sorted(glob.glob(os.path.join(a.data_dir, "popgraph_P64_*_real.npz")))
    if fs:
        z = np.load(fs[0], allow_pickle=True)
        roles, mask, prior, dale, pop = z["roles"], z["mask"], z["prior"], z["dale"], z["pop"]
        pg.header(["Population", "Role", "Neurons", "Presynaptic populations", "Postsynaptic populations"])
        p0 = pg.r
        for i in range(len(roles)):
            pg.row([i, str(roles[i]), int((pop == i).sum()), int(mask[i].sum() - 1), int(mask[:, i].sum() - 1)], kinds=["in", "t", "in", "in", "in"])
        p1 = pg.r - 1
        rr = pg.row(["Total", "", f"=SUM(C{p0}:C{p1})", f"=SUM(D{p0}:D{p1})", f"=SUM(E{p0}:E{p1})"], fmts=[None, None, "#,##0", "#,##0", "#,##0"])
        for j in range(1, 6):
            pg.ws.cell(rr, j).font = Font(name=FONT, size=10, bold=True)
        pg.skip()
        pg.header(["Target population", "Source population", "Share of target's synaptic input", "Dale balance (+1 excit., -1 inhib.)"])
        for i in range(len(roles)):
            for j in range(len(roles)):
                if mask[i, j] and i != j:
                    pg.row([i, j, float(np.exp(prior[i, j])), float(dale[i, j])], fmts=[None, None, "0.0%", "+0.00;-0.00"])
    pg.widths([18, 18, 26, 30, 24])

    # ------------------------------------------------------------------ Data_Licenses
    dl = Sheet(wb, "Data_Licenses")
    dl.title("Data and licences")
    dl.header(["Use", "Dataset", "Licence", "Source"])
    for r_ in [("connectome", "MaleCNS v1.0 (Berg et al. 2026)", "CC-BY 4.0", "male-cns.janelia.org"),
               ("pretraining", "FineWeb-Edu", "ODC-By", "huggingface.co/datasets/HuggingFaceFW/fineweb-edu"),
               ("pretraining", "PMC Open Access (common-pile/pubmed)", "per-article open licences", "huggingface.co/datasets/common-pile/pubmed"),
               ("pretraining", "Dolma 3 mix", "ODC-By", "huggingface.co/datasets/allenai/dolma3_mix-6T"),
               ("pretraining", "Sangraha verified Hindi", "CC-BY 4.0", "huggingface.co/datasets/ai4bharat/sangraha"),
               ("ICD coding", "CodiEsp (CLEF eHealth 2020), English MT", "CC-BY 4.0", "huggingface.co/datasets/Biomedical-TeMU/CodiEsp_corpus"),
               ("specialty + summaries", "MTSamples", "Apache-2.0 (HF mirror)", "huggingface.co/datasets/harishnair04/mtsamples"),
               ("sentiment", "SST-2", "research use", "huggingface.co/datasets/stanfordnlp/sst2"),
               ("code names", "CMS ICD-10-CM order file, April 2024", "US public domain", "huggingface.co/datasets/TachyHealth/International_Classification_Diseases_Clinical_Modification_icd10cm_order_April_2024"),
               ("not used", "MIMIC-IV-Note", "PhysioNet credentialed DUA", "code refuses it without --mimic-dua-ack")]:
        dl.row(list(r_), kinds=["t"] * 4)
    dl.widths([20, 42, 28, 90])

    # ------------------------------------------------------------------ Commands
    cm = Sheet(wb, "Commands")
    cm.title("Exact reproduction commands")
    cm.header(["Step", "Command"])
    for r_ in [("connectome", "python src/prepare_male_flybrain.py data/male_cns"),
               ("10M benchmark", "bash scripts/run_flyformer_10m.sh"),
               ("300M backbones", "bash scripts/run_300m_clinical.sh"),
               ("clinical tasks", "python src/flytasks.py train --ckpt runs_300m/s-flyformer-1/pretrain/final.pt --out tasks/flyformer"),
               ("clinical tasks (control)", "python src/flytasks.py train --ckpt runs_300m/s-transformer-5L/pretrain/final.pt --out tasks/transformer"),
               ("TF-IDF reference", "python src/flytasks.py baseline --out tasks/tfidf"),
               ("inference cost", "python src/flytasks.py bench --out tasks/flyformer"),
               ("QIRA-Fly", "python src/flyqira.py fit --tasks tasks/flyformer --hop 4 && python src/flyqira.py eval --tasks tasks/flyformer --hop 4"),
               ("app", "streamlit run app/flymind_app.py --server.port 8501"),
               ("this workbook", "python src/make_workbook.py")]:
        cm.row(list(r_), kinds=["t", "t"])
    cm.widths([24, 130])

    # ------------------------------------------------------------------ Summary (second sheet, links only)
    sm = wb.create_sheet("Summary", 1)
    s2 = Sheet.__new__(Sheet); s2.ws, s2.r = sm, 1; sm.sheet_view.showGridLines = False
    s2.title("Headline results", "Every number below is a live link to the sheet that measured it.")
    s2.header(["Question", "Answer", "Unit", "Source"])
    br = bench_ref
    rows_s = [
        ("10M: FlyFormer-1 FineWeb perplexity", f"=Bench_10M!E{br.get(('s-flyformer-1', 'v0.2 (this work)'), 1)}", "#,##0.0", "Bench_10M"),
        ("10M: transformer-5L FineWeb perplexity (same H200 run)", f"=Bench_10M!E{br.get(('s-transformer-5L', 'v0.2 (this work)'), 1)}", "#,##0.0", "Bench_10M"),
        ("10M: FlyFormer-1 vs transformer-5L", f"=Bench_10M!K{br.get(('s-flyformer-1', 'v0.2 (this work)'), 1)}", "+0.0%;-0.0%", "Bench_10M"),
        ("10M: best v0.1.0 fly model (attnff) vs its transformer", f"=Bench_10M!K{br.get(('s-attnff-1', 'v0.1.0'), 1)}", "+0.0%;-0.0%", "Bench_10M"),
        ("10M: real vs shuffled wiring (FlyFormer-1, FineWeb)",
         f"=IFERROR(Bench_10M!E{br.get(('s-flyformer-1', 'v0.2 (this work)'), 1)}/Bench_10M!E{br.get(('s-flyformer-1-shuffled', 'v0.2 (this work)'), 1)}-1,\"pending\")", "+0.0%;-0.0%", "Bench_10M"),
        ("10M: FlyFormer-1 training speed vs attnff v0.1.0",
         f"=IFERROR(Bench_10M!J{br.get(('s-flyformer-1', 'v0.2 (this work)'), 1)}/Bench_10M!J{br.get(('s-attnff-1', 'v0.1.0'), 1)},\"pending\")", "0\"x\"", "Bench_10M"),
        ("300M: FlyFormer-1 vs transformer-5L, FineWeb", f"=Pretrain_300M!I{r300['s-flyformer-1']}", "+0.0%;-0.0%", "Pretrain_300M"),
        ("ICD micro-F1: FlyFormer-1", f"=Clinical_Tasks!B{task_rows['ICD micro-F1']}", "0.000", "Clinical_Tasks"),
        ("ICD micro-F1: FlyFormer − transformer", f"=Clinical_Tasks!E{task_rows['ICD micro-F1']}", "+0.000;-0.000", "Clinical_Tasks"),
        ("ICD micro-F1: FlyFormer − TF-IDF", f"=Clinical_Tasks!F{task_rows['ICD micro-F1']}", "+0.000;-0.000", "Clinical_Tasks"),
        ("Specialty accuracy: FlyFormer-1", f"=Clinical_Tasks!B{task_rows['Specialty accuracy']}", "0.0%", "Clinical_Tasks"),
        ("Sentiment accuracy: FlyFormer-1", f"=Clinical_Tasks!B{task_rows['Sentiment accuracy']}", "0.0%", "Clinical_Tasks"),
        ("Summary ROUGE-L: FlyFormer-1", f"=Clinical_Tasks!B{task_rows['Summary ROUGE-L']}", "0.000", "Clinical_Tasks"),
        ("Weights in memory, bf16 (MB)", "=Inference_Cost!E5", "#,##0", "Inference_Cost"),
    ]
    for qtxt, f, fmt, src in rows_s:
        rr = s2.row([qtxt, f, "", src], fmts=[None, fmt, None, None], kinds=["t", "link", "t", "t"])
        sm.cell(rr, 2).fill = KEY_FILL
        sm.cell(rr, 3).value = {"0.000": "score 0-1", "0.0%": "share", "#,##0.0": "perplexity", "+0.0%;-0.0%": "relative change",
                                "+0.000;-0.000": "points", "#,##0": "MB", "0\"x\"": "times faster"}.get(fmt, "")
    s2.skip()
    s2.note("Negative relative change = lower perplexity than the reference (better). 'pending' = that run had not finished when this file was built.")
    for j, w in enumerate([58, 16, 16, 18], 1):
        sm.column_dimensions[get_column_letter(j)].width = w
    for ws_ in wb.worksheets:
        ws_.freeze_panes = None
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    wb.save(a.out)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
