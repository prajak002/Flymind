"""Cost profile of one preset with random weights: full-sequence inference and one training step.

    python scripts/profile_cost.py <name> <device> <threads> -- <flymind.py arguments after the command>

Prints one JSON line per measurement. Inference is one forward pass over a document of T tokens (batch 1), which is
how a clinical note is coded. Training is one forward + backward + AdamW step at T = 512 (batch 1).
GPU numbers use bf16 autocast like the training runs; CPU numbers are fp32 on a fixed number of threads.
"""
import json, os, resource, sys, time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import flymind as fm  # noqa: E402

name, device, threads = sys.argv[1], sys.argv[2], int(sys.argv[3])
rest = sys.argv[sys.argv.index("--") + 1:]
torch.set_num_threads(threads)
box = {}
fm.cmd_params = lambda a: box.setdefault("a", a)                  # let main() resolve the preset, then stop
sys.argv = ["flymind.py", "params"] + rest
fm.main()
a = box["a"]
dev = torch.device(device)
tok = fm.load_tokenizer()
g = fm.load_graph(a) if a.arch in ("colony", "moe", "flyformer", "flymind5", "flyslice") else None
torch.manual_seed(0)
model = getattr(fm, fm.ARCHS[a.arch])(g, a, len(tok)).to(dev)
params = sum(p.numel() for p in model.parameters())
cuda = dev.type == "cuda"


def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024          # MB, high-water mark of the process


def measure(fn, reps):
    if cuda:
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    fn()                                                                        # warm-up
    ts = []
    for _ in range(reps):
        if cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter(); fn()
        if cuda:
            torch.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
    mem = torch.cuda.max_memory_allocated() / 2**20 if cuda else rss()
    return sorted(ts)[len(ts) // 2], mem


def batch(T):
    ids = torch.randint(0, len(tok), (1, T), device=dev)
    reset = torch.zeros(1, T, dtype=torch.bool, device=dev); reset[:, 0] = True
    return ids, reset


def out(kind, T, sec, mem):
    print(json.dumps(dict(name=name, device=device, threads=threads, params_M=round(params / 1e6, 2), kind=kind, T=T,
                          sec=round(sec, 4), ms_per_token=round(1000 * sec / T, 4), peak_MB=round(mem, 1),
                          mem_is="cuda peak allocated" if cuda else "process RSS high-water")), flush=True)


amp = lambda: torch.autocast("cuda", dtype=torch.bfloat16, enabled=cuda)
weights_mb = params * 4 / 2**20
print(json.dumps(dict(name=name, device=device, params_M=round(params / 1e6, 2), fp32_weights_MB=round(weights_mb, 1),
                      int8_weights_MB=round(weights_mb / 4, 1))), flush=True)

# training step first (RSS is a high-water mark, so the cheap measurements go first)
model.train()
opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
ids, reset = batch(512)


def train_step():
    with amp():
        y, _, lb = model.run(ids, reset)
        loss = torch.nn.functional.cross_entropy(model.logits(y).float().view(-1, len(tok)), ids.t().reshape(-1)) + lb
    opt.zero_grad(set_to_none=True); loss.backward(); opt.step()


try:
    out("train_step", 512, *measure(train_step, 3))
except Exception as e:                                                          # noqa: BLE001
    print(json.dumps(dict(name=name, kind="train_step", error=repr(e)[:300])), flush=True)
del opt
model.eval()
for T in [int(t) for t in os.environ.get("PROFILE_T", "512,2048,8192").split(",")]:
    ids, reset = batch(T)

    def infer():
        with torch.no_grad(), amp():
            model.run(ids, reset)
    try:
        out("inference", T, *measure(infer, 3))
    except Exception as e:                                                      # noqa: BLE001
        print(json.dumps(dict(name=name, kind="inference", T=T, error=repr(e)[:300])), flush=True)
