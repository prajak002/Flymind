#!/usr/bin/env python3
"""Upload every experiment folder on the GPU box to the Hugging Face repo Pras13/flymind-runs.

Reads the HF token from stdin so it is never written to the box's disk:
    ssh box 'cd /workspace/Flymind && /venv/main/bin/python scripts/upload_runs_hf.py' < token_file
Mirrors runs_*/<run>/ (metrics, logs, checkpoints), status_*.log, scripts/ and src/ into the repo,
one commit per run. Partial files (*.tmp) are skipped. Resumable: files already in the repo with the
same size are not sent again. With --verify it only prints local files missing from the repo.
"""
import glob
import os
import sys

from huggingface_hub import HfApi

REPO = os.environ.get("RUNS_REPO", "Pras13/flymind-runs")
ROOT = "/workspace/Flymind"
SKIP = (".tmp",)

token = sys.stdin.readline().strip()
api = HfApi(token=token)
api.create_repo(REPO, repo_type="model", private=True, exist_ok=True)


def remote_sizes():
    out = {}
    for it in api.list_repo_tree(REPO, repo_type="model", recursive=True):
        if getattr(it, "size", None) is not None:
            out[it.path] = it.size
    return out


def local_files(rel_dir):
    for p in glob.glob(os.path.join(ROOT, rel_dir, "**", "*"), recursive=True):
        if os.path.isfile(p) and not p.endswith(SKIP) and "__pycache__" not in p:
            yield os.path.relpath(p, ROOT)


units = ["."] + sorted(os.path.relpath(d, ROOT) for d in glob.glob(os.path.join(ROOT, "runs_*", "*"))
                       if os.path.isdir(d)) + ["scripts", "src"]
have = remote_sizes()
missing_total = 0
for u in units:
    if u == ".":
        files = [os.path.relpath(p, ROOT) for p in glob.glob(os.path.join(ROOT, "status_*.log"))]
        files += [os.path.relpath(p, ROOT) for p in glob.glob(os.path.join(ROOT, "runs_*", "*.log"))]
        files += [os.path.relpath(p, ROOT) for p in glob.glob(os.path.join(ROOT, "reports", "*.xlsx"))]
    else:
        files = list(local_files(u))
    todo = [f for f in files if have.get(f) != os.path.getsize(os.path.join(ROOT, f))]
    missing_total += len(todo)
    if "--verify" in sys.argv:
        for f in todo:
            print("MISSING", f)
        continue
    if not todo:
        continue
    gb = sum(os.path.getsize(os.path.join(ROOT, f)) for f in todo) / 1e9
    print(f"upload {u}: {len(todo)} files, {gb:.2f} GB", flush=True)
    api.upload_folder(repo_id=REPO, repo_type="model", folder_path=ROOT, allow_patterns=todo,
                      commit_message=f"Add {u if u != '.' else 'logs and tracker'}")
print("VERIFY" if "--verify" in sys.argv else "UPLOAD", "DONE, missing:", missing_total, flush=True)
