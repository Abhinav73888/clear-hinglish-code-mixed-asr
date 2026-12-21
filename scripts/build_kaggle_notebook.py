"""Build notebooks/train_on_kaggle.ipynb: a self-contained Kaggle notebook (the clear_asr code is embedded,
the MUCS data is downloaded from OpenSLR), so it needs no GitHub access and no uploaded datasets.

    python scripts/build_kaggle_notebook.py      # re-run after changing the code

The notebook is written for Kaggle's 30 GPU-hours a week:
  * run without a GPU it does a free smoke test of every step on CPU;
  * GPUs evaluate baselines while the training data downloads, and both T4s are kept busy;
  * a training run that runs out of memory retries with a smaller batch, resuming from its checkpoint;
  * before Kaggle's 12-hour limit it stops cleanly so the outputs are saved and the next run resumes.
"""
import base64
import io
import json
import subprocess
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "train_on_kaggle.ipynb"
EXCLUDE = ("tests/", "notebooks/", ".github/")


def packed_code() -> str:
    files = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for f in files:
            if not f.startswith(EXCLUDE) and (ROOT / f).is_file():
                tar.add(ROOT / f, arcname=f)
    b64 = base64.b64encode(buf.getvalue()).decode()
    return "\n".join(b64[i:i + 100] for i in range(0, len(b64), 100))


def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src.strip("\n").splitlines(True)}


def code(src, hidden=False):
    meta = {"jupyter": {"source_hidden": True}, "collapsed": False} if hidden else {}
    return {"cell_type": "code", "metadata": meta, "execution_count": None, "outputs": [],
            "source": src.strip("\n").splitlines(True)}


CELLS = [
    md("""
# CLEAR on Kaggle: train and evaluate everything in one run

Trains the three Whisper-small models (FT, FE, FE + prompt), evaluates every system including CLEAR rescoring,
and saves the models and the results table to the **Output** tab. Built to make the most of Kaggle's
**30 GPU hours a week**.

### Step 1: free check (uses no GPU hours)
Right panel → *Session options* → **Accelerator: None**, **Internet: On**. Click **Save Version → Save & Run All**.
Without a GPU the notebook runs every step on a few utterances on CPU (about 30 min). If it ends with
`failed or skipped: none`, the full run will work.

### Step 2: the real run (about 7–8 GPU hours, one session)
**Accelerator: GPU T4 x2**, then **Save Version → Save & Run All** again. It runs in the background, even with
the browser closed; follow it under *View Active Events*. Both GPUs work at once.

### Saving GPU hours
* Kaggle counts GPU time for as long as a GPU session is open, **even when idle**. Edit with *Accelerator: None*;
  use the GPU only through *Save & Run All*, never by leaving an interactive GPU session open.
* The run stops itself at 11 h 15 min (Kaggle's limit is 12 h) and saves its checkpoints. To continue, attach
  that output (*Add Input → Your Work*, pick this notebook) and *Save & Run All* again: only unfinished work runs.
* GPU and internet need a phone-verified account (*Settings → Phone verification*).
"""),
    code("""
import os, time, torch
T0 = time.time()
QUICK = False           # GPU only: a 20-minute run (300 steps, 200 test segments) instead of the full one
INCLUDE_LARGE = True    # also evaluate whisper-large-v2 (the PromptingWhisper baseline, ~45 GPU minutes)
STOP_AFTER_H = 11.25    # stop cleanly before Kaggle's 12-hour limit so the outputs are saved

GPUS = torch.cuda.device_count()
MODE = "smoke" if GPUS == 0 else ("quick" if QUICK else "full")
SETTINGS = {
    #          steps eval  train extras                                   eval limits
    "smoke": (2,    1,    "--max-train 16 --max-dev 8 --warmup-steps 0",  "--max-eval 8 --max-dev 8 --num-beams 1 --max-new-tokens 60 --batch-size 4"),
    "quick": (300,  100,  "--max-dev 100",                                "--max-eval 200 --max-dev 100"),
    "full":  (4000, 500,  "--early-stop 3",                               ""),
}
STEPS, EVAL_STEPS, TRAIN_EXTRA, LIMIT = SETTINGS[MODE]
WORK = "/kaggle/working" if MODE != "smoke" else "/tmp/smoke"   # the smoke test keeps nothing in the output
DATA = "/tmp/mucs"
print(f"mode: {MODE} ({GPUS} GPU{'s' if GPUS != 1 else ''})" + ("  <- no GPU: free CPU check of every step" if MODE == "smoke" else ""))
"""),
    code("""
# The clear_asr package, embedded (built by scripts/build_kaggle_notebook.py). Unpacks it and installs it.
import base64, io, tarfile, subprocess, sys
CODE = '''
@@CODE@@
'''
SRC = "/tmp/clear_asr"
subprocess.run(["rm", "-rf", SRC], check=True)
tarfile.open(fileobj=io.BytesIO(base64.b64decode("".join(CODE.split()))), mode="r:gz").extractall(SRC)
r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", f"{SRC}[train,fast]",
                    "transformers==5.3.0", "accelerate==1.13.0"], capture_output=True, text=True)
if r.returncode:
    print(r.stdout[-2000:], r.stderr[-3000:]); raise SystemExit("install failed")
print("clear_asr installed")
""", hidden=True),
    code("""
# Data and resume. MUCS 2021 Hindi-English (OpenSLR 104) is downloaded by the first jobs below, so the GPUs
# can start on baselines while the 7.3 GB training set is still arriving.
import glob, shutil

def find_mucs(root="/kaggle/input", depth=5):
    for dirpath, dirs, files in os.walk(root):
        if dirpath.count(os.sep) - root.count(os.sep) >= depth:
            dirs[:] = []
        if os.path.basename(dirpath) == "transcripts" and "segments" in files:
            base = os.path.dirname(os.path.dirname(dirpath))
            if all(os.path.exists(f"{base}/{s}/transcripts/segments") for s in ("train", "test")):
                return base
    return None

attached = find_mucs()
if attached:
    DATA = attached
    print("using attached MUCS data:", DATA)

# Resume: copy models, checkpoints and results from an attached earlier run of this notebook.
for d in ["models", "results"]:
    for src in glob.glob(f"/kaggle/input/**/{d}", recursive=True)[:5] if MODE != "smoke" else []:
        print("resuming from", src)
        shutil.copytree(src, f"{WORK}/{d}", dirs_exist_ok=True)

def download(split):
    if attached or os.path.exists(f"{DATA}/.{split}_ok"):
        return "true"
    tries = " || ".join(
        f"(rm -rf {DATA}/{split} && curl -sSfL --retry 3 {m}/resources/104/Hindi-English_{split}.tar.gz | tar -xz -C {DATA})"
        for m in ["https://www.openslr.org", "https://openslr.trmal.net", "https://openslr.elda.org"])
    return f"set -o pipefail; mkdir -p {DATA} && ({tries}) && touch {DATA}/.{split}_ok && du -sh {DATA}/{split}"
"""),
    md("## Train and evaluate\nEach job's full log is in `logs/` in the output; progress is printed every 10 minutes."),
    code("""
import re, signal
M, R = f"{WORK}/models", f"{WORK}/results"
LOGS = "/kaggle/working/logs" if os.path.isdir("/kaggle/working") else f"{WORK}/logs"
for d in (M, R, LOGS):
    os.makedirs(d, exist_ok=True)
slug = lambda s: re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")

def train(name, flags, batches):
    # Biggest batch first; on failure (e.g. out of GPU memory) the next one resumes from the last checkpoint.
    out = f"{M}/{name}"
    if MODE == "smoke":
        batches = [(2, 1)]
    runs = [f"clear-train --data-root {DATA} --out {out} --max-steps {STEPS} --eval-steps {EVAL_STEPS} "
            f"--batch-size {b} --grad-accum {a} {TRAIN_EXTRA} {flags}" for b, a in batches]
    return f"({' || '.join(runs)}) && rm -rf {out}_ckpt"

def ev(name, model, flags=""):
    return f"clear-eval --data-root {DATA} --out-dir {R}/{slug(name)} --model {model} --name '{name}' {LIMIT} {flags}"

# (job, command, jobs it waits for, needs a GPU). In priority order: long training runs first.
JOBS = [
    ("data test",       download("test"), [], False),
    ("data train",      download("train"), [], False),
    ("train FT",        train("whisper_small_ft", "", [(8, 2), (4, 4)]), ["data train"], True),
    ("train FE",        train("whisper_small_fe", "--freeze-encoder", [(16, 1), (8, 2)]), ["data train"], True),
    ("train FE+prompt", train("whisper_small_fe_prompt", "--freeze-encoder --prompt", [(16, 1), (8, 2)]), ["data train"], True),
    ("eval ZS",         ev("Whisper ZS", "openai/whisper-small", "--language none"), ["data test"], True),
    ("eval ZS+hi",      ev("Whisper ZS + hi tag", "openai/whisper-small"), ["data test"], True),
    ("eval FT",         ev("Whisper FT", f"{M}/whisper_small_ft"), ["train FT", "data test"], True),
    ("eval FE",         ev("Whisper FE", f"{M}/whisper_small_fe"), ["train FE", "data test"], True),
    ("eval FE+prompt",  ev("Whisper FE + prompt", f"{M}/whisper_small_fe_prompt"), ["train FE+prompt", "data test"], True),
    ("eval CLEAR",      ev("CLEAR", f"{M}/whisper_small_fe_prompt", "--rescore --tune --save-weights --batch-size 4"), ["train FE+prompt", "data test"], True),
    ("eval CLEAR (FT)",  ev("CLEAR (FT)", f"{M}/whisper_small_ft", "--rescore --tune --save-weights --batch-size 4"), ["train FT", "data test"], True),
]
if INCLUDE_LARGE and MODE == "full":
    JOBS.append(("eval large-v2", ev("PromptingWhisper (large-v2, hi)", "openai/whisper-large-v2", "--batch-size 4"), ["data test"], True))

def last_line(path):
    try:
        text = open(path, errors="ignore").read()[-4000:]
    except OSError:
        return ""
    lines = [l.strip() for l in re.split(r"[\\r\\n]", text) if l.strip()]
    return lines[-1][:150] if lines else ""

def run_all(jobs, n_gpu=max(1, GPUS), report_every=600, stop_after_s=STOP_AFTER_H * 3600):
    todo, running, done, failed, slots = list(jobs), {}, set(), set(), list(range(n_gpu))
    print(f"{len(jobs)} jobs, {n_gpu} GPU slot(s), stopping at {STOP_AFTER_H} h")
    last_report = time.time()

    def start(name, cmd, gpu):
        log = f"{LOGS}/{slug(name)}.log"
        env = dict(os.environ, PYTHONUNBUFFERED="1", TOKENIZERS_PARALLELISM="false", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
        if gpu is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        p = subprocess.Popen(cmd, shell=True, executable="/bin/bash", stdout=open(log, "w"),
                             stderr=subprocess.STDOUT, env=env, start_new_session=True)
        running[name] = (p, gpu, log, time.time())
        print(f"> {time.strftime('%H:%M')} started {name}" + (f" on GPU {gpu}" if gpu is not None else ""))

    def stop(p):
        if p.poll() is None:
            try:
                os.killpg(p.pid, signal.SIGTERM)
            except OSError:
                p.terminate()

    try:
        while todo or running:
            for name, (p, gpu, log, t0) in list(running.items()):
                if p.poll() is None:
                    continue
                del running[name]
                mins = (time.time() - t0) / 60
                if p.returncode == 0:
                    done.add(name); print(f"+ {time.strftime('%H:%M')} finished {name} ({mins:.0f} min)")
                else:
                    failed.add(name); print(f"x {name} FAILED after {mins:.0f} min (exit {p.returncode}). End of its log:")
                    print(open(log, errors="ignore").read()[-3000:])
            if time.time() - T0 > stop_after_s:
                print(f"\\n! {STOP_AFTER_H} h reached: stopping so the outputs are saved. Unfinished: "
                      f"{sorted(running) + [j[0] for j in todo]}. Attach this run's output and run again to resume.")
                for p, *_ in running.values():
                    stop(p)
                for p, *_ in running.values():
                    p.wait()
                return done, failed | {f"{n} (unfinished)" for n in list(running) + [j[0] for j in todo]}
            for job in [j for j in todo if any(d in failed for d in j[2])]:
                print(f"- skipped {job[0]} (needs {', '.join(d for d in job[2] if d in failed)})")
                todo.remove(job); failed.add(job[0])
            for job in [j for j in todo if all(d in done for d in j[2])]:
                name, cmd, _, needs_gpu = job
                free = [g for g in slots if g not in {r[1] for r in running.values()}]
                if needs_gpu and not free:
                    continue
                todo.remove(job)
                start(name, cmd, free[0] if needs_gpu else None)
            if running and time.time() - last_report > report_every:
                last_report = time.time()
                print(f"  -- {(time.time() - T0) / 3600:.1f} h elapsed")
                for name, (_, gpu, log, t0) in running.items():
                    print(f"  {name} [{(time.time() - t0) / 60:.0f} min]: {last_line(log)}")
            time.sleep(10)
    except KeyboardInterrupt:
        for p, *_ in running.values():
            stop(p)
        raise
    return done, failed

done, failed = run_all(JOBS)
print(f"\\ndone: {len(done)}, failed or skipped: {sorted(failed) or 'none'}  |  "
      f"session time so far {(time.time() - T0) / 3600:.2f} h (= GPU hours used, if on GPU)")
"""),
    md("## Results"),
    code("""
import json, pandas as pd
res = {}
for f in sorted(glob.glob(f"{R}/*/results.json")):
    res.update(json.load(open(f)))
json.dump(res, open(f"{R}/results.json", "w"), indent=2, ensure_ascii=False)
ORDER = ["Whisper ZS", "Whisper ZS + hi tag", "PromptingWhisper (large-v2, hi)", "Whisper FT", "Whisper FE",
         "Whisper FE + prompt", "CLEAR (LM only)", "CLEAR", "CLEAR (FT)"]
table = pd.DataFrame()
if res:
    df = pd.DataFrame(res).T
    df = df.loc[[n for n in ORDER if n in df.index] + [n for n in df.index if n not in ORDER]]
    table = df[["S-WER", "P-WER", "T-WER", "n_utts", "empty_hyps"]]
    lines = ["| System | S-WER | P-WER | T-WER | utterances |", "|---|---|---|---|---|"]
    lines += [f"| {n} | {r['S-WER']} | {r['P-WER']} | {r['T-WER']} | {r['n_utts']} |" for n, r in table.iterrows()]
    open(f"{R}/results.md", "w").write("\\n".join(lines) + "\\n")
if "CLEAR" in res:
    print(f"CLEAR weights: lambda={res['CLEAR'].get('lm_weight')}, gamma={res['CLEAR'].get('word_bonus')}")
if MODE == "smoke":
    print("Smoke test only: these numbers are meaningless (2 training steps). Switch to a GPU for the real run.")
table
"""),
    md("## Package the final model for the app"),
    code("""
best = f"{M}/whisper_small_fe_prompt"
if MODE != "smoke" and os.path.exists(f"{best}/config.json"):
    subprocess.run(["bash", f"{SRC}/scripts/convert_ct2.sh", best, "int8"], check=True)   # fast CPU version for the app
    shutil.make_archive(f"{WORK}/whisper_small_fe_prompt", "zip", M, "whisper_small_fe_prompt")
    shutil.make_archive(f"{WORK}/whisper_small_fe_prompt-ct2", "zip", M, "whisper_small_fe_prompt-ct2")
print(subprocess.run(f"du -sh {WORK}/* 2>/dev/null", shell=True, capture_output=True, text=True).stdout)
print(f"total session time {(time.time() - T0) / 3600:.2f} h")
"""),
    md("""
## Use the trained model on your Mac

From the **Output** tab download `whisper_small_fe_prompt.zip` (accurate mode, GPU) or
`whisper_small_fe_prompt-ct2.zip` (fast on CPU), plus `results/results.md` for the report. Then:

```bash
cd clear_asr && unzip ~/Downloads/whisper_small_fe_prompt.zip -d models/
.venv/bin/python app.py --open --model models/whisper_small_fe_prompt
```
"""),
]


def main():
    code_lines = [l + "\n" for l in packed_code().split("\n")]
    cells = json.loads(json.dumps(CELLS))
    for c in cells:
        c["source"] = [x for line in c["source"] for x in (code_lines if line == "@@CODE@@\n" else [line])]
    nb = {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
          "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                       "language_info": {"name": "python"},
                       "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True, "isGpuEnabled": True}}}
    OUT.write_text(json.dumps(nb, indent=1, ensure_ascii=False))
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e3:.0f} kB)")


if __name__ == "__main__":
    main()
