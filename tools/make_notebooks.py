# tools/make_notebooks.py
# Writes the Kaggle notebooks of the evaluation from one template, so that they never drift apart:
#   colab/diaries.ipynb   Qwen describes the recordings of a job list (evaluation/run_diaries.py)
#   colab/answers.ipynb   every answering system answers the questions of a job list (evaluation/run_answers.py)
#   colab/writer.ipynb    our own diary writer is trained, on both GPUs together (writer/train.py, TODO D4)
#   colab/test_features.ipynb   hands, objects and pictures of the test videos, without a GPU (TODO F5)
#
#   python -m tools.make_notebooks
#
# The notebooks take the code from GitHub by themselves. On one account the GPUs take the next unfinished job whenever
# they are free (--claims); several accounts split a list with ACCOUNTS and ACCOUNT. The writer trains on one account.

import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
META = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
        "kaggle": {"accelerator": "nvidiaTeslaT4", "isGpuEnabled": True, "isInternetEnabled": True, "language": "python",
                   "sourceType": "notebook", "dataSources": []}}

PACKAGES = "'transformers==4.57.6', 'accelerate'"                    # the same versions as on the laptop
# our writer is trained and used with this peft (as on the laptop); Kaggle's own 0.21.2 stops on Kaggle's old torchao
PEFT = "0.22.0"

KINDS = {
    "diaries": {
        "stage": "val", "module": "evaluation.run_diaries", "zip": "diaries", "files": "diaries", "per_job": "1",
        "title": "Mnemo evaluation: diaries on the GPU",
        "what": "Qwen3-VL describes a list of recordings, once for every system we compare.",
        "inputs": "the EPIC videos (for `val` and `val-writer`: the dataset with the validation part); for `val-writer` "
                  "also the **output of the writer notebook** (Add Input → Your Work → Notebooks), which has our own "
                  "writer's adapter",
        "extra_args": "'--together', '8', *(['--adapter', ADAPTER] if ADAPTER else [])",
    },
    "answers": {
        "stage": "val-rehearsal", "module": "evaluation.run_answers", "zip": "answers", "files": "answers",
        "per_job": "len(SYSTEMS)",
        "title": "Mnemo evaluation: answering the questions on the GPU",
        "what": "Every answering system answers the same questions: Mnemo from its diary, the captions of every moment, and "
                "Qwen looking at the video itself. The job list says which of them run.",
        "inputs": "the EPIC videos (for `val-rehearsal` and `val-answers`: the dataset with the validation part) and the **diaries of the "
                  "original Qwen**: the output of the diaries notebook run with STAGE = `val` (Add Input → Your Work → "
                  "Notebooks), or a private dataset with its `diaries_val_0.zip`. They must have `diaries/states` and "
                  "`diaries/captions`; our writer's diaries (`val-writer`) are not used (A0.8)",
        "extra_args": "'--diaries', DIARIES",
    },
}


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)}


def code(text):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": text.strip("\n").splitlines(True)}


GPU_CHECK = '''
def gpus():
    import torch
    n = torch.cuda.device_count()
    assert n >= 1, 'right panel, Accelerator, GPU T4 x2'
    return ', '.join(torch.cuda.get_device_name(i) for i in range(n))
check('GPU', gpus)'''


EPIC_CHECK = '''
def epic():
    n = sum(f.endswith('.mp4') or f.startswith('epic_') for r, d, fs in os.walk('/kaggle/input', followlinks=True) for f in fs)
    assert n, 'Add Input, then choose the dataset with the EPIC videos'
    return f'{n} files'
check('EPIC videos are attached', epic)'''


def checks(extra: str, gpu: str = GPU_CHECK, epic: str = EPIC_CHECK) -> dict:
    return code('''
# 1. CHECKS: every line must say OK
import os, sys, glob, json, shutil, subprocess, time, urllib.request
REPO = 'https://github.com/imlikhiths/MNemo'
failed = []
def check(name, fn):
    try:
        r = fn()
        print(f'OK    {name}' + (f'  ({r})' if r not in (None, True) else ''))
    except Exception as e:
        failed.append(name)
        print(f'FAIL  {name}  ->  {type(e).__name__}: {str(e)[:160]}')
check('Internet is on (right panel, Settings)', lambda: urllib.request.urlopen(REPO, timeout=30).status)''' + gpu + epic + extra + '''
check('free disk, GB', lambda: round(shutil.disk_usage('/kaggle/working').free / 1e9))
assert not failed, f'Fix this first: {failed}'
''')


def setup(packages: str) -> dict:
    return code('''
# 2. CODE AND PACKAGES (about 3 min)
WORK, CODE = '/kaggle/working', '/tmp/mnemo'
shutil.rmtree(CODE, ignore_errors=True)
subprocess.run(['git', 'clone', '-q', '--depth', '1', '-b', 'evaluation', REPO, CODE], check=True)
os.chdir(CODE)
sys.path.insert(0, CODE)
# the same versions as on the laptop, on every account
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', ''' + packages + '''], check=True)
import torch
from tools.version import made_with
N_GPU = torch.cuda.device_count()
print(made_with())
''')


def videos(skip: str) -> dict:
    return code('''
# 3. VIDEOS: EPIC and ADL from the attached datasets, Charades-Ego is downloaded
from evaluation.jobs import rec_id, share
from tools.fetch_epic_sets import link_pieces, part_name
JOBS = f'{CODE}/evaluation/jobs/{STAGE}.json'
jobs = json.load(open(JOBS))['jobs']
mine = share(jobs, ACCOUNT, ACCOUNTS)
my_jobs = [j for j in jobs if rec_id(j['rec']) in mine]
my_recs = list({rec_id(j['rec']): j['rec'] for j in my_jobs}.values())
''' + skip + '''print(f'{STAGE}: {len(jobs)} jobs; this account: {len(my_jobs)} jobs on {len(mine)} recordings')

EPIC = '/tmp/epic'
print(link_pieces('/kaggle/input', EPIC), 'EPIC pieces found')
need = set()
for r in my_recs:
    if r['dataset'] == 'EPIC-KITCHENS-100':
        need |= ({f'sessions/{part_name(p)}.mp4' for p in r['parts']} if 'parts' in r else
                 {f"{'train' if r['role'] == 'train' else 'clips'}/{r['name']}.mp4"})
missing = sorted(x for x in need if not os.path.exists(f'{EPIC}/{x}'))
assert not missing, f'{len(missing)} EPIC pieces are missing. Attach the EPIC dataset of this part. First ones: {missing[:5]}'

CH, LIST = '/tmp/charades/videos', '/tmp/charades/list.txt'
os.makedirs(CH, exist_ok=True)
ids = sorted({p['video'] for r in my_recs if r['dataset'] == 'Charades-Ego' for p in r['parts']})
t = time.time()
for attempt in range(3):
    have = {os.path.basename(p)[:-4] for p in glob.glob(f'{CH}/**/*.mp4', recursive=True)}
    todo = [v for v in ids if v not in have]
    if not todo:
        break
    with open(LIST, 'w') as f:
        f.write('\\n'.join(f'{v}.mp4' for v in todo) + '\\n')
    subprocess.run('curl -sL https://ai2-public-datasets.s3-us-west-2.amazonaws.com/charades/CharadesEgo_v1_480.tar '
                   f'| tar -x -C {CH} --wildcards --no-anchored -T {LIST}', shell=True)
print(f'Charades-Ego: {len(ids) - len(todo)} of {len(ids)} videos in {(time.time() - t) / 60:.0f} min')
assert not todo, 'The Charades-Ego download failed three times. Run the notebook again.'

ADL = '/tmp/adl'
os.makedirs(f'{ADL}/videos', exist_ok=True)
for r, d, fs in os.walk('/kaggle/input', followlinks=True):
    for f in fs:
        if f.startswith('P_') and f.endswith('.MP4') and not os.path.exists(f'{ADL}/videos/{f}'):
            os.symlink(os.path.join(r, f), f'{ADL}/videos/{f}')
missing = sorted({r['video'] for r in my_recs if r['dataset'] == 'ADL'} - set(os.listdir(f'{ADL}/videos')))
assert not missing, f'Attach the dataset engram-adl. Missing: {missing}'
json.dump({'epic': EPIC, 'charades': CH, 'adl': ADL}, open('/tmp/roots.json', 'w'))
''')


def cells(kind: str) -> list[dict]:
    k = KINDS[kind]
    diaries_check = '''
def diaries():
    import zipfile
    found = [r for r, d, fs in os.walk('/kaggle/input', followlinks=True) if r.endswith('/diaries/states')]
    found += [os.path.join(r, f) for r, d, fs in os.walk('/kaggle/input', followlinks=True) for f in fs
              if f.startswith('diaries_') and f.endswith('.zip')
              and any(n.startswith('diaries/states/') for n in zipfile.ZipFile(os.path.join(r, f)).namelist())]
    assert found, ('Add Input: the output of the diaries notebook run with STAGE = val, or a dataset with its '
                   'diaries_val_0.zip (it has diaries/states and diaries/captions)')
    return found[0]
check('the diaries are attached', diaries)''' if kind == "answers" else ""
    find_diaries = '''
# the diaries of the attached diaries notebook (a folder, or the zip file it made)
DIARIES = '/tmp/diaries'
src = diaries()
if src.endswith('.zip'):
    shutil.unpack_archive(src, DIARIES)
else:
    shutil.copytree(os.path.dirname(os.path.dirname(src)), DIARIES, dirs_exist_ok=True)
print(len(glob.glob(f'{DIARIES}/diaries/*/*.json')), 'diaries found')
# before any GPU work: every recording of this account has the diary each system reads (evaluation/run_answers.py)
from evaluation.run_answers import DIARY
SYSTEMS = json.load(open(JOBS))['systems']
read = sorted({DIARY[s] for s in SYSTEMS if s in DIARY})
need = sorted({f"{DIARIES}/diaries/{d}/{rec_id(j['rec'])}__nogap.json" for j in my_jobs for d in read})
missing = [x for x in need if not os.path.exists(x)]
assert not missing, (f'{len(missing)} of {len(need)} diaries are missing (first: {missing[:2]}). Attach the output '
                     'of the diaries notebook run with STAGE = val, or a dataset with its diaries_val_0.zip')
print(f'all {len(need)} diaries the answers need are there', read, 'for', SYSTEMS)''' if kind == "answers" else ""
    find_adapter = '''
# our own diary writer, when this list uses it: the adapter in the attached writer notebook's output
need = sorted({j['adapter'] for j in my_jobs if 'adapter' in j})
ADAPTER = None
if need:
    from modules.vlm_logger import adapter_fingerprint
    found = [r for r, d, fs in os.walk('/kaggle/input', followlinks=True) if 'adapter_model.safetensors' in fs]
    right = [r for r in found if adapter_fingerprint(r) == need[0]]
    assert len(need) == 1 and right, (f'Add Input, Your Work, Notebooks: the writer notebook (adapter {need[0]}). '
                                      f'Found: {[adapter_fingerprint(r) for r in found]}')
    ADAPTER = right[0]
    from importlib.metadata import version
    assert version('peft') == ''' + repr(PEFT) + ''', (f'our writer needs peft ''' + PEFT + ''', the version that '
                                         f'trained it, not {version("peft")}')
    print('our own writer:', ADAPTER, '(adapter', need[0] + ')')''' if kind == "diaries" else ""
    return [
        md(f'''
# {k["title"]}

{k["what"]} The lists are in `evaluation/jobs/`.

**Settings (right panel):** Accelerator **GPU T4 x2**, Internet **On**. Input: {k["inputs"]}. The code comes from GitHub
by itself.

**How to run:** Save Version → **Save & Run All (Commit)**. You can close the browser. When it has finished, download
`{k["zip"]}_<STAGE>_<ACCOUNT>.zip` from **Output**.

**If it says NOT COMPLETE at the end:** add this notebook's output as input and run it once more. Finished work is kept.

*Made by `tools/make_notebooks.py`: change that file, not this notebook.*
'''),
        code(f'''
STAGE = '{k["stage"]}'       # which list: evaluation/jobs/<STAGE>.json
ACCOUNTS = 1        # how many Kaggle accounts share this list
ACCOUNT = 0         # this account: 0 .. ACCOUNTS-1
'''),
        checks(diaries_check),
        setup(PACKAGES + (f", 'peft=={PEFT}'" if kind == "diaries" else "")),        # only the diaries can use our writer
        videos(""),
        code(f'''
# 4. WHAT AN EARLIER RUN ALREADY MADE (only if its output is attached as input)
OUT = f'{{WORK}}/out_{{STAGE}}_{{ACCOUNT}}'
os.makedirs(f'{{OUT}}/cache', exist_ok=True)
lines = 0
for r, d, fs in os.walk('/kaggle/input', followlinks=True):
    for f in fs:
        if f.endswith('.json') and f'/out_{{STAGE}}_' in r and '/{k["files"]}/' in r:
            dst = f"{{OUT}}/{k["files"]}/{{r.split('/{k["files"]}/', 1)[1]}}/{{f}}"
            if not os.path.exists(dst):
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                shutil.copy(os.path.join(r, f), dst)
        elif f.endswith('.jsonl') and os.path.basename(r) == 'cache' and f'/out_{{STAGE}}_' in r:
            with open(os.path.join(r, f)) as src, open(f'{{OUT}}/cache/{{f}}', 'a') as dst:
                for line in src:
                    dst.write(line)
                    lines += 1
print(len(glob.glob(f'{{OUT}}/{k["files"]}/*/*.json')), 'finished files and', lines, 'saved answers from an earlier run')''' + find_diaries + find_adapter + '''
'''),
        code(f'''
# 5. RUN: one process per GPU, each takes the next unfinished job when it is free; progress every 10 minutes
procs, t = [], time.time()
for g in range(N_GPU):
    log = open(f'{{WORK}}/run_{{STAGE}}_{{g}}.log', 'a')
    procs.append(subprocess.Popen(
        [sys.executable, '-m', '{k["module"]}', '--jobs', JOBS, '--roots', '/tmp/roots.json', '--out', OUT,
         '--share', f'{{ACCOUNT}}/{{ACCOUNTS}}', '--claims', f'{{OUT}}/claims', '--deadline-min', '600', {k["extra_args"]}],
        cwd=CODE, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(g)), stdout=log, stderr=subprocess.STDOUT))
TOTAL = len(my_jobs) * {k["per_job"]}
def finished():
    return len(glob.glob(f'{{OUT}}/{k["files"]}/*/*.json'))
def last_lines(g, n):
    return '\\n'.join([l for l in open(f'{{WORK}}/run_{{STAGE}}_{{g}}.log').read().splitlines() if l.strip()][-n:])
while any(p.poll() is None for p in procs):
    for _ in range(60):
        time.sleep(10)
        if all(p.poll() is not None for p in procs):
            break
    print(f'{{(time.time() - t) / 60:4.0f}} min: {{finished()}} of {{TOTAL}} done', flush=True)
    for g in range(N_GPU):
        print(f'      GPU {{g}}: {{last_lines(g, 1)[:170]}}', flush=True)
for g in range(N_GPU):
    print(f'\\nGPU {{g}} ended with code {{procs[g].returncode}} after {{(time.time() - t) / 60:.0f}} min:\\n{{last_lines(g, 12)}}')
print('\\nALL DONE' if finished() == TOTAL else
      f'\\nNOT COMPLETE: {{TOTAL - finished()}} left. Add this output as input and run once more.')
'''),
        code(f'''
# 6. ONE FILE TO DOWNLOAD
for g in range(N_GPU):
    shutil.copy(f'{{WORK}}/run_{{STAGE}}_{{g}}.log', OUT)
shutil.make_archive(f'{{WORK}}/{k["zip"]}_{{STAGE}}_{{ACCOUNT}}', 'zip', OUT)
print(f'{k["zip"]}_{{STAGE}}_{{ACCOUNT}}.zip', round(os.path.getsize(f'{{WORK}}/{k["zip"]}_{{STAGE}}_{{ACCOUNT}}.zip') / 1e6, 1), 'MB')
'''),
    ]


def writer_cells() -> list[dict]:
    targets_check = '''
import hashlib
def targets():
    found = [os.path.join(r, f) for r, d, fs in os.walk('/kaggle/input', followlinks=True) for f in fs if f == 'targets.jsonl']
    assert found, 'Add Input, Your Datasets: engram-writer-targets (it has targets.jsonl)'
    with open(found[0], 'rb') as f:
        sha = hashlib.sha256(f.read()).hexdigest()[:12]
    assert sha == TARGETS_SHA, f'targets.jsonl has the fingerprint {sha}, not {TARGETS_SHA}: upload the right file'
    return found[0]
check('the training targets are attached', targets)'''
    skip = "my_recs = [r for r in my_recs if not os.path.exists(f'{FRAMES}/{rec_id(r)}.npz')]   # pictures not cut yet\n"
    return [
        md('''
# Mnemo: training our own diary writer on the GPU

Qwen3-VL learns to write what people really do in the training recordings: a small LoRA adapter on top of the frozen
model (TODO D4, evaluation plan A0.8). Only the training people are used, never the validation or test people.

**Settings (right panel):** Accelerator **GPU T4 x2**, Internet **On**. Input: the EPIC training videos
(**engram-epic-train**) and the private dataset **engram-writer-targets** (the file `targets.jsonl`). The code comes from
GitHub by itself.

**How to run:** Save Version → **Save & Run All (Commit)**. You can close the browser. It first cuts the pictures of every
training window from the videos, then trains on both GPUs together. When it has finished, download `writer_adapter.zip`
from **Output**.

**If it says NOT COMPLETE at the end:** add this notebook's output as input and run it once more. It continues from its
last checkpoint, and the pictures already cut are kept.

*Made by `tools/make_notebooks.py`: change that file, not this notebook.*
'''),
        code('''
STAGE = 'writer-teacher'        # the training recordings: evaluation/jobs/<STAGE>.json
ACCOUNTS, ACCOUNT = 1, 0        # the training runs on one account, both GPUs together
TARGETS_SHA = 'dba197669c48'    # the fingerprint of targets.jsonl (writer/data.py): checked before anything runs
HOURS = 11                      # Kaggle stops a run after 12 hours: the training stops by itself before that, and saves
import time
T0 = time.time()
'''),
        checks(targets_check),
        setup(PACKAGES + f", 'peft=={PEFT}'"),
        code('''
# 3. WHAT AN EARLIER RUN ALREADY MADE (only if its output is attached as input): the pictures and the last checkpoint
TARGETS = targets()
OUT, FRAMES = f'{WORK}/out_writer', f'{WORK}/writer_frames'
os.makedirs(FRAMES, exist_ok=True)
kept = 0
for r, d, fs in os.walk('/kaggle/input', followlinks=True):
    if os.path.basename(r) == 'writer_frames':
        for f in fs:
            if f.endswith('.npz') and not f.endswith('.part.npz') and not os.path.exists(f'{FRAMES}/{f}'):
                shutil.copy(os.path.join(r, f), FRAMES)
                kept += 1
    elif r.endswith('/out_writer/checkpoint') and 'state.pt' in fs and not os.path.exists(f'{OUT}/checkpoint/state.pt'):
        shutil.copytree(os.path.dirname(r), OUT, dirs_exist_ok=True)
print(kept, 'recordings already cut;', 'a checkpoint' if os.path.exists(f'{OUT}/checkpoint/state.pt') else 'no checkpoint',
      'from an earlier run')
'''),
        videos(skip),
        code('''
# 4. THE PICTURES OF EVERY TRAINING WINDOW, cut from the videos by the diary's own reader (a stopped run keeps what is cut)
def follow(name, cmd, env=None):
    \"\"\"Run cmd with its output in a log file; its last line every 10 minutes, its last lines at the end.\"\"\"
    log, t = f'{WORK}/{name}.log', time.time()
    with open(log, 'a') as f:
        p = subprocess.Popen(cmd, cwd=CODE, env=env, stdout=f, stderr=subprocess.STDOUT)
    def last(n):
        return '\\n'.join([l for l in open(log).read().splitlines() if l.strip()][-n:])
    while p.poll() is None:
        for _ in range(60):
            time.sleep(10)
            if p.poll() is not None:
                break
        print(f'{(time.time() - t) / 60:4.0f} min: {last(1)[-170:]}', flush=True)
    print(f'\\n{name} ended with code {p.returncode} after {(time.time() - t) / 60:.0f} min:\\n{last(15)}')
    return p.returncode
follow('writer_frames', [sys.executable, '-m', 'writer.train', 'frames', '--targets', TARGETS, '--roots', '/tmp/roots.json',
                         '--out', FRAMES, '--jobs', JOBS, '--workers', '4'])
recs = {json.loads(line)['rec'] for line in open(TARGETS)}
cut = {f[:-4] for f in os.listdir(FRAMES) if f.endswith('.npz') and not f.endswith('.part.npz')}
assert recs <= cut, f'{len(recs - cut)} recordings have no pictures yet. Run the notebook once more.'
print(f'the pictures of all {len(recs)} recordings are ready:',
      round(sum(os.path.getsize(f'{FRAMES}/{f}') for f in os.listdir(FRAMES)) / 1e9, 1), 'GB')
'''),
        code('''
# 5. TRAINING: both GPUs together; progress every 10 minutes. It stops by itself before Kaggle's limit and keeps a checkpoint
from huggingface_hub import snapshot_download
from writer.train import MODEL
snapshot_download(MODEL)                                          # once, before the two processes start
MINUTES = round(HOURS * 60 - (time.time() - T0) / 60 - 30)        # 30 minutes kept for the end and for saving
print(MINUTES, 'minutes left for training')
if MINUTES >= 60:
    follow('writer_train', [sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nproc_per_node', str(N_GPU),
                            '-m', 'writer.train', 'fit', '--targets', TARGETS, '--frames', FRAMES, '--out', OUT,
                            '--workers', '2', '--deadline-min', str(MINUTES)],
           env=dict(os.environ, NCCL_P2P_DISABLE='1'))           # the two T4s share through memory: safe, costs nothing here
if MINUTES < 60:
    print('\\nNOT COMPLETE: cutting the pictures took the time. Add this output as input and run once more (they are kept).')
elif not os.path.exists(f'{OUT}/summary.json'):
    print('\\nFAILED: the training stopped with an error (the lines above). Nothing to continue from yet.')
else:
    summary = json.load(open(f'{OUT}/summary.json'))
    print('\\nALL DONE: the adapter is in writer_adapter.zip' if summary['finished'] else
          f"\\nNOT COMPLETE: {summary['steps']} of {summary['of']} steps. Add this output as input and run once more.")
'''),
        code('''
# 6. ONE FILE TO DOWNLOAD: the adapter, its summary and the logs (the pictures and the checkpoint stay in Output)
Z = '/tmp/writer_zip'
shutil.rmtree(Z, ignore_errors=True)
os.makedirs(Z)
for x in ('adapter', 'summary.json', 'train_log.jsonl'):
    if os.path.isdir(f'{OUT}/{x}'):
        shutil.copytree(f'{OUT}/{x}', f'{Z}/{x}')
    elif os.path.exists(f'{OUT}/{x}'):
        shutil.copy(f'{OUT}/{x}', Z)
for x in ('writer_frames.log', 'writer_train.log'):
    if os.path.exists(f'{WORK}/{x}'):
        shutil.copy(f'{WORK}/{x}', Z)
shutil.make_archive(f'{WORK}/writer_adapter', 'zip', Z)
print('writer_adapter.zip', round(os.path.getsize(f'{WORK}/writer_adapter.zip') / 1e6, 1), 'MB:', sorted(os.listdir(Z)))
'''),
    ]


# the same versions as on the laptop, where the features of the training and validation videos were made or checked
DETECTORS = "'mediapipe==1.1.0', 'ultralytics==8.4.175', 'open_clip_torch==3.3.0'"


def test_features_cells() -> list[dict]:
    which = '''
# The kitchen and the home videos can be done in one run or in two: this run takes the ones that are attached.
def attached():
    names = [f for r, d, fs in os.walk('/kaggle/input', followlinks=True) for f in fs]
    kitchen = sum(f.endswith('.mp4') or f.startswith('epic_') and f.endswith('.zip') for f in names)
    home = len({f for f in names if f.startswith('P_') and f.endswith('.MP4')})
    assert kitchen or home, 'Add Input: engram-epic-test (kitchen), engram-adl (home), or both'
    assert home in (0, 20), f'only {home} of the 20 home videos are there: attach the complete engram-adl, or remove it'
    for name, there in (('kitchen', kitchen), ('home', home)):
        (RUN if there else LEFT_OUT).append(name)
    return f'{kitchen} kitchen files, {home} home videos'
RUN, LEFT_OUT = [], []
check('test videos are attached', attached)
SETS = [s for name in RUN for s in {'kitchen': ['epic_test_clips', 'epic_sessions'], 'home': ['adl_sessions']}[name]]
if RUN:
    print('THIS RUN:', ' and '.join(RUN), 'videos')
if RUN and LEFT_OUT:
    print('NOT IN THIS RUN:', LEFT_OUT[0], 'videos. Run this notebook once more with them attached.')'''
    return [
        md('''
# Mnemo evaluation: hands, objects and pictures of the test videos

Our small models do not look at the videos themselves. They read two kinds of numbers: where hands and objects are, five
times a second, and what the whole picture looks like, twice a second. This notebook makes those numbers for the kitchen
and home test videos (TODO F5). No model is trained and no result is shown. The Charades-Ego test videos are done on the
laptop.

**Settings (right panel):** Accelerator **None** (this costs no GPU hours), Internet **On**. The code comes from GitHub by
itself.

**Input:** the kitchen videos (**engram-epic-test**), the home videos (**engram-adl**), or both. The notebook does the ones
that are attached, so they can also be done in two runs.

**How to run:** Save Version → **Save & Run All (Commit)**. You can close the browser. When it has finished, download the
zip file from **Output**: `test_features_kitchen_0.zip`, `test_features_home_0.zip` or `test_features_kitchen_home_0.zip`.

**If it says NOT COMPLETE at the end:** add this notebook's output as input and run it once more. Finished work is kept.

*Made by `tools/make_notebooks.py`: change that file, not this notebook.*
'''),
        code('''
SHARES = 1          # how many notebooks share the work
SHARE = 0           # this notebook: 0 .. SHARES-1
HOURS = 10.5        # Kaggle stops a run after 12 hours: nothing new is started after this time
import time
T0 = time.time()
'''),
        checks(which, gpu="", epic=""),
        setup(DETECTORS),
        code('''
# 3. THE DETECTORS ARE THE FROZEN ONES (evaluation/frozen.json), and so is the code that uses them
from modules.hand_detector import ensure_hand_model
from modules.object_detector import ObjectDetector
ensure_hand_model()
ObjectDetector(any_object=True)                                   # fetches yolov8n.pt once, before the processes start
from evaluation.freeze import check as frozen_check
different = frozen_check()
assert not different, 'This is not the frozen system:\\n' + '\\n'.join(different)
print('hand and object detectors, and the code, are as frozen')
'''),
        code('''
# 4. VIDEOS of this share
from evaluation.recording import load_recording
from model.perception_store import seconds, split, stage_entries
from tools.fetch_epic_sets import link_pieces
mine = split(stage_entries('test', '', SETS), SHARES, SHARE)
EPIC, ADL, FLAT = '/tmp/epic', '/tmp/adl', '/tmp/flat'
print(link_pieces('/kaggle/input', EPIC), 'EPIC pieces found')
os.makedirs(f'{ADL}/videos', exist_ok=True)
os.makedirs(FLAT, exist_ok=True)
for r, d, fs in os.walk('/kaggle/input', followlinks=True):
    for f in fs:
        if f.startswith('P_') and f.endswith('.MP4') and not os.path.exists(f'{ADL}/videos/{f}'):
            os.symlink(os.path.join(r, f), f'{ADL}/videos/{f}')
ROOTS = {'epic': EPIC, 'charades': '/tmp/none', 'adl': ADL}
json.dump(ROOTS, open('/tmp/roots.json', 'w'))
files = sorted({p.file for x in mine for p in load_recording(x['entry'], ROOTS).parts})
missing = [f for f in files if not os.path.exists(f)]
assert not missing, f'{len(missing)} videos are missing. First ones: {missing[:5]}'
for f in files:                                                    # one folder with exactly this share's videos
    if not os.path.exists(f'{FLAT}/{os.path.basename(f)}'):
        os.symlink(os.path.realpath(f), f'{FLAT}/{os.path.basename(f)}')
print(f'share {SHARE} of {SHARES}: {len(mine)} recordings, {len(files)} videos')
'''),
        code('''
# 5. WHAT AN EARLIER RUN ALREADY MADE (only if its output is attached as input)
NAME = f"test_features_{'_'.join(RUN)}_{SHARE}"
OUT = f'{WORK}/{NAME}'
os.makedirs(f'{OUT}/clip', exist_ok=True)
kept = 0
for r, d, fs in os.walk('/kaggle/input', followlinks=True):
    for f in fs:
        if f.endswith('.npz') and not f.endswith('.part.npz') and '/test_features_' in r + '/':
            dst = f"{OUT}/{r.split('/test_features_', 1)[1].split('/', 1)[1]}/{f}"
            if not os.path.exists(dst):
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                shutil.copy(os.path.join(r, f), dst)
                kept += 1
print(kept, 'files from an earlier run')
N = os.cpu_count()
def follow(name, cmds, done, total, env=None):
    """Run the commands together, each with its own log file; how much is done every 10 minutes."""
    t, logs = time.time(), [f'{WORK}/{name}_{i}.log' for i in range(len(cmds))]
    procs = [subprocess.Popen(c, cwd=CODE, env=env, stdout=open(l, 'a'), stderr=subprocess.STDOUT) for c, l in zip(cmds, logs)]
    while any(p.poll() is None for p in procs):
        for _ in range(60):
            time.sleep(10)
            if all(p.poll() is not None for p in procs):
                break
        print(f'{(time.time() - t) / 60:4.0f} min: {done()} of {total} {name}', flush=True)
    for p, l in zip(procs, logs):
        lines = [x for x in open(l, errors='replace').read().splitlines() if x.strip()]
        bad = [x for x in lines if 'MISSING' in x or 'DEADLINE' in x] or (lines[-12:] if p.returncode else [])
        if bad:
            print(f'{os.path.basename(l)}, exit code {p.returncode}:\\n  ' + '\\n  '.join(bad[-12:]))
def minutes_left():
    return max(1, round(HOURS * 60 - (time.time() - T0) / 60))
'''),
        code('''
# 6. PICTURES (about an hour)
names = sorted(os.path.splitext(f)[0] for f in os.listdir(FLAT))
json.dump(names, open('/tmp/order.json', 'w'))
follow('pictures', [[sys.executable, '-m', 'intake.pictures', '--videos', FLAT, '--order', '/tmp/order.json',
                     '--out', f'{OUT}/clip', '--workers', str(max(1, N // 2))]],
       lambda: sum(os.path.exists(f'{OUT}/clip/{n}.npz') for n in names), len(names))
'''),
        code('''
# 7. HANDS AND OBJECTS (several hours): one process per processor core, one thread each
def command(i, n, out, *extra):
    return [sys.executable, '-u', '-m', 'model.perception_store', '--stage', 'test', '--sets', *SETS, '--roots', '/tmp/roots.json',
            '--share', f'{SHARE}/{SHARES}', '--proc', f'{i}/{n}', '--out', out, *extra]
BASE = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', YOLO_VERBOSE='False')
ENV = None                                                         # the detector once crashed on Kaggle: try it first
for name, extra in (('normal', {}), ('without oneDNN', {'MNEMO_NO_MKLDNN': '1'}),
                    ('without oneDNN, basic CPU instructions', {'MNEMO_NO_MKLDNN': '1', 'ATEN_CPU_CAPABILITY': 'default'})):
    shutil.rmtree('/tmp/try', ignore_errors=True)
    r = subprocess.run(command(0, 1, '/tmp/try', '--limit', '1'), cwd=CODE, env=dict(BASE, **extra), capture_output=True, text=True)
    ok = r.returncode == 0 and len(glob.glob('/tmp/try/*/*.npz')) == 1
    print(f'{name}: ' + ('works' if ok else f'failed (exit code {r.returncode})\\n' + (r.stdout + r.stderr)[-1200:]))
    if ok:
        ENV = dict(BASE, **extra)
        break
assert ENV is not None, 'The detector does not run here: send a screenshot of the text above'
hands = lambda: sum(os.path.exists(f"{OUT}/{x['set']}/{x['id']}.npz") for x in mine)
follow('hands', [command(i, N, OUT, '--deadline-min', str(minutes_left())) for i in range(N)], hands, len(mine), ENV)
'''),
        code('''
# 8. CHECK EVERY FILE, AND ONE FILE TO DOWNLOAD
r = subprocess.run([sys.executable, '-m', 'tools.check_features', '--stage', 'test', '--sets', *SETS, '--stores', OUT,
                    '--pictures', f'{OUT}/clip', '--share', f'{SHARE}/{SHARES}'], cwd=CODE, capture_output=True, text=True)
print(r.stdout[-6000:], r.stderr[-1500:])
shutil.make_archive(OUT, 'zip', OUT)
print(f'{NAME}.zip', round(os.path.getsize(f'{OUT}.zip') / 1e6), 'MB')
print(f"\\nALL DONE for the {' and '.join(RUN)} videos" if r.returncode == 0 else
      '\\nNOT COMPLETE. Add this output as input and run once more.')
if LEFT_OUT:
    print(f'Still to do in another run: the {LEFT_OUT[0]} videos')
'''),
    ]


def main():
    cpu = dict(META, kaggle=dict(META["kaggle"], accelerator="none", isGpuEnabled=False))
    for kind in [*KINDS, "writer", "test_features"]:
        own = {"writer": writer_cells, "test_features": test_features_cells}
        nb = {"cells": own[kind]() if kind in own else cells(kind), "metadata": cpu if kind == "test_features" else META,
              "nbformat": 4, "nbformat_minor": 5}
        path = os.path.join(ROOT, "colab", f"{kind}.ipynb")
        with open(path, "w") as f:
            json.dump(nb, f, indent=1)
            f.write("\n")
        print("wrote", os.path.relpath(path, ROOT))


if __name__ == "__main__":
    main()
