# evaluation/freeze.py
# The system freeze (docs/evaluation_plan.md, section 8 and amendment A1; TODO E3). evaluation/frozen.json holds every
# value, prompt, model file and code file that decides a result. From then on nothing is tuned.
#
#   python -m evaluation.freeze                     compare the project with the freeze; lists every difference
#   python -m evaluation.freeze --write "why"       freeze the project as it is now (a later one needs an amendment)
#
# The runs on test recordings (evaluation/run_diaries.py, evaluation/run_answers.py) do not start when anything differs.

import argparse
import hashlib
import json
import os
from datetime import date

import config as C

FROZEN = os.path.join(C.ROOT, "evaluation", "frozen.json")
CODE = ["config.py",
        # the diary
        "modules/vlm_logger.py", "modules/state_memory.py", "modules/state_memory.json", "evaluation/diary_runner.py",
        "evaluation/run_diaries.py", "evaluation/recording.py", "modules/types.py", "tools/fetch_epic_sets.py",
        # answering
        "query/coverage_qa.py", "query/ask.py", "query/time_phrases.py", "query/llm_qa.py", "search/rank.py",
        "modules/text_embed.py", "evaluation/qa_baselines.py",
        "evaluation/run_answers.py", "evaluation/typed.py",
        # choosing moments
        "evaluation/window_choice.py", "evaluation/selectors.py", "evaluation/gate_g1.py", "model/small_tcn.py",
        "model/architecture.py", "model/train.py", "model/train_small.py", "modules/landmarks.py", "model/perception_store.py", "modules/perception.py", "modules/ego_motion.py",
        "modules/hand_detector.py", "modules/object_detector.py", "modules/features.py", "intake/pictures.py",
        # questions, truth and scoring
        "evaluation/questions.py", "evaluation/truth.py", "evaluation/found.py", "evaluation/luck.py",
        "evaluation/log_accuracy.py", "evaluation/state_probes.py", "evaluation/final_analysis.py", "evaluation/alerts.py", "evaluation/cost.py",
        "evaluation/human/judge_answers.py",
        # which recordings, and what is run on them
        "evaluation/jobs.py", "evaluation/jobs/test.json",
        "evaluation/sets/epic_test_clips.json", "evaluation/sets/epic_sessions.json",
        "evaluation/sets/charades_sessions.json", "evaluation/sets/adl_sessions.json", "evaluation/sets/adl_lengths.json"]
# Loaded by the runs but not frozen, with the reason (tests/test_freeze.py finds every file the runs load)
FREE = {"evaluation/freeze.py": "this check",
        "tools/version.py": "only names the versions in every result",
        "evaluation/sets.py": "made the lists of recordings, which are frozen themselves",
        "intake/charades.py": "made the lists of recordings", "tools/fetch_epic_windows.py": "made the lists and cut the videos",
        "model/extract_features.py": "features of the draft's old model", "model/data.py": "training of the draft's old model",
        "model/metrics.py": "training of the draft's old model", "intake/features.py": "hand features for intake, not used (A0.10)",
        "modules/storage.py": "the app's database", "modules/video_source.py": "the app's video reader",
        "writer/data.py": "our own diary writer, not used (A0.8)"}
# not in git (only on the laptop): checked where they exist
MODELS = ["models/small/gate_seed0.pt", "models/small/intake_pictures_seed1.pt", "models/hoi_tcn.pt",
          "hand_landmarker.task", "yolov8n.pt"]
PACKAGES = {"transformers": "4.57.6", "sentence-transformers": "5.7.0", "torch": "2.11.0"}      # of the validation runs


def sha(data: bytes | str) -> str:
    return hashlib.sha256(data.encode() if isinstance(data, str) else data).hexdigest()


def file_sha(rel: str) -> str | None:
    path = os.path.join(C.ROOT, rel)
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        return sha(f.read())


PEOPLE_FILES = {"questions_file": "evaluation/sets/human_questions.json",    # the writers' questions (H1, kit.py)
                "moments_file": "evaluation/sets/human_moments.json"}        # the two judges' merged answers (H2)
TYPED_JOBS = "evaluation/jobs/test-typed.json"                              # their questions as GPU jobs (A3)


def jobs_sha(rel: str) -> str | None:
    """Fingerprint of a job file without the windows our models choose (added later by evaluation/window_choice.py);
    None while the file does not exist."""
    path = os.path.join(C.ROOT, rel)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        jobs = json.load(f)["jobs"]
    return sha(json.dumps([{k: j[k] for k in sorted(j) if k != "chosen"} for j in jobs], sort_keys=True))


def questions_sha() -> str:
    """Fingerprint of the test questions made by rules. The windows our small models choose are added to the same file
    later (evaluation/window_choice.py), so they do not count."""
    with open(os.path.join(C.ROOT, "evaluation", "jobs", "test-answers.json")) as f:
        jobs = json.load(f)["jobs"]
    return sha(json.dumps([{k: j[k] for k in sorted(j) if k != "chosen"} for j in jobs], sort_keys=True))


def settings() -> dict:
    """Every value that decides a result, in words a person can check against the plan."""
    from evaluation import qa_baselines as B
    from evaluation import run_answers as R
    from evaluation import window_choice as W
    from evaluation.diary_runner import prompt_text
    from evaluation.selectors import HEARTBEAT_WINDOWS
    from query import ask, coverage_qa as Q
    from query.llm_qa import PROMPT
    v = C.VLM_PROMPT_VERSION
    return {
        "describer": {"model": C.VLM_MODEL, "version": C.MODEL_VERSIONS[C.VLM_MODEL], "window_s": C.VLM_WINDOW_S,
                      "frames": C.VLM_FRAMES, "frame_width": C.VLM_FRAME_W, "max_new_tokens": C.VLM_MAX_NEW_TOKENS,
                      "max_actions": C.VLM_MAX_ACTIONS, "greedy": True, "prompt": v,
                      "prompt_sha": {style: sha(prompt_text(style, C.VLM_FRAMES, C.VLM_WINDOW_S, ["fridge", "tap"], v))
                                     for style in ("states-nocheck", "states", "states-neutral", "actions")}},
        "answering": {"model": C.VLM_MODEL, "max_new_tokens": R.MAX_TOKENS, "together": R.TOGETHER,
                      "prompt_sha": {"yes_no": sha(Q._INTRO + Q._YESNO), "when": sha(Q._INTRO + Q._WHEN), "free": sha(PROMPT),
                                     "direct": sha(B._DIRECT_INTRO + B._DIRECT_YESNO + B._DIRECT_WHEN)},
                      "diary_lines": Q.MAX_ROWS, "diary_lines_free_answer": ask.FREE_LINES,
                      "search": {"model": C.TEXT_EMBED_MODEL, "version": C.MODEL_VERSIONS[C.TEXT_EMBED_MODEL], "fusion_k": C.FUSION_K},
                      "cant_tell_share_not_filmed": Q.MIN_UNSEEN, "medicine_no_is_cant_tell": True,
                      "captions_max_chars": B.LLOVI_MAX_CHARS, "direct_pictures": [B.PICTURES, B.PICTURES_UPRIGHT]},
        "chosen_moments": {"action_model": W.GATE_MODEL, "action_threshold": W.GATE_THRESHOLD, "detector": W.DETECTOR_MODEL,
                           "detector_threshold": W.DETECTOR_THRESHOLD, "heartbeat_windows": HEARTBEAT_WINDOWS,
                           "draft_trigger_threshold": C.GATE_THRESHOLD},
        "test_questions_sha": questions_sha(), "packages": PACKAGES,
        # the people's files: None until they arrive (A3); then they are frozen with an amendment before any test run
        "people": {**{k: file_sha(f) for k, f in PEOPLE_FILES.items()}, "typed_jobs_sha": jobs_sha(TYPED_JOBS)}}


def now() -> dict:
    return {"settings": json.loads(json.dumps(settings())), "code": {f: file_sha(f) for f in CODE},
            "models": {f: file_sha(f) for f in MODELS}}


def _flat(d: dict, at: str = "") -> dict:
    out = {}
    for k, v in d.items():
        out |= _flat(v, f"{at}{k} / ") if isinstance(v, dict) else {at + k: v}
    return out


def differences(frozen: dict, current: dict) -> list[str]:
    """What is not as it was frozen. A model file that is not on this computer is no difference."""
    a, b, out = _flat(frozen), _flat(current), []
    for k in sorted(a.keys() | b.keys()):
        if a.get(k) != b.get(k) and not (k.startswith("models / ") and b.get(k) is None):
            short = lambda x: str(x)[:16]
            out.append(f"{k}: frozen {short(a.get(k))}, now {short(b.get(k))}")
    return out


def check() -> list[str]:
    if not os.path.exists(FROZEN):
        return ["nothing is frozen yet (evaluation/frozen.json is missing)"]
    with open(FROZEN) as f:
        d = json.load(f)
    return differences({k: d[k] for k in ("settings", "code", "models")}, now())


def other_packages() -> list[str]:
    """Packages whose version here is not that of the validation runs. Kaggle changes its own from time to time, so this
    is said, not forbidden; every result also names its versions (tools/version.py)."""
    from importlib.metadata import PackageNotFoundError, version
    out = []
    for name, want in PACKAGES.items():
        try:
            have = version(name).split("+")[0]
        except PackageNotFoundError:
            have = "missing"
        if have != want:
            out.append(f"{name} is {have}, the validation runs had {want}")
    return out


def stop_unless_frozen(jobs: list[dict]):
    """Called by the runs: test recordings are only run with the frozen system."""
    for note in other_packages():
        print("NOTE:", note, flush=True)
    if not any(j["rec"].get("role") == "test" for j in jobs):
        return
    if diff := check():
        raise SystemExit("These are TEST recordings, and the system differs from the freeze:\n  " + "\n  ".join(diff)
                         + "\nGo back to the frozen code, or write an amendment and freeze again.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", metavar="WHY", help="freeze the project as it is now")
    a = ap.parse_args()
    if not a.write:
        diff = check()
        print("\n".join(diff) if diff else "Everything is as it was frozen.")
        raise SystemExit(1 if diff else 0)
    current = now()
    missing = [f for part in ("code", "models") for f, h in current[part].items() if h is None]
    assert not missing, f"not found: {missing}"
    history = []
    if os.path.exists(FROZEN):
        with open(FROZEN) as f:
            old = json.load(f)
        history = old["history"] + [{"changed": differences({k: old[k] for k in current}, current)}]
    history.append({"on": date.today().isoformat(), "why": a.write})
    with open(FROZEN, "w") as f:
        json.dump({"history": history, **current}, f, indent=1)
        f.write("\n")
    print(f"frozen: {len(CODE)} code files, {len(MODELS)} model files, {len(_flat(current['settings']))} settings")


if __name__ == "__main__":
    main()
