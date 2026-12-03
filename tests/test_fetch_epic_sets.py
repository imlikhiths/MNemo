# tools/fetch_epic_sets.py: pieces in 1-minute chunks, shared fairly over accounts, chunks joined back exactly.
import subprocess

from tools.fetch_epic_sets import chunks_of, join, pieces, share
from tools.fetch_epic_windows import duration


def test_every_piece_once_with_its_part():
    ps = pieces()
    assert len({(p["sub"], p["name"]) for p in ps}) == len(ps) == 704
    hours = {k: sum(p["length"] for p in ps if p["part"] == k) / 3600 for k in ("val", "test", "train")}
    assert round(hours["val"], 1) == 2.0 and round(hours["test"], 1) == 5.6 and round(hours["train"], 1) == 8.7


def test_chunks_cover_the_piece_and_a_tiny_remainder_joins_the_last_chunk():
    p = {"sub": "sessions", "name": "X_e183.00", "video": "X", "start": 0.0, "length": 183.0, "part": "val"}
    cs = chunks_of(p)
    assert [(c["start"], c["length"]) for c in cs] == [(0.0, 60.0), (60.0, 60.0), (120.0, 63.0)]
    assert cs[0]["rel"] == "chunks/sessions/X_e183.00__c000.mp4"
    one = chunks_of({"sub": "clips", "name": "Y_w5", "video": "Y", "start": 5.0, "length": 60.0, "part": "test"})
    assert [(c["start"], c["length"], c["rel"]) for c in one] == [(5.0, 60.0, "clips/Y_w5.mp4")]


def test_share_is_balanced_and_complete():
    ps = [p for p in pieces() if p["part"] == "train"]
    parts = [share(ps, 3, k) for k in range(3)]
    names = [p["name"] for part in parts for p in part]
    assert sorted(names) == sorted(p["name"] for p in ps)
    loads = [sum(p["length"] for p in part) for part in parts]
    assert max(loads) - min(loads) <= 60.0


def _clip(path, seconds):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc=size=64x48:rate=10:duration={seconds}",
                    "-c:v", "libx264", "-preset", "veryfast", str(path)], check=True)


def test_join_puts_chunks_together_and_checks_the_length(tmp_path):
    p = {"sub": "sessions", "name": "Z_e130.00", "video": "Z", "start": 0.0, "length": 130.0, "part": "val"}
    cs = chunks_of(p)
    for c in cs:
        (tmp_path / c["rel"]).parent.mkdir(parents=True, exist_ok=True)
        _clip(tmp_path / c["rel"], c["length"])
    (tmp_path / "sessions").mkdir(exist_ok=True)
    assert join(str(tmp_path), p)
    assert abs(duration(str(tmp_path / "sessions" / "Z_e130.00.mp4")) - 130.0) < 0.5
    assert not any((tmp_path / c["rel"]).exists() for c in cs)                 # chunks removed after joining


def test_join_waits_for_missing_chunks(tmp_path):
    p = {"sub": "sessions", "name": "W_e130.00", "video": "W", "start": 0.0, "length": 130.0, "part": "val"}
    c0 = chunks_of(p)[0]
    (tmp_path / c0["rel"]).parent.mkdir(parents=True, exist_ok=True)
    _clip(tmp_path / c0["rel"], 60)
    (tmp_path / "sessions").mkdir()
    assert not join(str(tmp_path), p)


def test_link_pieces_finds_them_in_folders_and_in_a_zip(tmp_path):
    import zipfile

    from tools.fetch_epic_sets import link_pieces
    clip = next(p for p in pieces() if p["sub"] == "clips")["name"] + ".mp4"
    train = next(p for p in pieces() if p["sub"] == "train")["name"] + ".mp4"
    (tmp_path / "in" / "any" / "folder").mkdir(parents=True)
    (tmp_path / "in" / "any" / "folder" / clip).write_bytes(b"a")
    with zipfile.ZipFile(tmp_path / "in" / "epic_train_0.zip", "w") as z:
        z.writestr("train/" + train, b"bb")
    assert link_pieces(str(tmp_path / "in"), str(tmp_path / "out")) == 2
    assert (tmp_path / "out" / "clips" / clip).read_bytes() == b"a" and (tmp_path / "out" / "train" / train).read_bytes() == b"bb"
