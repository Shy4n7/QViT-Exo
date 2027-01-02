import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import shared_hunt


def run(*args, cwd):
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True)


@pytest.fixture
def machines(tmp_path, monkeypatch):
    """Two clones of one repository with an empty shared list; switch(name) works on one of them."""
    origin, seed = tmp_path / "origin.git", tmp_path / "seed"
    run("init", "-q", "--bare", str(origin), cwd=tmp_path)
    run("init", "-q", "-b", "main", str(seed), cwd=tmp_path)
    for key, value in (("user.name", "Test"), ("user.email", "test@example.com"), ("commit.gpgsign", "false")):
        run("config", key, value, cwd=seed)
    run("commit", "-q", "--allow-empty", "-m", "start", cwd=seed)
    run("push", "-q", str(origin), "main", f"main:{shared_hunt.BRANCH}", cwd=seed)
    for name in ("github", "laptop"):
        run("clone", "-q", "-b", "main", str(origin), str(tmp_path / name), cwd=tmp_path)
        for key, value in (("user.name", "Test"), ("user.email", "test@example.com"), ("commit.gpgsign", "false")):
            run("config", key, value, cwd=tmp_path / name)

    def switch(name):
        monkeypatch.setattr(shared_hunt, "ROOT", tmp_path / name)
        monkeypatch.setattr(shared_hunt, "LOG", tmp_path / name / ".hunt-log")

    monkeypatch.setattr(shared_hunt.time, "sleep", lambda s: None)
    return switch


def stars(*tics):
    return pd.DataFrame({"tic": tics, "pool": "recent"})


def batch(machine, passed=0):
    return {"machine": machine, "pool": "recent", "judge": "models", "dips": 4, "passed": passed, "minutes": 1.5}


def shared_list():
    shared_hunt.refresh_log()
    return shared_hunt.read_csv(shared_hunt.LOG / "stars_searched.csv", shared_hunt.STAR_COLUMNS)["tic"].tolist()


def test_both_machines_add_to_one_list_without_repeats(machines):
    machines("laptop")
    shared_hunt.save("first", stars(1, 2), batch=batch("laptop"))
    machines("github")
    totals = shared_hunt.save("second", stars(2, 3).assign(ra=[20.0, 30.0]), batch=batch("github", passed=1))
    assert totals["stars"] == 3 and totals["signals_to_look_at"] == 1
    assert set(totals["last_search"]) == {"laptop", "github"}
    machines("laptop")
    assert shared_list() == [1, 2, 3]
    assert pd.read_csv(shared_hunt.LOG / "stars_searched.csv")["ra"].tolist()[1:] == [20.0, 30.0]  # the gap of star 2 was filled
    batches = pd.read_csv(shared_hunt.LOG / "batches.csv")
    assert batches[["machine", "stars", "passed"]].values.tolist() == [["laptop", 2, 0], ["github", 2, 1]]


def signals(*rows):
    return pd.DataFrame([{"tic": tic, "period": 16.78167, "depth_ppm": 673.0, "model_prob": prob, "failed": "sde>=8"} for tic, prob in rows]).reindex(columns=shared_hunt.SIGNAL_COLUMNS)


def test_the_closest_call_of_a_night_is_kept(machines):
    machines("github")
    first = shared_hunt.save("first", stars(1, 2), signals((1, 0.3), (2, None)), batch("github"))
    assert (first["closest"]["tic"], first["closest"]["model_prob"]) == (1, 0.3)
    assert shared_hunt.save("second", stars(3), signals((3, 0.1)), batch("github"))["closest"]["tic"] == 1
    assert shared_hunt.save("third", stars(4), signals((4, 0.34)), batch("github"))["closest"]["tic"] == 4


def test_the_closest_call_of_the_night_before_is_forgotten():
    old = {"at": "2026-12-26T22:10:00+00:00", "tic": 1, "model_prob": 0.3}
    assert shared_hunt.closest(old, None, "2026-12-26T22:15:00+00:00") == old
    assert shared_hunt.closest(old, None, "2026-12-27T22:10:00+00:00") is None
    assert shared_hunt.closest(old, signals((2, None)), "2026-12-27T22:10:00+00:00") is None
    assert shared_hunt.closest(old, signals((2, 0.02)), "2026-12-27T22:10:00+00:00")["tic"] == 2


def test_a_save_that_loses_the_race_keeps_the_stars_of_both(machines, monkeypatch):
    machines("laptop")
    shared_hunt.save("first", stars(1))
    refresh, raced = shared_hunt.refresh_log, []

    def refresh_then_lose():
        refresh()
        if not raced:
            raced.append(True)
            machines("github")
            monkeypatch.setattr(shared_hunt, "refresh_log", refresh)
            shared_hunt.save("faster", stars(2))
            machines("laptop")

    monkeypatch.setattr(shared_hunt, "refresh_log", refresh_then_lose)
    shared_hunt.save("slower", stars(3))
    assert raced and sorted(shared_list()) == [1, 2, 3]


def test_earlier_lists_are_added_once(machines, tmp_path):
    machines("laptop")
    for name, tics in (("a", (1, 2)), ("b", (2, 3))):
        (tmp_path / "old" / name).mkdir(parents=True)
        stars(*tics).to_csv(tmp_path / "old" / name / "stars_searched.csv", index=False)
    shared_hunt.add_lists([tmp_path / "old", tmp_path / "missing"])
    shared_hunt.add_lists([tmp_path / "old"])
    assert shared_list() == [1, 2, 3]


def test_signals_that_pass_stay_out_of_the_public_log(tmp_path):
    signals = pd.DataFrame({"tic": [111111111, 222222222, 333333333, 222222222], "period": 2.0, "snr": [9, 5, 9, 6],
                            "passed": [True, False, True, False], "failed": ["", "sde>=8", "", "snr>=7.1"]})
    signals.to_csv(tmp_path / "all_signals.csv", index=False)
    signals[signals["passed"]].assign(list=["worth a look", "ruled out"]).to_csv(tmp_path / "candidates.csv", index=False)
    look, rejected = shared_hunt.split_signals(tmp_path)
    assert look["tic"].tolist() == [111111111]
    assert sorted(rejected["tic"]) == [222222222, 333333333]  # one signal per star, so a missing second one gives nothing away
    assert rejected.set_index("tic")["snr"][222222222] == 6
    assert "111111111" not in shared_hunt.hide_stars("WARNING repeat check failed TIC 111111111: x")


@pytest.mark.parametrize("candidates", ["\n", "tic,passed\n"])
def test_a_batch_without_candidates(tmp_path, candidates):
    (tmp_path / "candidates.csv").write_text(candidates)
    (tmp_path / "all_signals.csv").write_text(candidates)
    look, rejected = shared_hunt.split_signals(tmp_path)
    assert look.empty and rejected.empty


def fake_hunt(tics):
    def search(pool, n, seed, out, extra):
        (out / "plots").mkdir()
        (out / "plots" / f"TIC{tics[0]}_s86_P2.500.png").write_bytes(b"plot")
        stars(*tics).to_csv(out / "stars_searched.csv", index=False)
        row = {"tic": tics[0], "period": 2.5, "t0": 1.0, "depth_ppm": 900.0, "dur_h": 2.0, "snr": 9.0, "failed": "", "passed": True,
               "list": "worth a look", "repeats": None, "double_star_signs": "none seen"}
        pd.DataFrame([row]).to_csv(out / "all_signals.csv", index=False)
        pd.DataFrame([row]).to_csv(out / "candidates.csv", index=False)
        return True
    return search


def test_a_passing_signal_gets_a_private_draft_with_its_plot(machines, monkeypatch, tmp_path):
    machines("github")
    drafts = []
    monkeypatch.setattr(shared_hunt, "draft", lambda tag, title, notes, files: drafts.append((tag, notes.read_text(), [Path(f).name for f in files])))
    monkeypatch.setattr(shared_hunt, "search", fake_hunt([123456789, 5]))
    monkeypatch.setattr(sys, "argv", ["x", "--machine", "github", "--stars", "2", "--keep", str(tmp_path / "keep")])
    shared_hunt.main()
    (tag, text, files), = drafts
    assert tag == "signal-TIC123456789_P2.500" and "TIC123456789_s86_P2.500.png" in files
    assert "not a planet candidate until" in text and "Signs of a second star: none seen" in text
    assert json.loads((shared_hunt.LOG / "totals.json").read_text())["signals_to_look_at"] == 1
    monkeypatch.setattr(sys, "argv", ["x", "--machine", "github", "--not-within", "12"])
    monkeypatch.setattr(shared_hunt, "search", None)  # must not be called again tonight
    shared_hunt.main()


def test_a_batch_whose_draft_fails_on_github_is_not_saved(machines, monkeypatch, tmp_path):
    machines("github")

    def fail(*args):
        raise subprocess.CalledProcessError(1, ["gh", "TIC123456789"])

    monkeypatch.setattr(shared_hunt, "draft", fail)
    monkeypatch.setattr(shared_hunt, "search", fake_hunt([123456789]))
    monkeypatch.setattr(sys, "argv", ["x", "--machine", "github", "--stars", "1", "--keep", str(tmp_path / "keep")])
    with pytest.raises(SystemExit) as stopped:
        shared_hunt.main()
    assert "123456789" not in str(stopped.value)
    assert shared_list() == []


def test_the_notice_says_unknown_if_gaia_could_not_be_asked(monkeypatch, tmp_path):
    from tess_hunt import binaries

    quiet = {"ruwe": 1.0, "non_single": 0, "rv_amplitude": 3.0, "rv_misfit": 0.5, "rv_constant_probability": 0.6, "rv_visits": 20, "rv_teff": 5500}
    monkeypatch.setattr(binaries, "fetch_eclipsing", lambda stars: pd.DataFrame(columns=["target", "distance", "name", "period"]))
    monkeypatch.setattr(binaries, "fetch_gaia", lambda stars: pd.DataFrame([quiet], index=[1]))  # no answer for star 2
    candidates = pd.DataFrame({"tic": [1, 2], "ra": 0.0, "dec": 0.0, "period": 2.5, "depth_ppm": 900.0, "snr": 9.0, "model_prob": 0.9})
    binaries.add_lists(candidates).to_csv(tmp_path / "candidates.csv", index=False)
    (tmp_path / "all_signals.csv").write_text("tic,passed\n")
    notices = {s["tic"]: shared_hunt.notice(s) for _, s in shared_hunt.split_signals(tmp_path)[0].iterrows()}
    assert "Signs of a second star: none seen" in notices[1]
    assert "Signs of a second star: unknown" in notices[2]


def test_the_notice_names_the_checks_that_got_no_answer(monkeypatch, tmp_path):
    from tess_hunt import binaries, neighbours

    def offline(*args):
        raise OSError("offline")

    def notices():
        candidates = pd.DataFrame({"tic": [1], "ra": 0.0, "dec": 0.0, "period": 2.5, "depth_ppm": 900.0, "snr": 9.0, "model_prob": 0.9})
        binaries.add_lists(neighbours.add_neighbour_check(candidates)).to_csv(tmp_path / "candidates.csv", index=False)
        return shared_hunt.notice(shared_hunt.split_signals(tmp_path)[0].iloc[0])

    (tmp_path / "all_signals.csv").write_text("tic,passed\n")
    for module, name in ((binaries, "fetch_gaia"), (binaries, "fetch_eclipsing"), (neighbours, "fetch_neighbours")):
        monkeypatch.setattr(module, name, offline)
    assert "Checks without an answer: neighbouring stars, signs of a second star, known double stars" in notices()
    monkeypatch.setattr(binaries, "fetch_eclipsing", lambda stars: pd.DataFrame(columns=["target", "distance", "name", "period"]))
    monkeypatch.setattr(neighbours, "fetch_neighbours", lambda stars: pd.DataFrame({"target": [1], "neighbour": [1], "distance": [0.0], "tmag": [10.0]}))
    assert "Checks without an answer: signs of a second star\n" in notices()
    quiet = {"ruwe": 1.0, "non_single": 0, "rv_amplitude": 3.0, "rv_misfit": 0.5, "rv_constant_probability": 0.6, "rv_visits": 20, "rv_teff": 5500}
    monkeypatch.setattr(binaries, "fetch_gaia", lambda stars: pd.DataFrame([quiet], index=[1]))
    assert "Checks without an answer" not in notices()
