"""Search new stars in small batches and share one list of searched stars between machines.

The list, the totals and the rejected signals are on the branch hunt-log, which is
checked out in .hunt-log/. Every batch reads the list first, leaves out its stars and
adds its own, so the nightly job on GitHub (.github/workflows/nightly-search.yml) and
the laptop (big_search.bat) never repeat each other, and stopping loses one batch at most.

A signal that passes every check becomes a draft release with its plot. Only people
who can write to the repository see drafts; the public totals show just how many there are.

python scripts/shared_hunt.py --pools deep oldest --stars 1000 --gpu --workers 2
python scripts/shared_hunt.py --stars 0 --add-lists ../_bighunt results   # stars of earlier searches
python scripts/shared_hunt.py --stars 0 --send-models                     # models for the nightly job, as a draft
"""
from __future__ import annotations

import argparse
import ctypes
import json
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BRANCH, LOG = "hunt-log", ROOT / ".hunt-log"
MODELS, MODELS_TAG = ROOT / "models" / "tess", "hunt-models"
CACHE = ROOT / "data" / "shared_fits"
STAR_COLUMNS = ["tic", "ra", "dec", "pool", "sectors", "machine", "judge", "searched_on"]
BATCH_COLUMNS = ["at", "machine", "pool", "judge", "stars", "dips", "passed", "minutes"]
SIGNAL_COLUMNS = ["tic", "pool", "period", "t0", "depth_ppm", "dur_h", "snr", "model_prob", "failed"]
CLOSEST_COLUMNS = ["tic", "period", "depth_ppm", "model_prob", "failed"]
SAME_NIGHT = timedelta(hours=6)
RULED_OUT = "ruled out"
ONLINE_CHECKS = {"neighbour_dip_ppm": "neighbouring stars", "double_star_signs": "signs of a second star", "known_double_star": "known double stars"}
PUSH_ATTEMPTS = 6
MAX_FAILURES = 3
STAY_AWAKE = 0x80000001  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED


def git(*args: str, cwd: Path | None = None) -> str:
    return subprocess.run(["git", *args], cwd=cwd or ROOT, check=True, capture_output=True, text=True).stdout.strip()


def refresh_log() -> None:
    git("fetch", "-q", "origin", BRANCH)
    if (LOG / ".git").exists():
        git("reset", "-q", "--hard", git("rev-parse", "FETCH_HEAD"), cwd=LOG)
    else:
        git("worktree", "prune")
        git("worktree", "add", "-q", "--detach", str(LOG), "FETCH_HEAD")


def read_csv(path: Path, columns: list[str]) -> pd.DataFrame:
    """An empty table if the hunt had nothing to write."""
    try:
        return pd.read_csv(path).reindex(columns=columns)
    except (FileNotFoundError, pd.errors.EmptyDataError):
        return pd.DataFrame(columns=columns)


def read_totals() -> dict:
    path = LOG / "totals.json"
    return json.loads(path.read_text()) if path.exists() else {"stars": 0, "signals_to_look_at": 0, "last_search": {}}


def closest(best: dict | None, rejected: pd.DataFrame | None, now: str) -> dict | None:
    """The rejected signal of one night that the models liked most. The front page tells its story."""
    if best and datetime.fromisoformat(now) - datetime.fromisoformat(best["at"]) > SAME_NIGHT:
        best = None
    if rejected is None or not rejected["model_prob"].notna().any():
        return best
    top = rejected.loc[rejected["model_prob"].astype(float).idxmax(), CLOSEST_COLUMNS]
    if best and best["model_prob"] >= top["model_prob"]:
        return best
    return {"at": now, "tic": int(top["tic"]), "failed": str(top["failed"]), **{k: round(float(top[k]), 5) for k in ("period", "depth_ppm", "model_prob")}}


def merge(old: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    """Every star once; the first entry stays, and later ones only fill its gaps."""
    both = pd.concat([old, new], ignore_index=True) if len(old) else new
    return both.astype({"tic": "int64"}).groupby("tic", sort=False, as_index=False).first().reindex(columns=STAR_COLUMNS)


def save(message: str, stars: pd.DataFrame, rejected: pd.DataFrame | None = None, batch: dict | None = None) -> dict:
    """Add to the shared list. batch: BATCH_COLUMNS without at and stars. If the other machine was faster, start again from its version."""
    for attempt in range(PUSH_ATTEMPTS):
        refresh_log()
        table = merge(read_csv(LOG / "stars_searched.csv", STAR_COLUMNS), stars.reindex(columns=STAR_COLUMNS))
        table.to_csv(LOG / "stars_searched.csv", index=False, lineterminator="\n")
        if rejected is not None and len(rejected):
            path = LOG / "signals_rejected.csv"
            rejected.round(5).to_csv(path, mode="a", header=not path.exists(), index=False, lineterminator="\n")
        totals = read_totals()
        totals["stars"] = len(table)
        if batch:
            now = datetime.now(timezone.utc).isoformat(timespec="seconds")
            totals["signals_to_look_at"] += batch["passed"]
            totals["last_search"][batch["machine"]] = now
            totals["closest"] = closest(totals.get("closest"), rejected, now)
            path = LOG / "batches.csv"
            row = pd.DataFrame([{**batch, "at": now, "stars": len(stars)}], columns=BATCH_COLUMNS)
            row.to_csv(path, mode="a", header=not path.exists(), index=False, lineterminator="\n")
        (LOG / "totals.json").write_text(json.dumps(totals, indent=2) + "\n")
        git("add", "-A", cwd=LOG)
        if not git("status", "--porcelain", cwd=LOG):
            return totals
        git("commit", "-q", "-m", message, cwd=LOG)
        try:
            git("push", "-q", "origin", f"HEAD:{BRANCH}", cwd=LOG)
            return totals
        except subprocess.CalledProcessError as e:
            error = e.stderr
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"could not save to {BRANCH}: {error}")


def add_lists(folders: list[Path]) -> None:
    files = [f for folder in folders for f in sorted(folder.glob("**/stars_searched.csv"))]
    if not files:
        print("No earlier lists found in", *folders)
        return
    stars = pd.concat([read_csv(f, STAR_COLUMNS) for f in files], ignore_index=True)
    totals = save("Add the stars of earlier searches", stars.dropna(subset="tic").round({"ra": 4, "dec": 4}).assign(machine="", judge="earlier search"))
    print(f"{len(files)} earlier lists read. The shared list now has {totals['stars']:,} stars.")


def hide_stars(line: str) -> str:
    """Logs on GitHub are public, and the star of a signal that passes is not."""
    return re.sub(r"\d{6,}", "***", line)


def search(pool: str, n: int, seed: int, out: Path, extra: list[str]) -> bool:
    command = [sys.executable, "scripts/run_tess_hunt.py", "--pools", pool, "--per-pool", str(n), "--seed", str(seed), "--out", str(out),
               "--skip", str(LOG / "stars_searched.csv"), "--fits-cache", str(CACHE), *extra]
    with subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace") as run:
        for line in run.stdout:
            print(hide_stars(line), end="", flush=True)
    shutil.rmtree(CACHE, ignore_errors=True)
    return run.returncode == 0


def split_signals(out: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(signals to look at, the strongest rejected signal of each star in the columns of the log)

    One per star, because the search finds two: a star with only one rejected signal would give away that its other one passed.
    """
    try:
        candidates = pd.read_csv(out / "candidates.csv")
    except pd.errors.EmptyDataError:
        candidates = pd.DataFrame()
    named = candidates["list"] if len(candidates) else pd.Series(dtype=object)  # the hunt adds the column only if something passed
    look, ruled_out = candidates[named != RULED_OUT], candidates[named == RULED_OUT]
    signals = read_csv(out / "all_signals.csv", [*SIGNAL_COLUMNS, "passed"])
    failed = signals[signals["passed"] != True]  # noqa: E712
    rejected = [t.reindex(columns=SIGNAL_COLUMNS) for t in (failed, ruled_out.assign(failed=RULED_OUT)) if len(t)]
    if not rejected:
        return look, pd.DataFrame(columns=SIGNAL_COLUMNS)
    return look, pd.concat(rejected, ignore_index=True).sort_values("snr", ascending=False).drop_duplicates("tic")


def notice(signal: pd.Series) -> str:
    def value(name, text="{}", missing="unknown"):
        return missing if pd.isna(signal.get(name)) else text.format(signal[name])

    unanswered = ", ".join(check for name, check in ONLINE_CHECKS.items() if pd.isna(signal.get(name)))
    return "\n".join([
        "**A signal to look at.** It passed the automatic checks. Most signals like this turn out to be false alarms, "
        "so it is not a planet candidate until a person has looked at it.", "",
        f"- Star: [TIC {signal['tic']}](https://exofop.ipac.caltech.edu/tess/target.php?id={signal['tic']})",
        f"- Period: {signal['period']:.5f} days", f"- Depth: {signal['depth_ppm']:.0f} ppm", f"- Signal strength (SNR): {signal['snr']:.1f}",
        f"- List: {value('list')}", f"- Model score: {value('model_prob', '{:.2f}')}", f"- Dips repeat in other sectors: {value('repeats')}",
        f"- Signs of a second star: {value('double_star_signs')}",
        *([f"- Checks without an answer: {unanswered}"] if unanswered else []), "",
        "Look at the plot first: clear dips in both colours, and a flat bottom panel. The next steps are in TESS_HUNT.md."])


def keep_signal(signal: pd.Series, out: Path, keep: Path) -> bool:
    """The plot and numbers in a folder of their own, and as a draft release. False if the draft failed."""
    name = f"TIC{signal['tic']}_P{signal['period']:.3f}"
    folder = keep / name
    folder.mkdir(parents=True, exist_ok=True)
    signal.to_frame().T.to_csv(folder / f"{name}.csv", index=False)
    for plot in (out / "plots").glob(f"TIC{signal['tic']}_s*_P{signal['period']:.3f}.png"):
        shutil.copy(plot, folder)
    (folder / "notice.md").write_text(notice(signal), encoding="utf-8")
    files = [str(f) for f in folder.iterdir() if f.name != "notice.md"]
    try:
        draft(f"signal-{name}", f"Signal to look at: TIC {signal['tic']}", folder / "notice.md", files)
    except (OSError, subprocess.CalledProcessError):
        return False  # the error itself names the star
    return True


def draft(tag: str, title: str, notes: Path, files: list[str]) -> None:
    subprocess.run(["gh", "release", "create", tag, "--draft", "--title", title, "--notes-file", str(notes), *files],
                   cwd=ROOT, check=True, capture_output=True, text=True)


def send_models() -> None:
    """The files that tess_hunt.weighed.load reads, for the nightly job."""
    import joblib
    import sklearn

    chosen = json.loads((ROOT / "results/tess/pixel_vit.json").read_text())["chosen"]
    files = [MODELS / "weighed.joblib", MODELS / "feature_scaling.npz", *(MODELS / f"{chosen}_seed{s}.pt" for s in range(3))]
    print(f"The models are {sum(f.stat().st_size for f in files) / 1e6:.1f} MB together.")
    with tempfile.TemporaryDirectory() as folder:
        needs = Path(folder) / "requirements-models.txt"  # saved trees only load in the version that made them
        needs.write_text(f"scikit-learn=={sklearn.__version__}\njoblib=={joblib.__version__}\n")
        notes = Path(folder) / "notes.md"
        notes.write_text("Trained models for the nightly search. Keep this a draft: publishing it makes the files public.\n")
        subprocess.run(["gh", "release", "delete", MODELS_TAG, "--yes"], cwd=ROOT, capture_output=True)
        draft(MODELS_TAG, "Models for the nightly search (private draft)", notes, [*map(str, files), str(needs)])
    print("Sent as a private draft.")


def searched_lately(machine: str, hours: float) -> bool:
    last = read_totals()["last_search"].get(machine)
    return last is not None and datetime.now(timezone.utc) - datetime.fromisoformat(last) < timedelta(hours=hours)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pools", nargs="+", default=["recent"], help="the batches take turns")
    ap.add_argument("--stars", type=int, default=100)
    ap.add_argument("--batch", type=int, default=50)
    ap.add_argument("--minutes", type=float, default=480, help="start no batch that would probably end later than this")
    ap.add_argument("--machine", default="laptop")
    ap.add_argument("--not-within", type=float, default=0, metavar="HOURS", help="do nothing if this machine searched so recently")
    ap.add_argument("--add-lists", nargs="+", type=Path, default=[], metavar="FOLDER")
    ap.add_argument("--send-models", action="store_true")
    ap.add_argument("--keep", type=Path, default=ROOT / "results" / "signals_to_look_at")
    a, extra = ap.parse_known_args()  # the rest, such as --gpu, goes to run_tess_hunt.py

    if platform.system() == "Windows":
        ctypes.windll.kernel32.SetThreadExecutionState(STAY_AWAKE)
    refresh_log()
    if a.add_lists:
        add_lists(a.add_lists)
    if a.send_models:
        send_models()
    if a.not_within and searched_lately(a.machine, a.not_within):
        print("Already searched tonight.")
        return

    judge = "models" if (MODELS / "weighed.joblib").exists() else "checks only"
    start, longest, done, found, failures, batch = time.time(), 0.0, 0, 0, 0, 0
    while done < a.stars and time.time() - start + longest < 60 * a.minutes and failures < MAX_FAILURES:
        began, pool = time.time(), a.pools[batch % len(a.pools)]
        batch += 1
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            ok = search(pool, min(a.batch, a.stars - done), int(began), out, extra)
            stars = read_csv(out / "stars_searched.csv", ["tic", "ra", "dec", "pool", "sectors"]) if ok else pd.DataFrame()
            if stars.empty:
                failures += 1
                print("This batch failed, so its stars are not on the list.")
                continue
            look, rejected = split_signals(out)
            dips = len(read_csv(out / "all_signals.csv", ["tic"]))
            for _, signal in look.iterrows():
                if not keep_signal(signal, out, a.keep):
                    if a.machine == "github":
                        sys.exit("A signal passed, but its private draft could not be made. The batch was not saved.")
                    print(f"No draft on GitHub, so the plot is only in {a.keep}.")
        today = datetime.now(timezone.utc).date().isoformat()
        totals = save(f"Search {len(stars)} {pool} stars on {a.machine}", stars.round({"ra": 4, "dec": 4}).assign(machine=a.machine, judge=judge, searched_on=today),
                      rejected, {"machine": a.machine, "pool": pool, "judge": judge, "dips": dips, "passed": len(look), "minutes": round((time.time() - began) / 60, 1)})
        done, found, longest = done + len(stars), found + len(look), max(longest, time.time() - began)
        print(f"{done} stars searched, {found} signals to look at. All searches together: {totals['stars']:,} stars.", flush=True)
    if a.stars and not done:
        sys.exit("No star could be searched.")


if __name__ == "__main__":
    main()
