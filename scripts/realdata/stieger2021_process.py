"""Stream the Stieger et al. (2021) BCI/mindfulness EEG dataset (figshare 13123148) one session at a time:
download, extract session-level EEG features and maps with karun, save a small per-session Study, delete
the 600 MB raw file. The whole release is 377 GB; no more than a few files are on disk at once.

EEG: each trial's 0-2000 ms target-presentation window (after the 2 s inter-trial interval, before cursor
feedback), filtered per trial (60 Hz notch, 1-45 Hz zero-phase band-pass), decimated to 250 Hz and
concatenated, so that 2 s epochs on karun's fixed grid coincide with whole windows and no epoch spans a
splice. Trials the dataset flags as artefact are dropped; the dataset's noisy channels are marked bad.

    python stieger2021_process.py --out <folder> [--workers 2] [--subjects 1 2 ...] [--article article.json]

Without --article the file list is read from the figshare API. Each worker needs about 3 GB of memory.
"""
from __future__ import annotations

import argparse
import json
import time
import traceback
import urllib.request
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

FS_IN, FS = 1000, 250
WINDOW = (2000, 4000)          # samples of the 1 kHz trial: t = 0 .. 2000 ms after target onset
MEASURES = ("wpli", "imcoh", "coh", "plv")
TASKS = {1: "LR", 2: "UD", 3: "2D"}
ARTICLE_API = "https://api.figshare.com/v2/articles/13123148"


def session_recording(path: Path, subject: int, session: int):
    import scipy.io as sio
    from karun.eeg.montages import match_montage
    from karun.eeg.preprocess import bandpass, detect_bad_channels, flag_artefacts, notch, rereference
    from karun.eeg.recording import EEGRecording

    B = sio.loadmat(path, squeeze_me=True, struct_as_record=False)["BCI"]
    # 10-10 capitalisation (FPZ -> Fpz, FCZ -> FCz) so that karun recognises the montage
    labels = [str(c).replace("FP", "Fp") for c in B.chaninfo.label]
    labels = [c[:-1] + "z" if c.endswith("Z") else c for c in labels]
    td = list(np.atleast_1d(B.TrialData))
    art = np.array([bool(t.artifact) for t in td])
    # filter the trials in chunks on their first L samples (2 s before and >= 1 s after the window)
    keep = [k for k in range(len(td)) if not art[k]]
    data = np.atleast_1d(B.data)
    L = min(6000, min(data[k].shape[1] for k in keep))
    if L < WINDOW[1] + 500:
        raise ValueError(f"shortest trial has {L} samples")
    C, parts = len(labels), []
    for i in range(0, len(keep), 50):
        idx = keep[i:i + 50]
        Y = np.stack([np.asarray(data[k][:, :L], float) for k in idx], axis=2)         # channel, time, trial
        Y = np.moveaxis(Y, 1, 0).reshape(L, -1)                                        # time, channel*trial
        Y = bandpass(notch(Y, FS_IN, 60.0, harmonics=False), FS_IN, 1.0, 45.0).reshape(L, C, -1)
        parts.append(np.moveaxis(Y[WINDOW[0]:WINDOW[1]:FS_IN // FS], 2, 0).reshape(-1, C))   # trial-major
    X = np.concatenate(parts)
    del data, parts, Y
    segs = keep

    noisy = {str(c).upper() for c in np.atleast_1d(B.chaninfo.noisechan) if isinstance(c, str)}
    noisy |= {labels[int(c) - 1].upper() for c in np.atleast_1d(B.chaninfo.noisechan)
              if np.issubdtype(type(c), np.number) and 0 < int(c) <= len(labels)}
    bad = detect_bad_channels(X, FS)["bad"].to_numpy() | np.array([c.upper() in noisy for c in labels])

    md = B.metadata
    date, hour = str(int(md.date)), int(md.time) if np.isfinite(md.time) else 0
    start = pd.Timestamp(f"{date[:4]}-{date[4:6]}-{date[6:]} {hour:02d}:00")
    rec = EEGRecording(data=X, fs=FS, channels=labels, montage=match_montage(labels), subject=f"{subject:02d}",
                       session=f"{session:02d}", task="bci", start=start, bad_channels=bad,
                       meta={"order": session, "phase": "pre" if session == 1 else "post"},
                       history=("per-trial notch 60 Hz + band-pass 1-45 Hz, 0-2 s windows, 250 Hz",))
    rec = rereference(rec, "average")
    rep = flag_artefacts(rec, window=1.0, amplitude_uv=150.0)     # 1 s windows tile the 2 s segments
    rec = rec.replace(artefact=rep.mask)

    res = np.array([np.nan if t.result is None else float(t.result) for t in td], float)
    task = np.array([int(t.tasknumber) for t in td])
    beh = {"bci_accuracy": float(np.mean(res == 1))}                 # timeouts count as misses
    for k, name in TASKS.items():
        beh[f"bci_accuracy_{name}"] = float(np.mean(res[task == k] == 1)) if (task == k).any() else np.nan
    person = {"subject": f"{subject:02d}", "arm": "MBSR" if int(md.MBSRsubject) == 1 else "control",
              "age": float(md.age) if np.isfinite(md.age) else np.nan, "gender": str(md.gender),
              "meditation_hours": float(md.meditationpractice) if np.isfinite(md.meditationpractice) else np.nan}
    info = {"n_trials": len(td), "n_artifact_trials": int(art.sum()), "n_windows": len(segs),
            "clean_fraction": float(rep.fraction_kept), "n_bad_channels": int(bad.sum())}
    return rec, beh, person, info


def one(name: str, url: str, out: Path, size: int | None = None):
    import karun.eeg.sessions as es
    subject, session = (int(s) for s in name.removeprefix("S").removesuffix(".mat").split("_Session_"))
    dest = out / "sessions" / f"S{subject:02d}_{session:02d}.pkl"
    if dest.exists():
        return name, "cached", 0.0
    raw = out / "raw" / name
    t0 = time.time()
    try:
        import socket
        socket.setdefaulttimeout(120)          # a stalled connection otherwise blocks the worker for ever
        for attempt in range(5):
            try:
                urllib.request.urlretrieve(url, raw)
                if size is not None and raw.stat().st_size != size:
                    raise OSError(f"incomplete download: {raw.stat().st_size} of {size} bytes")
                break
            except Exception:
                raw.unlink(missing_ok=True)
                if attempt == 4:
                    raise
                time.sleep(15)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            rec, beh, person, info = session_recording(raw, subject, session)
            st = es.eeg_study([rec], measures=MEASURES, bands=("theta", "alpha", "beta"),
                              feature_kw=dict(epoch=2.0, overlap=0.0, min_epochs=20),
                              connectivity_kw=dict(epoch=2.0, overlap=0.0, min_epochs=20))
        st.add_features(pd.DataFrame([{"subject": rec.subject, "session": rec.session, "task": "bci",
                                       "modality": "behaviour", "measure": k, "value": v} for k, v in beh.items()]))
        pd.to_pickle({"study": st, "person": person, "info": {**info, "subject": subject, "session": session}}, dest)
        status = "ok"
    except Exception as e:
        (out / "errors").mkdir(exist_ok=True)
        (out / "errors" / f"{name}.txt").write_text(traceback.format_exc())
        status = f"error: {e}"
    finally:
        raw.unlink(missing_ok=True)
    return name, status, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--article", type=Path, help="figshare article JSON (file list); default: fetched from the API")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--subjects", type=int, nargs="*")
    a = ap.parse_args()
    (a.out / "sessions").mkdir(parents=True, exist_ok=True)
    (a.out / "raw").mkdir(exist_ok=True)
    if a.article is None:
        with urllib.request.urlopen(ARTICLE_API, timeout=120) as r:
            article = json.load(r)
    else:
        article = json.loads(a.article.read_text())
    files = [f for f in article["files"] if f["name"].endswith(".mat")]
    if a.subjects:
        files = [f for f in files if int(f["name"].split("_")[0][1:]) in a.subjects]
    print(len(files), "sessions", flush=True)
    done = 0
    with ProcessPoolExecutor(a.workers) as ex:
        futs = [ex.submit(one, f["name"], f["download_url"], a.out, f.get("size")) for f in files]
        for fu in as_completed(futs):
            name, status, dt = fu.result()
            done += 1
            print(f"{done}/{len(files)} {name} {status} {dt:.0f} s", flush=True)


if __name__ == "__main__":
    main()
