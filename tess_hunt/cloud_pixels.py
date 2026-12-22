"""Read TESS pixels straight from NASA's public cloud copy (bucket stpubdata).

Gives the same pixels as the TESScut service. Every request is a small byte
range and many run at once: far from the US a single connection may only get
some 15 KB/s, but the speed grows with the number of connections.
"""
from __future__ import annotations

import io
import logging
import math
import threading
import time as clock
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests
from astropy.io import fits

from .catalogs import write_atomic

log = logging.getLogger(__name__)

URL = "https://stpubdata.s3.amazonaws.com/tess/public/mast/tess-s{:04d}-{}-{}-cube.fits"
CACHE = Path("data/tess_cubes")
CONNECTIONS = 80  # requests start to fail somewhere above 128
PIECE = 150_000  # bytes
BLOCK = 2880     # FITS files are padded to this
ATTEMPTS = 5
WCS_KEYS = ("CTYPE", "CRVAL", "CRPIX", "CD1_", "CD2_", "A_", "B_", "AP_", "BP_", "RADESYS", "EQUINOX", "WCSAXES")

_pool = ThreadPoolExecutor(CONNECTIONS)
_session = requests.Session()
_session.mount("https://", requests.adapters.HTTPAdapter(pool_connections=1, pool_maxsize=CONNECTIONS + 16))
_cubes: dict[str, dict] = {}
_locks: dict[str, threading.Lock] = {}
_guard = threading.Lock()


def _piece(url: str, start: int, end: int) -> bytes:
    for attempt in range(ATTEMPTS):
        try:
            r = _session.get(url, headers={"Range": f"bytes={start}-{end - 1}"}, timeout=60)
            if r.status_code == 404:
                raise LookupError(f"no such file: {url}")
            r.raise_for_status()
            if len(r.content) != end - start:
                raise OSError(f"got {len(r.content)} of {end - start} bytes")
            return r.content
        except (requests.RequestException, OSError) as e:
            if attempt == ATTEMPTS - 1:
                raise
            log.debug("retry %s: %s", url, e)
            clock.sleep(1 + 2 * attempt)


def _read(url: str, ranges: list[tuple[int, int]]) -> list[bytes]:
    pieces = [[_pool.submit(_piece, url, a, min(a + PIECE, end)) for a in range(start, end, PIECE)] for start, end in ranges]
    return [b"".join(p.result() for p in group) for group in pieces]


def _header(url: str, start: int) -> tuple[fits.Header, int]:
    raw = b""
    while b"END" + b" " * 77 not in raw:
        raw += _piece(url, start + len(raw), start + len(raw) + BLOCK)
    return fits.Header.fromstring(raw.decode("ascii")), start + len(raw)


def _describe(url: str) -> dict:
    """Where the pixels are in the file, plus time, quality and sky position of the frames."""
    image, first = _header(url, _header(url, 0)[1])
    planes, frames, columns, rows = (image[f"NAXIS{i}"] for i in (1, 2, 3, 4))
    head, data_start = _header(url, first + math.ceil(4 * planes * frames * columns * rows / BLOCK) * BLOCK)
    raw, = _read(url, [(data_start, data_start + head["NAXIS1"] * head["NAXIS2"])])
    table = fits.BinTableHDU.fromstring(head.tostring().encode() + raw + b"\0" * (-len(raw) % BLOCK)).data
    quality = np.asarray(table["DQUALITY"], int)
    solved = np.flatnonzero(np.isfinite(table["CRVAL1"]) & np.isfinite(table["CD1_1"]) & (quality == 0))
    if not len(solved):
        raise LookupError(f"no sky position in {url}")
    middle = table[solved[np.argmin(np.abs(solved - len(table) // 2))]]
    # "== itself" leaves out NaN: frames with a simpler distortion model have no value for the highest terms
    wcs = fits.Header({k: middle[k] for k in table.names
                       if k.startswith(WCS_KEYS) and not k.endswith(("P", "DMAX")) and middle[k] == middle[k]})
    return {"first": first, "planes": planes, "frames": frames, "columns": columns, "rows": rows, "wcs": wcs.tostring(),
            "time": (np.asarray(table["TSTART"], float) + np.asarray(table["TSTOP"], float)) / 2, "quality": quality}


def _cube(sector: int, camera: int, ccd: int) -> dict:
    """The description of one file, kept in memory and on disk for the next star."""
    from astropy.wcs import WCS

    url = URL.format(int(sector), int(camera), int(ccd))
    with _guard:
        lock = _locks.setdefault(url, threading.Lock())
    with lock:
        if url in _cubes:
            return _cubes[url]
        saved = CACHE / url.rsplit("/", 1)[1].replace(".fits", ".npz")
        if saved.exists():
            with np.load(saved) as f:
                found = {k: f[k] for k in f.files}
        else:
            found = _describe(url)
            CACHE.mkdir(parents=True, exist_ok=True)
            content = io.BytesIO()
            np.savez_compressed(content, **found)
            write_atomic(saved, content.getvalue())
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            wcs = WCS(fits.Header.fromstring(str(found["wcs"])))
        _cubes[url] = {**{k: int(found[k]) for k in ("first", "planes", "frames", "columns", "rows")},
                       "url": url, "wcs": wcs, "time": found["time"], "quality": found["quality"]}
        return _cubes[url]


def fetch_cutout(ra: float, dec: float, sector: int, camera: int, ccd: int, size: int):
    """(time, cube, target pixel), as tess_hunt.pixels.fetch_cutout."""
    cube = _cube(sector, camera, ccd)
    x, y = (float(v) for v in cube["wcs"].all_world2pix(ra, dec, 0))
    left, bottom = round(x - size / 2), round(y - size / 2)  # rounded as TESScut does
    if left < 0 or bottom < 0 or left + size > cube["columns"] or bottom + size > cube["rows"]:
        raise LookupError("the star is too close to the edge of the camera")
    pixel = 4 * cube["planes"] * cube["frames"]
    starts = [cube["first"] + ((bottom + i) * cube["columns"] + left) * pixel for i in range(size)]
    raw = _read(cube["url"], [(s, s + size * pixel) for s in starts])
    flux = np.stack([np.frombuffer(r, ">f4").reshape(size, cube["frames"], cube["planes"])[:, :, 0] for r in raw])
    good = cube["quality"] == 0
    return cube["time"][good], np.moveaxis(flux, 2, 0)[good].astype(float), (x - left, y - bottom)
