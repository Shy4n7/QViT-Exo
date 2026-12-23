"""The box search of astropy's BoxLeastSquares (method "fast", objective "likelihood") on the GPU."""
from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np

BATCH_ELEMENTS = 32_000_000  # up to 800 MB of GPU memory

_state = {"device": None, "lock": nullcontext()}


def use_gpu(lock=None, device="cuda") -> None:
    """Call once per process. Workers that share the GPU must get the same lock."""
    import torch

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("no CUDA GPU found, run without --gpu")
    _state.update(device=device, lock=lock or nullcontext())


def enabled() -> bool:
    return _state["device"] is not None


def _batch(torch, t, y, periods, durations, bin_width, oversample):
    n_bins = torch.ceil(periods / bin_width).long() + oversample
    size, rows = int(n_bins.max()) + 1, len(periods)
    turns = t[None] / periods[:, None]
    index = ((turns - turns.floor()) * periods[:, None] / bin_width).int() + 1
    index = (index + torch.arange(rows, device=t.device, dtype=torch.int32)[:, None] * size).flatten()
    flux = torch.zeros(rows * size, device=t.device).index_add_(0, index, y.float().expand(rows, -1).flatten()).double()
    count = torch.bincount(index, minlength=rows * size)
    first = torch.arange(1, oversample + 1, device=t.device).expand(rows, -1)
    wrapped = n_bins[:, None] - oversample + first - 1
    flux, count = (v.view(rows, size) for v in (flux, count))
    flux, count = (v.scatter(1, wrapped, v.gather(1, first)).cumsum(1) for v in (flux, count))
    # single precision from here: this is most of the work, and games cards are slow in double precision
    flux, count, total = flux.float(), count.float(), y.sum().float()
    beyond = torch.arange(size, device=t.device)[None] - n_bins[:, None]
    best = torch.full((rows,), -torch.inf, device=t.device)
    start, length = torch.zeros_like(n_bins), torch.zeros_like(n_bins)
    for bins in durations:
        n_in, y_in = (v[:, bins:] - v[:, :size - bins] for v in (count, flux))
        depth = (total - y_in) / (len(t) - n_in) - y_in / n_in
        value = (0.5 * n_in * depth**2).masked_fill_(~(depth >= 0) | (n_in >= len(t)) | (beyond[:, bins:] > 0), -torch.inf)
        value, at = value.max(1)
        better = value > best
        best, start, length = torch.where(better, value, best), torch.where(better, at, start), torch.where(better, bins, length)
    return best, start, length


def power(time, flux, noise, periods, durations, oversample) -> SimpleNamespace:
    """Same fields and values as BoxLeastSquares(time, flux, noise).power(periods, durations, "likelihood", oversample=oversample)."""
    import torch

    bin_width = float(np.min(durations)) / oversample
    bins = [int(np.floor(d / bin_width + 0.5)) for d in durations]
    origin = float(np.min(time))
    t, y, p = (torch.as_tensor(np.ascontiguousarray(v, dtype=np.float64), device=_state["device"])
               for v in (time - origin, (flux - np.median(flux)) / noise, periods))
    step = max(1, int(BATCH_ELEMENTS / max(len(time), np.max(periods) / bin_width + oversample)))
    parts = []
    for i in range(0, len(periods), step):
        with _state["lock"]:
            parts.append([v.cpu().numpy() for v in _batch(torch, t, y, p[i:i + step], bins, bin_width, oversample)])
            torch.cuda.empty_cache()  # the other workers need the memory
    best, start, length = (np.concatenate(v) for v in zip(*parts))
    duration = length * bin_width
    return SimpleNamespace(period=np.asarray(periods), power=best.astype(float), duration=duration,
                           transit_time=(start * bin_width + 0.5 * duration) % periods + origin)
