from __future__ import annotations

from dataclasses import dataclass
import numpy as np

@dataclass
class FlashCrashParams:
    drop_pct: float
    drop_window_bars: int
    rebound_pct: float
    rebound_window_bars: int
    merge_separation_bars: int


def _refine_event_lows(events: list[dict], timestamps: np.ndarray, close: np.ndarray) -> list[dict]:
    """Ensure each event has a single low_idx at the bottom-most close within [start_idx, end_idx]."""
    if not events:
        return events
    N = len(close)
    for e in events:
        s = int(e.get("start_idx", 0))
        t = int(e.get("end_idx", s))
        s = max(0, min(N - 1, s))
        t = max(0, min(N - 1, t))
        if t < s:
            s, t = t, s
        low_rel = int(np.argmin(close[s:t+1]))
        low_idx = s + low_rel
        e["low_idx"] = int(low_idx)
        e["low_price"] = float(close[low_idx])
        e["low_time"] = str(timestamps[low_idx])
    return events

def find_flashcrashes_rule_based(timestamps: np.ndarray, close: np.ndarray, params: FlashCrashParams) -> list[dict]:
    N = len(close)
    dw, rw = params.drop_window_bars, params.rebound_window_bars
    events = []
    i = dw
    while i < N - 1:
        start = max(0, i - dw)
        pre_max = close[start:i+1].max()
        low_price = close[i]
        if pre_max <= 0:
            i += 1
            continue
        drawdown = (pre_max - low_price) / pre_max
        if drawdown >= params.drop_pct:
            end = min(N, i + rw + 1)
            future_max = close[i:end].max()
            rebound = (future_max - low_price) / max(low_price, 1e-12)
            if rebound >= params.rebound_pct:
                pre_idx = start + int(np.argmax(close[start:i+1]))
                target = low_price * (1.0 + params.rebound_pct)
                reach_idx = i + int(np.argmax(close[i:end] >= target)) if (close[i:end] >= target).any() else (end - 1)
                events.append({
                    "start_idx": int(pre_idx),
                    "low_idx": int(i),
                    "end_idx": int(reach_idx),
                    "start_time": str(timestamps[pre_idx]),
                    "low_time": str(timestamps[i]),
                    "end_time": str(timestamps[reach_idx]),
                    "pre_high": float(pre_max),
                    "low_price": float(low_price),
                    "drawdown_pct": float(drawdown),
                    "rebound_pct": float(rebound),
                })
                i += params.merge_separation_bars
                continue
        i += 1

    if not events:
        return events
    events = _refine_event_lows(events, timestamps, close)
    events.sort(key=lambda e: e["low_idx"])
    merged = [events[0]]
    for e in events[1:]:
        prev = merged[-1]
        if abs(e["low_idx"] - prev["low_idx"]) <= params.merge_separation_bars:
            if e["low_price"] < prev["low_price"]:
                merged[-1] = e
        else:
            merged.append(e)
    return _refine_event_lows(merged, timestamps, close)
def events_to_label_series(N: int, events: list[dict]) -> np.ndarray:
    y = np.zeros((N,), dtype=np.int8)
    for e in events:
        y[e["start_idx"] : e["end_idx"] + 1] = 1
    return y

def candidates_to_pred_events(timestamps: np.ndarray, close: np.ndarray, candidate_idxs: np.ndarray, params: FlashCrashParams) -> list[dict]:
    N = len(close)
    dw, rw = params.drop_window_bars, params.rebound_window_bars
    cand = np.unique(candidate_idxs.astype(int))
    cand = cand[(cand >= dw) & (cand < N)]
    events = []
    for c in cand:
        left = max(0, c - dw)
        right = min(N, c + dw + 1)
        low_idx = left + int(np.argmin(close[left:right]))
        start = max(0, low_idx - dw)
        pre_max = close[start:low_idx+1].max()
        low_price = close[low_idx]
        if pre_max <= 0:
            continue
        drawdown = (pre_max - low_price) / pre_max
        if drawdown < params.drop_pct:
            continue
        end = min(N, low_idx + rw + 1)
        future_max = close[low_idx:end].max()
        rebound = (future_max - low_price) / max(low_price, 1e-12)
        if rebound < params.rebound_pct:
            continue
        pre_idx = start + int(np.argmax(close[start:low_idx+1]))
        target = low_price * (1.0 + params.rebound_pct)
        reach_idx = low_idx + int(np.argmax(close[low_idx:end] >= target)) if (close[low_idx:end] >= target).any() else (end - 1)
        events.append({
            "start_idx": int(pre_idx),
            "low_idx": int(low_idx),
            "end_idx": int(reach_idx),
            "start_time": str(timestamps[pre_idx]),
            "low_time": str(timestamps[low_idx]),
            "end_time": str(timestamps[reach_idx]),
            "pre_high": float(pre_max),
            "low_price": float(low_price),
            "drawdown_pct": float(drawdown),
            "rebound_pct": float(rebound),
        })

    if not events:
        return events
    events = _refine_event_lows(events, timestamps, close)
    events.sort(key=lambda e: e["low_idx"])
    merged = [events[0]]
    for e in events[1:]:
        prev = merged[-1]
        if abs(e["low_idx"] - prev["low_idx"]) <= params.merge_separation_bars:
            if e["low_price"] < prev["low_price"]:
                merged[-1] = e
        else:
            merged.append(e)
    return _refine_event_lows(merged, timestamps, close)
