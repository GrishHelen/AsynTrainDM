import numpy as np


def binary_mask(value):
    mask = np.asarray(value)
    if mask.shape != (64, 64) or not np.isin(mask, (0, 1)).all():
        raise ValueError("Expected a binary 64x64 foreground mask")
    return mask.astype(bool, copy=True)


def distance(left, right):
    changed = int(np.count_nonzero(left != right))
    union = int(np.count_nonzero(left | right))
    intersection = int(np.count_nonzero(left & right))
    return {"changed_pixels": changed, "changed_fraction": changed / left.size,
            "iou": intersection / union if union else 1.0}


def cycle_period(history):
    # Require two full repeats of a cycle, including the repeated endpoint.
    for period in range(2, (len(history) - 1) // 2 + 1):
        tail = history[-(2 * period + 1):]
        if all(np.array_equal(tail[i], tail[i + period]) for i in range(period + 1)):
            if any(not np.array_equal(tail[0], value) for value in tail[1:period]):
                return period
    return None


def inspect_history(history, settings):
    current = history[-1]
    area = float(current.mean())
    recurrence = next((len(history) - 1 - i for i in range(len(history) - 3, -1, -1)
                       if np.array_equal(current, history[i])
                       and any(not np.array_equal(current, x) for x in history[i + 1:])), None)
    result = {"pass": len(history) - 1, **distance(history[-2], current),
              "foreground_fraction": area, "empty": area == 0, "full": area == 1,
              "iou_to_initial": distance(history[0], current)["iou"],
              "cycle_period": cycle_period(history), "recurrence_period": recurrence, "stop_reason": None}
    count = settings["exact_patience"]
    if len(history) > count and all(np.array_equal(current, x) for x in history[-count - 1:]):
        result["stop_reason"] = "stable_exact"
        return result
    count = settings["patience"]
    if len(history) <= count or recurrence is not None:
        return result
    # Pairwise comparisons within the window reject slow drift, not just large single updates.
    window = history[-count - 1:]
    comparisons = [distance(a, b) for i, a in enumerate(window) for b in window[i + 1:]]
    result["window_min_iou"] = min(item["iou"] for item in comparisons)
    result["window_max_changed_fraction"] = max(item["changed_fraction"] for item in comparisons)
    if (result["window_min_iou"] >= settings["min_iou"]
            and result["window_max_changed_fraction"] <= settings["max_changed_fraction"]):
        result["stop_reason"] = "stable_approx"
    return result
