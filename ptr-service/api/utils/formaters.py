import numpy as np


def format_for_echarts(x: np.ndarray, y: np.ndarray) -> list[list[float]]:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    mask = np.isfinite(x) & np.isfinite(y) & (x > 0)   # x > 0: wymóg osi log
    return np.column_stack((x[mask], y[mask])).tolist()