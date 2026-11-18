from typing import List, Tuple

import numpy as np


def format_for_echarts(x: np.ndarray, y: np.ndarray) -> List[Tuple[float, float]]:
    return np.column_stack((x, y)).tolist()