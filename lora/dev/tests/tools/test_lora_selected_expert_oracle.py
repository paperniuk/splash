import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
from lora_selected_expert_oracle import packed_expert_factor


def test_flat_packed_b_uses_output_rank_expert_order():
    # Each output row holds rank-major, expert-minor values.
    packed = np.array([[0, 1, 2, 3], [10, 11, 12, 13]])
    np.testing.assert_array_equal(packed_expert_factor(packed, 'B', 2, 0),
                                  [[0, 2], [10, 12]])
    np.testing.assert_array_equal(packed_expert_factor(packed, 'B', 2, 1),
                                  [[1, 3], [11, 13]])
    a = np.arange(12).reshape(4, 3)
    np.testing.assert_array_equal(packed_expert_factor(a, 'A', 2, 1),
                                  [[6, 7, 8], [9, 10, 11]])
