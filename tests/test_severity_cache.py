"""The crack image cache follows the outline of the crack, so a changed crack never reuses an old image."""
import os
import sys

import pytest

pytest.importorskip("shapely")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from crack_severity import shape_key  # noqa: E402


def test_key_follows_the_outline():
    a = {"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 0]]]}
    b = {"type": "Polygon", "coordinates": [[[0, 0], [2, 0], [1, 1], [0, 0]]]}
    assert shape_key(a) == shape_key(dict(reversed(list(a.items())))) != shape_key(b)
