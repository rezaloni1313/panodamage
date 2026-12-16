import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from crack_severity import level  # noqa: E402

NAN = math.nan


def test_default_is_medium_when_not_measured():
    assert level(None, NAN, NAN, NAN) == ("medium", "not_measured")


def test_thin_opening_is_low():
    # 5 mm opening at a 3.4 mm panorama pixel: below 2 pixels, no visible opening
    assert level(5.0, 3.4, 0.03, 0.0) == ("low", "thin")


def test_resolved_opening_is_medium():
    assert level(12.0, 3.4, 0.03, 0.0) == ("medium", "resolved")


def test_network_cracking_is_high_even_unmeasured():
    assert level(None, NAN, NAN, 0.6) == ("high", "alligator")


def test_wide_or_broken_is_high():
    assert level(80.0, 3.4, 0.03, 0.0) == ("high", "wide")
    assert level(12.0, 3.4, 0.3, 0.0) == ("high", "broken")
