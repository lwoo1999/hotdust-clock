"""Every manuscript number, recomputed from the derived products, rounds to
the value as printed."""

import math
import re

import pytest

from hotdust_clock.config import load_paper_config
from hotdust_clock.reproduce import all_numbers

_NUMBER = re.compile(r"[+-]?\d[\d,]*(?:\.\d+)?")


def rounds_to(value: float, printed: str) -> bool:
    """``value`` agrees with the first number in ``printed`` at its precision.

    A trailing ``%`` means per cent; ``10^k`` means the order of magnitude;
    an unsigned printed value is compared with ``|value|``. A leading ``≈``
    (an approximate value in the text) allows one unit in the last digit.
    """
    if printed.startswith("10^"):
        return math.floor(math.log10(value)) == int(printed[3:])
    token = _NUMBER.search(printed).group(0)
    rest = printed[_NUMBER.search(printed).end() :]
    scale = 100.0 if rest.startswith("%") else 1.0
    digits = len(token.split(".")[1]) if "." in token else 0
    target = float(token.replace(",", ""))
    x = value * scale if token[0] in "+-" else abs(value) * scale
    if printed.startswith("≈"):
        return abs(x - target) <= 10.0**-digits
    return round(x, digits) == target


def test_rounding_rule():
    assert rounds_to(0.995721, "99.6%")
    assert rounds_to(-0.00757, "0.008")
    assert rounds_to(0.0395454, "+0.0395")
    assert rounds_to(27609, "27,609 (21,228 + 6,381)")
    assert rounds_to(2.29e8, "10^8")
    assert not rounds_to(0.0407, "3.9%")
    assert not rounds_to(-0.03, "+0.03")
    assert rounds_to(16.48, "≈17")
    assert not rounds_to(15.9, "≈17")


def test_all_numbers_round_to_the_printed_values(derived):
    numbers = all_numbers(derived, load_paper_config())
    assert len({n.key for n in numbers}) == len(numbers)
    wrong = [
        (n.key, n.value, n.printed)
        for n in numbers
        if n.printed is not None and not rounds_to(n.value, n.printed)
    ]
    assert not wrong, wrong
    assert sum(n.printed is not None for n in numbers) >= 60


@pytest.mark.parametrize(
    "key", ["oii.reference_sed_chi2", "sample.median_eddington_ratio_oii"]
)
def test_numbers_added_in_phase_2_are_present(derived, key):
    assert key in {n.key for n in all_numbers(derived, load_paper_config())}
