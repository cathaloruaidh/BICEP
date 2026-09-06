"""Relationship coefficients must not depend on the order of FAM rows."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from BF_Functions import Pedigree


# Four generations with unrelated, fully specified founders. These are the
# relationship coefficients used by BICEP (diagonal 1), not half-scaled kinship.
IDS = "ABCDEFG"
FATHERS = ("0", "0", "A", "0", "C", "0", "E")
MOTHERS = ("0", "0", "B", "0", "D", "0", "F")
EXPECTED = np.array([
    [1,     0,     .5,  0,    .25, 0,  .125],
    [0,     1,     .5,  0,    .25, 0,  .125],
    [.5,    .5,    1,   0,    .5,  0,  .25],
    [0,     0,     0,   1,    .5,  0,  .25],
    [.25,   .25,   .5,  .5,   1,   0,  .5],
    [0,     0,     0,   0,    0,   1,  .5],
    [.125,  .125,  .25, .25,  .5,  .5, 1],
])


def make_pedigree(order):
    positions = [IDS.index(iid) for iid in order]
    return Pedigree(
        np.array(["F1"]), np.array(list(order)),
        np.array(FATHERS)[positions], np.array(MOTHERS)[positions],
        np.array(list("1212121"))[positions], np.array(["1"] * 7),
    )


rng = np.random.default_rng(20260906)
ORDERS = [IDS, IDS[::-1], "CGEABDF"]
ORDERS += ["".join(rng.permutation(list(IDS))) for _ in range(12)]


@pytest.mark.parametrize("order", ORDERS)
def test_relationships_are_independent_of_pedigree_row_order(order):
    ped = make_pedigree(order)
    canonical = [order.index(iid) for iid in IDS]
    actual = ped.kinshipMatrix[np.ix_(canonical, canonical)]
    np.testing.assert_array_equal(actual, EXPECTED)
    np.testing.assert_array_equal(actual, actual.T)
    np.testing.assert_array_equal(np.diag(actual), np.ones(7))


def test_reverse_order_preserves_great_grandparent_relationship():
    ped = make_pedigree(IDS[::-1])
    a = np.flatnonzero(ped.indID == "A")[0]
    g = np.flatnonzero(ped.indID == "G")[0]
    assert ped.kinshipMatrix[a, g] == 0.125
    assert ped.kinshipMatrix[g, a] == 0.125
