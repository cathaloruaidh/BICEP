"""Proper Beta priors integrate to one; likelihoods match an exact oracle."""
from fractions import Fraction
from math import factorial
from pathlib import Path
import sys

import pytest
import scipy.special as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import BF_Functions as bf


def beta_exact(a, b):
    return Fraction(factorial(a-1)*factorial(b-1), factorial(a+b-1))


@pytest.fixture(autouse=True)
def table(monkeypatch):
    # Match the table representation expected by the original implementation.
    monkeypatch.setattr(bf, 'binomCoeff',
                        [[float(sp.binom(n, k)) for k in range(128)]
                         for n in range(128)])


@pytest.mark.parametrize('a,b', [(1,1),(2,2),(2,3),(5,5),(10,10),(1,4)])
@pytest.mark.parametrize('counts', [(0,0,0,0),(2,1,1,3),(10,3,5,7),(1,0,0,0)])
def test_normalized_neutral_beta_matches_exact_integral(a, b, counts):
    k1,k2,l1,l2 = counts
    expected = float(beta_exact(k1+l1+a, k2+l2+b) / beta_exact(a,b))
    assert bf.I_neu_beta(*counts,a,b) == pytest.approx(expected,rel=2e-12,abs=0)


@pytest.mark.parametrize('counts', [(0,0,0,0),(2,1,1,3),(1,0,0,0)])
def test_beta_one_one_preserves_uniform_neutral_model(counts):
    assert bf.I_neu_beta(*counts,1,1) == pytest.approx(bf.I_neu(*counts),rel=2e-12,abs=0)


def test_beta_integral_does_not_require_a_finite_binomial_table(monkeypatch):
    monkeypatch.setattr(bf,'binomCoeff',[])
    assert bf.I_neu_beta(0,0,0,0,50,75) == pytest.approx(1.0,rel=1e-12)
