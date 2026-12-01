"""Exercise BF_main sample assignment with a controlled VCF-reader boundary.

The production pedigree, inheritance, Bayes-factor and output functions run.
Only the VCF reader and multiprocessing Manager are replaced in these unit
regressions; a native-reader integration check is supplied separately.
"""
from pathlib import Path
import csv
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import BayesFactor

IDS = "ABCDEFG"
FATHERS = ("0", "0", "A", "0", "C", "0", "E")
MOTHERS = ("0", "0", "B", "0", "D", "0", "F")
SEXES = "1212121"
PHENOTYPES = ("1", "1", "1", "2", "2", "1", "2")
GT_TEXT = {0: "0/0", 1: "0/1", 2: "1/1", 3: "./."}
DEFAULT_GT = dict(zip(IDS, (0, 0, 0, 1, 1, 0, 1)))


def write_inputs(directory, samples, genotypes):
    fam = directory / "family.fam"
    vcf = directory / "family.vcf"
    fam.write_text("".join(
        f"F1\t{iid}\t{father}\t{mother}\t{sex}\t{phenotype}\n"
        for iid, father, mother, sex, phenotype in
        zip(IDS, FATHERS, MOTHERS, SEXES, PHENOTYPES)
    ))
    vcf.write_text(
        "##fileformat=VCFv4.2\n"
        "##contig=<ID=1,length=1000>\n"
        '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n'
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t"
        + "\t".join(samples) + "\n"
        + "1\t100\tv1\tA\tC\t.\tPASS\t.\tGT\t"
        + "\t".join(GT_TEXT[genotypes[s]] for s in samples) + "\n"
    )
    return fam, vcf


def run_bf(directory, samples, genotypes, monkeypatch, *, native=False,
           key=None, branch=None):
    directory.mkdir()
    fam, vcf = write_inputs(directory, samples, genotypes)
    calls = []
    max_sample_indices = []
    real_calculate = BayesFactor.calculateBF
    real_max = BayesFactor.getMaxBF

    def capture(pedigree, cache, priors, data):
        calls.append((pedigree.indID.copy(), data[0].copy(), str(data[1])))
        return real_calculate(pedigree, cache, priors, data)

    def capture_max(pedigree, cache, priors, sample_indices):
        max_sample_indices.append((pedigree.indID.copy(), list(sample_indices)))
        return real_max(pedigree, cache, priors, sample_indices)

    values = np.array([genotypes[s] for s in samples], dtype=np.int32)
    variant = SimpleNamespace(
        CHROM="1", start=99, REF="A", ALT=["C"], ID="v1",
        gt_types=values, format=lambda name: values.reshape(-1, 1),
    )

    class Reader:
        def __init__(self, path, gts012):
            assert Path(path) == vcf
            assert gts012 is True
            self.samples = list(samples)

        def __iter__(self):
            return iter([variant])

    args = SimpleNamespace(
        cores=1, fam=str(fam), vcf=str(vcf), prefix="result", minAff=0,
        priorCaus="uniform", priorNeut="uniform", branch=branch,
        tempDir=str(directory) + "/", outputDir=str(directory) + "/",
        cnv=False, key=key,
    )
    # These replacements are scoped to this call, including nested invocations.
    with monkeypatch.context() as m:
        if not native:
            m.setattr(BayesFactor, "VCF", Reader)
        m.setattr(BayesFactor, "Manager", lambda: SimpleNamespace(dict=dict))
        m.setattr(BayesFactor, "calculateBF", capture)
        m.setattr(BayesFactor, "getMaxBF", capture_max)
        with np.errstate(divide="ignore"):
            BayesFactor.BF_main(args)
    with (directory / "result.BF.txt").open() as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    return calls, rows, max_sample_indices


CASES = [
    ("ABCDEFG", {}, None),
    ("GFEDCBA", {}, None),
    ("XABCDEFG", {"X": 1}, None),
    ("ABCXDEFG", {"X": 1}, None),
    ("ABCDEFGX", {"X": 1}, None),
    ("XAYBCZDEFG", {"X": 1, "Y": 0, "Z": 3}, None),
    ("XABCDEFG", {"X": 2}, None),
    ("XABCDEFG", {"X": 0, "G": 2}, None),
    ("XABCDFG", {"X": 1}, None),
    ("XABCDEFG", {"X": 0, "D": 3}, None),
    ("XABCDEFG", {"X": 1}, "CR"),
]


@pytest.mark.parametrize("samples,overrides,key", CASES)
def test_vcf_columns_remain_aligned_with_pedigree_samples(
        tmp_path, monkeypatch, samples, overrides, key):
    genotypes = {**DEFAULT_GT, **overrides}
    calls, rows, max_indices = run_bf(
        tmp_path / "run", samples, genotypes, monkeypatch, key=key,
    )
    expected = np.array([
        -1 if iid not in samples or genotypes[iid] == 3
        else 1 if genotypes[iid] == 2 else genotypes[iid]
        for iid in IDS
    ])
    assert len(calls) == 1
    np.testing.assert_array_equal(calls[0][0], list(IDS))
    np.testing.assert_array_equal(calls[0][1], expected)
    homozygous = any(genotypes[iid] == 2 for iid in IDS if iid in samples)
    string = "HOM_ALT" if homozygous else "".join(
        "." if gt == -1 else str(gt) for gt in expected
    )
    assert calls[0][2] == string
    assert len(rows) == 1
    assert rows[0]["STRING"] == string
    assert int(rows[0]["AFF_CARR"]) == sum(
        gt == 1 and pheno == "2" for gt, pheno in zip(expected, PHENOTYPES)
    )
    assert max_indices[0][1] == [IDS.index(iid) for iid in samples if iid in IDS]


@pytest.mark.parametrize("samples", ["XABCDEFG", "ABCXDEFG", "GFEDCBAX"])
def test_adding_an_unrelated_vcf_sample_does_not_change_results(
        tmp_path, monkeypatch, samples):
    genotypes = {**DEFAULT_GT, "X": 1}
    _, baseline, _ = run_bf(tmp_path / "baseline", IDS, genotypes, monkeypatch)
    _, observed, _ = run_bf(tmp_path / "extra", samples, genotypes, monkeypatch)
    assert observed == baseline


def test_branch_selection_preserves_sample_mapping(tmp_path, monkeypatch):
    genotypes = {**DEFAULT_GT, "X": 1}
    _, baseline, base_max = run_bf(
        tmp_path / "baseline", IDS, genotypes, monkeypatch, branch="D",
    )
    _, observed, actual_max = run_bf(
        tmp_path / "extra", "XABCDEFG", genotypes, monkeypatch, branch="D",
    )
    assert observed == baseline
    np.testing.assert_array_equal(actual_max[0][0], base_max[0][0])
    assert actual_max[0][1] == base_max[0][1]
