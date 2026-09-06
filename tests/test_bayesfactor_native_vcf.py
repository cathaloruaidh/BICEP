"""Native cyvcf2 integration gate. Requires an installed cyvcf2, not a stub."""
import pytest
import cyvcf2

from test_bayesfactor_sample_mapping import DEFAULT_GT, IDS, run_bf


@pytest.mark.parametrize("samples", ["XABCDEFG", "ABCXDEFG", "ABCDEFGX"])
def test_native_vcf_with_extra_samples(tmp_path, monkeypatch, samples):
    # Do not silently count the offline import-only stub as native validation.
    assert getattr(cyvcf2, "__version__", None), "Install native cyvcf2 first"
    genotypes = {**DEFAULT_GT, "X": 1}
    _, baseline, _ = run_bf(
        tmp_path / "baseline", IDS, genotypes, monkeypatch, native=True,
    )
    _, observed, _ = run_bf(
        tmp_path / "extra", samples, genotypes, monkeypatch, native=True,
    )
    assert observed == baseline
