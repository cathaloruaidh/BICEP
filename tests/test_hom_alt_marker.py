"""Preserve the production exclusion key; include real cyvcf2/VCF execution."""
import ast
import csv
from pathlib import Path
import sys
from types import SimpleNamespace

import cyvcf2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import BayesFactor
from BF_Functions import genotypeString


@pytest.mark.parametrize('size',range(1,13))
def test_production_marker_assignment_is_not_truncated(size):
    # Execute the two production statements without copying their implementation.
    tree = ast.parse((ROOT/'src/BayesFactor.py').read_text())
    fn = next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='BF_main')
    assign = [n for n in fn.body if isinstance(n,ast.Assign) and
              any(isinstance(t,ast.Name) and t.id=='varString' for t in n.targets)]
    mask = [n for n in fn.body if isinstance(n,ast.Expr) and
            isinstance(n.value,ast.Call) and isinstance(n.value.func,ast.Attribute) and
            n.value.func.attr=='putmask']
    assert len(assign)==len(mask)==1
    ns = {'np':np,'genotypeString':genotypeString,
          'genotypes':np.zeros((size,2),dtype=int),'homozygous':np.array([True,False])}
    exec(compile(ast.Module(body=assign+mask,type_ignores=[]),'production-mask','exec'),ns)
    assert ns['varString'][0]=='HOM_ALT'
    assert ns['varString'][1]=='0'*size


@pytest.mark.parametrize('genotypes,expected',[
    (('1/1','0/0','0/1'),'HOM_ALT'),
    (('0/0','1/1','0/1'),'HOM_ALT'),
    (('0/1','0/0','0/1'),'101'),
])
def test_native_vcf_small_pedigree_exclusion(tmp_path,monkeypatch,genotypes,expected):
    assert cyvcf2.__version__, 'Real native cyvcf2 is required'
    fam=tmp_path/'family.fam';vcf=tmp_path/'family.vcf'
    fam.write_text('F1\tF\t0\t0\t1\t2\nF1\tM\t0\t0\t2\t1\nF1\tC\tF\tM\t1\t2\n')
    vcf.write_text('##fileformat=VCFv4.2\n##contig=<ID=1,length=1000>\n'
       '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n'
       '#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tF\tM\tC\n'
       '1\t100\tv1\tA\tC\t.\tPASS\t.\tGT\t'+'\t'.join(genotypes)+'\n')
    args=SimpleNamespace(cores=1,fam=str(fam),vcf=str(vcf),prefix='result',minAff=0,
         priorCaus='uniform',priorNeut='uniform',branch=None,tempDir=str(tmp_path)+'/',
         outputDir=str(tmp_path)+'/',cnv=False,key=None)
    # Only the interprocess cache is replaced. Native reading and the production
    # pedigree, inheritance calculations, score and output path execute.
    monkeypatch.setattr(BayesFactor,'Manager',lambda:SimpleNamespace(dict=dict))
    with np.errstate(divide='ignore'):
        BayesFactor.BF_main(args)
    with (tmp_path/'result.BF.txt').open() as handle:
        rows=list(csv.DictReader(handle,delimiter='\t'))
    assert len(rows)==1
    assert rows[0]['STRING']==expected
    if expected=='HOM_ALT':
        assert float(rows[0]['BF'])==0
    else:
        assert np.isfinite(float(rows[0]['BF']))
