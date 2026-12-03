import csv
import gzip
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from topdown_agent.service.tooldefs import hooks_module

pass

HEADER = 'ModifiedPeptide\tPrecursorCharge\tPrecursorMz\tTr_recalibrated\tProductMz\tLibraryIntensity\n'
ROW = 'PEPTIDEK\t2\t464.7347\t12.5\t391.1823\t1\n'

@pytest.mark.parametrize('prefix', ['', 'PAR1_annotation\t'])
def test_plain_transition_header_remains_text(tmp_path, prefix):
    path = tmp_path / 'library.tsv'
    path.write_text(prefix + HEADER + ('sample\t' if prefix else '') + ROW)
    hooks_module("diann")._sniff_diann_library(path)

def test_ordinary_report_gets_a_format_hint(tmp_path):
    path = tmp_path / 'library.tsv'
    path.write_text('Protein\tPeptide\tIntensity\nP1\tPEPTIDEK\t1\n')
    assert hooks_module("diann")._sniff_diann_library(path) is not None

def test_gzip_gets_an_uncertain_format_hint(tmp_path):
    path = tmp_path / 'library.tsv.gz'
    path.write_bytes(gzip.compress((HEADER + ROW).encode()))
    assert hooks_module("diann")._sniff_diann_library(path) is not None

def test_large_file_only_reads_bounded_header(tmp_path, monkeypatch):
    path = tmp_path / 'library.tsv'
    with path.open('wb') as stream:
        stream.write((HEADER + ROW).encode())
        stream.truncate(256 * 1024 * 1024)
    original = Path.open
    reads = []
    class Tracked:
        def __init__(self, inner): self.inner = inner
        def __enter__(self): return self
        def __exit__(self, *args): return self.inner.__exit__(*args)
        def read(self, n=-1):
            assert 0 <= n <= 8192, n
            reads.append(n)
            return self.inner.read(n)
        def __getattr__(self, name): return getattr(self.inner, name)
    def opened(self, *args, **kwargs):
        stream = original(self, *args, **kwargs)
        return Tracked(stream) if self == path else stream
    monkeypatch.setattr(Path, 'open', opened)
    hooks_module("diann")._sniff_diann_library(path)
    assert reads and sum(reads) <= 8196

@pytest.mark.parametrize('unit,rt', [('minutes',12.5),('seconds',750.),('irt',-25.0),('arbitrary',-1.5)])
@pytest.mark.parametrize('charge,sequence', [(1,'PEPTIDEK'),(2.0,'AC(UniMod:4)DM(UniMod:35)K'),(4,'(UniMod:1)PEPTIDEK')])
def test_legal_conversion_values_are_retained(tmp_path, unit, rt, charge, sequence):
    from topdown_agent.service.library_conversion import convert_library, verify_conversion
    source = tmp_path / 'library.parquet'; output = tmp_path / 'library.tsv'
    row = {'Modified.Sequence':sequence, 'Precursor.Charge':charge, 'Precursor.Mz':464.7347,
           'RT':rt, 'Fragment.Mz':391.1823, 'Relative.Intensity':0., 'Fragment.Type':'y',
           'Fragment.Charge':1.0, 'Fragment.Series.Number':3.0, 'Decoy':False,
           'Fragment.Loss.Type':'noloss', 'Ion.Mobility':0.95, 'Annotation':'retained'}
    pq.write_table(pa.table({k:[v] for k,v in row.items()}).replace_schema_metadata({b'rt_unit':unit.encode()}), source)
    if unit == 'arbitrary':
        # The explicit unit contract requires an identified physical or iRT scale.
        with pytest.raises(ValueError, match='RT unit'):
            convert_library(source, output, rt_unit=unit)
        assert not output.exists()
        return
    convert_library(source, output, rt_unit=unit)
    verified = verify_conversion(source, output)
    assert verified['verified'] and verified['output_rt_unit']==unit
    with output.open() as f: data = next(csv.DictReader(f, delimiter='\t'))
    assert data['ModifiedPeptide']==sequence and data['PrecursorCharge']==str(int(charge))
    assert float(data['Tr_recalibrated'])==rt and data['FragmentCharge']=='1'
    assert data['FragmentSeriesNumber']=='3' and data['Annotation']=='retained'
    hooks_module("diann")._sniff_diann_library(output)
