import csv
import io
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from topdown_agent.service.tooldefs import hooks_module
from topdown_agent.service import checks

pass
HEADER='PAR1_annotation\tModifiedPeptide\tPrecursorCharge\tPrecursorMz\tTr_recalibrated\tProductMz\tLibraryIntensity\tNote\n'
ROW='sample\tPEPTIDEK\t2\t464.7347\t12.5\t391.1823\t1\tPAR1'
@pytest.mark.parametrize('newline',['','\n'])
@pytest.mark.parametrize('extension',['.tsv','.library'])
def test_text_with_both_magic_markers_remains_text(tmp_path,newline,extension):
    p=tmp_path/('transitions'+extension); p.write_text(HEADER+ROW+newline)
    rows=list(csv.DictReader(io.StringIO(p.read_text()),delimiter='\t'))
    assert len(rows)==1 and rows[0]['ProductMz']=='391.1823' and rows[0]['Note']=='PAR1'
    hooks_module("diann")._sniff_diann_library(p)

@pytest.mark.parametrize('extension',['.parquet','.tsv','.speclib'])
@pytest.mark.parametrize('cut',[0,1,4,8])
def test_native_or_truncated_parquet_is_advisory(tmp_path,extension,cut):
    p=tmp_path/('native'+extension)
    pq.write_table(pa.table({'ModifiedPeptide':['PEPTIDEK'],'ProductMz':[391.1823]}),p)
    data=p.read_bytes()
    if cut:p.write_bytes(data[:-cut])
    assert hooks_module("diann")._sniff_diann_library(p) is not None


@pytest.mark.parametrize('kind', ['text', 'truncated', 'unknown'])
@pytest.mark.parametrize('entry', ['preflight', 'service', 'adapter', 'extra_lib'])
async def test_library_entry_points_use_the_same_content_check(tmp_path, monkeypatch, kind, entry):
    from tests import _trust_doubles
    from topdown_agent.service.models import ToolBinaryConfig, ToolServiceConfig
    from topdown_agent.service.service import ToolService
    from topdown_agent.service.specs import TOOL_SPECS
    from topdown_agent.templates.loader import validate
    from topdown_agent.templates.semantic_preflight import preflight_template

    path = tmp_path / 'library.speclib'
    if kind == 'text':
        path.write_text(HEADER + ROW)
    elif kind == 'truncated':
        pq.write_table(pa.table({'ModifiedPeptide': ['PEPTIDEK'], 'ProductMz': [391.1823]}), path)
        path.write_bytes(path.read_bytes()[:-8])
    else:
        path.write_bytes(b'\x00\x01unrecognized-library\x00')
    raw = tmp_path / 'input.mzML'
    raw.write_text('<mzML/>')
    params = {'extra_cmdline': f'--lib "{path}"'} if entry == 'extra_lib' else {'library_path': str(path)}
    if entry == 'extra_lib':
        text = tmp_path / 'transitions.tsv'
        text.write_text(HEADER + ROW + '\n')
        params['library_path'] = str(text)
    if entry == 'preflight':
        template = validate({'id': 'neutral-input', 'label': 'neutral-input', 'description': 'Transition input',
                             'steps': [{'step_id': 'search', 'tool': 'diann', 'params': params}], 'edges': []}, origin='user')
        errors = [e for e in preflight_template(template).errors if e.code == 'UNSUPPORTED_INPUT_FORMAT']
        assert not errors, errors
    elif entry in ('adapter', 'extra_lib'):
        checks.validate_inputs(TOOL_SPECS["diann"], (raw,), params)
    else:
        _trust_doubles.confirm(monkeypatch, tmp_path / 'trust', _trust_doubles.STAND_IN)
        service = ToolService(ToolServiceConfig(binaries={'diann': ToolBinaryConfig(
            binary=_trust_doubles.STAND_IN)}), verify_binaries=False)
        result = await service.validate('diann', [str(raw)], params)
        assert result.valid, result.errors


@pytest.mark.parametrize('suffix', ['.csv', '.parquet', '.speclib'])
def test_quoted_text_columns_are_parsed(tmp_path, suffix):
    path = tmp_path / ('transitions' + suffix)
    path.write_text('\ufeff"ModifiedPeptide","ProductMz","Note"\n"PEPTIDEK",391.1823,"a,b"\n')
    hooks_module("diann")._sniff_diann_library(path)


@pytest.mark.parametrize('data', [
    b'ModifiedPeptide\tProductMz\nPEPTIDEK\n',
    b'ModifiedPeptide\tProductMz\n"PEPTIDEK\t391.1823\n',
    b'ModifiedPeptide\tProductMz\nPEPTIDEK\t\x00391.1823\n',
    b'ModifiedPeptide\tProductMz\nPEPTIDEK\t\xff\n',
])
def test_unparseable_text_gets_an_uncertain_format_note(tmp_path, data):
    path = tmp_path / 'transitions.speclib'
    path.write_bytes(data)
    assert hooks_module("diann")._sniff_diann_library(path) is not None


def test_marker_envelope_does_not_establish_parquet(tmp_path):
    path = tmp_path / 'transitions.speclib'
    path.write_bytes(b'PAR1' + b'not metadata' + (12).to_bytes(4, 'little') + b'PAR1')
    assert hooks_module("diann")._sniff_diann_library(path) is not None


def test_large_parquet_reads_only_a_bounded_sample_and_real_metadata(tmp_path, monkeypatch):
    path = tmp_path / 'library.speclib'
    pq.write_table(pa.table({'ModifiedPeptide': ['PEPTIDEK'], 'ProductMz': [391.1823]}), path)
    original_bytes = path.read_bytes()
    length = int.from_bytes(original_bytes[-8:-4], 'little')
    footer = original_bytes[-8-length:]
    with path.open('wb') as stream:
        stream.write(b'PAR1')
        stream.seek(256 * 1024 * 1024)
        stream.write(footer)
    original_open = Path.open
    original_reader = pq.ParquetFile
    reads, parsed = [], []

    class Tracked:
        def __init__(self, inner): self.inner = inner
        def __enter__(self): return self
        def __exit__(self, *args): return self.inner.__exit__(*args)
        def read(self, n=-1):
            assert 0 <= n <= 8192
            reads.append(n)
            return self.inner.read(n)
        def __getattr__(self, name): return getattr(self.inner, name)

    def opened(self, *args, **kwargs):
        stream = original_open(self, *args, **kwargs)
        return Tracked(stream) if self == path else stream

    def metadata_reader(source, **kwargs):
        reader = original_reader(source, **kwargs)
        parsed.append(reader.metadata.num_rows)
        return reader

    monkeypatch.setattr(Path, 'open', opened)
    monkeypatch.setattr(pq, 'ParquetFile', metadata_reader)
    assert hooks_module("diann")._sniff_diann_library(path) is not None
    assert parsed == [1]
    assert sum(reads) <= 8192 + len(footer)
