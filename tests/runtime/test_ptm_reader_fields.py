"""Raw fields retain the TopPIC 1.8.1 reader's interpretation."""
import pytest

from topdown_agent.runtime.ptm_format import PTMFormatError, PTMVerificationIncomplete, parse_modifications


@pytest.mark.parametrize('table,reason', [
    ('Neutral,12.5, K,any,-1\n', '残基'),
    ('Neutral,12.5,K ,any,-1\n', '残基'),
    ('Neutral,12.5,K, any,-1\n', '位置'),
    ('Neutral,12.5,K,any ,-1\n', '位置'),
    ('Neutral,12.5,K,any,2147483648\n', '范围'),
    ('Neutral,12.5,K,any,-2147483649\n', '范围'),
])
def test_official_reader_failure_is_not_marked_valid(table, reason):
    with pytest.raises(PTMFormatError, match=reason):
        parse_modifications(table)


def test_names_are_preserved_and_compared_exactly():
    rows = parse_modifications(' Neutral ,12.5,K,any,-1\nNeutral,2,Q,N-term,-1\n')
    assert [row['name'] for row in rows] == [' Neutral ', 'Neutral']


@pytest.mark.parametrize('identifier', [-2147483648, 2147483647])
def test_cpp_int_boundaries_are_readable(identifier):
    assert parse_modifications(f'Neutral,12.5,K,any,{identifier}\n')[0]['unimod_id'] == identifier


@pytest.mark.parametrize('mass,identifier', [
    ('1_2.5', '-1suffix'),
    (' 12.5suffix', '+2147483647tail'),
    ('0x1.8p+1', '0x10'),
])
def test_cpp_numeric_prefixes_are_not_reinterpreted(mass, identifier):
    with pytest.raises(PTMVerificationIncomplete, match='未完整核实'):
        parse_modifications(f'Neutral,{mass},K,any,{identifier}\n')


@pytest.mark.parametrize('mass', [
    '2.2250738585072012e-308', '2.2250738585072014e-308', '1e0', '1E+2', '-1e-6',
    '0.0000001', '12.1234567', '12.5000000',
    '100000.000001', '-100000.000001', '100001', '-100001',
    pytest.param('1' + '0' * 5000, id='long-integer'),
    '0', '-0', '0.000000', '-0.000000',
    '+12.5', '.5', '-.5', '12.', ' 12.5', '12.5 ', '１２', '١٢', 'nan', 'inf',
])
def test_mass_outside_decimal_grammar_is_unverified(mass):
    with pytest.raises(PTMVerificationIncomplete, match='未完整核实'):
        parse_modifications(f'Neutral,{mass},K,any,-1\n')


@pytest.mark.parametrize('mass', [
    '1', '-1', '12.5', '0.000001', '-0.000001', '99999.999999', '-99999.999999',
    '100000', '-100000', '100000.000000', '-100000.000000',
    '000001.000001', '000100000.000000', '0.100000',
])
def test_decimal_mass_boundaries_are_verified(mass):
    assert parse_modifications(f'Neutral,{mass},K,any,-1\n')[0]['mass'] == float(mass)


@pytest.mark.parametrize('mass', ['1e0', '100000.000001', '0',
                                  pytest.param('1' + '0' * 5000, id='long-integer')])
def test_mass_is_checked_as_text_before_float_conversion(monkeypatch, mass):
    from topdown_agent.runtime import ptm_format

    def unexpected_conversion(value):
        pytest.fail('质量文本尚未通过核实，不应转为浮点数')

    monkeypatch.setattr(ptm_format, 'float', unexpected_conversion, raising=False)
    with pytest.raises(PTMVerificationIncomplete, match='未完整核实'):
        parse_modifications(f'Neutral,{mass},K,any,-1\n')
