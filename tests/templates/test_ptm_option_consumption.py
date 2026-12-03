"""Values of TopPIC 1.8.1 options are consumed before modification decoding."""
import shlex

import pytest

from topdown_agent.service.modification_contract import modification_configuration
from topdown_agent.service.specs import TOOL_SPECS

# v1.8.1 src/console/toppic_argument.cpp, desc.add_options(), not display_desc.
VALUE_OPTIONS = [
    ('activation', 'a'), ('fixed-mod', 'f'), ('n-terminal-form', 'n'),
    ('n-terminal-label', 'N'), ('num-shift', 's'), ('min-shift', 'm'),
    ('max-shift', 'M'), ('variable-ptm-num', 'S'), ('variable-ptm-file-name', 'b'),
    ('mass-error-tolerance', 'e'), ('proteoform-error-tolerance', 'p'),
    ('proteoform-type', 'R'), ('spectrum-cutoff-type', 't'), ('spectrum-cutoff-value', 'v'),
    ('proteoform-cutoff-type', 'T'), ('proteoform-cutoff-value', 'V'),
    ('local-ptm-file-name', 'B'), ('miscore-threshold', 'H'),
    ('num-combined-spectra', 'r'), ('combined-file-name', 'c'),
    ('thread-number', 'u'), ('top-prsm-number', 'U'),
    ('filtering-result-number', None), ('database-file-name', None),
    ('spectrum-file-name', None),
]


@pytest.mark.parametrize('flag', [flag for name, short in VALUE_OPTIONS
    for flag in (['--' + name, '-' + short] if short else ['--' + name])])
@pytest.mark.parametrize('value', ['-fC57', '-S0', '-btable.txt'])
def test_option_value_is_not_reinterpreted_as_modification_option(flag, value):
    record = modification_configuration(TOOL_SPECS["toppic"], {'extra_cmdline': shlex.join([flag, value])})
    if flag not in ('-f', '--fixed-mod'):
        assert record['configured_params']['fixed_mod'] is None, record
    if flag not in ('-S', '--variable-ptm-num'):
        assert record['effective_variable_limit'] == 3, record
    if flag not in ('-b', '--variable-ptm-file-name'):
        assert record['configured_params']['variable_ptm_file_name'] is None, record


@pytest.mark.parametrize('extra', [
    '-c=-fC57 -S2', '--combined-file-name=-fC57 -S2',
    '-c-fC57 -S2', '-c -fC57 -S2',
])
def test_following_independent_option_is_still_consumed(extra):
    record = modification_configuration(TOOL_SPECS["toppic"], {'extra_cmdline': extra})
    assert record['configured_params']['fixed_mod'] is None
    assert record['effective_variable_limit'] == 2


def test_end_of_options_keeps_option_shaped_positional_values():
    record = modification_configuration(TOOL_SPECS["toppic"], {'extra_cmdline': '-- -fC57 -S0'})
    assert record['configured_fixed_modifications'] == []
    assert record['effective_variable_limit'] == 3
