import pytest


@pytest.mark.parametrize(("command", "expected"), [
    pytest.param("cp -t output -- one.txt two.txt", ("output/one.txt", "output/two.txt"), id="cp-target-option"),
    pytest.param("mv --target-directory=output one.txt", ("output/one.txt",), id="mv-target-option"),
    pytest.param("install -m 644 -toutput one.txt", ("output/one.txt",), id="install-target-option"),
    pytest.param("cp source/one.txt output", ("output/one.txt",), id="directory-destination"),
    pytest.param("mv -T one.txt output", ("output",), id="explicit-file-destination"),
    pytest.param("tee -a -- 'one file' two.txt", ("one file", "two.txt"), id="tee-operands"),
    pytest.param("printf x > a.txt 2>> b.txt 3>&1", ("a.txt", "b.txt"), id="multiple-redirects"),
    pytest.param("cd ./output && echo x > a.txt", ("output/a.txt",), id="literal-cwd"),
    pytest.param('cd "$somewhere" && echo x > a.txt', (), id="unknown-cwd"),
    pytest.param('printf x > "$target" > /dev/null', (), id="dynamic-redirect"),
    pytest.param("echo x > a\\ b.txt", ("a b.txt",), id="escaped-redirect"),
    pytest.param("cp *.csv sub/", ("sub/one.csv", "sub/two.csv"), id="glob-cp-dir"),
    pytest.param("cp -r d1/* d2/", ("d2/nested.csv",), id="glob-cp-recursive"),
    pytest.param("cp *.txt output", ("output/alpha.txt",), id="glob-cp-plain-dir"),
    pytest.param("cp -t output *.txt", ("output/alpha.txt",), id="glob-cp-target-flag"),
    pytest.param("cp --dereference one.txt out.txt", ("out.txt",), id="cp-dereference"),
    pytest.param("env cp one.txt out.txt", ("out.txt",), id="wrapper-env"),
    pytest.param("timeout 5 cp one.txt out.txt", ("out.txt",), id="wrapper-timeout"),
    pytest.param("nice -n 5 cp one.txt out.txt", ("out.txt",), id="wrapper-nice"),
    pytest.param("nohup cp one.txt out.txt", ("out.txt",), id="wrapper-nohup"),
    pytest.param("command cp one.txt out.txt", ("out.txt",), id="wrapper-command"),
    pytest.param("sort -o out.txt one.txt", ("out.txt",), id="sort-short-output"),
    pytest.param("sort --output=out.txt one.txt", ("out.txt",), id="sort-long-output"),
    pytest.param("ln -sf one.txt out.txt", ("out.txt",), id="ln-symbolic-force"),
])
def test_extracts_write_targets(tmp_path, command, expected):
    from topdown_agent.agent.bash_targets import write_targets

    (tmp_path / "output").mkdir()
    (tmp_path / "sub").mkdir()
    (tmp_path / "d1").mkdir()
    (tmp_path / "d2").mkdir()
    for name in ("one.csv", "two.csv", "alpha.txt", "d1/nested.csv"):
        (tmp_path / name).write_text("x\n")
    assert write_targets(command, tmp_path) == tuple(tmp_path / path for path in expected)


@pytest.mark.parametrize("command", [
    pytest.param("cp *.missing output", id="unmatched-glob-dir"),
    pytest.param("cp --debug one.txt out.txt", id="cp-unknown-long"),
    pytest.param("cp -Z one.txt out.txt", id="cp-unknown-short"),
    pytest.param("mv -Z one.txt out.txt", id="mv-unknown-short"),
    pytest.param("mv --exchange one.txt out.txt", id="mv-exchange"),
    pytest.param("echo one.txt | xargs cp out.txt", id="xargs-cp"),
])
def test_unparseable_write_targets_flag_uncertainty(tmp_path, command):
    from topdown_agent.agent.bash_targets import analyze_write_targets

    (tmp_path / "output").mkdir()
    report = analyze_write_targets(command, tmp_path)
    assert report.uncertain is True


@pytest.mark.parametrize("command", [
    pytest.param("sort --help", id="sort-help"),
    pytest.param("sort --version", id="sort-version"),
    pytest.param("cp --help", id="cp-help"),
    pytest.param("mv --version", id="mv-version"),
    pytest.param("install --help", id="install-help"),
    pytest.param("ln --help", id="ln-help"),
    pytest.param("tee --help", id="tee-help"),
    pytest.param("sort --help -o out.txt", id="sort-help-with-output"),
    pytest.param("sort --version -o out.txt in.txt", id="sort-version-with-output"),
    pytest.param("cp --help one.txt out.txt", id="cp-help-with-operands"),
    pytest.param("cp --version one.txt out.txt", id="cp-version-with-operands"),
    pytest.param("mv --help one.txt out.txt", id="mv-help-with-operands"),
    pytest.param("install --version one.txt out.txt", id="install-version-with-operands"),
    pytest.param("ln --version one.txt out.txt", id="ln-version-with-operands"),
    pytest.param("tee --help out.txt", id="tee-help-with-operand"),
    pytest.param("tee --version out.txt", id="tee-version-with-operand"),
])
def test_help_and_version_flags_report_no_write_targets(tmp_path, command):
    from topdown_agent.agent.bash_targets import TargetReport, analyze_write_targets

    # Help and version flags exit after printing without creating or overwriting files.
    report = analyze_write_targets(command, tmp_path)
    assert report == TargetReport(targets=(), uncertain=False, hint=None)


@pytest.mark.parametrize("command", [
    pytest.param("cp --bogus a b", id="cp-bogus"),
    pytest.param("tee --bogus f", id="tee-bogus"),
    pytest.param("xargs cp --help", id="xargs-cp-help"),
])
def test_unknown_flags_and_xargs_preserve_uncertainty(tmp_path, command):
    from topdown_agent.agent.bash_targets import TargetReport, analyze_write_targets

    report = analyze_write_targets(command, tmp_path)
    assert report == TargetReport(targets=(), uncertain=True, hint=".")


def test_sort_version_sort_still_reports_output_target(tmp_path):
    from topdown_agent.agent.bash_targets import TargetReport, analyze_write_targets

    report = analyze_write_targets("sort --version-sort -o out.txt in.txt", tmp_path)
    assert report == TargetReport(targets=(tmp_path / "out.txt",), uncertain=False, hint=None)
