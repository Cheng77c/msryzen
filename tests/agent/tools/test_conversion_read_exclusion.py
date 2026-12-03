"""Real execution checks using only neutral files under the test directory."""
import fcntl
import errno
import inspect
import json
import os
from pathlib import Path
import shlex
import sys
import pytest
from topdown_agent.agent.tools import bash_ops, library
from topdown_agent.service import sandbox, seccomp

async def run(work, command, monkeypatch, pinned=True):
    monkeypatch.setenv('STUDIO_SANDBOX_PROFILE','sandbox')
    monkeypatch.setenv('STUDIO_SANDBOX_ALLOW_NETWORK','0')
    raw=os.open(work,os.O_RDONLY|os.O_DIRECTORY)
    fd=fcntl.fcntl(raw,fcntl.F_DUPFD_CLOEXEC,seccomp.SECCOMP_FD+1)
    os.close(raw)
    try:
        options={'cwd_fd':fd} if pinned and 'cwd_fd' in inspect.signature(bash_ops.run_sandboxed).parameters else {}
        return await bash_ops.run_sandboxed(command, workspace=str(work),timeout_s=30,**options)
    finally: os.close(fd)

@pytest.mark.parametrize('pinned',[False,True])
async def test_denied_file_stays_hidden_in_selected_work_directory(tmp_path,monkeypatch,pinned):
    work=tmp_path/'work'; work.mkdir()
    neutral=work/'blocked.txt'; neutral.write_text('neutral-denied-marker')
    original=bash_ops.default_deny_read
    monkeypatch.setattr(bash_ops,'default_deny_read',lambda:[*original(),str(neutral)])
    command=shlex.join([sys.executable,'-c',"from pathlib import Path\ntry: print('READ_RESULT='+Path('blocked.txt').read_text())\nexcept OSError as exc: print('READ_DENIED='+str(exc.errno))"])
    text=await run(work,command,monkeypatch,pinned)
    print(json.dumps({'pinned':pinned,'result':text}))
    assert 'exit code 0' in text,text
    assert 'neutral-denied-marker' not in text,text

async def test_descriptor_execution_retains_network_env_and_limits(tmp_path,monkeypatch):
    work=tmp_path/'work';work.mkdir()
    monkeypatch.setenv('RVD4_NEUTRAL_VARIABLE','neutral-host-value')
    script="""import os,resource,socket,json
result={'env':os.getenv('RVD4_NEUTRAL_VARIABLE'),'cpu':resource.getrlimit(resource.RLIMIT_CPU),'file':resource.getrlimit(resource.RLIMIT_FSIZE)}
try:
 socket.socket(socket.AF_INET,socket.SOCK_STREAM)
 result['inet_socket']='opened'
except OSError as exc: result['inet_socket']=exc.errno
print('CHECK='+json.dumps(result))
"""
    text=await run(work,shlex.join([sys.executable,'-c',script]),monkeypatch)
    print(text)
    assert 'exit code 0' in text,text
    data=json.loads(next(line.removeprefix('CHECK=') for line in text.splitlines() if line.startswith('CHECK=')))
    assert data['env'] is None and data['inet_socket']==errno.EAFNOSUPPORT,data
    assert data['cpu'][0]==600 and data['file'][0]==8*1024**3,data

async def test_real_engine_respects_explicit_sample_read_exclusion(tmp_path,monkeypatch, file_workspace):
    from types import SimpleNamespace
    from tests.service.test_transition_streaming import source_table
    from topdown_agent.service.models import ToolBinaryConfig, ToolServiceConfig
    from topdown_agent.service.service import ToolService
    monkeypatch.setenv('STUDIO_SANDBOX_PROFILE','sandbox')
    source=source_table(tmp_path,changes={'FragmentType':['y','b'],'FragmentCharge':[1,1],'FragmentSeriesNumber':[3,2]})
    output=tmp_path/'converted.tsv'; library.conversion.convert_library(source,output)
    service=ToolService(ToolServiceConfig(binaries={'diann':ToolBinaryConfig(binary='/opt/fragpipe-tools/diann/diann-1.8.1.8')}),verify_binaries=False)
    real=bash_ops.run_sandboxed; original=bash_ops.default_deny_read; observed={}
    async def run_engine(command,**kwargs):
        args=shlex.split(command); sample=Path(args[args.index('--lib')+1])
        if not sample.is_absolute(): sample=Path(os.readlink(f"/proc/self/fd/{kwargs['cwd_fd']}"))/sample
        assert sample.is_file()
        # Supply one explicit read exclusion, as deployment configuration can.
        monkeypatch.setattr(bash_ops,'default_deny_read',lambda:[*original(),str(sample)])
        observed['excluded']=str(sample); observed['command']=args
        text=await real(command,**kwargs); observed['text']=text; return text
    monkeypatch.setattr(bash_ops,'run_sandboxed',run_engine)
    tool_adapter = SimpleNamespace(_workspace_root=tmp_path,_svc=service)
    config = await file_workspace(tool_adapter)
    tool = library.build_library_tools(tool_adapter)[0].with_config(config)
    receipt=json.loads(await tool.ainvoke({'action':'verify','source_path':str(source),
                                         'output_path':str(output),'wait':True}))
    monkeypatch.setattr(bash_ops,'default_deny_read',lambda:[*original(),str(output)])
    command=shlex.join(['/opt/fragpipe-tools/diann/diann-1.8.1.8','--lib',str(output),
                        '--out','report.tsv','--out-lib','loaded.tsv','--gen-spec-lib','--threads','1'])
    direct=await real(command,workspace=str(tmp_path),timeout_s=30)
    print(json.dumps({'observed':observed,'receipt':receipt,'excluded_workflow_input':direct},indent=2))
    assert 'DIA-NN' in direct and 'exit code 0' not in direct,direct
    assert not receipt['engine_read_verified'],observed

async def test_17_read_exclusion_checker_detects_removed_mask(tmp_path,monkeypatch):
    for name in ('normal','altered','restored'): (tmp_path/name).mkdir()
    async def check(name):
        with monkeypatch.context() as patch:
            await test_denied_file_stays_hidden_in_selected_work_directory(tmp_path/name,patch,False)
    await check('normal')
    original=sandbox._expand_deny_read
    with monkeypatch.context() as patch:
        patch.setattr(sandbox,'_expand_deny_read',lambda paths:[p for p in original(paths) if Path(p).name!='blocked.txt'])
        with pytest.raises(AssertionError,match='READ_RESULT=neutral-denied-marker'): await check('altered')
    await check('restored')
    print(json.dumps({'normal':'pass','removed_mask':'AssertionError','restored':'pass'}))
