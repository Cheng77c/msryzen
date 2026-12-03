import os, subprocess, sys, time
from pathlib import Path
import psutil, pytest

@pytest.mark.parametrize('explicit_close',[False,True])
@pytest.mark.parametrize('monitor_env',['0',None])
def test_server_lifecycle_can_exit(tmp_path,explicit_close,monitor_env):
    marker=tmp_path/'lifespan-ended'
    code='''
import asyncio, sys
from pathlib import Path
from topdown_agent.api.app import app
from topdown_agent.runtime import state_db
from topdown_agent.agent import run_wake
run_wake.available=lambda:False
async def main():
    async with app.router.lifespan_context(app):
        await state_db.get_job_store().initialize()
        await state_db.get_thread_store().initialize()
    if sys.argv[2]=='True': await state_db.aclose_stores()
asyncio.run(main())
Path(sys.argv[1]).write_text('lifespan and event loop ended')
'''
    cmd=[sys.executable,'-B','-c',code,str(marker),str(explicit_close)]
    env=dict(os.environ,STUDIO_WORKSPACE=str(tmp_path),STUDIO_STATE_DIR=str(tmp_path/'state'),TOPDOWN_TOOL_DETECT='0')
    for key in ['CANVAS_DRAFT_GC_ENABLED','JOB_MONITOR_ENABLED']:env.pop(key,None)
    if monitor_env is not None:
        env['JOB_MONITOR_ENABLED']=monitor_env
    with (tmp_path/'child.log').open('w') as output:
        p=subprocess.Popen(cmd,cwd=Path(__file__).resolve().parents[2],env=env,stdout=output,stderr=subprocess.STDOUT)
        try:
            deadline=time.monotonic()+45
            while not marker.exists() and p.poll() is None and time.monotonic()<deadline:time.sleep(.05)
            assert marker.exists(),(tmp_path/'child.log').read_text()
            try:code=p.wait(timeout=2)
            except subprocess.TimeoutExpired:code=None
            print('PROCESS_EXIT',{'explicit_close':explicit_close,'lifespan_ended':True,'exit_code':code,'still_alive':p.poll() is None})
            assert code==0,'Process stayed alive after API lifespan and asyncio.run ended'
        finally:
            if p.poll() is None:
                identity=psutil.Process(p.pid)
                assert identity.ppid()==os.getpid() and identity.cmdline()==cmd
                print('CLEANUP',{'pid':p.pid,'parent_and_cmdline_verified':True})
                p.terminate();p.wait(timeout=5)
