"""Probe the real vendored MCP stdio server; no mock server or tool execution."""
import json, os, subprocess, sys, pathlib, tempfile
from importlib.metadata import version
print('SDK',version('mcp'))
src=str(pathlib.Path('upstream/src').resolve())
def msg(i, method, **params):
    return dict(jsonrpc='2.0',id=i,method=method,params=params)
init=msg(1,'initialize',protocolVersion='unknown',clientInfo={'name':'contract','version':'1'},capabilities={})
ready=dict(jsonrpc='2.0',method='notifications/initialized')
def run(command, directory, seq):
    env=dict(os.environ,PYTHONPATH=src,PYTHONDONTWRITEBYTECODE='1',PYTHONUTF8='1')
    if command!=oracle:
        env={k:v for k,v in env.items() if not k.upper().startswith("PYTHON")}
        env['PATH']=r"C:\Program Files\Git\cmd;C:\Windows\System32;C:\Windows"
    p=subprocess.Popen(command,cwd=directory,env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE)
    try:
        replies=[]
        for q in seq:
            p.stdin.write(json.dumps(q).encode()+b'\n')
            p.stdin.flush()
            if 'id' in q:
                line=p.stdout.readline()
                assert line, q
                result=json.loads(line)
                assert result['id']==q['id'],result
                replies.append(result)
        p.stdin.close()
        assert p.wait(timeout=10)==0
        return replies
    finally:
        if p.poll() is None: p.kill()
oracle=[sys.executable,'-m','nanolize.mcp_server']
probe=[init,ready,msg(2,'tools/list'),msg(3,'tools/call',name='inspect_repository',arguments={'zz':1}),msg(4,'tools/call',name='not_a_tool',arguments={}),msg(5,'nonsense'),msg(6,'ping')]
if __name__=='__main__':
    with tempfile.TemporaryDirectory() as d:
        replies=run(oracle,d,probe)
        print(replies[0]['result']['protocolVersion'],replies[0]['result']['capabilities'])
        tools=replies[1]['result']['tools']
        print('Registered:',len(tools))
        for t in tools:
            if t['name'] in ('inspect_repository','discover_capabilities'):print(json.dumps(t))
        for r in replies[2:]:print(json.dumps(r))
        assert len(tools)==51
