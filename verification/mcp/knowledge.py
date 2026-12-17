"""Run exact public-derived package queries over both real MCP processes and SDK."""
from oracle import *
import asyncio, hashlib
from mcp import Client, StdioServerParameters
sys.path.insert(0,src)
from nanolize.knowledge import write_knowledge_package

binary=str(pathlib.Path('rust/target/release/examples/sub_nano_mcp.exe').resolve(strict=True))
data=json.loads(pathlib.Path(sys.argv[1]).read_text(encoding='utf-8'))
def query(i,package,**args):
    return msg(i,'tools/call',name='query_agent_knowledge',arguments={'package':package,**args})
def value(reply):
    r=reply['result']
    assert not r.get('isError'),r
    assert json.loads(r['content'][0]['text'])==r['structuredContent']
    return r['structuredContent']
def listing(i):
    return msg(i,'tools/list')
def digest(path):
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in pathlib.Path(path).iterdir()}
rows=data['queries']+data['rich_queries']
with tempfile.TemporaryDirectory() as d:
    for i,pkg in enumerate([data['package'],data['rich_packages']['full'],data['rich_packages']['reduced']]):
        target=pathlib.Path(d)/('package '+str(i))
        write_knowledge_package(pkg,target)
        target=str(target.resolve(strict=True))
        before=digest(target)
        probes=[r for r in rows if r['expected']['package_sha256']==pkg['package_sha256']]
        seq=[init,ready,listing(2)]
        for n,row in enumerate(probes):
            seq.extend([query(3+2*n,target,**row['arguments']),query(4+2*n,pkg,**row['arguments'])])
        a,b=run(oracle,d,seq),run([binary,d,target],d,seq)
        upstream={t['name']:t for t in a[1]['result']['tools']}
        native={t['name']:t for t in b[1]['result']['tools']}
        assert len(upstream)==51 and set(native)=={
            'inspect_repository','discover_capabilities','operation_identity','query_agent_knowledge'
        }
        refused=run([binary,d,target],d,[init,ready,msg(2,'tools/call',name='export_agent_knowledge',arguments={})])[-1]
        assert refused['result']['isError'] and refused['result']['content'][0]['text']=='Unknown tool: export_agent_knowledge'
        assert set(native['query_agent_knowledge']['inputSchema']['properties'])==set(upstream['query_agent_knowledge']['inputSchema']['properties'])
        for n,(l,r) in enumerate(zip(a[2:],b[2:],strict=True)):
            assert value(l)==value(r)==probes[n//2]['expected'],(i,n)
        print('Exact raw stdio payloads',len(b)-2,'on',i,flush=True)
        shifted=dict(pkg,package_sha256='0'*64)
        invalid=[query(2,str(pathlib.Path(d)/'other')),query(3,target+'/index.json'),query(4,shifted),query(5,target,limit=0),query(6,target,capability_id='not-a-capability')]
        denied=run([binary,d,target],d,[init,ready,*invalid])
        assert all(x['result']['isError'] and 'structuredContent' not in x['result'] for x in denied[1:])
        assert run([binary,d],d,[init,ready,query(2,target)])[-1]['result']['isError']
        print('6 refusals, including valid path that was not bound at startup',flush=True)
        async def sdk():
            setup=StdioServerParameters(command=binary,args=[d,target],cwd=d)
            async with Client(setup,read_timeout_seconds=30) as client:
                tools={t.name for t in (await client.list_tools()).tools}
                assert tools==set(native)
                for row in probes:
                    r=await client.call_tool('query_agent_knowledge',{'package':target,**row['arguments']})
                    assert not r.is_error and r.structured_content==row['expected']
                r=await client.call_tool('operation_identity',{'include_catalog':True})
                assert r.structured_content['operation_count']==4
                assert {x['name'] for x in r.structured_content['catalog']}==tools
        asyncio.run(sdk())
        assert digest(target)==before
        print('SDK payload, exact scoped catalog, and unchanged package bytes confirmed',flush=True)
