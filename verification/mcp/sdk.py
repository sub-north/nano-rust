"""Exercise a real MCP client, native startup isolation and malformed message recovery."""
import asyncio,json,os,pathlib,subprocess,tempfile
from mcp import Client, StdioServerParameters
binary=str(pathlib.Path('rust/target/release/examples/sub_nano_mcp.exe').resolve(strict=True))

async def verify(d):
    root=pathlib.Path(d)
    src=root/'item.py'
    src.write_text("raise RuntimeError('never execute project code')\n",encoding='utf-8')
    params=StdioServerParameters(command=binary,args=[d],cwd=d)
    async with Client(params,read_timeout_seconds=30) as client:
        tools=(await client.list_tools()).tools
        assert len(tools)==3
        for t in tools:
            if t.name=="operation_identity": continue
            a=t.annotations
            assert a.read_only_hint and a.idempotent_hint and not a.destructive_hint and not a.open_world_hint
            assert t.input_schema['additionalProperties'] is False
            r=await client.call_tool(t.name,{'path':d})
            assert not r.is_error and isinstance(r.structured_content,dict),r
            assert json.loads(r.content[0].text)==r.structured_content
            print(t.name,'validated through SDK')
        src.unlink()
        r=await client.call_tool('discover_capabilities',{'path':d})
        assert 'item.py' in r.structured_content['inventory']
        print('immutable snapshot after source removal')
    assert not list(root.iterdir()),list(root.iterdir())

with tempfile.TemporaryDirectory() as d:
    asyncio.run(verify(d))
    finite=subprocess.run([binary,d],input=b'not-json\n{"jsonrpc":"2.0","method":"ping","id":"ok"}\n',capture_output=True,timeout=15,check=True)
    bad,ok=map(json.loads,finite.stdout.splitlines())
    assert bad['error']['code']==-32700 and ok=={'jsonrpc':'2.0','id':'ok','result':{}}
    huge=subprocess.run([binary,d],input=b'x'*1048577,capture_output=True,timeout=15)
    assert huge.returncode!=0 and not huge.stdout and b'1 MiB' in huge.stderr
    print('parse recovery and input bound verified')
