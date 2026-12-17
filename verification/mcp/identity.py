"""Compare identity semantics with pinned upstream and the actual catalog on the wire."""
import asyncio, hashlib
from mcp import Client, StdioServerParameters
from oracle import *
binary=str(pathlib.Path('rust/target/release/examples/sub_nano_mcp.exe').resolve(strict=True))
def call(i,**kwargs):
    return msg(i,'tools/call',name='operation_identity',arguments=kwargs)
def compact(value):
    return json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()
def result(reply):
    p=reply['result']
    assert not p.get('isError'),p
    return p['structuredContent']
with tempfile.TemporaryDirectory() as d:
    seq=[init,ready,msg(2,'tools/list'),call(3),call(4,include_catalog=True),call(5,expected_digest='BAD')]
    up=run(oracle,d,seq)
    native=run([binary,d],d,seq)
    for replies, count in [(up,51),(native,3)]:
        names=[v['name'] for v in replies[1]['result']['tools']]
        assert len(names)==count and len(set(names))==count
        if count==51: print('Upstream inventory:',', '.join(sorted(names)))
        summary,full=map(result,replies[2:4])
        assert summary['operation_count']==len(names) and 'catalog' not in summary
        assert summary['compatibility']=='unknown' and summary['operation']=='identity'
        assert {row['name'] for row in full['catalog']}==set(names)
        assert {k:v for k,v in full.items() if k!='catalog'}==summary
        assert replies[4]['result']['isError']
        print('compact, detailed and invalid digest checks matched for',count,'tools')
    refs={v['name']:v for v in native[1]['result']['tools']}
    full=result(native[3])
    for row in full['catalog']:
        tool=refs[row['name']]
        for a,b in [('input_schema','inputSchema'),('output_schema','outputSchema'),('description','description'),('annotations','annotations')]:
            assert row[a]==tool[b]
        assert row['policy']['effects']==['read_contract' if row['name']=='operation_identity' else 'read_target']
    expected=hashlib.sha256(compact(dict(schema_version=1,contract_revision=full['contract_revision'],package_version=full['version'],operations=full['catalog']))).hexdigest()
    assert expected==full['operation_contract_digest']
    origin=result(up[3])['operation_contract_digest']
    assert expected!=origin
    assert native[4]['result']==up[4]['result'],(native[4],up[4])
    queries=[(5,expected,'aligned'),(6,origin,'mismatch')]
    checks=run([binary,d],d,[init,ready,*[call(i,expected_digest=x) for i,x,_ in queries],call(7,include_catalog="true"),call(8,extra="no")])
    for reply,(_,_,status) in zip(checks[1:3],queries):
        assert result(reply)['compatibility']==status
    assert all(r['result']['isError'] for r in checks[3:])
    print('actual schema digest, upstream mismatch, and strict inputs validated')
    async def sdk():
        p=StdioServerParameters(command=binary,args=[d],cwd=d)
        async with Client(p,read_timeout_seconds=20) as client:
            r=await client.call_tool('operation_identity',{'expected_digest':expected,'include_catalog':True})
            assert not r.is_error and r.structured_content['compatibility']=='aligned'
            assert json.loads(r.content[0].text)==r.structured_content
            assert r.structured_content['catalog']==full['catalog']
        print('identity SDK response matches wire catalog')
    asyncio.run(sdk())
