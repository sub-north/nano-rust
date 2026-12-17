"""Differential tests of actual stdio executables, including messages sent after errors."""
from oracle import *
import shutil

binary=str(pathlib.Path("rust/target/release/examples/sub_nano_mcp.exe").resolve(strict=True))
example=pathlib.Path("upstream/examples/capability_project").resolve()
def check(d):
    d=str(pathlib.Path(d).resolve(strict=True))
    call=lambda i,n,**a:msg(i,'tools/call',name=n,arguments={'path':d,**a})
    inspect='inspect_repository'
    discover='discover_capabilities'
    seq=probe+[call(7,inspect),call(8,inspect,limit=1),call(9,discover),call(10,inspect,limit=100,scope='.')]
    ref=run(oracle,d,seq)
    got=run([binary,d],d,seq)
    assert ref[0]['result']['protocolVersion']==got[0]['result']['protocolVersion']
    assert ref[0]['result']['capabilities']['tools']==got[0]['result']['capabilities']['tools'],ref[0]['result']['capabilities']
    tools={t['name']:t for t in got[1]['result']['tools']}
    assert set(tools)=={inspect,discover,"operation_identity"}
    print('3 native names /',len(ref[1]['result']['tools']),'registered upstream operations')
    for a,b in zip(ref[2:],got[2:],strict=True):
        if a['id']>=7:
            assert 'structuredContent' in a['result'],a
            assert 'structuredContent' in b['result'],b
            expected=a['result']['structuredContent']
            actual=b['result']['structuredContent']
            assert expected==actual,(a['id'],sorted(k for k in expected.keys()|actual.keys() if expected.get(k)!=actual.get(k)))
            assert json.loads(b['result']['content'][0]['text'])==actual
        else:
            assert a==b,(a,b)
        print('matched',a['id'])
    denied=[call(11,inspect,scope='..'),call(12,inspect,path='..'),call(13,discover,output='report.json'),call(14,inspect,limit=0),call(15,discover,entrypoints=['../outside']),call(16,'verify_repository')]
    replies=run([binary,d],d,[init,ready,*denied,msg(17,'ping')])
    for r in replies[1:-1]:
        assert r.get('result',{}).get('isError') or 'error' in r,r
        print('refused',r['id'])
    assert replies[-1]['result']=={}
    assert not (pathlib.Path(d)/'report.json').exists()
with tempfile.TemporaryDirectory() as d:
    shutil.copytree(example,d,dirs_exist_ok=True)
    check(d)
with tempfile.TemporaryDirectory() as d:
    (pathlib.Path(d)/'unicode.py').write_text('def café(value):\n    return value * 3\n',encoding='utf8')
    check(d)

check(str(pathlib.Path('upstream/src/nanolize').resolve(strict=True)))
