"""Emit verified coverage across the pinned oracle registry and native server."""
import ast, asyncio, json, pathlib, tempfile, textwrap
from mcp import Client, StdioServerParameters
from oracle import run, oracle, msg, init, ready, src
binary=str(pathlib.Path('rust/target/release/examples/sub_nano_mcp.exe').resolve(strict=True))
module=pathlib.Path(src)/'nanolize/mcp_server.py'
tree=ast.parse(module.read_text(encoding='utf-8'))
registered={}
for node in tree.body:
    if not isinstance(node,ast.FunctionDef):continue
    if not any(isinstance(dec, ast.Call) and ast.unparse(dec.func)=='server.tool' for dec in node.decorator_list):continue
    dependencies=set()
    for entry in ast.walk(node):
        if isinstance(entry,ast.ImportFrom):
            dependencies.add('.'*entry.level+(entry.module or ''))
    registered[node.name]={'source_line':node.lineno,'direct_local_imports':sorted(dependencies)}
partial={
'discover_capabilities':['configurable entrypoints','upstream output file','upstream large Node report trim','cross-platform and broader corpus parity'],
'inspect_repository':['scoped subdirectories','requests outside startup snapshot','cross-platform and broader corpus parity'],
'operation_identity':['the native catalog is deliberately distinct from the 51-tool upstream catalog'],
}
def call(i, tool, args):
    return msg(i,'tools/call',name=tool,arguments=args)
def failure(response):
    assert response['result']['isError'],response
    return response['result']['content'][0]['text']
with tempfile.TemporaryDirectory() as d:
    reference=run(oracle,d,[init,ready,msg(2,'tools/list'),call(3,'operation_identity',{'include_catalog':True})])
    catalog=reference[2]['result']['structuredContent']['catalog']
    upstream_names={t['name'] for t in reference[1]['result']['tools']}
    assert upstream_names==set(registered)=={c['name'] for c in catalog}
    assert len(upstream_names)==len(catalog)==51
    unserved=sorted(upstream_names-set(partial))
    native=run([binary,d],d,[init,ready,msg(2,'tools/list'),call(3,'operation_identity',{'include_catalog':True}),
       *[call(i,tool,{}) for i,tool in enumerate(unserved,4)]])
    native_names={t['name'] for t in native[1]['result']['tools']}
    identity=native[2]['result']['structuredContent']
    assert native_names==set(partial)=={t['name'] for t in identity['catalog']}
    assert identity['operation_count']==3
    for name, reply in zip(unserved,native[3:],strict=True):
        assert failure(reply)=='Unknown tool: '+name
    print('48 upstream-only names refused at actual stdio endpoint without dispatch')
    async def sdk():
        p=StdioServerParameters(command=binary,args=[d],cwd=d)
        async with Client(p,read_timeout_seconds=30) as client:
            assert {t.name for t in (await client.list_tools()).tools}==native_names
            for name in unserved:
                r=await client.call_tool(name,{})
                assert r.is_error and r.content[0].text=='Unknown tool: '+name
            r=await client.call_tool('operation_identity',{})
            assert not r.is_error and r.structured_content['operation_contract_digest']==identity['operation_contract_digest']
    asyncio.run(sdk())
    print('SDK repeated all 48 denials; identity still healthy')
    matrix=[]
    for entry in sorted(catalog,key=lambda c:c['name']):
        name=entry['name']
        deps=registered[name]['direct_local_imports']
        gaps=partial.get(name,['native implementation of upstream behavior and effects','upstream differential coverage'])
        if name=='propose_test_environment':
            gaps=['safe startup snapshot of supported manifests and requirement includes','compatible environment plan and dependency parsing across PyPI, npm and other ecosystems','parity on nonfixture repositories without reading private files, credentials or paths outside startup scope']
        matrix.append({'name':name,'status':'restricted' if name in partial else 'unserved','native_registered':name in native_names,
            'upstream':{'file':'upstream/src/nanolize/mcp_server.py',**registered[name],'effects':entry['policy']['effects'],
              'input_schema':entry['input_schema'],'output_schema':entry['output_schema'],'annotations':entry['annotations']},
            'remaining_gaps':gaps})
    result={'schema_version':1,'upstream_active_digest':reference[2]['result']['structuredContent']['operation_contract_digest'],
      'native_active_digest':identity['operation_contract_digest'],'upstream_count':51,'native_restricted_count':3,'unserved_count':48,'tools':matrix}
    pathlib.Path('mcp-proof/coverage.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print('Coverage matrix verified: 51 upstream, 3 native restricted, 48 unserved; 0 full upstream contracts claimed.')
