"""Cold wall times only: startup, negotiation, one verified response, shutdown."""
from oracle import *
from time import perf_counter_ns
from statistics import median
from hashlib import sha256
binary=str(pathlib.Path('rust/target/release/examples/sub_nano_mcp.exe').resolve(strict=True))
target=str(pathlib.Path('upstream/src/nanolize').resolve(strict=True))
output={}
for name in ['inspect_repository','discover_capabilities']:
    seq=[init,ready,msg(2,'tools/call',name=name,arguments={'path':target})]
    commands={'native':[binary,target],'upstream':oracle}
    samples={k:[] for k in commands}
    digest=None
    for i in range(6):
        for k in list(commands)[::1 if i%2==0 else -1]:
            start=perf_counter_ns()
            result=run(commands[k],target,seq)
            elapsed=(perf_counter_ns()-start)/1e6
            value=result[1]['result']['structuredContent']
            actual=sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
            if digest is None: digest=actual
            assert actual==digest,(name,i,k,digest,actual)
            if i: samples[k].append(elapsed)
    output[name]={'payload_sha256':digest,'cold_ms':samples,'median_ms':{k:median(v) for k,v in samples.items()}}
    print(name,output[name],flush=True)
pathlib.Path('mcp-proof/timing.json').write_text(json.dumps(output,indent=2)+'\n',encoding='utf-8')
