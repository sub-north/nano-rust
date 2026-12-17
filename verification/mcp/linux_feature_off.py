import subprocess
p=subprocess.run(['cargo','check','--locked','--no-default-features','--manifest-path','rust/Cargo.toml'],capture_output=True,text=True)
print(p.stdout,p.stderr,sep='\n')
assert p.returncode == 101 and 'Linux headless knowledge-query is opt-in: enable native-knowledge-cli; the default app is Windows-only.' in p.stderr
print('PASS Linux feature-off refusal with intended compiler diagnostic')
