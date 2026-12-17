"""Record independent stdout/stderr receipts even for failed gates."""
import subprocess, sys, textwrap, pathlib, hashlib, os
from PIL import Image, ImageDraw, ImageFont
p = pathlib.Path('mcp-proof')
p.mkdir(exist_ok=True)
name = sys.argv[1]
run = subprocess.run(sys.argv[2:], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
data = run.stdout
(p / (name+'.log')).write_bytes(data)
print(data.decode('utf-8', 'replace'), flush=True)
lines = [name + '   exit=' + str(run.returncode), os.environ.get('GITHUB_SHA', ''), 'raw sha256: ' + hashlib.sha256(data).hexdigest()]
for line in data.decode('utf-8','replace').splitlines()[-24:]:
    lines.extend(textwrap.wrap(line,110)[:4])
im = Image.new('RGB',(1350,60+24*len(lines)), '#100d19')
draw = ImageDraw.Draw(im)
font = ImageFont.load_default(size=17)
for i,line in enumerate(lines):
    draw.text((20,18+24*i),line,font=font,fill='#ded9ef' if i else ('#f99391' if run.returncode else '#80eca1'))
im.save(p / (name+'.png'))
sys.exit(run.returncode)
