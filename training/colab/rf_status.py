import json, re, subprocess
log = open('/content/data/_roboflow.log').read()
print('DONE' if 'ROBOFLOW DONE' in log else 'running')
for line in log.splitlines():
    if ' META ' in line:
        m = json.loads(line.split(' META ', 1)[1])
        print(m['project'][:22], m['type'][:4], m.get('images'), len(m['classes']))
    elif 'NO VERSIONS' in line or 'ERROR' in line:
        print('X', ' '.join(line.split()[2:4])[:34])
