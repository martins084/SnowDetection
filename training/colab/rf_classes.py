import json, os
log = open('/content/data/_roboflow.log').read()
print('DONE' if 'ROBOFLOW DONE' in log else 'running')
out = {}
for line in log.splitlines():
    if ' META ' in line:
        m = json.loads(line.split(' META ', 1)[1])
        out[m['project']] = {'type': m['type'], 'images': m.get('images'), 'license': m.get('license'), 'classes': m['classes']}
json.dump(out, open('/content/drive/MyDrive/polareye/audit/roboflow_meta.json', 'w'), indent=1)
for k, v in out.items():
    print(k[:14], v['type'][:3], ','.join(c[:9] for c in v['classes'][:14])[:120])
