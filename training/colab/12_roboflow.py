"""Download the shortlisted Roboflow Universe datasets (background, .complete markers).

Needs Colab secret ROBOFLOW_API_KEY. Each project's latest version is exported in the
format matching its type; project metadata (type, classes, image count, license) is logged
so the taxonomy step can decide how to use it. Zips are cached on Drive (small).
Log: /content/data/_roboflow.log
"""
import os
import subprocess
import textwrap

from google.colab import userdata

CANDIDATES = [
    # rare hazard classes
    ('snowcity', 'snow-pile'),
    ('university-of-minnesota-cmnhh', 'snow-pile-classification3'),
    ('nikitas-workspace-vbswo', 'snow-98rvi'),
    ('steve-chun', 'fallen-tree-segmentation'),
    ('object-detection-oudof', 'fallen_trees_trunk'),
    ('object-detection-oudof', 'fallen_trees_baidu600'),
    ('neevd', 'neevd'),
    ('rugved-1hbyd', 'road-hazard-detection-prip4'),
    ('road-hazards-xt8mb', 'road-hazards-o4z7s'),
    ('rocklemon', 'unusal-road-obstacles-zeael'),
    ('josiahs-workspace-2ds0l', 'road-obstacle-detection-2alu7'),
    ('aa-vrqxv', 'city_problems'),
    # dense road-surface state (semantic seg: snow/dry/humid/slush/wet)
    ('labeling-4mdyv', 'labeling-kwangju'),
    ('moveawheel-labeling-task', 'labeling-0dmm1'),
    ('datalabel1-onqig', 'seg-1mixm'),
    # scene-level road condition classification (Dry/Ice/Slush/Snow/Wet)
    ('roads-pjwmf', 'roads-q0nh0'),
    ('jeswin-wilson-vc5cd', 'roads-0oaql'),
    ('udot-classification', 'adverse-conditions'),
    # pedestrian viewpoint sidewalk
    ('hamed-majidifard-tfpfr', 'sidewalk-mrk2l'),
]
FORMAT = {'object-detection': 'yolov8', 'instance-segmentation': 'yolov8',
          'semantic-segmentation': 'png-mask-semantic', 'classification': 'folder'}

worker = textwrap.dedent(r'''
import json, os, shutil, sys, time, traceback
DATA, CACHE = '/content/data', '/content/drive/MyDrive/polareye/cache/roboflow'
os.makedirs(CACHE, exist_ok=True)
CANDIDATES = json.loads(sys.argv[1]); FORMAT = json.loads(sys.argv[2])
def log(*a): print(time.strftime('%H:%M:%S'), *a, flush=True)
os.system('pip -q install roboflow')
from roboflow import Roboflow
rf = Roboflow(api_key=os.environ['ROBOFLOW_API_KEY'])
meta = {}
for ws, proj in CANDIDATES:
    name = f'rf_{proj}'.replace('-', '_')
    dst = f'{DATA}/{name}'
    if os.path.exists(f'{dst}/.complete'):
        log('skip', name); continue
    try:
        p = rf.workspace(ws).project(proj)
        vers = p.versions()
        if not vers:
            log('NO VERSIONS', ws, proj); continue
        v = max(vers, key=lambda x: int(str(x.version).split('/')[-1]))
        fmt = FORMAT.get(p.type, 'yolov8')
        info = {'workspace': ws, 'project': proj, 'type': p.type, 'version': str(v.version),
                'classes': list(getattr(p, 'classes', {}) or {}), 'images': getattr(v, 'images', None),
                'license': getattr(p, 'license', None) or getattr(v, 'license', None), 'format': fmt}
        log('META', json.dumps(info))
        v.download(fmt, location=dst, overwrite=True)
        open(f'{dst}/.complete', 'w').write(json.dumps(info))
        meta[name] = info
        shutil.make_archive(f'{CACHE}/{name}', 'zip', DATA, name)
        log('done', name)
    except Exception:
        log('ERROR', ws, proj, traceback.format_exc()[-500:])
json.dump(meta, open(f'{DATA}/_roboflow_meta.json', 'w'), indent=1)
log('ROBOFLOW DONE')
''')
open('/content/data/_rf_worker.py', 'w').write(worker)
import json  # noqa: E402
def _secret(*names):
    for n in names:
        try:
            v = userdata.get(n)
            if v:
                return v.strip()
        except Exception:
            pass
    raise SystemExit('Roboflow key not readable: grant notebook access to the secret')


env = dict(os.environ, ROBOFLOW_API_KEY=_secret('ROBOFLOW_API_KEY', 'Roboflow', 'roboflow', 'ROBOFLOW'))
subprocess.Popen(['nohup', 'python', '/content/data/_rf_worker.py', json.dumps(CANDIDATES), json.dumps(FORMAT)],
                 stdout=open('/content/data/_roboflow.log', 'w'), stderr=subprocess.STDOUT, env=env)
print('roboflow download started; log /content/data/_roboflow.log')
