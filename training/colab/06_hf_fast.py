# Faster HF fetch: plain HTTP (Xet off), one process per dataset in parallel,
# completion tracked by .complete marker files instead of "folder exists".
import os, subprocess, textwrap, time
from google.colab import userdata
subprocess.run('pkill -f _download_worker.py; pkill -f _hf_one.py', shell=True)
time.sleep(2)
one = textwrap.dedent(r'''
import os, sys, time, subprocess, traceback
name, repo = sys.argv[1], sys.argv[2]
DATA, CACHE = '/content/data', '/content/drive/MyDrive/polareye/cache'
dst = f'{DATA}/{name}'
if os.path.exists(f'{dst}/.complete'):
    print('already complete', name); sys.exit()
from huggingface_hub import snapshot_download
for attempt in range(5):
    try:
        t = time.time()
        snapshot_download(repo_id=repo, repo_type='dataset', local_dir=dst, max_workers=48)
        open(f'{dst}/.complete', 'w').write(time.ctime())
        print(time.strftime('%H:%M:%S'), 'done', name, f'{time.time()-t:.0f}s', flush=True)
        subprocess.run(f'cd {DATA} && tar -cf {CACHE}/{name}.tar {name}', shell=True)
        print(time.strftime('%H:%M:%S'), 'cached', name, flush=True)
        break
    except Exception:
        print('retry', attempt, traceback.format_exc()[-600:], flush=True)
        time.sleep(30)
''')
open('/content/data/_hf_one.py', 'w').write(one)
env = dict(os.environ, HF_TOKEN=userdata.get('HF_TOKEN').strip(), HF_HUB_DISABLE_XET='1')
env.pop('HF_HUB_ENABLE_HF_TRANSFER', None)
HF = {'rdd2022': 'dronefreak/RDD2022', 'obstacles_road': 'Dderedor/obstacles_on_the_road',
      'roadanomaly21': 'kumuji/roadanomaly21_roadobstacle21', 'sidewalk_semantic': 'segments/sidewalk-semantic'}
open('/content/data/pothole_seg/.complete', 'w').write('ok')
for name, repo in HF.items():
    subprocess.Popen(f'nohup python /content/data/_hf_one.py {name} {repo} > /content/data/_hf_{name}.log 2>&1 &', shell=True, env=env)
# the generic waiter looks for ALL DONE in _download.log: write it when all four complete
waiter = ' && '.join(f'test -f /content/data/{n}/.complete' for n in HF)
subprocess.Popen(f'nohup sh -c "until {waiter}; do sleep 30; done; echo ALL DONE >> /content/data/_download.log" >/dev/null 2>&1 &', shell=True)
print('started', list(HF))
