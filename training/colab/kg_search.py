import json, os, subprocess
from google.colab import userdata
tok = userdata.get('polarpro').strip()
env = dict(os.environ)
if tok.startswith('{'):
    j = json.loads(tok); env.update(KAGGLE_USERNAME=j['username'], KAGGLE_KEY=j['key'])
else:
    env['KAGGLE_API_TOKEN'] = tok
for q in ['rdd2022', 'road damage detection 2022']:
    print(subprocess.run(['kaggle', 'datasets', 'list', '-s', q, '--sort-by', 'votes', '--page-size', '12'],
                         capture_output=True, text=True, env=env).stdout)
