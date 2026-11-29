# Restart only the Hugging Face/GitHub download worker with HF_TOKEN (higher rate limits).
# snapshot_download resumes: files already on disk are skipped.
import os, subprocess, time
from google.colab import userdata
subprocess.run('pkill -f _download_worker.py', shell=True)
time.sleep(2)
env = dict(os.environ, HF_TOKEN=userdata.get('HF_TOKEN').strip(), HF_XET_HIGH_PERFORMANCE='1')
env.pop('HF_HUB_ENABLE_HF_TRANSFER', None)
subprocess.Popen('nohup python /content/data/_download_worker.py /content/data /content/drive/MyDrive/polareye/cache >> /content/data/_download.log 2>&1 &',
                 shell=True, env=env)
print('hf worker restarted with token')
