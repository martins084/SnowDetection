import os, shutil, subprocess, sys
from google.colab import drive, userdata
drive.mount('/content/drive')
os.makedirs('/content/drive/MyDrive/polareye', exist_ok=True)
print(sys.version)
print(subprocess.run('nvidia-smi -L; nproc; free -g | head -2; df -h /content | tail -1',
                     shell=True, capture_output=True, text=True).stdout)
print('drive free GB:', shutil.disk_usage('/content/drive/MyDrive').free // 2**30)
for k in ('KAGGLE_USERNAME', 'KAGGLE_KEY'):
    try:
        print(k, 'set' if userdata.get(k) else 'empty')
    except Exception as e:
        print(k, 'missing:', type(e).__name__)
