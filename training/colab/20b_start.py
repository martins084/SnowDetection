import os, subprocess
from google.colab import drive
if not os.path.ismount('/content/drive'):
    drive.mount('/content/drive')
print(subprocess.run('nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; nproc; free -g | sed -n 2p; df -h /content | tail -1', shell=True, capture_output=True, text=True).stdout)
import os
import subprocess

os.makedirs('/content/work', exist_ok=True)
cmd = r'''
set -x
nvidia-smi -L
pip -q install -U ultralytics transformers timm onnx onnxslim pycocotools
cd /content/work
for t in /content/drive/MyDrive/polareye/sets/*.tar; do
  n=$(basename $t .tar); [ -d "$n" ] || tar -xf "$t" &
done
wait
du -sh /content/work/*
echo RESTORE DONE
'''
subprocess.Popen(['nohup', 'bash', '-c', cmd], stdout=open('/content/work/_restore.log', 'w'), stderr=subprocess.STDOUT)
print('gpu restore started; log /content/work/_restore.log')
