"""GPU runtime bootstrap: mount check, restore the built sets from Drive, install deps.

Run first on every fresh GPU runtime. Restores in parallel; log /content/work/_restore.log.
"""
import os
import subprocess

assert os.path.ismount('/content/drive'), 'mount Drive first'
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
