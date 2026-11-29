# Keep the kernel busy (avoids idle disconnect) and show status every 3 min until the audit finishes.
import os, subprocess, time
from IPython.display import clear_output
while not (os.path.exists('/content/data/_audit.log') and 'yolo' in open('/content/data/_audit.log').read() + ''
           and subprocess.run('pgrep -f _audit.py', shell=True, capture_output=True).returncode):
    clear_output(wait=True)
    print(time.strftime('%H:%M:%S'))
    print(subprocess.run('for f in /content/data/_fetch.log /content/data/_rdd_kg.log; do echo "== $f"; tail -c 2000 $f 2>/dev/null | tr "\r" "\n" | grep -v "^ *$" | tail -n 4 | cut -c1-160; done; du -sh /content/data /content/_dl 2>/dev/null; df -h /content | tail -1',
                         shell=True, capture_output=True, text=True).stdout)
    time.sleep(180)
print('AUDIT FINISHED')
print(open('/content/data/_audit.log').read()[-20000:])
