import subprocess, time
r = subprocess.run("date +%T; echo sam_done $(ls /content/work/hazard_seg/labels/*/ 2>/dev/null | wc -l) / 29617; echo pseudo_labelled $(ls /content/work/pseudo/labels 2>/dev/null | wc -l); for f in _sam _pseudo _surf; do echo == $f; tail -c 1500 /content/work/$f.log 2>/dev/null | tr '\r' '\n' | grep -av '^ *$' | tail -n 3 | cut -c1-110; done; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader",
                   shell=True, capture_output=True)
print(r.stdout.decode('utf-8', 'replace'))
