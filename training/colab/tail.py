import subprocess
print(subprocess.run('for f in /content/data/_hf_*.log /content/data/_kaggle.log; do echo "== $f"; tail -c 3000 $f 2>/dev/null | tr "\r" "\n" | grep -v "^ *$" | tail -n 3 | cut -c1-160; done; du -sh /content/data/* /content/_dl/* 2>/dev/null | sort -h | tail -n 14; df -h /content | tail -1',
                     shell=True, capture_output=True, text=True).stdout)
