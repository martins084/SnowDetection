import subprocess
print(subprocess.run('for f in /content/data/_restore.log /content/data/_fetch.log; do echo "== $f"; tail -c 3000 $f 2>/dev/null | tr "\r" "\n" | grep -v "^ *$" | tail -n 6 | cut -c1-200; done; du -sh /content/data/* /content/_dl/* 2>/dev/null | sort -h | tail -n 14; df -h /content | tail -1; uptime',
                     shell=True, capture_output=True, text=True).stdout)
