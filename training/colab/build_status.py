import subprocess
print(subprocess.run("for f in /content/work/_build.log /content/work/_build_hz.log; do echo == $f; grep -E 'START|END|ERROR|cached|instances|surface_seg |surface_cls|scene_cls|pseudo_pool|rf source|jobs|DONE' $f | cut -c1-200 | tail -22; done; du -sh /content/work/* 2>/dev/null",
                     shell=True, capture_output=True, text=True).stdout)
