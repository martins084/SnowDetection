import subprocess
GH = {'snow_covered_roads': 'https://github.com/modraa-pixels/Snow-Covered-Roads-Dataset',
      'black_ice_hsi': 'https://github.com/cv-chaitali/Black-Ice-Classification-with-Hyperspectral-Imaging-and-Deep-Learning'}
cmd = ' ; '.join(f'(test -f /content/data/{n}/.complete || (rm -rf /content/data/{n} && git clone -q --depth 1 {u} /content/data/{n} && touch /content/data/{n}/.complete))' for n, u in GH.items())
subprocess.Popen(['nohup', 'sh', '-c', cmd + '; echo GIT DONE'], stdout=open('/content/data/_git.log', 'w'), stderr=subprocess.STDOUT)
print('git clones started')
