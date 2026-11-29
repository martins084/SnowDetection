import json, subprocess, glob, yaml
print(json.load(open('/content/work/hazard_raw/stats.json'))['instances'])
for l in open('/content/work/_build_hz.log'):
    if 'rf_neevd' in l:
        d = l.split('rf_neevd', 1)[1]
        print('neevd map:', d[:600])
for r in ['rf_labeling_kwangju', 'rf_seg_1mixm', 'rf_labeling_0dmm1']:
    print('##', r, subprocess.run(f'ls /content/data/{r}; ls /content/data/{r}/* | head -4; find /content/data/{r} -name "_classes.csv" | head -3', shell=True, capture_output=True, text=True).stdout.replace('\n', ' | ')[:500])
    for c in glob.glob(f'/content/data/{r}/**/_classes.csv', recursive=True)[:1]:
        print(open(c).read()[:300])
