"""Build compact, unified training sets on the CPU runtime and cache them on Drive.

Outputs (/content/work, each tarred to Drive polareye/sets/<name>.tar):
  hazard_raw/   images/{train,val}/*.jpg + labels/{train,val}/*.txt   (YOLO; box rows OR polygon rows)
                unified classes below; box rows become SAM 2 masks on the GPU runtime
  surface_seg/  images/{train,val}/*.jpg + masks/{train,val}/*.png    (0 ignore,1 dry,2 wet,3 slush,4 snow)
  surface_cls/  {train,val}/<rscd class>/*.jpg                         (RSCD-1M balanced subsample)
  scene_cls/    {train,val}/{dry,wet,ice,slush,snow}/*.jpg             (Roboflow scene-level sets)
  pseudo_pool/  images/*.jpg                                           (Skoltech + Montreal winter frames)
  rdd_check.jpg per-class crop sheet to confirm RDD class ids before training

Background job; log /content/work/_build.log ; finished marker /content/work/.build_complete
"""
import os
import subprocess
import textwrap

os.makedirs('/content/work', exist_ok=True)
worker = textwrap.dedent(r'''
import csv, glob, hashlib, json, os, random, re, shutil, subprocess, sys, time, traceback
from concurrent.futures import ProcessPoolExecutor
import cv2, numpy as np
D, W = '/content/data', '/content/work'
SETS = '/content/drive/MyDrive/polareye/sets'
os.makedirs(SETS, exist_ok=True)
HAZ = ['pothole', 'crack', 'open_manhole', 'snowbank', 'fallen_tree', 'debris', 'barrier', 'animal']
SURF = {'dry': 1, 'wet': 2, 'humid': 2, 'slush': 3, 'snow': 4}
MAX_SIDE = 1280
random.seed(0)
def log(*a): print(time.strftime('%H:%M:%S'), *a, flush=True)
def split_of(key, val_frac=0.1):
    return 'val' if int(hashlib.md5(key.encode()).hexdigest(), 16) % 1000 < val_frac * 1000 else 'train'
def save_img(src, dst, max_side=MAX_SIDE, interp=cv2.INTER_AREA):
    im = cv2.imread(src, cv2.IMREAD_COLOR)
    if im is None: return False
    h, w = im.shape[:2]; s = max_side / max(h, w)
    if s < 1: im = cv2.resize(im, (round(w * s), round(h * s)), interpolation=interp)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    return cv2.imwrite(dst, im, [cv2.IMWRITE_JPEG_QUALITY, 90])

# ------------------------------------------------------------------ hazards
def map_name(name):
    n = name.lower().replace('-', '_').replace(' ', '_')
    if 'snow' in n and 'pile' in n: return 'snowbank'
    if 'fallen' in n and ('tr' in n): return 'fallen_tree'
    if n in ('debris', 'rocks', 'rock', 'objects', 'object') or 'debris' in n: return 'debris'
    if 'construct' in n or 'cone' in n or 'barrier' in n: return 'barrier'
    if 'pothole' in n: return 'pothole'
    if 'manhole' in n: return 'open_manhole'
    if n in ('animal', 'dog', 'deer'): return 'animal'
    return None
def yolo_sources():
    """(name, root_with_split_dirs, {src_id: unified or None}, splitmap)"""
    out = []
    # RDD2022 ids verified visually (rdd_check.jpg): 0-2 cracks, 3 = markings/manholes/'other', 4 = potholes
    out.append(('rdd', f'{D}/rdd2022_kg/RDD_SPLIT', {0: 'crack', 1: 'crack', 2: 'crack', 3: None, 4: 'pothole'}, {'train': 'train', 'val': 'val', 'test': 'val'}))
    out.append(('obst', f'{D}/obstacles_road/unified_obstacles', {0: 'animal', 1: 'open_manhole', 3: 'pothole', 6: 'crack'}, {'train': 'train', 'valid': 'val'}))
    for y in sorted(glob.glob(f'{D}/rf_*/data.yaml')):
        root = os.path.dirname(y)
        if os.path.basename(root) in ('rf_neevd',): continue   # caption-style classes (crashed cars), not debris
        import yaml
        nm = yaml.safe_load(open(y)).get('names') or []
        lst = [nm[k] for k in sorted(nm)] if isinstance(nm, dict) else list(nm)
        m = {i: map_name(n) for i, n in enumerate(lst)}
        if any(m.values()):
            out.append((os.path.basename(root), root, m, {'train': 'train', 'valid': 'val', 'test': 'val'}))
            log('rf source', os.path.basename(root), {lst[i]: v for i, v in m.items() if v})
    return out
def conv_one(args):
    src_img, lab, dst_img, dst_lab, idmap = args
    rows = []
    if os.path.exists(lab):
        for line in open(lab):
            p = line.split()
            if len(p) < 5: continue
            u = idmap.get(int(float(p[0])))
            if u is None: continue
            rows.append(' '.join([str(HAZ.index(u))] + p[1:]))
    if not rows: return 0
    if not save_img(src_img, dst_img): return 0
    os.makedirs(os.path.dirname(dst_lab), exist_ok=True)
    open(dst_lab, 'w').write('\n'.join(rows) + '\n')
    return len(rows)
def build_hazard():
    jobs = []
    for name, root, idmap, splits in yolo_sources():
        for sdir, split in splits.items():
            for img in glob.glob(f'{root}/{sdir}/images/*'):
                stem = os.path.splitext(os.path.basename(img))[0]
                lab = f'{root}/{sdir}/labels/{stem}.txt'
                key = f'{name}__{stem}'[:150]
                jobs.append((img, lab, f'{W}/hazard_raw/images/{split}/{key}.jpg', f'{W}/hazard_raw/labels/{split}/{key}.txt', idmap))
    # pothole_seg (Roboflow export inside zips)
    ps = f'{D}/pothole_seg/data'
    for z in glob.glob(f'{ps}/*.zip'):
        subprocess.run(f'cd {ps} && unzip -q -o "{z}" -d "{z[:-4]}"', shell=True)
    for lab in glob.glob(f'{ps}/**/labels/*.txt', recursive=True):
        stem = os.path.splitext(os.path.basename(lab))[0]
        imgs = glob.glob(os.path.dirname(os.path.dirname(lab)) + f'/images/{stem}.*')
        if imgs:
            split = 'val' if 'valid' in lab or 'test' in lab else 'train'
            jobs.append((imgs[0], lab, f'{W}/hazard_raw/images/{split}/pseg__{stem}.jpg', f'{W}/hazard_raw/labels/{split}/pseg__{stem}.txt', {0: 'pothole'}))
    log('hazard jobs', len(jobs))
    with ProcessPoolExecutor(os.cpu_count()) as ex:
        n = list(ex.map(conv_one, jobs, chunksize=64))
    hist = [0] * len(HAZ)
    for lab in glob.glob(f'{W}/hazard_raw/labels/*/*.txt'):
        for line in open(lab):
            hist[int(line.split()[0])] += 1
    json.dump({'names': HAZ, 'instances': dict(zip(HAZ, hist)), 'images': sum(1 for x in n if x)},
              open(f'{W}/hazard_raw/stats.json', 'w'), indent=1)
    log('hazard instances', dict(zip(HAZ, hist)))
def rdd_check():
    tiles = {c: [] for c in range(5)}
    labs = glob.glob(f'{D}/rdd2022_kg/RDD_SPLIT/train/labels/*.txt'); random.shuffle(labs)
    for lab in labs[:3000]:
        img = lab.replace('/labels/', '/images/')[:-4] + '.jpg'
        im = cv2.imread(img)
        if im is None: continue
        h, w = im.shape[:2]
        for line in open(lab):
            c, x, y, bw, bh = map(float, line.split()[:5]); c = int(c)
            if len(tiles[c]) >= 8: continue
            x0, y0 = int((x - bw / 2) * w), int((y - bh / 2) * h); x1, y1 = int((x + bw / 2) * w), int((y + bh / 2) * h)
            crop = im[max(0, y0):y1, max(0, x0):x1]
            if crop.size: tiles[c].append(cv2.resize(crop, (160, 160)))
        if all(len(v) >= 8 for v in tiles.values()): break
    rows = []
    for c in range(5):
        t = tiles[c] + [np.zeros((160, 160, 3), np.uint8)] * (8 - len(tiles[c]))
        row = np.hstack(t); cv2.putText(row, f'id {c}', (5, 25), 0, 0.9, (0, 255, 255), 2); rows.append(row)
    cv2.imwrite(f'{W}/rdd_check.jpg', np.vstack(rows))

# ------------------------------------------------------------------ surface seg
def build_surface_seg():
    for root in sorted(glob.glob(f'{D}/rf_*')):
        csvs = glob.glob(f'{root}/**/_classes.csv', recursive=True)
        if not csvs: continue
        for c in csvs:
            sdir = os.path.dirname(c)
            lut = np.zeros(256, np.uint8)
            for row in csv.DictReader(open(c)):
                vals = list(row.values())
                try: px, name = int(vals[0]), vals[1].strip().lower()
                except Exception: continue
                lut[px] = SURF.get(name, 0)
            split = 'val' if os.path.basename(sdir) in ('valid', 'test') else 'train'
            n = 0
            for m in glob.glob(f'{sdir}/*_mask.png'):
                img = m.replace('_mask.png', '.jpg')
                if not os.path.exists(img): continue
                key = f'{os.path.basename(root)}__{os.path.basename(img)[:-4]}'[:150]
                mk = cv2.imread(m, cv2.IMREAD_GRAYSCALE)
                if mk is None: continue
                mk = lut[mk]
                if (mk > 0).mean() < 0.02: continue
                im = cv2.imread(img); h, w = im.shape[:2]; s = 1024 / max(h, w)
                if s < 1:
                    im = cv2.resize(im, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
                    mk = cv2.resize(mk, (im.shape[1], im.shape[0]), interpolation=cv2.INTER_NEAREST)
                os.makedirs(f'{W}/surface_seg/images/{split}', exist_ok=True); os.makedirs(f'{W}/surface_seg/masks/{split}', exist_ok=True)
                cv2.imwrite(f'{W}/surface_seg/images/{split}/{key}.jpg', im, [cv2.IMWRITE_JPEG_QUALITY, 92])
                cv2.imwrite(f'{W}/surface_seg/masks/{split}/{key}.png', mk)
                n += 1
            log('surface_seg', os.path.basename(root), os.path.basename(sdir), n)

# ------------------------------------------------------------------ classification sets
def copy_one(a):
    src, dst = a
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    return save_img(src, dst, max_side=360)
def build_surface_cls(per_class=6000, val_per_class=300):
    root = f'{D}/rscd_1m/RSCD dataset-1million'
    jobs = []
    for cdir in sorted(glob.glob(f'{root}/train/*')):
        c = os.path.basename(cdir); fs = sorted(os.listdir(cdir)); random.shuffle(fs)
        jobs += [(f'{cdir}/{f}', f'{W}/surface_cls/train/{c}/{f[:-4]}.jpg') for f in fs[:per_class]]
    byc = {}
    for f in os.listdir(f'{root}/vali_20k'):
        m = re.search(r'-(.+)\.\w+$', f)
        if m: byc.setdefault(m.group(1).replace('-', '_'), []).append(f)
    for c, fs in byc.items():
        jobs += [(f'{root}/vali_20k/{f}', f'{W}/surface_cls/val/{c}/{f[:-4]}.jpg') for f in fs[:val_per_class]]
    with ProcessPoolExecutor(os.cpu_count()) as ex:
        ok = sum(ex.map(copy_one, jobs, chunksize=256))
    log('surface_cls', ok, 'of', len(jobs))
def build_scene_cls():
    norm = {'dry': 'dry', 'clear': 'dry', 'wet': 'wet', 'ice': 'ice', 'slush': 'slush', 'snow': 'snow'}
    jobs = []
    for root in sorted(glob.glob(f'{D}/rf_*')):
        for cdir in glob.glob(f'{root}/*/*/'):
            c = os.path.basename(cdir.rstrip('/')).lower()
            if c not in norm: continue
            split = 'val' if '/valid/' in cdir or '/test/' in cdir else 'train'
            for f in glob.glob(f'{cdir}*.jpg'):
                jobs.append((f, f'{W}/scene_cls/{split}/{norm[c]}/{os.path.basename(root)}__{os.path.basename(f)}'))
    with ProcessPoolExecutor(os.cpu_count()) as ex:
        ok = sum(ex.map(copy_one, jobs, chunksize=128))
    log('scene_cls', ok, 'of', len(jobs))

# ------------------------------------------------------------------ pseudo-label pool
def pool_one(a):
    return save_img(a[0], a[1], max_side=1280)
def build_pool():
    jobs = []
    for seq in glob.glob(f'{D}/skoltech_winter/skoltech_*_*/skoltech_*'):
        fs = sorted(glob.glob(f'{seq}/*.jpg'))[::8]
        jobs += [(f, f'{W}/pseudo_pool/images/sko_{os.path.basename(seq)}_{os.path.basename(f)}') for f in fs]
    for c in ('medium', 'plowed', 'light', 'clear'):
        fs = sorted(glob.glob(f'{D}/snow_covered_roads/dataset/train/{c}/*')); random.shuffle(fs)
        jobs += [(f, f'{W}/pseudo_pool/images/mtl_{c}_{os.path.basename(f)}') for f in fs[:900 if c != 'clear' else 300]]
    with ProcessPoolExecutor(os.cpu_count()) as ex:
        ok = sum(ex.map(pool_one, jobs, chunksize=32))
    log('pseudo_pool', ok, 'of', len(jobs))

def tar(name):
    t = time.time()
    subprocess.run(f'cd {W} && tar -cf {SETS}/{name}.tar.part {name} && mv {SETS}/{name}.tar.part {SETS}/{name}.tar', shell=True)
    log('cached', name, subprocess.run(f'du -sh {SETS}/{name}.tar', shell=True, capture_output=True, text=True).stdout.strip(), f'{time.time()-t:.0f}s')
ONLY = set(sys.argv[1].split(',')) if len(sys.argv) > 1 else None
for step, fn, name in [('rdd_check', rdd_check, None), ('hazard', build_hazard, 'hazard_raw'),
                       ('surface_seg', build_surface_seg, 'surface_seg'), ('surface_cls', build_surface_cls, 'surface_cls'),
                       ('scene_cls', build_scene_cls, 'scene_cls'), ('pseudo_pool', build_pool, 'pseudo_pool')]:
    if ONLY and step not in ONLY: continue
    try:
        t = time.time(); log('START', step); fn(); log('END', step, f'{time.time()-t:.0f}s')
        if name: tar(name)
    except Exception:
        log('ERROR', step, traceback.format_exc()[-1500:])
shutil.copy(f'{W}/rdd_check.jpg', f'{SETS}/rdd_check.jpg') if os.path.exists(f'{W}/rdd_check.jpg') else None
if not ONLY:
    open(f'{W}/.build_complete', 'w').write(time.ctime())
log('BUILD DONE', sorted(ONLY) if ONLY else 'all')
''')
open('/content/work/_build.py', 'w').write(worker)
subprocess.Popen('nohup python /content/work/_build.py > /content/work/_build.log 2>&1 &', shell=True)
print('build started; log /content/work/_build.log')
