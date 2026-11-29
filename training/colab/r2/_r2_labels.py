"""Round 2 labels: restore round-1 set, apply review_r2 (boxes -> SAM masks, merged), benchmark GT,
pseudo-label pool frames (round-1 model + Grounding-DINO), synthesise snowy fallen branches, write data_r2.yaml."""
import glob, json, os, random, time, zipfile
import cv2, numpy as np, torch
from PIL import Image
D, W = '/content/drive/MyDrive/polareye', '/content/work'
HS, POOL, RAW = f'{W}/hazard_seg', f'{W}/pseudo_pool/images', f'{W}/hazard_raw'
HAZ = ['pothole', 'crack', 'open_manhole', 'snowbank', 'fallen_tree', 'debris', 'barrier', 'animal']
def log(*a): print(time.strftime('%H:%M:%S'), *a, flush=True)
REV = json.load(open(f'{W}/review_r2.json'))
MAN = {it['id']: it for it in json.loads(zipfile.ZipFile(f'{D}/review/round2_bundle.zip').read('manifest.json'))['items']}
BENCH = {k for k, it in MAN.items() if it['split'] == 'benchmark'}

# 1. restore the round-1 training set (labels cached on Drive, images hard-linked)
if not os.path.isdir(f'{HS}/labels'):
    os.makedirs(HS, exist_ok=True); os.system(f'tar -xzf {D}/sets/hazard_seg_labels.tgz -C {HS}')
for lab in glob.glob(f'{HS}/labels/*/*.txt'):
    sp, st = lab.split('/')[-2], os.path.basename(lab)[:-4]
    os.makedirs(f'{HS}/images/{sp}', exist_ok=True); dst = f'{HS}/images/{sp}/{st}.jpg'
    src = f'{POOL}/{st[8:]}.jpg' if st.startswith('pseudo__') else f'{RAW}/images/{sp}/{st}.jpg'
    if not os.path.exists(dst) and os.path.exists(src): os.link(src, dst)
log('restored', len(glob.glob(f'{HS}/labels/train/*.txt')), 'train labels')


def poly_mask(poly, w, h):
    m = np.zeros((h, w), np.uint8)
    cv2.fillPoly(m, [np.array([[x * w, y * h] for x, y in poly], np.int32)], 1)
    return m


def polys_of(m, w, h, min_frac=0.0005):
    cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in cs:
        if cv2.contourArea(c) < min_frac * w * h: continue
        c = cv2.approxPolyDP(c, 0.002 * cv2.arcLength(c, True), True).reshape(-1, 2)
        if len(c) >= 3: out.append([[round(float(x) / w, 5), round(float(y) / h, 5)] for x, y in c])
    return out


def merge(inst, w, h):
    """union same-class masks that touch (chained boxes along one snowbank become one object)"""
    k = np.ones((max(3, w // 100),) * 2, np.uint8)
    out = []
    for c in sorted({c for c, _ in inst}):
        u = np.zeros((h, w), np.uint8)
        for cc, m in inst:
            if cc == c: u |= m
        n, lab = cv2.connectedComponents(cv2.dilate(u, k))
        out += [(c, (u & (lab == i)).astype(np.uint8)) for i in range(1, n)]
    return out


from ultralytics import SAM, YOLO  # noqa: E402
sam = SAM('sam2.1_b.pt')


def sam_masks(im, boxes, fallback):
    if not boxes: return []
    h, w = im.shape[:2]
    r = sam(im, bboxes=boxes, verbose=False)[0]
    data = r.masks.data.cpu().numpy() if r.masks is not None else [None] * len(boxes)
    out = []
    for b, m in zip(boxes, data):
        x1, y1, x2, y2 = [int(round(v)) for v in b]
        clip = np.zeros((h, w), np.uint8); clip[max(0, y1):y2, max(0, x1):x2] = 1
        m = clip * 0 if m is None else cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) & clip
        if m.sum() < 0.15 * max(1, (x2 - x1) * (y2 - y1)):
            if not fallback: continue
            m = clip  # SAM failed on a human box (thin crack, dark night frame): keep the box
        out.append(m)
    return out


def write(stem, src, inst, w, h, allow_empty=False):
    rows = [f'{HAZ.index(c)} ' + ' '.join(f'{x} {y}' for x, y in p) for c, m in merge(inst, w, h) for p in polys_of(m, w, h)]
    if not rows and not allow_empty: return 0
    dst = f'{HS}/images/train/{stem}.jpg'
    if not os.path.exists(dst): os.link(src, dst)
    open(f'{HS}/labels/train/{stem}.txt', 'w').write('\n'.join(rows) + ('\n' if rows else ''))
    return max(1, len(rows))


# 2. reviewed frames: accepted model masks + SAM masks of the reviewer's boxes
gt, reviewed, n_rows = {}, set(), 0
for k, rv in REV.items():
    if k not in MAN or k.startswith('sample_'): continue      # dashboard samples are benchmarked locally
    it, src = MAN[k], f'{POOL}/{k}.jpg'
    im = cv2.imread(src); h, w = im.shape[:2]
    inst = [(m['cls'], poly_mask(m['polygon'], w, h)) for m in it['masks'] if m['id'] in rv['a']]
    bx = [(HAZ[c], [x1 * w, y1 * h, x2 * w, y2 * h]) for c, x1, y1, x2, y2 in rv['b']]
    inst += list(zip([c for c, _ in bx], sam_masks(im, [b for _, b in bx], fallback=True)))
    if it['split'] == 'benchmark':
        gt[k] = [{'cls': c, 'polygon': p} for c, m in merge(inst, w, h) for p in polys_of(m, w, h)]
    else:
        for f in glob.glob(f'{HS}/*/train/pseudo__{k}.*'): os.remove(f)
        for r in range(3): n_rows += write(f'r2__{k}__{r}', src, inst, w, h, allow_empty=True)  # x3: human labels weigh more
        reviewed.add(k)
json.dump(gt, open(f'{D}/review/benchmark_gt.json', 'w'))
log('reviewed train frames', len(reviewed), 'rows', n_rows, '| benchmark frames', len(gt))

# 3. pseudo-labels round 2 (resumable): round-1 pseudo masks + round-1 model + Grounding-DINO snowbanks
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor  # noqa: E402
proc = AutoProcessor.from_pretrained('IDEA-Research/grounding-dino-base')
gd = AutoModelForZeroShotObjectDetection.from_pretrained('IDEA-Research/grounding-dino-base').to('cuda').eval()
model = YOLO(f'{D}/models/hazard/run/weights/best.pt')
TEXT = 'snowbank. snow pile. plowed snow pile. snow heap along the curb.'
THR, DEF = {'snowbank': 0.20, 'barrier': 0.35}, 0.50   # round-2 review: snowbank 130/130 accepted, barrier 20/23
CK, PROG = f'{D}/sets/r2_pseudo.tgz', f'{HS}/r2_progress.json'
processed, written = set(), set()
if os.path.exists(CK):
    os.system(f'tar -xzf {CK} -C {HS}')
    s = json.load(open(PROG)); processed, written = set(s['p']), set(s['w'])
    for st in written:
        dst = f'{HS}/images/train/pseudo__{st}.jpg'
        if not os.path.exists(dst): os.link(f'{POOL}/{st}.jpg', dst)


def checkpoint():
    json.dump({'p': sorted(processed), 'w': sorted(written)}, open(PROG, 'w'))
    open(f'{HS}/r2_files.txt', 'w').write('\n'.join(['r2_progress.json'] + [f'labels/train/pseudo__{s}.txt' for s in written]))
    os.system(f'tar -czf {CK}.part -C {HS} -T {HS}/r2_files.txt && mv {CK}.part {CK}')


pool = [p for p in sorted(glob.glob(f'{POOL}/*.jpg')) if os.path.basename(p)[:-4] not in BENCH | reviewed]
t0 = last = time.time()
for i, p in enumerate(pool):
    stem = os.path.basename(p)[:-4]
    if stem in processed: continue
    im = cv2.imread(p); h, w = im.shape[:2]
    inst = []
    old = f'{HS}/labels/train/pseudo__{stem}.txt'
    if os.path.exists(old) and stem not in written:
        for line in open(old):
            v = line.split()
            if len(v) >= 7 and HAZ[int(v[0])] != 'fallen_tree':
                inst.append((HAZ[int(v[0])], poly_mask(list(zip(map(float, v[1::2]), map(float, v[2::2]))), w, h)))
    r = model.predict(im, imgsz=800, conf=0.15, verbose=False, device=0)[0]
    if r.masks is not None:
        for m, c, s in zip(r.masks.data.cpu().numpy(), r.boxes.cls.tolist(), r.boxes.conf.tolist()):
            c = r.names[int(c)]
            if c != 'fallen_tree' and s >= THR.get(c, DEF):
                inst.append((c, cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)))
    with torch.inference_mode():
        enc = proc(images=Image.fromarray(im[:, :, ::-1]), text=TEXT, return_tensors='pt').to('cuda')
        res = proc.post_process_grounded_object_detection(gd(**enc), enc.input_ids, threshold=0.35, text_threshold=0.28,
                                                          target_sizes=[(h, w)])[0]
    bxs = [b for b in res['boxes'].tolist() if 0.002 < (b[2] - b[0]) * (b[3] - b[1]) / (w * h) < 0.6 and b[3] >= 0.35 * h]
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    v_med = float(np.median(hsv[..., 2]))
    for m in sam_masks(im, bxs, fallback=False):   # snow must be brighter than the frame and unsaturated
        if hsv[..., 2][m > 0].mean() > 1.1 * v_med and hsv[..., 1][m > 0].mean() < 70: inst.append(('snowbank', m))
    processed.add(stem)
    if inst and write(f'pseudo__{stem}', p, inst, w, h): written.add(stem)
    if time.time() - last > 300:
        checkpoint(); last = time.time()
        log(f'pseudo {len(processed)}/{len(pool)} written {len(written)} {(time.time() - t0) / max(1, i):.2f}s/img')
checkpoint()
log('PSEUDO DONE', len(written), 'of', len(pool))
del gd, sam
torch.cuda.empty_cache()

# 4. synthetic snow-covered fallen branches on snowy street frames
random.seed(1); np.random.seed(1)
src = []
for lab in glob.glob(f'{HS}/labels/train/*.txt'):
    st = os.path.basename(lab)[:-4]
    if st.startswith(('pseudo__', 'r2__', 'synth__')): continue
    for line in open(lab):
        v = line.split()
        if v and v[0] == '4' and len(v) >= 9:
            pts = np.array(list(zip(map(float, v[1::2]), map(float, v[2::2]))))
            if 0.15 < np.ptp(pts[:, 0]) < 0.95 and np.ptp(pts[:, 1]) > 0.05:
                src.append((f'{HS}/images/train/{st}.jpg', pts))
bgs = [l for l in glob.glob(f'{HS}/labels/train/pseudo__*.txt') if any(x.startswith('3 ') for x in open(l))]
log('synth sources', len(src), 'snowy backgrounds', len(bgs))


def snowify(obj):
    h, w = obj.shape[:2]
    a = 0.2 + 0.35 * np.linspace(1, 0, h)[:, None] + np.random.normal(0, 0.1, (h, w))
    blobs = cv2.resize((np.random.rand(h // 6 + 2, w // 6 + 2) > 0.5).astype(np.float32), (w, h))
    a = np.clip(0.6 * a + 0.45 * cv2.GaussianBlur(blobs, (0, 0), 2), 0, 0.9)[..., None]
    return obj * (1 - a) + 235 * a


n = 0
for k in range(1500 if src and bgs else 0):
    sp, pts = src[k % len(src)]
    im = cv2.imread(sp)
    bgl = random.choice(bgs)
    bg = cv2.imread(bgl.replace('/labels/', '/images/')[:-4] + '.jpg')
    if im is None or bg is None: continue
    m = poly_mask(pts.tolist(), im.shape[1], im.shape[0])
    x, y, bw, bh = cv2.boundingRect(m)
    if bw < 20 or bh < 10: continue
    h, w = bg.shape[:2]
    s = min(random.uniform(0.25, 0.65) * w / bw, 0.55 * h / bh)
    nw, nh = max(8, int(bw * s)), max(8, int(bh * s))
    obj = cv2.resize(im[y:y + bh, x:x + bw], (nw, nh)).astype(np.float32)
    om = cv2.resize(m[y:y + bh, x:x + bw], (nw, nh), interpolation=cv2.INTER_NEAREST)
    if random.random() < 0.5: obj, om = obj[:, ::-1], om[:, ::-1]
    obj = snowify(obj)
    py = max(0, random.randint(int(0.6 * h), h) - nh); px = random.randint(0, max(0, w - nw))
    region = bg[py:py + nh, px:px + nw].astype(np.float32); rh, rw = region.shape[:2]
    obj, om = obj[:rh, :rw], np.ascontiguousarray(om[:rh, :rw])
    if not om.any(): continue
    obj = np.clip(obj * np.clip((region.mean() + 1) / (obj[om > 0].mean() + 1), 0.6, 1.4), 0, 255)
    a = cv2.GaussianBlur(om.astype(np.float32), (5, 5), 0)[..., None]
    bg[py:py + rh, px:px + rw] = (region * (1 - a) + obj * a).astype(np.uint8)
    full = np.zeros((h, w), np.uint8); full[py:py + rh, px:px + rw] = om
    rows = [r for r in open(bgl).read().splitlines() if r.strip()]
    rows += ['4 ' + ' '.join(f'{x} {y}' for x, y in p) for p in polys_of(full, w, h)]
    cv2.imwrite(f'{HS}/images/train/synth__{k}.jpg', bg)
    open(f'{HS}/labels/train/synth__{k}.txt', 'w').write('\n'.join(rows) + '\n')
    n += 1
log('synth images', n)

# 5. train list (crack-only images capped as in round 1) + data_r2.yaml; cache round-2 labels on Drive
random.seed(0)
train, crack_only = [], []
for lab in sorted(glob.glob(f'{HS}/labels/train/*.txt')):
    img = lab.replace('/labels/', '/images/')[:-4] + '.jpg'
    if not os.path.exists(img): continue
    cls = {int(l.split()[0]) for l in open(lab) if l.strip()}
    (crack_only if cls == {1} else train).append(img)
random.shuffle(crack_only)
train += crack_only[:6000]
open(f'{HS}/train_r2.txt', 'w').write('\n'.join(train) + '\n')
open(f'{HS}/data_r2.yaml', 'w').write(f'path: {HS}\ntrain: train_r2.txt\nval: images/val\nnames: {json.dumps(dict(enumerate(HAZ)))}\n')
os.system(f'cd {HS} && tar -czf {D}/sets/hazard_seg_r2.tgz labels data_r2.yaml train_r2.txt images/train/synth__*')
log('LABELS DONE train images', len(train))
