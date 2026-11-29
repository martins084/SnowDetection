"""Dense road-surface state segmenter: SegFormer (MiT-B3) on /content/work/surface_seg.

Classes: 0 other (non-road / unlabeled), 1 dry, 2 wet (incl. humid), 3 slush, 4 snow.
This replaces CLIPSeg's whole-path "glossy" blob with a per-pixel surface map.
Resumable (checkpoint per epoch on Drive). Env: SSEG_MODEL, SSEG_EPOCHS, SSEG_BS, SSEG_CROP.
Background job; log /content/work/_sseg.log
"""
import os
import subprocess
import textwrap

worker = textwrap.dedent(r'''
import glob, json, os, random, time
import cv2, numpy as np, torch, torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import SegformerForSemanticSegmentation
ROOT = '/content/work/surface_seg'
OUT = '/content/drive/MyDrive/polareye/models/surface_seg'; os.makedirs(OUT, exist_ok=True)
NAMES = ['other', 'dry', 'wet', 'slush', 'snow']
MODEL = os.environ.get('SSEG_MODEL', 'nvidia/mit-b3'); EPOCHS = int(os.environ.get('SSEG_EPOCHS', 40))
BS = int(os.environ.get('SSEG_BS', 16)); CROP = int(os.environ.get('SSEG_CROP', 512))
MEAN = np.array([0.485, 0.456, 0.406]) * 255; STD = np.array([0.229, 0.224, 0.225]) * 255
def log(*a): print(time.strftime('%H:%M:%S'), *a, flush=True)
ALL_TR = sorted(glob.glob(f'{ROOT}/images/train/*.jpg')); ALL_VA = sorted(glob.glob(f'{ROOT}/images/val/*.jpg'))
if len(ALL_VA) < 50:   # Roboflow exports often ship train-only: hold out every 10th image
    ALL_VA = ALL_VA + ALL_TR[::10]; ALL_TR = [p for i, p in enumerate(ALL_TR) if i % 10]
class DS(Dataset):
    def __init__(s, split, train):
        s.ims = ALL_TR if split == 'train' else ALL_VA; s.train = train
    def __len__(s): return len(s.ims)
    def __getitem__(s, i):
        im = cv2.imread(s.ims[i])[:, :, ::-1]
        mk = cv2.imread(s.ims[i].replace('/images/', '/masks/')[:-4] + '.png', cv2.IMREAD_GRAYSCALE)
        if s.train:
            sc = random.uniform(0.5, 1.5) * CROP / min(im.shape[:2])
            im = cv2.resize(im, None, fx=sc, fy=sc, interpolation=cv2.INTER_LINEAR)
            mk = cv2.resize(mk, (im.shape[1], im.shape[0]), interpolation=cv2.INTER_NEAREST)
            ph, pw = max(0, CROP - im.shape[0]), max(0, CROP - im.shape[1])
            if ph or pw:
                im = cv2.copyMakeBorder(im, 0, ph, 0, pw, cv2.BORDER_CONSTANT, value=0)
                mk = cv2.copyMakeBorder(mk, 0, ph, 0, pw, cv2.BORDER_CONSTANT, value=255)
            y = random.randint(0, im.shape[0] - CROP); x = random.randint(0, im.shape[1] - CROP)
            im, mk = im[y:y + CROP, x:x + CROP], mk[y:y + CROP, x:x + CROP]
            if random.random() < 0.5: im, mk = im[:, ::-1], mk[:, ::-1]
            # photometric: dusk/night/overcast robustness without touching wet/dry cues too much
            im = np.clip(im * random.uniform(0.6, 1.3) + random.uniform(-25, 25), 0, 255)
        else:
            s_ = 768 / max(im.shape[:2])
            im = cv2.resize(im, None, fx=s_, fy=s_); mk = cv2.resize(mk, (im.shape[1], im.shape[0]), interpolation=cv2.INTER_NEAREST)
        x = torch.from_numpy(((np.ascontiguousarray(im) - MEAN) / STD).transpose(2, 0, 1)).float()
        return x, torch.from_numpy(np.ascontiguousarray(mk)).long()
def collate_val(b): return b
dev = 'cuda'
net = SegformerForSemanticSegmentation.from_pretrained(MODEL, num_labels=5, id2label=dict(enumerate(NAMES)),
                                                       label2id={n: i for i, n in enumerate(NAMES)}, ignore_mismatched_sizes=True).to(dev)
tr, va = DS('train', True), DS('val', False)
log('train', len(tr), 'val', len(va))
dl = DataLoader(tr, BS, shuffle=True, num_workers=os.cpu_count(), drop_last=True, pin_memory=True, persistent_workers=True)
opt = torch.optim.AdamW([{'params': net.segformer.parameters(), 'lr': 6e-5}, {'params': net.decode_head.parameters(), 'lr': 6e-4}], weight_decay=0.01)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, [6e-5, 6e-4], total_steps=EPOCHS * len(dl), pct_start=0.05)
# class weights from pixel frequency (slush is rare)
cnt = np.zeros(5)
for p in random.sample(tr.ims, min(400, len(tr.ims))):
    m = cv2.imread(p.replace('/images/', '/masks/')[:-4] + '.png', cv2.IMREAD_GRAYSCALE); cnt += np.bincount(m.ravel(), minlength=256)[:5]
wts = torch.tensor((cnt.sum() / np.maximum(cnt, 1)) ** 0.5, dtype=torch.float32); wts = (wts / wts.mean()).to(dev)
log('pixel freq', (cnt / cnt.sum()).round(3).tolist(), 'weights', wts.tolist())
ck, start, best = f'{OUT}/last.pt', 0, 0.0
if os.path.exists(ck):
    s = torch.load(ck, map_location=dev); net.load_state_dict(s['net']); opt.load_state_dict(s['opt']); sched.load_state_dict(s['sched'])
    start, best = s['epoch'] + 1, s['best']; log('resumed', start)
@torch.no_grad()
def evaluate():
    net.eval(); inter = np.zeros(5); union = np.zeros(5)
    for x, y in DataLoader(va, 1, num_workers=4):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            lg = net(pixel_values=x.to(dev)).logits
        p = F.interpolate(lg.float(), size=y.shape[-2:], mode='bilinear').argmax(1).cpu().numpy(); t = y.numpy()
        ok = t != 255
        for c in range(5):
            inter[c] += ((p == c) & (t == c) & ok).sum(); union[c] += (((p == c) | (t == c)) & ok).sum()
    iou = inter / np.maximum(union, 1); return iou
for ep in range(start, EPOCHS):
    net.train(); t0 = time.time(); tot = 0
    for k, (x, y) in enumerate(dl):
        x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            lg = net(pixel_values=x).logits
        lg = F.interpolate(lg.float(), size=y.shape[-2:], mode='bilinear')
        loss = F.cross_entropy(lg, y, weight=wts, ignore_index=255)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step(); tot += loss.item()
    iou = evaluate(); miou = iou[1:].mean()
    log(f'ep {ep} loss {tot / len(dl):.3f} mIoU(road classes) {miou:.4f}', dict(zip(NAMES, iou.round(3).tolist())), f'{time.time() - t0:.0f}s')
    if miou > best:
        best = miou; net.save_pretrained(f'{OUT}/best')
    torch.save({'net': net.state_dict(), 'opt': opt.state_dict(), 'sched': sched.state_dict(), 'epoch': ep, 'best': best}, ck)
best_net = SegformerForSemanticSegmentation.from_pretrained(f'{OUT}/best').to(dev).eval().float()
torch.onnx.export(best_net, torch.randn(1, 3, 512, 512, device=dev), f'{OUT}/surface_seg.onnx', input_names=['image'],
                  output_names=['logits'], dynamic_axes={'image': {0: 'n', 2: 'h', 3: 'w'}, 'logits': {0: 'n', 2: 'h', 3: 'w'}}, opset_version=17)
json.dump({'names': NAMES, 'mean': MEAN.tolist(), 'std': STD.tolist(), 'best_miou': float(best)}, open(f'{OUT}/surface_seg.json', 'w'), indent=1)
log('SSEG DONE best mIoU', best)
''')
open('/content/work/_sseg.py', 'w').write(worker)
subprocess.Popen('cd /content/work && nohup python _sseg.py > _sseg.log 2>&1 &', shell=True)
print('surface-seg training started; log /content/work/_sseg.log')
