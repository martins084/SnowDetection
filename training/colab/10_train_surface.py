"""Surface-condition classifier (RSCD + winter extras) — multi-head ConvNeXt-V2.

Heads
  friction   : dry, wet, water, fresh_snow, melted_snow, ice          (6)
  material   : asphalt, concrete, mud, gravel, none                   (5)  none = snow/ice covered
  unevenness : smooth, slight, severe, none                           (4)

Engine mapping (polareye/vision_engine.py SURFACE_CLIP_PROMPTS order):
  dry <- dry | wet <- wet + water | slush <- melted_snow | snow <- fresh_snow | glossy_ice_risk <- ice

Resumable: checkpoints every epoch to Drive. Run on a GPU runtime (L4 or A100).
Config via env: SURF_MODEL, SURF_EPOCHS, SURF_PER_CLASS, SURF_BS, SURF_IMG.
"""
import glob
import json
import os
import random
import re
import time
from collections import Counter

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

os.system('pip -q install timm onnx onnxscript')
import timm  # noqa: E402
from torchvision.io import ImageReadMode, decode_image, read_file  # noqa: E402
from torchvision.transforms import v2 as T  # noqa: E402

DATA = '/content/data'
OUT = '/content/drive/MyDrive/polareye/models/surface'
os.makedirs(OUT, exist_ok=True)
MODEL = os.environ.get('SURF_MODEL', 'convnextv2_tiny.fcmae_ft_in22k_in1k')
EPOCHS = int(os.environ.get('SURF_EPOCHS', 8))
PER_CLASS = int(os.environ.get('SURF_PER_CLASS', 6000))     # cap per fine RSCD class (27 classes)
BS = int(os.environ.get('SURF_BS', 192))
IMG = int(os.environ.get('SURF_IMG', 224))

FRICTION = ['dry', 'wet', 'water', 'fresh_snow', 'melted_snow', 'ice']
MATERIAL = ['asphalt', 'concrete', 'mud', 'gravel', 'none']
UNEVEN = ['smooth', 'slight', 'severe', 'none']
ENGINE_KEYS = ['dry', 'wet', 'slush', 'snow', 'glossy_ice_risk']
FRICTION_TO_ENGINE = {'dry': 'dry', 'wet': 'wet', 'water': 'wet', 'fresh_snow': 'snow',
                      'melted_snow': 'slush', 'ice': 'glossy_ice_risk'}


def parse_rscd(name):
    """'2022012523414614-wet-asphalt-smooth.jpg' or folder 'wet_asphalt_smooth' -> (f, m, u) idx."""
    s = name.lower().replace('-', '_').replace(' ', '_')
    f = next((x for x in ('fresh_snow', 'melted_snow', 'water', 'wet', 'dry', 'ice') if re.search(rf'(^|_){x}(_|$|\.)', s)), None)
    if f is None:
        return None
    m = next((x for x in MATERIAL[:4] if re.search(rf'(^|_){x}(_|$|\.)', s)), 'none')
    u = next((x for x in UNEVEN[:3] if re.search(rf'(^|_){x}(_|$|\.)', s)), 'none')
    return FRICTION.index(f), MATERIAL.index(m), UNEVEN.index(u)


def collect(split_globs, cap):
    by_cls = {}
    for g in split_globs:
        for p in glob.iglob(g, recursive=True):
            if not p.lower().endswith(('.jpg', '.jpeg', '.png')):
                continue
            lab = parse_rscd(os.path.basename(p)) or parse_rscd(os.path.basename(os.path.dirname(p)))
            if lab:
                by_cls.setdefault(lab, []).append(p)
    random.seed(0)
    items = []
    for lab, ps in by_cls.items():
        random.shuffle(ps)
        items += [(p, lab) for p in ps[:cap]]
    random.shuffle(items)
    return items


class DS(Dataset):
    def __init__(self, items, train):
        self.items = items
        if train:
            # street-photo ground crops look different from RSCD close-ups: vary scale, angle, light, blur
            self.tf = T.Compose([
                T.RandomResizedCrop(IMG, scale=(0.35, 1.0), ratio=(0.6, 1.8), antialias=True),
                T.RandomHorizontalFlip(),
                T.RandomPerspective(0.35, p=0.5),
                T.ColorJitter(0.45, 0.4, 0.3, 0.04),
                T.RandomApply([T.GaussianBlur(5, (0.1, 2.0))], p=0.3),
                T.RandomGrayscale(0.05),
                T.ToDtype(torch.float32, scale=True),
                T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ])
        else:
            self.tf = T.Compose([T.Resize(IMG, antialias=True), T.CenterCrop(IMG),
                                 T.ToDtype(torch.float32, scale=True),
                                 T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p, (f, m, u) = self.items[i]
        try:
            im = decode_image(read_file(p), mode=ImageReadMode.RGB)
        except Exception:
            im = torch.zeros(3, IMG, IMG, dtype=torch.uint8)
        return self.tf(im), torch.tensor([f, m, u])


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = timm.create_model(MODEL, pretrained=True, num_classes=0, drop_path_rate=0.1)
        d = self.body.num_features
        self.f = nn.Linear(d, len(FRICTION))
        self.m = nn.Linear(d, len(MATERIAL))
        self.u = nn.Linear(d, len(UNEVEN))

    def forward(self, x):
        z = self.body(x)
        return self.f(z), self.m(z), self.u(z)


def main():
    dev = 'cuda'
    # compact balanced RSCD subsample built by 13_build_sets.py (folder name = class)
    root = '/content/work/surface_cls'
    train = collect([f'{root}/train/*/*'], PER_CLASS)
    val = collect([f'{root}/val/*/*'], 400)
    if not train:
        raise SystemExit(f'no RSCD images found under {root}')
    hist = Counter(FRICTION[lab[0]] for _, lab in train)
    print('train', len(train), dict(hist), '| val', len(val))
    # balance friction classes (the safety-relevant head)
    w = [1.0 / hist[FRICTION[lab[0]]] for _, lab in train]
    dl = DataLoader(DS(train, True), BS, sampler=WeightedRandomSampler(w, len(train)),
                    num_workers=os.cpu_count(), pin_memory=True, drop_last=True, persistent_workers=True)
    vl = DataLoader(DS(val, False), BS, num_workers=os.cpu_count(), pin_memory=True)

    net = Net().to(dev).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=4e-4, weight_decay=0.05)
    steps = EPOCHS * len(dl)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-4, total_steps=steps, pct_start=0.08)
    ck = f'{OUT}/last.pt'
    start, best = 0, 0.0
    if os.path.exists(ck):
        s = torch.load(ck, map_location=dev)
        net.load_state_dict(s['net']); opt.load_state_dict(s['opt']); sched.load_state_dict(s['sched'])
        start, best = s['epoch'] + 1, s['best']
        print('resumed at epoch', start)
    amp = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler(enabled=amp == torch.float16)

    for ep in range(start, EPOCHS):
        net.train(); t0 = time.time(); tot = 0.0
        for k, (x, y) in enumerate(dl):
            x = x.to(dev, non_blocking=True).to(memory_format=torch.channels_last); y = y.to(dev)
            with torch.autocast('cuda', dtype=amp):
                lf, lm, lu = net(x)
                loss = (F.cross_entropy(lf, y[:, 0], label_smoothing=0.05)
                        + 0.4 * F.cross_entropy(lm, y[:, 1], label_smoothing=0.05)
                        + 0.4 * F.cross_entropy(lu, y[:, 2], label_smoothing=0.05))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item()
            if k % 200 == 0:
                print(f'ep {ep} it {k}/{len(dl)} loss {loss.item():.3f} {time.time()-t0:.0f}s', flush=True)
        acc, eng_acc, cm = evaluate(net, vl, dev, amp)
        print(f'== ep {ep} train_loss {tot/len(dl):.3f} friction_acc {acc:.4f} engine5_acc {eng_acc:.4f} ({time.time()-t0:.0f}s)')
        print('confusion (rows=true friction):', cm)
        if eng_acc > best:
            best = eng_acc
            torch.save(net.state_dict(), f'{OUT}/best.pt')
        torch.save({'net': net.state_dict(), 'opt': opt.state_dict(), 'sched': sched.state_dict(),
                    'epoch': ep, 'best': best}, ck)
    calibrate_and_export(vl, dev, amp)


@torch.no_grad()
def evaluate(net, vl, dev, amp, return_logits=False):
    net.eval(); logits, ys = [], []
    for x, y in vl:
        with torch.autocast('cuda', dtype=amp):
            lf, _, _ = net(x.to(dev).to(memory_format=torch.channels_last))
        logits.append(lf.float().cpu()); ys.append(y[:, 0])
    L, Y = torch.cat(logits), torch.cat(ys)
    if return_logits:
        return L, Y
    pred = L.argmax(1)
    eng = lambda t: torch.tensor([ENGINE_KEYS.index(FRICTION_TO_ENGINE[FRICTION[i]]) for i in t])
    cm = torch.zeros(6, 6, dtype=torch.long)
    for a, b in zip(Y, pred):
        cm[a, b] += 1
    return (pred == Y).float().mean().item(), (eng(pred) == eng(Y)).float().mean().item(), cm.tolist()


def calibrate_and_export(vl, dev, amp):
    net = Net().to(dev)
    net.load_state_dict(torch.load(f'{OUT}/best.pt', map_location=dev))
    L, Y = evaluate(net, vl, dev, amp, return_logits=True)
    temp = torch.ones(1, requires_grad=True)
    o = torch.optim.LBFGS([temp], lr=0.05, max_iter=200)
    def closure():
        o.zero_grad(); loss = F.cross_entropy(L / temp, Y); loss.backward(); return loss
    o.step(closure)
    T_ = float(temp.item())
    print('temperature', T_)
    net.eval().float()
    x = torch.randn(1, 3, IMG, IMG, device=dev)
    torch.onnx.export(net, x, f'{OUT}/surface.onnx', input_names=['image'],
                      output_names=['friction', 'material', 'unevenness'],
                      dynamic_axes={'image': {0: 'n'}}, opset_version=17)
    json.dump({'model': MODEL, 'img': IMG, 'temperature': T_, 'friction': FRICTION, 'material': MATERIAL,
               'unevenness': UNEVEN, 'friction_to_engine': FRICTION_TO_ENGINE, 'engine_keys': ENGINE_KEYS,
               'mean': [0.485, 0.456, 0.406], 'std': [0.229, 0.224, 0.225]},
              open(f'{OUT}/surface.json', 'w'), indent=1)
    print('exported', f'{OUT}/surface.onnx')


main()
