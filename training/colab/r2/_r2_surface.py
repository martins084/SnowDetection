"""Round 2 surface classifier: fine-tune round-1 ConvNeXt-V2 on RSCD replay + Roboflow scene sets (frost/ice photos).
Exports to models/surface_r2 only if scene accuracy improves without losing >1.5 pt on RSCD."""
import glob, json, os, random, re
from collections import Counter
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
import timm
from torchvision.io import ImageReadMode, decode_image, read_file
from torchvision.transforms import v2 as T
D, W = '/content/drive/MyDrive/polareye', '/content/work'
SRC, OUT = f'{D}/models/surface', f'{D}/models/surface_r2'
os.makedirs(OUT, exist_ok=True)
MODEL, IMG, BS, EPOCHS = 'convnextv2_tiny.fcmae_ft_in22k_in1k', 224, 96, 3
FRICTION = ['dry', 'wet', 'water', 'fresh_snow', 'melted_snow', 'ice']
MATERIAL = ['asphalt', 'concrete', 'mud', 'gravel', 'none']
UNEVEN = ['smooth', 'slight', 'severe', 'none']
ENGINE_KEYS = ['dry', 'wet', 'slush', 'snow', 'glossy_ice_risk']
F2E = {'dry': 'dry', 'wet': 'wet', 'water': 'wet', 'fresh_snow': 'snow', 'melted_snow': 'slush', 'ice': 'glossy_ice_risk'}
SCENE = {'dry': 0, 'wet': 1, 'snow': 3, 'slush': 4, 'ice': 5}


def parse_rscd(name):
    s = name.lower().replace('-', '_').replace(' ', '_')
    f = next((x for x in ('fresh_snow', 'melted_snow', 'water', 'wet', 'dry', 'ice') if re.search(rf'(^|_){x}(_|$|\.)', s)), None)
    if f is None: return None
    m = next((x for x in MATERIAL[:4] if re.search(rf'(^|_){x}(_|$|\.)', s)), 'none')
    u = next((x for x in UNEVEN[:3] if re.search(rf'(^|_){x}(_|$|\.)', s)), 'none')
    return FRICTION.index(f), MATERIAL.index(m), UNEVEN.index(u)


def rscd(split, cap):
    by = {}
    for p in glob.glob(f'{W}/surface_cls/{split}/*/*'):
        lab = parse_rscd(os.path.basename(os.path.dirname(p))) or parse_rscd(os.path.basename(p))
        if lab: by.setdefault(lab, []).append(p)
    out = []
    for lab, ps in by.items():
        random.shuffle(ps); out += [(p, lab, 0) for p in ps[:cap]]
    return out


def scene(split, cap):
    out = []
    for c, f in SCENE.items():
        ps = glob.glob(f'{W}/scene_cls/{split}/{c}/*'); random.shuffle(ps)
        out += [(p, (f, -100, -100), 1) for p in ps[:cap]]
    return out


NORM = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
TR = T.Compose([T.RandomResizedCrop(IMG, scale=(0.35, 1.0), ratio=(0.6, 1.8), antialias=True), T.RandomHorizontalFlip(),
                T.RandomPerspective(0.35, p=0.5), T.ColorJitter(0.45, 0.4, 0.3, 0.04),
                T.RandomApply([T.GaussianBlur(5, (0.1, 2.0))], p=0.3), T.ToDtype(torch.float32, scale=True), NORM])
VA = T.Compose([T.Resize(IMG, antialias=True), T.CenterCrop(IMG), T.ToDtype(torch.float32, scale=True), NORM])


class DS(Dataset):
    def __init__(self, items, train): self.items, self.tf = items, TR if train else VA
    def __len__(self): return len(self.items)
    def __getitem__(self, i):
        p, lab, sc = self.items[i]
        try:
            im = decode_image(read_file(p), mode=ImageReadMode.RGB)
        except Exception:
            im = torch.zeros(3, IMG, IMG, dtype=torch.uint8)
        if sc: im = im[:, int(im.shape[1] * 0.45):]   # scene photos: classify the ground, not the sky
        return self.tf(im), torch.tensor(lab)


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = timm.create_model(MODEL, pretrained=False, num_classes=0)
        d = self.body.num_features
        self.f, self.m, self.u = nn.Linear(d, 6), nn.Linear(d, 5), nn.Linear(d, 4)
    def forward(self, x):
        z = self.body(x); return self.f(z), self.m(z), self.u(z)


@torch.no_grad()
def engine_acc(net, items):
    net.eval(); ok = n = 0; L, Y = [], []
    for x, y in DataLoader(DS(items, False), batch_size=256, num_workers=os.cpu_count()):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            lf, _, _ = net(x.cuda())
        lf = lf.float().cpu(); L.append(lf); Y.append(y[:, 0])
        e = lambda t: torch.tensor([ENGINE_KEYS.index(F2E[FRICTION[i]]) for i in t])
        ok += (e(lf.argmax(1)) == e(y[:, 0])).sum().item(); n += len(y)
    return ok / max(1, n), torch.cat(L), torch.cat(Y)


random.seed(0)
train = rscd('train', 600) + scene('train', 3000)
v_r, v_s = rscd('val', 300), scene('val', 400)
print('train', len(train), Counter(FRICTION[l[0]] for _, l, _ in train), '| val rscd', len(v_r), 'scene', len(v_s), flush=True)
net = Net().cuda()
net.load_state_dict(torch.load(f'{SRC}/best.pt', map_location='cuda'))
r0, _, _ = engine_acc(net, v_r); s0, _, _ = engine_acc(net, v_s)
print(f'round1: rscd {r0:.4f} scene {s0:.4f}', flush=True)
hist = Counter(l[0] for _, l, _ in train)
sampler = WeightedRandomSampler([1.0 / hist[l[0]] for _, l, _ in train], len(train))
dl = DataLoader(DS(train, True), batch_size=BS, sampler=sampler, num_workers=os.cpu_count(), drop_last=True, persistent_workers=True)
opt = torch.optim.AdamW(net.parameters(), lr=1e-4, weight_decay=0.05)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-4, total_steps=EPOCHS * len(dl), pct_start=0.1)
best = (s0, r0, None)
for ep in range(EPOCHS):
    net.train()
    for x, y in dl:
        x, y = x.cuda(), y.cuda()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            lf, lm, lu = net(x)
            loss = F.cross_entropy(lf.float(), y[:, 0], label_smoothing=0.05)
            for lo, t in ((lm, y[:, 1]), (lu, y[:, 2])):
                if (t >= 0).any(): loss = loss + 0.4 * F.cross_entropy(lo.float(), t, ignore_index=-100)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
    r, _, _ = engine_acc(net, v_r); s, _, _ = engine_acc(net, v_s)
    print(f'ep {ep}: rscd {r:.4f} scene {s:.4f}', flush=True)
    if s > best[0] and r >= r0 - 0.015:
        best = (s, r, ep); torch.save(net.state_dict(), f'{OUT}/best.pt')
json.dump({'round1': {'rscd': r0, 'scene': s0}, 'best': {'scene': best[0], 'rscd': best[1], 'epoch': best[2]}},
          open(f'{OUT}/metrics.json', 'w'), indent=1)
if best[2] is None:
    print('SURFACE R2: no improvement, round-1 model kept'); raise SystemExit
net.load_state_dict(torch.load(f'{OUT}/best.pt', map_location='cuda'))
_, L, Y = engine_acc(net, v_r + v_s)
temp = torch.ones(1, requires_grad=True)
o = torch.optim.LBFGS([temp], lr=0.05, max_iter=200)
def closure():
    o.zero_grad(); l = F.cross_entropy(L / temp, Y); l.backward(); return l
o.step(closure)
net.eval().float()
torch.onnx.export(net, torch.randn(1, 3, IMG, IMG, device='cuda'), f'{OUT}/surface.onnx', input_names=['image'],
                  output_names=['friction', 'material', 'unevenness'], dynamic_axes={'image': {0: 'n'}}, opset_version=17)
json.dump({'model': MODEL, 'img': IMG, 'temperature': float(temp.item()), 'friction': FRICTION, 'material': MATERIAL,
           'unevenness': UNEVEN, 'friction_to_engine': F2E, 'engine_keys': ENGINE_KEYS,
           'mean': [0.485, 0.456, 0.406], 'std': [0.229, 0.224, 0.225]}, open(f'{OUT}/surface.json', 'w'), indent=1)
print('SURFACE R2 DONE', best)
