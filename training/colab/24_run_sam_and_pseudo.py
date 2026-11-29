"""Turn box-only hazard labels into instance masks with SAM 2 -> YOLO-seg dataset.

Input : /content/work/hazard_raw/{images,labels}/{train,val}   (rows: box "c x y w h" or polygon)
Output: /content/work/hazard_seg/{images,labels}/{train,val} + data.yaml   (all rows polygons)
Long boxes on thin cracks get a box-polygon instead of a SAM mask (SAM over-segments cracks).
Background job; log /content/work/_sam.log
"""
import os
import subprocess
import textwrap

worker = textwrap.dedent(r'''
import glob, json, os, time
import cv2, numpy as np, torch
from ultralytics import SAM
HAZ = ['pothole', 'crack', 'open_manhole', 'snowbank', 'fallen_tree', 'debris', 'barrier', 'animal']
SRC, DST = '/content/work/hazard_raw', '/content/work/hazard_seg'
def log(*a): print(time.strftime('%H:%M:%S'), *a, flush=True)
sam = SAM('sam2.1_b.pt')
def mask_to_poly(m, w, h):
    m = (m > 0).astype(np.uint8)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs: return None
    c = max(cs, key=cv2.contourArea)
    if cv2.contourArea(c) < 25: return None
    c = cv2.approxPolyDP(c, 0.002 * cv2.arcLength(c, True), True).reshape(-1, 2)
    if len(c) < 3: return None
    return ' '.join(f'{x / w:.5f} {y / h:.5f}' for x, y in c)
def box_poly(x, y, bw, bh):
    x0, y0, x1, y1 = x - bw / 2, y - bh / 2, x + bw / 2, y + bh / 2
    return f'{x0:.5f} {y0:.5f} {x1:.5f} {y0:.5f} {x1:.5f} {y1:.5f} {x0:.5f} {y1:.5f}'
stats = {'sam': 0, 'boxpoly': 0, 'poly_kept': 0, 'dropped': 0}
CKPT = '/content/drive/MyDrive/polareye/sets/hazard_seg_labels.tgz'
def checkpoint():
    os.system(f'cd {DST} && tar -czf {CKPT}.part labels && mv {CKPT}.part {CKPT}')
if os.path.exists(CKPT) and not os.path.isdir(f'{DST}/labels'):
    os.makedirs(DST, exist_ok=True); os.system(f'tar -xzf {CKPT} -C {DST}')
    for lab in glob.glob(f'{DST}/labels/*/*.txt'):   # re-link images for restored labels
        sp, st = lab.split('/')[-2], os.path.basename(lab)[:-4]
        os.makedirs(f'{DST}/images/{sp}', exist_ok=True)
        if not os.path.exists(f'{DST}/images/{sp}/{st}.jpg') and os.path.exists(f'{SRC}/images/{sp}/{st}.jpg'):
            os.link(f'{SRC}/images/{sp}/{st}.jpg', f'{DST}/images/{sp}/{st}.jpg')
    log('restored checkpoint', len(glob.glob(f'{DST}/labels/*/*.txt')))
last_ck = time.time()
t0 = time.time()
labs = sorted(glob.glob(f'{SRC}/labels/*/*.txt'))
for i, lab in enumerate(labs):
    split = lab.split('/')[-2]; stem = os.path.basename(lab)[:-4]
    img_p = f'{SRC}/images/{split}/{stem}.jpg'
    out_lab = f'{DST}/labels/{split}/{stem}.txt'
    if os.path.exists(out_lab): continue
    im = cv2.imread(img_p)
    if im is None: continue
    h, w = im.shape[:2]
    rows, boxes, box_cls = [], [], []
    for line in open(lab):
        p = line.split(); c = int(p[0]); v = list(map(float, p[1:]))
        if len(v) > 4:
            rows.append(f'{c} ' + ' '.join(f'{a:.5f}' for a in v)); stats['poly_kept'] += 1
        elif HAZ[c] == 'crack' or min(v[2] * w, v[3] * h) < 12:
            rows.append(f'{c} ' + box_poly(*v)); stats['boxpoly'] += 1
        else:
            x, y, bw, bh = v
            boxes.append([(x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h]); box_cls.append(c)
    if boxes:
        with torch.inference_mode():
            r = sam(im, bboxes=boxes, verbose=False)[0]
        ms = r.masks.data.cpu().numpy() if r.masks is not None else []
        for c, m, b in zip(box_cls, ms, boxes):
            m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
            fill = m[int(b[1]):int(b[3]), int(b[0]):int(b[2])].mean() if m.any() else 0
            poly = mask_to_poly(m, w, h) if 0.15 < fill <= 1.0 else None
            if poly: rows.append(f'{c} {poly}'); stats['sam'] += 1
            else:
                bx = [(b[0] + b[2]) / 2 / w, (b[1] + b[3]) / 2 / h, (b[2] - b[0]) / w, (b[3] - b[1]) / h]
                rows.append(f'{c} ' + box_poly(*bx)); stats['boxpoly'] += 1
    os.makedirs(os.path.dirname(out_lab), exist_ok=True); os.makedirs(f'{DST}/images/{split}', exist_ok=True)
    if not os.path.exists(f'{DST}/images/{split}/{stem}.jpg'):
        os.link(img_p, f'{DST}/images/{split}/{stem}.jpg')
    open(out_lab, 'w').write('\n'.join(rows) + '\n')
    if i % 500 == 0:
        log(f'{i}/{len(labs)}', stats, f'{(time.time() - t0) / max(i, 1):.2f}s/img')
    if time.time() - last_ck > 300:   # labels to Drive every 5 min: a lost runtime costs minutes, not hours
        checkpoint(); last_ck = time.time()
open(f'{DST}/data.yaml', 'w').write(f'path: {DST}\ntrain: images/train\nval: images/val\nnames: {json.dumps(dict(enumerate(HAZ)))}\n')
json.dump(stats, open(f'{DST}/sam_stats.json', 'w'))
checkpoint()
log('SAM DONE', stats)
''')
open('/content/work/_sam.py', 'w').write(worker)
subprocess.Popen('cd /content/work && nohup python _sam.py > _sam.log 2>&1 &', shell=True)
print('SAM conversion started; log /content/work/_sam.log')


"""Pseudo-label rare hazards on unlabeled winter frames: Grounding-DINO boxes -> SAM 2 masks.

Pool : /content/work/pseudo_pool/images (Skoltech dashcam + Montreal traffic cams)
Out  : /content/work/pseudo/{images,labels}  YOLO-seg rows + conf in labels_conf/*.json
       Drive polareye/review/review_bundle.zip  (index.html + manifest.json + images) for human review
Background job; log /content/work/_pseudo.log
"""
import base64
import os
import subprocess
import textwrap

REVIEW_HTML_B64 = 'PCFkb2N0eXBlIGh0bWw+CjxodG1sIGxhbmc9ImVuIj4KPGhlYWQ+CjxtZXRhIGNoYXJzZXQ9InV0Zi04Ij4KPHRpdGxlPlBvbGFyRXllIGxhYmVsIHJldmlldzwvdGl0bGU+CjxzdHlsZT4KICA6cm9vdCB7IGNvbG9yLXNjaGVtZTogZGFyazsgLS1iZzojMTExNDE4OyAtLXBhbmVsOiMxYjIwMjc7IC0tbGluZTojMmMzMzNkOyAtLWZnOiNlNmU5ZWU7IC0tbXV0ZTojOGQ5N2E1OwogICAgICAgICAgLS1vazojMjJjNTVlOyAtLWJhZDojZWY0NDQ0OyAtLWZsYWc6I2Y1OWUwYjsgfQogICogeyBib3gtc2l6aW5nOiBib3JkZXItYm94OyB9CiAgYm9keSB7IG1hcmdpbjowOyBmb250OjE0cHgvMS40IHN5c3RlbS11aSwgc2Fucy1zZXJpZjsgYmFja2dyb3VuZDp2YXIoLS1iZyk7IGNvbG9yOnZhcigtLWZnKTsKICAgICAgICAgZGlzcGxheTpncmlkOyBncmlkLXRlbXBsYXRlLWNvbHVtbnM6IDFmciAzNDBweDsgaGVpZ2h0OjEwMHZoOyB9CiAgI3N0YWdlIHsgcG9zaXRpb246cmVsYXRpdmU7IG92ZXJmbG93OmhpZGRlbjsgZGlzcGxheTpmbGV4OyBhbGlnbi1pdGVtczpjZW50ZXI7IGp1c3RpZnktY29udGVudDpjZW50ZXI7IH0KICAjc3RhZ2UgaW1nLCAjc3RhZ2Ugc3ZnIHsgcG9zaXRpb246YWJzb2x1dGU7IG1heC13aWR0aDoxMDAlOyBtYXgtaGVpZ2h0OjEwMCU7IH0KICBhc2lkZSB7IGJhY2tncm91bmQ6dmFyKC0tcGFuZWwpOyBib3JkZXItbGVmdDoxcHggc29saWQgdmFyKC0tbGluZSk7IGRpc3BsYXk6ZmxleDsgZmxleC1kaXJlY3Rpb246Y29sdW1uOyB9CiAgaGVhZGVyIHsgcGFkZGluZzoxMnB4IDE0cHg7IGJvcmRlci1ib3R0b206MXB4IHNvbGlkIHZhcigtLWxpbmUpOyB9CiAgaGVhZGVyIGgxIHsgZm9udC1zaXplOjE1cHg7IG1hcmdpbjowIDAgNnB4OyB9CiAgLm11dGUgeyBjb2xvcjp2YXIoLS1tdXRlKTsgZm9udC1zaXplOjEycHg7IH0KICAjbGlzdCB7IGZsZXg6MTsgb3ZlcmZsb3c6YXV0bzsgcGFkZGluZzo4cHg7IH0KICAuaXRlbSB7IGJvcmRlcjoxcHggc29saWQgdmFyKC0tbGluZSk7IGJvcmRlci1yYWRpdXM6OHB4OyBwYWRkaW5nOjhweCAxMHB4OyBtYXJnaW4tYm90dG9tOjZweDsgY3Vyc29yOnBvaW50ZXI7IH0KICAuaXRlbS5zZWwgeyBvdXRsaW5lOjJweCBzb2xpZCAjNjBhNWZhOyB9CiAgLml0ZW0gLnJvdyB7IGRpc3BsYXk6ZmxleDsganVzdGlmeS1jb250ZW50OnNwYWNlLWJldHdlZW47IGdhcDo4cHg7IH0KICAuaXRlbVtkYXRhLXY9YWNjZXB0XSB7IGJvcmRlci1jb2xvcjp2YXIoLS1vayk7IH0KICAuaXRlbVtkYXRhLXY9cmVqZWN0XSB7IGJvcmRlci1jb2xvcjp2YXIoLS1iYWQpOyBvcGFjaXR5Oi42OyB9CiAgLml0ZW1bZGF0YS12PWZsYWddIHsgYm9yZGVyLWNvbG9yOnZhcigtLWZsYWcpOyB9CiAgLmJ0bnMgeyBkaXNwbGF5OmZsZXg7IGdhcDo0cHg7IG1hcmdpbi10b3A6NnB4OyB9CiAgYnV0dG9uIHsgYmFja2dyb3VuZDojMjYyZDM2OyBjb2xvcjp2YXIoLS1mZyk7IGJvcmRlcjoxcHggc29saWQgdmFyKC0tbGluZSk7IGJvcmRlci1yYWRpdXM6NnB4OyBwYWRkaW5nOjRweCA4cHg7IGN1cnNvcjpwb2ludGVyOyB9CiAgYnV0dG9uOmhvdmVyIHsgYm9yZGVyLWNvbG9yOiM2MGE1ZmE7IH0KICBmb290ZXIgeyBwYWRkaW5nOjEwcHggMTRweDsgYm9yZGVyLXRvcDoxcHggc29saWQgdmFyKC0tbGluZSk7IGRpc3BsYXk6ZmxleDsgZ2FwOjZweDsgZmxleC13cmFwOndyYXA7IH0KICAjZHJvcCB7IHBvc2l0aW9uOmZpeGVkOyBpbnNldDowOyBkaXNwbGF5OmZsZXg7IGFsaWduLWl0ZW1zOmNlbnRlcjsganVzdGlmeS1jb250ZW50OmNlbnRlcjsgYmFja2dyb3VuZDojMDAwYzsgZm9udC1zaXplOjE4cHg7IH0KICAjZHJvcC5oaWRkZW4geyBkaXNwbGF5Om5vbmU7IH0KICBrYmQgeyBiYWNrZ3JvdW5kOiMyNjJkMzY7IGJvcmRlcjoxcHggc29saWQgdmFyKC0tbGluZSk7IGJvcmRlci1yYWRpdXM6NHB4OyBwYWRkaW5nOjAgNHB4OyBmb250LXNpemU6MTFweDsgfQogIHRleHRhcmVhIHsgd2lkdGg6MTAwJTsgYmFja2dyb3VuZDojMTIxNjFiOyBjb2xvcjp2YXIoLS1mZyk7IGJvcmRlcjoxcHggc29saWQgdmFyKC0tbGluZSk7IGJvcmRlci1yYWRpdXM6NnB4OyB9Cjwvc3R5bGU+CjwvaGVhZD4KPGJvZHk+CjxkaXYgaWQ9InN0YWdlIj48aW1nIGlkPSJpbWciIGFsdD0iIj48c3ZnIGlkPSJvdiI+PC9zdmc+PC9kaXY+Cjxhc2lkZT4KICA8aGVhZGVyPgogICAgPGgxIGlkPSJ0aXRsZSI+UG9sYXJFeWUgbGFiZWwgcmV2aWV3PC9oMT4KICAgIDxkaXYgY2xhc3M9Im11dGUiIGlkPSJwb3MiPjwvZGl2PgogICAgPGRpdiBjbGFzcz0ibXV0ZSI+PGtiZD5BPC9rYmQ+IGFjY2VwdCDCtyA8a2JkPlI8L2tiZD4gcmVqZWN0IMK3IDxrYmQ+Rjwva2JkPiBmbGFnIMK3IDxrYmQ+4oaR4oaTPC9rYmQ+IG1hc2sgwrcgPGtiZD7ihpDihpI8L2tiZD4gaW1hZ2UgwrcgPGtiZD5TaGlmdCtBPC9rYmQ+IGFjY2VwdCBhbGw8L2Rpdj4KICA8L2hlYWRlcj4KICA8ZGl2IGlkPSJsaXN0Ij48L2Rpdj4KICA8ZGl2IHN0eWxlPSJwYWRkaW5nOjAgMTBweCA4cHgiPjx0ZXh0YXJlYSBpZD0ibm90ZSIgcm93cz0iMiIgcGxhY2Vob2xkZXI9Im5vdGUgZm9yIHRoaXMgaW1hZ2UgKG1pc3NlZCBvYmplY3RzLCB3cm9uZyBjbGFzcy4uLikiPjwvdGV4dGFyZWE+PC9kaXY+CiAgPGZvb3Rlcj4KICAgIDxidXR0b24gaWQ9InByZXYiPuKGkCBQcmV2PC9idXR0b24+PGJ1dHRvbiBpZD0ibmV4dCI+TmV4dCDihpI8L2J1dHRvbj4KICAgIDxidXR0b24gaWQ9InNhdmUiPlNhdmUgcmV2aWV3Lmpzb248L2J1dHRvbj4KICAgIDxzcGFuIGNsYXNzPSJtdXRlIiBpZD0ic3RhdHMiPjwvc3Bhbj4KICA8L2Zvb3Rlcj4KPC9hc2lkZT4KPGRpdiBpZD0iZHJvcCI+RHJvcCB0aGUgcmV2aWV3IGZvbGRlcidzIDxiPiZuYnNwO21hbmlmZXN0Lmpzb24mbmJzcDs8L2I+IGhlcmUsIG9yIG9wZW4gdGhpcyBwYWdlIHdpdGggP209bWFuaWZlc3QuanNvbjwvZGl2Pgo8c2NyaXB0PgovKiBtYW5pZmVzdC5qc29uOiB7Iml0ZW1zIjpbeyJpZCIsImltYWdlIiwic291cmNlIiwibWFza3MiOlt7ImlkIiwiY2xzIiwiY29uZiIsInBvbHlnb24iOltbeCx5XSwuLi5dICgwLi4xKX1dfV19ICovCmNvbnN0IENPTE9SUyA9IHtzbm93YmFuazonI2Q5NzcwNicsIHNsdXNoX3BhdGNoOicjN2MzYWVkJywgZ2xvc3N5X3BhdGNoOicjMDI4NGM3JywgcHVkZGxlX3dldDonIzM4YmRmOCcsCiAgcG90aG9sZV9jcmFjazonIzkzMzNlYScsIGZhbGxlbl9icmFuY2g6JyNlYTU4MGMnLCBiYXJyaWVyOicjZjk3MzE2JywgZGVicmlzOicjZmI5MjNjJywgcGFya2VkX3ZlaGljbGU6JyM2NDc0OGInLAogIGJsb2NrZWRfY3Jvc3N3YWxrOicjZTExZDQ4JywgcGVkZXN0cmlhbjonIzE2YTM0YScsIHZlaGljbGU6JyM2MGE1ZmEnfTsKbGV0IE0gPSBudWxsLCBpID0gMCwgc2VsID0gMCwgcmV2aWV3ID0gSlNPTi5wYXJzZShsb2NhbFN0b3JhZ2UuZ2V0SXRlbSgncGVfcmV2aWV3JykgfHwgJ3t9Jyk7CmNvbnN0ICQgPSBpZCA9PiBkb2N1bWVudC5nZXRFbGVtZW50QnlJZChpZCk7CgpmdW5jdGlvbiBwZXJzaXN0KCkgeyBsb2NhbFN0b3JhZ2Uuc2V0SXRlbSgncGVfcmV2aWV3JywgSlNPTi5zdHJpbmdpZnkocmV2aWV3KSk7IHN0YXRzKCk7IH0KZnVuY3Rpb24gcnYoaXRlbSkgeyByZXR1cm4gcmV2aWV3W2l0ZW0uaWRdIHx8PSB7bWFza3M6e30sIG5vdGU6Jyd9OyB9CmZ1bmN0aW9uIHN0YXRzKCkgewogIGlmICghTSkgcmV0dXJuOwogIGxldCBuID0gMCwgZCA9IDA7CiAgZm9yIChjb25zdCBpdCBvZiBNLml0ZW1zKSBmb3IgKGNvbnN0IG0gb2YgaXQubWFza3MpIHsgbisrOyBpZiAocmV2aWV3W2l0LmlkXT8ubWFza3NbbS5pZF0pIGQrKzsgfQogICQoJ3N0YXRzJykudGV4dENvbnRlbnQgPSBgJHtkfS8ke259IG1hc2tzIGRlY2lkZWRgOwp9CmZ1bmN0aW9uIHJlbmRlcigpIHsKICBjb25zdCBpdCA9IE0uaXRlbXNbaV0sIHIgPSBydihpdCk7CiAgJCgncG9zJykudGV4dENvbnRlbnQgPSBgJHtpICsgMX0gLyAke00uaXRlbXMubGVuZ3RofSDCtyAke2l0LnNvdXJjZSB8fCAnJ30gwrcgJHtpdC5pZH1gOwogICQoJ25vdGUnKS52YWx1ZSA9IHIubm90ZSB8fCAnJzsKICBjb25zdCBpbWcgPSAkKCdpbWcnKTsKICBpbWcub25sb2FkID0gKCkgPT4gewogICAgY29uc3Qgb3YgPSAkKCdvdicpLCBiID0gaW1nLmdldEJvdW5kaW5nQ2xpZW50UmVjdCgpLCBzID0gJCgnc3RhZ2UnKS5nZXRCb3VuZGluZ0NsaWVudFJlY3QoKTsKICAgIG92LnNldEF0dHJpYnV0ZSgndmlld0JveCcsICcwIDAgMSAxJyk7IG92LnNldEF0dHJpYnV0ZSgncHJlc2VydmVBc3BlY3RSYXRpbycsICdub25lJyk7CiAgICBPYmplY3QuYXNzaWduKG92LnN0eWxlLCB7bGVmdDogKGIubGVmdCAtIHMubGVmdCkgKyAncHgnLCB0b3A6IChiLnRvcCAtIHMudG9wKSArICdweCcsIHdpZHRoOiBiLndpZHRoICsgJ3B4JywgaGVpZ2h0OiBiLmhlaWdodCArICdweCd9KTsKICAgIG92LmlubmVySFRNTCA9IGl0Lm1hc2tzLm1hcCgobSwgaykgPT4gewogICAgICBjb25zdCB2ID0gci5tYXNrc1ttLmlkXSwgYyA9IENPTE9SU1ttLmNsc10gfHwgJyNlYWIzMDgnOwogICAgICBjb25zdCBwdHMgPSBtLnBvbHlnb24ubWFwKHAgPT4gcC5qb2luKCcsJykpLmpvaW4oJyAnKTsKICAgICAgcmV0dXJuIGA8cG9seWdvbiBwb2ludHM9IiR7cHRzfSIgZmlsbD0iJHtjfSIgZmlsbC1vcGFjaXR5PSIke2sgPT09IHNlbCA/IC40NSA6IC4yMn0iIHN0cm9rZT0iJHt2ID09PSAncmVqZWN0JyA/ICcjZWY0NDQ0JyA6IGN9IgogICAgICAgIHN0cm9rZS13aWR0aD0iJHtrID09PSBzZWwgPyAuMDA0IDogLjAwMn0iIHN0cm9rZS1kYXNoYXJyYXk9IiR7diA9PT0gJ3JlamVjdCcgPyAnLjAxJyA6ICcnfSIvPmA7CiAgICB9KS5qb2luKCcnKTsKICB9OwogIGltZy5zcmMgPSBpdC5pbWFnZTsKICAkKCdsaXN0JykuaW5uZXJIVE1MID0gaXQubWFza3MubWFwKChtLCBrKSA9PiBgCiAgICA8ZGl2IGNsYXNzPSJpdGVtICR7ayA9PT0gc2VsID8gJ3NlbCcgOiAnJ30iIGRhdGEtaz0iJHtrfSIgZGF0YS12PSIke3IubWFza3NbbS5pZF0gfHwgJyd9Ij4KICAgICAgPGRpdiBjbGFzcz0icm93Ij48YiBzdHlsZT0iY29sb3I6JHtDT0xPUlNbbS5jbHNdIHx8ICcjZWFiMzA4J30iPiR7bS5jbHN9PC9iPjxzcGFuIGNsYXNzPSJtdXRlIj4keyhtLmNvbmYgPz8gMCkudG9GaXhlZCgyKX08L3NwYW4+PC9kaXY+CiAgICAgIDxkaXYgY2xhc3M9ImJ0bnMiPjxidXR0b24gZGF0YS1hPSJhY2NlcHQiPkFjY2VwdDwvYnV0dG9uPjxidXR0b24gZGF0YS1hPSJyZWplY3QiPlJlamVjdDwvYnV0dG9uPjxidXR0b24gZGF0YS1hPSJmbGFnIj5GbGFnPC9idXR0b24+PC9kaXY+CiAgICA8L2Rpdj5gKS5qb2luKCcnKSB8fCAnPGRpdiBjbGFzcz0ibXV0ZSIgc3R5bGU9InBhZGRpbmc6OHB4Ij5ObyBtYXNrcy4gQWRkIGEgbm90ZSBpZiBzb21ldGhpbmcgd2FzIG1pc3NlZC48L2Rpdj4nOwogIHN0YXRzKCk7Cn0KZnVuY3Rpb24gZGVjaWRlKGEsIGsgPSBzZWwpIHsKICBjb25zdCBpdCA9IE0uaXRlbXNbaV07IGlmICghaXQubWFza3Nba10pIHJldHVybjsKICBydihpdCkubWFza3NbaXQubWFza3Nba10uaWRdID0gYTsgcGVyc2lzdCgpOwogIGlmIChrID09PSBzZWwgJiYgc2VsIDwgaXQubWFza3MubGVuZ3RoIC0gMSkgc2VsKys7CiAgcmVuZGVyKCk7Cn0KZnVuY3Rpb24gZ28oZCkgeyBpID0gTWF0aC5tYXgoMCwgTWF0aC5taW4oTS5pdGVtcy5sZW5ndGggLSAxLCBpICsgZCkpOyBzZWwgPSAwOyByZW5kZXIoKTsgfQoKJCgnbGlzdCcpLm9uY2xpY2sgPSBlID0+IHsKICBjb25zdCBlbCA9IGUudGFyZ2V0LmNsb3Nlc3QoJy5pdGVtJyk7IGlmICghZWwpIHJldHVybjsKICBjb25zdCBrID0gK2VsLmRhdGFzZXQuazsKICBpZiAoZS50YXJnZXQuZGF0YXNldC5hKSBkZWNpZGUoZS50YXJnZXQuZGF0YXNldC5hLCBrKTsgZWxzZSB7IHNlbCA9IGs7IHJlbmRlcigpOyB9Cn07CiQoJ25vdGUnKS5vbmlucHV0ID0gZSA9PiB7IHJ2KE0uaXRlbXNbaV0pLm5vdGUgPSBlLnRhcmdldC52YWx1ZTsgcGVyc2lzdCgpOyB9OwokKCdwcmV2Jykub25jbGljayA9ICgpID0+IGdvKC0xKTsgJCgnbmV4dCcpLm9uY2xpY2sgPSAoKSA9PiBnbygxKTsKJCgnc2F2ZScpLm9uY2xpY2sgPSAoKSA9PiB7CiAgY29uc3QgYmxvYiA9IG5ldyBCbG9iKFtKU09OLnN0cmluZ2lmeSh7bWFuaWZlc3Q6IE0ubmFtZSB8fCAnbWFuaWZlc3QuanNvbicsIHNhdmVkOiBuZXcgRGF0ZSgpLnRvSVNPU3RyaW5nKCksIHJldmlld30sIG51bGwsIDEpXSwge3R5cGU6ICdhcHBsaWNhdGlvbi9qc29uJ30pOwogIGNvbnN0IGEgPSBkb2N1bWVudC5jcmVhdGVFbGVtZW50KCdhJyk7IGEuaHJlZiA9IFVSTC5jcmVhdGVPYmplY3RVUkwoYmxvYik7IGEuZG93bmxvYWQgPSAncmV2aWV3Lmpzb24nOyBhLmNsaWNrKCk7Cn07CmRvY3VtZW50Lm9ua2V5ZG93biA9IGUgPT4gewogIGlmICghTSB8fCBlLnRhcmdldC50YWdOYW1lID09PSAnVEVYVEFSRUEnKSByZXR1cm47CiAgY29uc3QgayA9IGUua2V5LnRvTG93ZXJDYXNlKCk7CiAgaWYgKGsgPT09ICdhJyAmJiBlLnNoaWZ0S2V5KSB7IE0uaXRlbXNbaV0ubWFza3MuZm9yRWFjaCgoXywgaikgPT4gZGVjaWRlKCdhY2NlcHQnLCBqKSk7IHJldHVybjsgfQogIGlmIChrID09PSAnYScpIGRlY2lkZSgnYWNjZXB0Jyk7IGVsc2UgaWYgKGsgPT09ICdyJykgZGVjaWRlKCdyZWplY3QnKTsgZWxzZSBpZiAoayA9PT0gJ2YnKSBkZWNpZGUoJ2ZsYWcnKTsKICBlbHNlIGlmIChlLmtleSA9PT0gJ0Fycm93UmlnaHQnKSBnbygxKTsgZWxzZSBpZiAoZS5rZXkgPT09ICdBcnJvd0xlZnQnKSBnbygtMSk7CiAgZWxzZSBpZiAoZS5rZXkgPT09ICdBcnJvd0Rvd24nKSB7IHNlbCA9IE1hdGgubWluKHNlbCArIDEsIE0uaXRlbXNbaV0ubWFza3MubGVuZ3RoIC0gMSk7IHJlbmRlcigpOyB9CiAgZWxzZSBpZiAoZS5rZXkgPT09ICdBcnJvd1VwJykgeyBzZWwgPSBNYXRoLm1heChzZWwgLSAxLCAwKTsgcmVuZGVyKCk7IH0KfTsKZnVuY3Rpb24gbG9hZChtLCBuYW1lKSB7IE0gPSBtOyBNLm5hbWUgPSBuYW1lOyAkKCdkcm9wJykuY2xhc3NMaXN0LmFkZCgnaGlkZGVuJyk7IGkgPSAwOyBzZWwgPSAwOyByZW5kZXIoKTsgfQpjb25zdCBxID0gbmV3IFVSTFNlYXJjaFBhcmFtcyhsb2NhdGlvbi5zZWFyY2gpLmdldCgnbScpOwppZiAocSkgZmV0Y2gocSkudGhlbihyID0+IHIuanNvbigpKS50aGVuKG0gPT4gbG9hZChtLCBxKSk7CmRvY3VtZW50Lm9uZHJhZ292ZXIgPSBlID0+IGUucHJldmVudERlZmF1bHQoKTsKZG9jdW1lbnQub25kcm9wID0gYXN5bmMgZSA9PiB7IGUucHJldmVudERlZmF1bHQoKTsgY29uc3QgZiA9IGUuZGF0YVRyYW5zZmVyLmZpbGVzWzBdOyBsb2FkKEpTT04ucGFyc2UoYXdhaXQgZi50ZXh0KCkpLCBmLm5hbWUpOyB9Owp3aW5kb3cub25yZXNpemUgPSAoKSA9PiBNICYmIHJlbmRlcigpOwo8L3NjcmlwdD4KPC9ib2R5Pgo8L2h0bWw+Cg=='
worker = textwrap.dedent(r'''
import base64, glob, json, os, random, shutil, sys, time, zipfile
import cv2, numpy as np, torch
from PIL import Image
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
from ultralytics import SAM
HAZ = ['pothole', 'crack', 'open_manhole', 'snowbank', 'fallen_tree', 'debris', 'barrier', 'animal']
PROMPTS = {  # phrase -> unified class
    'snowbank': 'snowbank', 'snow pile': 'snowbank', 'plowed snow pile': 'snowbank',
    'fallen tree': 'fallen_tree', 'fallen branch': 'fallen_tree',
    'debris on road': 'debris', 'traffic cone': 'barrier', 'road barrier': 'barrier',
}
TEXT = '. '.join(PROMPTS) + '.'
POOL, OUT = '/content/work/pseudo_pool/images', '/content/work/pseudo'
REV = '/content/drive/MyDrive/polareye/review'
def log(*a): print(time.strftime('%H:%M:%S'), *a, flush=True)
dev = 'cuda'
proc = AutoProcessor.from_pretrained('IDEA-Research/grounding-dino-base')
gd = AutoModelForZeroShotObjectDetection.from_pretrained('IDEA-Research/grounding-dino-base').to(dev).eval()
sam = SAM('sam2.1_b.pt')
def phrase_cls(label):
    l = label.lower()
    for k in sorted(PROMPTS, key=len, reverse=True):
        if k in l: return PROMPTS[k]
    return None
def poly_of(m, w, h):
    cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs: return None
    c = max(cs, key=cv2.contourArea)
    if cv2.contourArea(c) < 200: return None
    c = cv2.approxPolyDP(c, 0.002 * cv2.arcLength(c, True), True).reshape(-1, 2)
    return [[round(float(x) / w, 5), round(float(y) / h, 5)] for x, y in c] if len(c) >= 3 else None
os.makedirs(f'{OUT}/images', exist_ok=True); os.makedirs(f'{OUT}/labels', exist_ok=True)
imgs = sorted(glob.glob(f'{POOL}/*.jpg'))
items, t0 = [], time.time()
CKPT = '/content/drive/MyDrive/polareye/sets/pseudo_progress.tgz'
processed = set()
if os.path.exists(CKPT):
    os.system(f'tar -xzf {CKPT} -C {OUT}')
    prog = json.load(open(f'{OUT}/progress.json'))
    processed, items = set(prog['processed']), prog['items']
    for it in items:   # images are copies of pool frames: restore them from the pool
        dst = f'{OUT}/{it["image"]}'
        if not os.path.exists(dst):
            shutil.copy(f'{POOL}/{os.path.basename(dst)}', dst)
    log('restored checkpoint', len(processed), 'processed', len(items), 'labelled')
last_ck = time.time()
def checkpoint():
    json.dump({'processed': sorted(processed), 'items': items}, open(f'{OUT}/progress.json', 'w'))
    os.system(f'cd {OUT} && tar -czf {CKPT}.part labels progress.json && mv {CKPT}.part {CKPT}')
for i, p in enumerate(imgs):
    stem = os.path.basename(p)[:-4]
    if stem in processed: continue
    processed.add(stem)
    if time.time() - last_ck > 300:
        checkpoint(); last_ck = time.time()
    im = cv2.imread(p); h, w = im.shape[:2]
    pil = Image.fromarray(im[:, :, ::-1])
    with torch.inference_mode():
        enc = proc(images=pil, text=TEXT, return_tensors='pt').to(dev)
        out = gd(**enc)
        res = proc.post_process_grounded_object_detection(out, enc.input_ids, threshold=0.33, text_threshold=0.28,
                                                          target_sizes=[(h, w)])[0]
    dets = []
    for b, s, lab in zip(res['boxes'].tolist(), res['scores'].tolist(), res.get('text_labels', res.get('labels'))):
        c = phrase_cls(str(lab))
        if c is None: continue
        x0, y0, x1, y1 = b; area = (x1 - x0) * (y1 - y0) / (w * h)
        if area > 0.6 or area < 0.002: continue          # whole-scene or speck boxes
        if y1 < 0.35 * h: continue                         # hazards touch the ground, not the sky
        dets.append((c, s, b))
    if not dets: continue
    with torch.inference_mode():
        r = sam(im, bboxes=[d[2] for d in dets], verbose=False)[0]
    rows, masks = [], []
    for (c, s, b), m in zip(dets, r.masks.data.cpu().numpy() if r.masks is not None else []):
        m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
        poly = poly_of(m, w, h)
        if not poly: continue
        rows.append(f'{HAZ.index(c)} ' + ' '.join(f'{x} {y}' for x, y in poly))
        masks.append({'id': f'{i}_{len(masks)}', 'cls': c, 'conf': round(s, 3), 'polygon': poly})
    if not rows: continue
    shutil.copy(p, f'{OUT}/images/{stem}.jpg')
    open(f'{OUT}/labels/{stem}.txt', 'w').write('\n'.join(rows) + '\n')
    items.append({'id': stem, 'source': stem.split('_')[0], 'image': f'images/{stem}.jpg', 'masks': masks})
    if i % 200 == 0:
        log(f'{i}/{len(imgs)} labelled={len(items)} {(time.time() - t0) / max(i, 1):.2f}s/img')
json.dump({'items': items}, open(f'{OUT}/all_items.json', 'w'))
checkpoint()
cnt = {}
for it in items:
    for m in it['masks']: cnt[m['cls']] = cnt.get(m['cls'], 0) + 1
log('pseudo instances', cnt)
# review bundle: up to 40 images per class, plus random fill to ~200
random.seed(0); pick, seen = [], set()
for c in HAZ:
    cand = [it for it in items if any(m['cls'] == c for m in it['masks'])]; random.shuffle(cand)
    for it in cand[:40]:
        if it['id'] not in seen: pick.append(it); seen.add(it['id'])
rest = [it for it in items if it['id'] not in seen]; random.shuffle(rest); pick += rest[:max(0, 200 - len(pick))]
os.makedirs(REV, exist_ok=True)
zp = f'{REV}/review_bundle.zip'
with zipfile.ZipFile(zp, 'w', zipfile.ZIP_DEFLATED) as z:
    z.writestr('index.html', base64.b64decode(sys.argv[1]))
    z.writestr('manifest.json', json.dumps({'items': pick}))
    for it in pick:
        im = cv2.imread(f'{OUT}/{it["image"]}'); s = 960 / max(im.shape[:2])
        if s < 1: im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        z.writestr(it['image'], cv2.imencode('.jpg', im, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes())
log('review bundle', zp, len(pick), 'images')
log('PSEUDO DONE')
''')
open('/content/work/_pseudo.py', 'w').write(worker)
subprocess.Popen(['nohup', 'python', '/content/work/_pseudo.py', REVIEW_HTML_B64],
                 stdout=open('/content/work/_pseudo.log', 'w'), stderr=subprocess.STDOUT, cwd='/content/work')
print('pseudo-labelling started; log /content/work/_pseudo.log')
