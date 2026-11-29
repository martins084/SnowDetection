# PolarEye Vision — training round 2

Goal: fix the round-1 weak spots without losing what works.

| Weak spot (round 1) | Evidence | Round-2 lever |
|---|---|---|
| Snowbank recall | mask mAP50 0.31; 26 reviewed frames with a missed snowbank | Your drawn boxes + multi-prompt re-labelling + self-training |
| Fallen branch under snow | 0 signal on `fallen_branch_debris.jpg`, even at conf 0.03 | Copy-paste synthesis + snowy-street pseudo-labels + your boxes |
| Frost glaze reads "wet" | `icy_footway_glare.jpg`; RSCD has little frost-type ice | Add Roboflow road-condition sets with an Ice class to the classifier |
| Barrier | only 7 val images, mAP50 0.10 | Add a traffic cone/barrier dataset (~2–3k images) |
| No fixed benchmark | round 1 compared on 8 samples only | Build a held-out benchmark first, so round 2 is measured |

Decisions:
- You draw boxes.
- Public data only.
- About 30 compute units on L4.
- ACDC skipped this round.

## Steps

### 0. Benchmark first (local + Colab CPU, no GPU units)
- Hold out about 150 frames that never enter training:
  - the 8 dashboard samples
  - your 2 screenshots
  - about 140 winter street and sidewalk frames from the pseudo-label pool and Roboflow val splits, chosen for viewpoint variety
- You label the frames in the review tool (step 1). Measure round-1 and round-2 models on them:
  - per-class hazard recall and precision
  - surface top-class accuracy
  - snow-coverage error

### 1. Review tool v2 (local, now)
`training/review/index.html` gains:
- **Draw box**: press `B`, drag, pick a class from the 8 hazard classes. You mark what the model missed.
- **Missed-only queue**: shows the 26 "missed snowbank" frames first, then the round-2 frames.
- The export stays `review.json`, with an added `boxes` array per image.

SAM 2 turns your boxes into masks on Colab, so you only draw rectangles. Estimated time: 30–45 min for about 150 frames.

### 2. New data (Colab CPU runtime, no GPU units)
| Data | Use |
|---|---|
| `rf_roads_q0nh0` (21k, Dry/Wet/Ice/Slush/Snow) and `rf_roads_0oaql` (already on Drive) | Scene-level ice/frost examples for the surface classifier |
| Roboflow traffic cone / road barrier set (search, check license) | Barrier class |
| Roboflow storm-damage / fallen-branch street-level sets (search) | Fallen branch from pedestrian height |
| Copy-paste synthesis | About 1,500 images: SAM-cut fallen branches pasted onto snowy sidewalk frames, with matched brightness and a white tint on the branch for snow cover |

### 3. Pseudo-labelling round 2 (L4, about 1 h, about 2 units)
- **Proposers:**
  - the round-1 hazard model at low confidence (0.10)
  - Grounding-DINO with several prompts: "snowbank", "pile of plowed snow", "snow heap along the curb", "fallen tree branch covered in snow", "broken tree limb on the sidewalk"
- SAM 2 masks the boxes, then the per-class thresholds from your round-1 review are applied.
- About 3,000 new pool frames, prioritising snowy street scenes.
- You spot-check a sample in the same review session as step 1.

### 4. Training (L4, about 4–5 h, about 20–25 units)
- **Hazard model:** fine-tune from the round-1 `best.pt`, not from scratch, for 25 epochs at 800 px.
  - Training data: the round-1 set, your boxes (weighted ×3 by repetition), round-2 pseudo-labels, synthesis, and the barrier and fallen-branch sets.
  - Cap crack-only images again, so cracks don't dominate.
- **Surface classifier:** fine-tune from the round-1 checkpoint for 3 epochs. RSCD plus the Roboflow scene sets (Ice and Slush upweighted).
- The surface segmenter stays as it is: 0.69 mIoU is fine for now.

### 5. Evaluate and swap (local)
- Benchmark round 1 vs. round 2. A model is swapped in only if it doesn't regress on any class by more than 2 points.
- Before/after screenshots in the Vision AI tab, plus the existing 30 tests.

## Budget
About 25–30 compute units on L4. Steps 0–2 run on a CPU runtime or locally.

## Order and your involvement
1. I build review tool v2 and pick the benchmark and missed frames. **You draw boxes** (about 40 min).
2. Data and pseudo-labelling run on Colab while you're away.
3. Training runs overnight, with the same keepalive setup as round 1.
4. Next day: benchmark results and the dashboard swap.
