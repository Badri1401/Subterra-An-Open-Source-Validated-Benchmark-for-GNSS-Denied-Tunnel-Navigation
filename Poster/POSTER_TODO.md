# Poster TODO — "Best-in-the-world" RSS 2026 checklist

_File: `Poster/MineXplore_ICRA2026_v4_FINAL_3.html` (A0 landscape, 1189×841 mm)._
_Every claim below is cross-checked against the actual repo (`README.md`,
`DEVILS_ADVOCATE.md`, the editorial memory, `mujoco/validation/plots/`). Nothing
here invents a file or a number._

---

## ✅ Already done in this pass
- **Removed the center QR** (the dashed "Live Discussion → Scan to Join Zoom"
  box that loaded the missing `sentinel_zoom_qr.png`). Center row now reflows to
  MuJoCo render + real LiDAR cloud.
- **ICRA → RSS everywhere in human-readable text:** `<title>`, author/affiliation
  strip, and footer. Dropped "IEEE" (RSS is not an IEEE conference).
- **Venue set to Sydney, Australia** (per your note) in the affiliation strip and
  footer.
- The two remaining `grep` hits for "ICRA 2026"/"Vienna" are coincidental
  substrings **inside base64 image data**, not visible text. No action needed.

---

## 🔴 THE ONE DECISION THAT GATES EVERYTHING

**The poster and the repository are telling two different stories.**

| | Poster (as written) | Repo today (`README.md` + paper editorial) |
|---|---|---|
| Name | **MineXplore** | **Subterra** |
| Environment | **Chilean copper mine**, Leung et al. 2017 IJRR, **697 m × 188 m**, **1,186 V-HACD hulls** | **~351 m shield tunnel**, reconstructed from real LiDAR+odometry pose logs |
| Robot | (unspecified) | **Unitree B2** quadruped |
| Headline validation | **"Scorecard 79.4%", jaggedness 97.6%, λ-peak 99.4%, ceiling 50.9%** | **2.46 cm mean surface error, 0.72 occupancy IoU**, 18 categories / 199 metrics |
| RL | **"C3: PPO+LSTM Baseline" = a contribution**; collision 45%→9%; ~90% in **<400 episodes** | RL is **explicitly NOT a contribution** — a learnability check; PPO, 5 seeds, all hit 90% coverage in **~1000 episodes** |
| Embedded figures | Chilean-mine renders / V-HACD hulls | tunnel figures live in `mujoco/validation/plots/` |

**Devil's advocate (why this is fatal if left):** An RSS reviewer or attendee who
has read the repo/paper will see a poster describing a *different project*. The
editorial memory is explicit — **never** show a "scorecard %", **never** frame RL
as a contribution. The poster currently does both. Worse, the images are literally
of the wrong site (a mine, not the tunnel), so relabeling text alone produces a
poster whose words and pictures disagree.

**You must pick one before any further polish:**
- **(A) Re-skin to Subterra** — rewrite copy to tunnel/2.46 cm/IoU 0.72/B2/RL-as-
  check **and** swap the mine figures for `mujoco/validation/plots/*` (I have the
  real files ready: `mismatch_slices.png`, `mesh_voxel_occ.png`, `fig_seed_scores.png`,
  `coverage_heatmap.png`, `contact_sheet.png`, …). **Recommended.**
- **(B) Keep MineXplore/mine** as a deliberately separate older poster — then I stop
  touching content and only fix RSS branding + design. (Contradicts "take details
  from the project folder," so I don't recommend it.)

---

## 📋 MASTER CHECKLIST (each item has its devil's-advocate counter)

### A. Content accuracy (assumes decision A)
1. **Title/name → Subterra** and subtitle to "LiDAR-validated benchmark for
   GNSS-denied *tunnel* navigation."
   - _Devil's advocate:_ If the GitHub repo/QR still says `MineXplore`, a rename
     breaks the link people scan. Rename the repo *or* keep the old slug visibly.
2. **Replace the Chilean-mine "Contribution C1"** with the real one: tunnel
   reconstructed **directly from LiDAR + odometry**, validated to **2.46 cm / IoU 0.72**.
   - _Devil's advocate:_ "2.46 cm" invites the centerline question — the centerline
     is the *vehicle path*, not the bore axis (~0.3 m offset, `DEVILS_ADVOCATE.md`
     GAP 2.4). Be ready to reconcile 30 cm offset vs 2.46 cm surface error, or a
     sharp reviewer punctures the headline.
3. **Kill the "Validation Scorecard 79.4%" panel.** Replace with plain numbers:
   2.46 cm, IoU 0.72, 18 categories / 199 metrics, global 97.1%.
   - _Devil's advocate:_ This is a hard editorial rule (no PASS/WARN, no scorecard
     %). Leaving it in is the single most likely thing to get called out by anyone
     who knows the project.
4. **Reframe RL as a learnability check, not a result.** "Standard PPO learns to
   ≥90% coverage in the released env (5 seeds)" — remove "Baseline / contribution"
   language and the "collision 45%→9%" stat unless it's still logged.
   - _Devil's advocate:_ Downplaying RL weakens visual punch — the coverage curve is
     the most poster-friendly figure. Keep the curve, just relabel it honestly.
5. **Fix the episode number:** "<400 episodes" → **~1000 episodes** (rolling-100).
   - _Devil's advocate:_ If any old run genuinely converged in 400, cite the exact
     `evaluate.py` CSV rather than the paper number — don't guess.
6. **Add the honest simplifications as a small "Scope & Limitations" note:** 2-D
   collapse (loses 8.12 m Z-range / 2.31 % grade), single bag, unknown SLAM
   provenance (zero quaternions), constant-bore approximation.
   - _Devil's advocate:_ Most posters hide limitations; a limitations box can read as
     weakness. But at RSS, a crisp honesty box *pre-empts* the exact attacks in
     `DEVILS_ADVOCATE.md` and reads as rigor. Keep it to 3 tight lines.

### B. Figures (all real files in `mujoco/validation/plots/`)
7. **Hero figure = `mismatch_slices.png`** (the 2.46 cm / IoU 0.72 story) in the
   center, large.
   - _Devil's advocate:_ It must be legible at 1–2 m viewing distance; validation
     plots are dense. Re-export at poster DPI or crop to the money panel.
8. Support figures: `mesh_voxel_occ.png` (occupancy), `coverage_heatmap.png`,
   `fig_seed_scores.png` / `fig_seed_cv.png` (per-seed), `contact_sheet.png` (montage).
   - _Devil's advocate:_ Don't dump all of them — 4 strong figures beat 8 small ones.
     Every figure needs a one-line "so-what" caption, not just a title label.
9. **Add a real B2-in-tunnel render / GIF still** (`mujoco/run_b2_tunnel.py --gif`).
   - _Devil's advocate:_ A quadruped photo sells "robotics"; but a static frame can
     look like a screenshot. Pick a frame with motion blur / clear pose.

### C. Design & legibility (poster-craft)
10. **Readable-at-distance rule:** title ≥ ~100 pt is fine; body is 15–18 pt — verify
    the smallest body text (contributions sub-bullets at 15 pt) is legible at 1.5 m.
    - _Devil's advocate:_ 15 pt on A0 ≈ borderline. Raise minimum body to ~18 pt;
      cut words instead of shrinking type.
11. **One accent system.** Currently amber + teal + coral + red "AUTONOMOUS A.F."
    box + blue Zoom text. That's 5 accent hues fighting.
    - _Devil's advocate:_ The red dashed "AUTONOMOUS A.F." CTA is punchy but reads as
      informal for RSS — consider toning to the amber/navy system or removing.
12. **Left→center→right reading flow:** Problem → Method/Validation → Results/Impact.
    Confirm the eye lands on the hero figure + headline metric within 5 seconds.
    - _Devil's advocate:_ The "Open to Collaboration" + CTA currently occupy prime
      lower-left real estate that should carry the result. Move contact to a corner.
13. **Broken asset:** `CPS_DEPT_LOGO.png` is referenced (line 173) but **missing**
    from `Poster/` — it renders as a broken image. Supply the file or remove the tag.
    - _Devil's advocate:_ Easy to miss because the base64 IISc logo next to it renders
      fine. Print-preview will show the gap.
14. **ICRA logo image still embedded** in the header right (`.icra-logo`, base64). It
    is an *ICRA*-branded graphic on an RSS poster.
    - _Devil's advocate:_ Text says RSS, logo says ICRA — inconsistent. Needs the RSS
      2026 logo asset (I can't fabricate one). Flagged for you to provide.

### D. Logistics / assets you still owe
15. **New author QR codes** (you said you'll provide) — drop-in for the three contact
    cards; current ones are base64 placeholders.
16. **RSS 2026 logo** (header right) — replace the ICRA logo.
17. **Confirm the GitHub QR** (`github.com/Badri1401/MineXplore`) — repo is now
    `Tunnel_RSS` per README badges. The header QR + caption may point to a dead/renamed
    repo.
    - _Devil's advocate:_ This is the one thing every visitor scans. A wrong URL is the
      most damaging small bug on the poster.
18. **Author name consistency:** header lists "Abhishek S*, Badrikanath Praharaj*,
    Sreeram MV*"; the "About the Authors" and contact cards order them differently.
    Pick one canonical order.

---

## Suggested order of execution (once you pick A)
1. Confirm rename + repo URL/QR (blocks 1, 17).
2. Swap the mine narrative → tunnel narrative (2–6).
3. Swap figures to `mujoco/validation/plots/*` (7–9).
4. Design pass: accent discipline, body-size floor, flow, broken assets (10–14).
5. Drop in the assets you provide: author QRs, RSS logo (15–16).
