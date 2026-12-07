# Subterra RSS 2026 Poster — Devil's-Advocate Critique & Scored TODO

**Standard applied:** how a poster from a top student (CMU RI, Berkeley BAIR,
Stanford / Fei-Fei Li's group, John M. Dolan's autonomy group) would read at a
crowded RSS session — a reviewer walking by must get the *takeaway in 5 seconds*,
the *evidence in 30 seconds*, and find *nothing sloppy* on close inspection.

**Verdict:** current file `Subterra_RSS2026_v1.html` ≈ **772 / 1000**.
Target after this TODO: **955+ / 1000**. All findings below are evidence-backed
(browser measurement + code), not opinion.

---

## Scoring rubric (current → target)

| # | Category | Weight | Now | Target | Why the gap |
|---|---|---|---|---|---|
| 1 | Takeaway clarity (one-glance message) | 200 | 130 | 190 | No headline result banner; title states *what*, never the *punchline* (2.46 cm + RL-solves-it). |
| 2 | Honesty & correctness (claims, data, **refs**) | 150 | 108 | 148 | **Refs [4] RLlib & [5] OpenAI Gym are wrong** — code uses SB3 + Gymnasium. |
| 3 | Layout: fit, no cropping, balance | 200 | 120 | 195 | **Left column overflows 116 px → AUTONOMOUS box clipped + collides with footer.** Hero image ~355 mm tall = 50% of centre. |
| 4 | Figure quality & legibility @1.5 m | 150 | 120 | 143 | Fidelity story split across 3 different figures; some plot axis text tiny; mesh-occupancy figure is weak vs `cross_section_overlay`. |
| 5 | Typography & density | 100 | 74 | 95 | Metrics row runs together (`90.0%100%2.46cm0.72`); 15 pt sub-bullets borderline at distance. |
| 6 | Professional tone (no gimmicks) | 100 | 55 | 95 | **"AUTONOMOUS A.F." + S.U.S./L.M.A.O./R.I.P. joke acronyms** read as unserious at RSS. |
| 7 | Reproducibility & links | 50 | 42 | 50 | GitHub QR fixed ✓; author QRs still placeholders; dataset provenance honest ✓. |
| 8 | Accessibility (contrast, colour count) | 50 | 33 | 45 | 5 competing accent hues (amber/teal/coral/red/blue); red-dashed box fights the navy/amber system. |
| | **Total** | **1000** | **772** | **955** | |

---

## P0 — BLOCKERS (fix before it can be shown)

### P0-1  Wrong references  *(you flagged this)*
Code truth (`task/04_gnss_denied_rl/train.py`, `requirements.txt`): **PPO via
Stable-Baselines3 2.8**, **Gymnasium 1.2**, **PyTorch 2.12**. NOT RLlib, NOT OpenAI Gym.
- `[4] Liang et al., "RLlib," ICML 2018` → **Raffin et al., "Stable-Baselines3," JMLR 2021**.
- `[5] Brockman et al., "OpenAI Gym," 2016` → **Towers et al., "Gymnasium," Farama 2023**.
- `[3] PPO Schulman 2017` ✓ keep · `[2] MuJoCo Todorov 2012` ✓ keep · `[1]` dataset provenance ✓ keep.
- `[6] Gao & Awuah-Offei, Gazebo mine sim, CASE 2025` — keep only as the "existing hand-built sim" comparator; otherwise drop.

### P0-2  Bottom cropping / footer collision  *(you flagged this)*
Measured: left column `scrollHeight 2777 > clientHeight 2661` → **116 px clipped**;
the CTA box bottom (y=3078) overruns the footer top (y≈3051). `.sec{overflow:hidden}`
silently eats the overflow, so content is *lost*, not just tight.
- Fix by (a) replacing the oversized AUTONOMOUS box with a compact professional note,
  (b) compacting the author cards (P1-2), (c) trimming section paddings.
- **Acceptance test:** every `.sec` must satisfy `scrollHeight ≤ clientHeight` and no
  element bottom may exceed the footer top. Re-measure in-browser after each change.

### P0-3  Unprofessional "AUTONOMOUS A.F." section  *(you flagged this)*
The red-dashed box with **S.U.S. / L.M.A.O. / R.I.P.** joke acronyms and "bury the old
benchmarks" is off-register for RSS. Replace with a tight, serious line, e.g.
*"Open directions: uncertainty-aware SLAM under drift, multi-agent exploration, and
robust planning with imperfect perception — collaborators welcome."* Restyle to the
navy/amber system (kill the red dashes).

---

## P1 — MAJOR (needed to clear ~900)

### P1-1  Hero image too big  *(you flagged this)*
B2 hero renders **632 mm wide × 355 mm tall** — half the centre column, dwarfing the
actual results. Cap it (`object-fit:cover`, max-height ≈ 150–165 mm) and let the two
validation figures below grow. Eye-candy must not outrank evidence.

### P1-2  Author cards redesign  *(you specified the layout)*
Current: vertical photo→name→**email**→QR, in a lopsided 2+1 grid, 545 px tall each.
Wanted: **remove email entirely**; per card = **photo on top with the name directly
under it on the left, QR code on the right**. Stack the 3 cards as compact full-width
rows so the section shrinks (helps P0-2).

### P1-3  Add a one-line headline result banner
Top posters lead with the punchline. Add a slim band under the title:
*"We reconstruct a real 351 m rail tunnel in MuJoCo to **2.46 cm / 0.72 IoU**, and show
standard RL (PPO) solves GNSS-denied navigation in it — 5/5 seeds to 90% coverage."*

### P1-4  Fix the metrics row
`90.0% 100% 2.46 cm 0.72` render with no separation. Add gaps/dividers and units so the
four KPIs read as distinct tiles.

---

## P2 — POLISH (the last ~50 pts to 955+)

- **P2-1  Tame the palette.** Pick 2 accents (amber + teal) on navy; recolour stray
  coral/red/blue chips. Consistency reads as rigor.
- **P2-2  Fidelity figure choice.** Consider `cross_section_overlay.png` (all 60 bore
  rings coincide — instantly legible "sim = real") in place of the weaker top-down
  mesh-occupancy panel; keep `mismatch_slices` as the money figure.
- **P2-3  Timeline is filler.** Trim or fold into "Future work"; reclaim vertical space.
- **P2-4  Caption discipline.** Every figure gets one *so-what* caption, not just a title
  chip (e.g. under coverage curve: "GNSS-denied PPO matches the oracle's 90% ceiling").
- **P2-5  Author QRs** — replace the 3 placeholder QRs when you send them.
- **P2-6  Optional CPS dept logo** — re-add the file if you want that partner mark
  (the broken ref was removed).
- **P2-7  Contrast pass** — ensure all chip text ≥ 4.5:1; the amber-on-white "Target 90%"
  chip is borderline.

---

## Acceptance checklist (must ALL pass to claim 955+)
- [ ] No `.sec` overflows; nothing clipped; footer clear. *(browser-measured)*
- [ ] Refs cite SB3 + Gymnasium; no RLlib/OpenAI Gym.
- [ ] No joke acronyms; tone reads as a serious RSS submission.
- [ ] Hero ≤ ~165 mm tall; results figures visually competitive with it.
- [ ] Author cards: photo+name left, QR right, no email, compact.
- [ ] Headline result banner present.
- [ ] Metrics row legible with separators/units.
- [ ] ≤ 2 accent colours used consistently.
- [ ] Re-rendered PNG reviewed end-to-end at full A0.
