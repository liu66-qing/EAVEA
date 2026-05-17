# TAVEA Experiment Status

**Project:** Topology-Aligned Volumetric Energy Adaptation
**Target venue:** MICCAI 2026
**Deadline:** 8 days from 2026-05-17

---

## Timeline

| Day | Phase | Tasks | Status |
|-----|-------|-------|--------|
| 1-2 | Phase 1 | Source model training (3 seeds, 2×4090) | PENDING |
| 3 | Phase 2 | Energy models (PTTEA + GATE) | PENDING |
| 4 | Phase 3a | TTA dev sweep (30 AMOS cases, 6 configs) | PENDING |
| 5-6 | Phase 3b | Final test (100 AMOS cases, all methods) | PENDING |
| 7 | Phase 3c | Replication seeds + ablations | PENDING |
| 8 | Buffer | Reruns / result compilation | PENDING |

---

## Success Gates

### Gate 1: Source Model (Phase 1)
- [ ] All 3 seeds: mean Dice ≥ 0.70 on BTCV source val
- [ ] Training stable (no NaN, no divergence)

### Gate 2: Energy Models (Phase 2)
- [ ] PTTEA energy separates clean/perturbed (AUC > 0.85)
- [ ] GATE energy-topology correlation > PTTEA correlation

### Gate 3: TTA Results (Phase 3)
- [ ] TAVEA > PTTEA on AMOS test (p < 0.0125, Bonferroni)
- [ ] TAVEA ≥ best non-oracle baseline (or within 0.5 Dice points)
- [ ] TAVEA failure rate ≤ PTTEA failure rate
- [ ] TAVEA B0 deviation < PTTEA B0 deviation on solid organs

---

## Key Decisions Log

| Date | Decision | Reason |
|------|----------|--------|
| 2026-05-17 | Approved plan v4 after 4 rounds of Codex review | Protocol-level approval |
| 2026-05-17 | Reduced compute: 960h → 250h | 8-day deadline, 2×4090 budget |
| 2026-05-17 | 12 overlapping organs (BTCV↔AMOS) | Portal/splenic vein excluded |
| 2026-05-17 | B0 claim on 5 solid organs only | Anatomical validity |
| 2026-05-17 | Unsupervised HP selection (min energy) | No target label leakage |

---

## Current Blockers

- [ ] AMOS dataset not yet downloaded
- [ ] Source model script needs rewrite (12-class DiceCE + deep supervision)
- [ ] Server access: need 2×4090 instance with persistent storage
