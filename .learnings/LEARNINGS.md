# Learnings Log

## [LRN-20260410-001] correction

**Logged**: 2026-04-10T12:10:00+08:00
**Priority**: high
**Status**: pending
**Area**: backend

### Summary
User corrected scope: stop fold1 work and focus on 2.5D model progression/evaluation.

### Details
Execution temporarily continued fold1 runner despite explicit user request to stop fold1 and prioritize 2.5D performance quality. This created misalignment with user priority and wasted resources.

### Suggested Action
When user gives a hard scope boundary (for example "stop fold1"), immediately enforce process stop and keep all subsequent operations inside requested scope unless user re-enables.

### Metadata
- Source: user_feedback
- Related Files: scripts/train_nnunet_full.py, logs/train_state.json
- Tags: scope-control, prioritization, execution-discipline

---

## [LRN-20260410-002] best_practice

**Logged**: 2026-04-10T12:10:00+08:00
**Priority**: high
**Status**: pending
**Area**: tests

### Summary
2.5D target generation should use 2.5D-consistent supervision instead of single-slice labels.

### Details
Using single-slice target with 2.5D input can underutilize context and destabilize ET/HD95. The script was updated to generate supervision from neighbor slices (`build_25d_regions`), improving training signal consistency.

### Suggested Action
Keep 2.5D supervision aligned with context window and track ET empty-rate and HD95 stability to validate that boundary behavior is actually improved.

### Metadata
- Source: conversation
- Related Files: scripts/train_2d_slice_baseline.py
- Tags: 2.5d, supervision, hd95-stability

---
