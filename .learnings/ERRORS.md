# Errors Log

## [ERR-20260410-001] powershell_property_expansion

**Logged**: 2026-04-10T12:10:00+08:00
**Priority**: medium
**Status**: pending
**Area**: infra

### Summary
PowerShell inline commands failed due to malformed property access and quote escaping.

### Error
```
CommandNotFoundException / ParserError with expressions like .Name or .Id in Where-Object/ForEach-Object blocks.
```

### Context
- Command/operation attempted: process filtering and termination using inline PowerShell snippets.
- Input/parameters: mixed quoting and missing `$_` object references.

### Suggested Fix
Prefer robust commands (`Get-Process -Name python`) or use Python for process inspection to avoid brittle inline PowerShell parsing.

### Metadata
- Reproducible: yes
- Related Files: logs/train_state.json

---

## [ERR-20260410-002] dataloader_memoryerror_25d

**Logged**: 2026-04-10T12:10:00+08:00
**Priority**: high
**Status**: pending
**Area**: backend

### Summary
2.5D training encountered DataLoader MemoryError when worker/case cache pressure was too high.

### Error
```
MemoryError: Caught MemoryError in DataLoader worker process ... bytearray(n_bytes)
```

### Context
- Command/operation attempted: 2.5D training with high auto-tuned workers/cache.
- Inputs: large volumes with nibabel full-load under multiprocessing.

### Suggested Fix
Use memory-safe config baseline (`num_workers=2`, `cache_cases=6`, capped eval slices) and avoid high worker counts on Windows unless profiling proves stability.

### Metadata
- Reproducible: yes
- Related Files: scripts/train_2d_slice_baseline.py, logs/2d_practical/fold_0/run_stderr.log

---
