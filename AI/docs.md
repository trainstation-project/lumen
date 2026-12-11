---
name: docs
description: Use whenever writing or editing code or READMEs in this repository. Write the fewest docs and comments that carry information the code doesn't.
---

# Minimal docs and comments

Code should explain itself through names and types. Write a doc or comment only when it tells a reader
something they can't get from the code.

## Rules

1. **No doc that restates the signature.** Skip docs on items whose name and types say it all. Never write
   "Returns the X" on `x()`.
2. **Document contracts.** Write a doc when a caller must know something the types don't show: a
   precondition, a unit, a layout, an error case, or what `None` means. One line is enough.
3. **Comment the why, never the what.** Add a short comment only above code whose reason isn't obvious: a
   trick, an invariant, an ordering that matters. Don't narrate lines.
4. **Keep required sections.** An `unsafe fn` keeps the `# Safety` section clippy's `missing_safety_doc`
   needs.
5. **READMEs stay short.** A folder README says what the folder is for and the invariants a contributor
   must keep. Don't repeat what the docs or the code already say.
6. **No history.** Measurements, alternatives tried and TODOs go in the commit message or PR, not the code.

## Checklist before finishing

- [ ] Every doc and comment in the diff says something the code doesn't.
- [ ] Each `unsafe fn` has its `# Safety` section.
