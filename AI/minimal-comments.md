---
name: minimal-comments
description: Use whenever writing or editing code in this repository. Keep comments as minimal as possible; drop comments that restate the code, narrate obvious steps, or repeat what a README or signature already says.
---

# Keep comments minimal

Code should explain itself through names and structure. Add a comment only when a reader could not tell *why* from the code alone.

## Write a comment only for

- A non-obvious invariant, constraint, or ordering requirement that breaks if changed.
- A hardware, compiler, driver, or library quirk or workaround.
- A `SAFETY:` justification for `unsafe` code.
- Required directives, lint/formatter pragmas, and third-party copyright headers.
- A short formula or bit-layout note when the math isn't obvious from the expression.

## Skip

- Comments that restate a function, struct, field, parameter, or variable name.
- Comments that narrate what the next line or block does.
- Banner/section divider comments and trailing comments on obvious statements.
- File-level `//!` or module docstrings that restate the folder's `README.md` or walk through every line of the file (see `readmes`).
- Verbose prose where one short phrase or no comment says enough.
- Trait-method docstrings on impls that restate the trait or return value (e.g. `/// Pass name.` above `fn name(&self) -> &'static str`).

## Style

- Prefer one short line over a paragraph.
- Keep comments attached to the statement they explain (see `spacing`); when removing a comment, clean up any orphaned blank line so formatting stays consistent.
- Don't leave commented-out code, TODOs, or change history behind.
