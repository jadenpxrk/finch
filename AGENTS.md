# Working on Finch

The benchmark harness that produced the numbers in `README.md` is outside this repository.

## Rules

- Extend an existing function and its request struct instead of adding a variant function.
- Keep each function at one level of abstraction. Inline a helper with one caller and no domain name.
- Write comments that explain why, in one line. Do not restate the code.

## Changes

- Include a regression test that fails before a bug fix and passes after it.
- For any behavior change in `finch-memory`, include a PR note showing packed context before and after.
