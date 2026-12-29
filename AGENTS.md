# Working on Finch

The benchmark harness lives in `bench/` and `scripts/` (outside default Cargo members); downloaded datasets stay outside Git.

## Rules

- Extend an existing function and its request struct instead of adding a variant function.
- Keep each function at one level of abstraction. Inline a helper with one caller and no domain name.
- Write no code comments except license headers, tool directives, or bug URLs.

## Changes

- Include a regression test that fails before a bug fix and passes after it.
- For any behavior change in `finch-memory`, include a PR note showing packed context before and after.
