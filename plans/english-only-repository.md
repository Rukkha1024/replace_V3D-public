# English-Only Repository Migration

## Goal

Use English for every tracked source file, including documentation, comments, messages, workbook field names, report labels, and default filenames.

## Scope

- Define the public workbook schema in `docs/workbook-schema.md`.
- Replace non-English workbook keys with canonical English keys.
- Convert Python and VBA comments, messages, and generated report labels to English.
- Reject Hangul characters in tracked text files during the public-release check.
- Add regression tests for workbook metadata and dominance handling.

Git history and private input workbooks are outside this migration. Existing private workbooks must adopt the public English schema before running the updated pipeline.

## Verification

1. Run `pytest tests`.
2. Run `python scripts/check_public_release.py`.
3. Confirm that a repository-wide Hangul scan returns no matches.
4. Review the final diff for unintended schema or numerical changes.
