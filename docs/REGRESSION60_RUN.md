# Run inventory

The archived checkpoints record provider, model, software version, timestamps,
prompt hashes where available, generated artifacts, and saved grades. The paper
in `paper/main.tex` describes the prompts, sampling, and tool settings. The
experiment code is included for inspection.

| Run | Location under `results/raw` |
| --- | --- |
| Original study checkpoints | `lcb_hard_full`, `lcb_medium_100` |
| LiveCodeBench baseline reviews and Gemini solo drafts | `regression60_reviews`, `regression60_gemini_solo` |
| BigCodeBench baseline drafts and reviews | `regression60_bcb_drafts`, `regression60_bcb_reviews` |
| Prompt repeats and earlier minimal-edit runs | `regression60_gpt_rep2`, `regression60_*minedit` |
| Matched Claude Code 2.1.330 runs (both arms back to back per draft) | `regression60_lcb_claude_matched` (LCB prompts), `regression60_bcb_minedit_claude_matched_330` (BCB prompts), `regression60_bcb_restyle_claude_matched_330` and `regression60_lcb_restyle_claude_matched_330` (original vs restyled drafts) |
| Authorship-label runs | `label_pilot*` |
| Author recognition | `style_recognition` |
| Restyled drafts and Claude reviews | `regression60_restyled_drafts`, `regression60_restyled_bcb_claude` |

The LiveCodeBench baseline includes 180 drafts and 540 reviews. BigCodeBench
includes 238 usable drafts and 714 baseline reviews. All three reviewers saw
each usable draft. Each matched Claude study has a `plan.json` (seed, pinned
binary hash, flags, draft hashes, arm order per draft), and its two arms contain
180 (LiveCodeBench) or 238 (BigCodeBench) graded reviews each. Both arms used
the same CLI version, tool settings and grader. The earlier Claude minimal-edit
and restyling runs are separate, unmatched runs.

The raw checkpoints and processed outputs use repository-relative paths for
drafts and prompts. Machine-specific home prefixes in copied metadata were
redacted for this package. The package retains the existing license notice
for upstream code.

See `README.md` for commands for analyzing the saved runs.
