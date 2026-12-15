# Fixtures for tests/test_vale.py

Each line that ends in `[expect: Rule, ...]` must get exactly those Synaptext rules from Vale, and every other line none.
The repository's `.vale.ini` exempts this folder, so the test lints a copy.
`wording-rules.CLAUDE.md` falls under the `[*CLAUDE.md]` section of `.vale.ini`: its two wording-rule bullets skip
`Terms` and `TermsZh`, the rest of it does not, and `Process` and `ClaudeRefs` do not apply to it.
