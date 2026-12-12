# TODO

Follow-ups recorded from code review. Each entry says whether it has been verified.

## keep-review-token-out-of-git-config

Status: unverified.

The revision of `anthropics/claude-code-action` reviewed on 2026-12-02 (`acfe799`, `v1.0.286`) writes the review job's read-only GitHub token into the base checkout's `.git/config` as the `origin` remote URL (`src/github/operations/git-config.ts`, `replaceCheckoutCredentials`). `.github/workflows/claude-review.yml` denies `Read`, `Grep`, and `Glob` on `./.git` and `./.git/**`, but a recursive `Grep` rooted at `.` (which `--allowedTools` approves) with a glob selecting `.git/config` names no protected path directly, so path-based deny rules alone cannot prove that recursive search results exclude protected descendants. Only `Grep` in content mode could return token text; `Glob` returns file names, not content. Whether Claude Code's `Grep` searches hidden folders when a glob asks for one, and whether it filters matched files against deny rules, is not verified. The output screen is the backstop: inside the URL the token keeps its `ghs_` prefix, so the screen withholds a review that quotes it whole, though not one that encodes it.

Recorded here on 2026-12-02 per owner ruling deferring this residual case until a live run on `main` can prove the fix: keep the token out of the working tree for the review session (for example, by removing the checkout's `.git` before the action step once live hosted reviews are running again, and confirming the review still completes and posts).
