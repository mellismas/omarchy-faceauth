# TODO

Follow-ups recorded from code review. Each entry says whether it has been verified.

## pull-request-target-default-policy

Status: unverified.

GitHub enforces a default policy for `pull_request_target` on affected public repositories from 2026-12-02, unless a repository event policy applies ([GitHub docs](https://docs.github.com/en/actions/reference/security/securely-using-pull_request_target#default-policy-for-pull_request_target)). Claude Review starts from `pull_request_target`, so automatic reviews could stop running here.

On 2026-11-30 the owner added an Actions event policy that covers only `.github/workflows/claude-review.yml` and allows its own three triggers: `pull_request_target`, `workflow_run`, and `workflow_dispatch`.

To close this entry, check the first Claude Review after 2026-12-02 that GitHub starts from a `pull_request_target` event for a pull request into `main` that `resolve` accepts (not a draft, a same-repository head, and not opened by Dependabot). A `workflow_run` or `workflow_dispatch` run doesn't count: the default policy is about `pull_request_target`, so only that event can show it is allowed. If that run started, the policy works and this entry can go. If GitHub skipped or blocked it, record the run and what GitHub reported.

## keep-review-token-out-of-git-config

Status: unverified.

The pinned `anthropics/claude-code-action` (`acfe799`, `v1.0.286`) writes the review job's read-only GitHub token into the base checkout's `.git/config` as the `origin` remote URL (`src/github/operations/git-config.ts`, `replaceCheckoutCredentials`). `.github/workflows/claude-review.yml` denies `Read`, `Grep`, and `Glob` on `./.git` and `./.git/**`, but a recursive `Grep` rooted at `.` (which `--allowedTools` approves) with a glob selecting `.git/config` names no protected path directly, so path-based deny rules alone cannot prove that recursive search results exclude protected descendants. Only `Grep` in content mode could return token text; `Glob` returns file names, not content. Whether Claude Code's `Grep` searches hidden folders when a glob asks for one, and whether it filters matched files against deny rules, is not verified. The output screen is the backstop: inside the URL the token keeps its `ghs_` prefix, so the screen withholds a review that quotes it whole, though not one that encodes it.

Recorded here on 2026-12-02 per owner ruling deferring this residual case until a live run on `main` can prove the fix: keep the token out of the working tree for the review session (for example, by removing the checkout's `.git` before the action step once live hosted reviews are running again, and confirming the review still completes and posts).
