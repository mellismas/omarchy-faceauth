# TODO

Follow-ups recorded from code review. Each entry says whether it has been verified.

## pull-request-target-default-policy

Status: unverified.

GitHub enforces a default policy for `pull_request_target` on affected public repositories from 2026-12-02, unless a repository event policy applies ([GitHub docs](https://docs.github.com/en/actions/reference/security/securely-using-pull_request_target#default-policy-for-pull_request_target)). Claude Review starts from `pull_request_target`, so automatic reviews could stop running here.

On 2026-11-30 the owner added an Actions event policy that covers only `.github/workflows/claude-review.yml` and allows its own three triggers: `pull_request_target`, `workflow_run`, and `workflow_dispatch`.

To close this entry, check the first Claude Review after 2026-12-02 that GitHub starts from a `pull_request_target` event for a pull request into `main` that `resolve` accepts (not a draft, a same-repository head, and not opened by Dependabot). A `workflow_run` or `workflow_dispatch` run doesn't count: the default policy is about `pull_request_target`, so only that event can show it is allowed. If that run started, the policy works and this entry can go. If GitHub skipped or blocked it, record the run and what GitHub reported.
