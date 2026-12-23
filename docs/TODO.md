# TODO

Follow-ups recorded from code review. Each entry says whether it has been verified.

## check-exposure-before-the-next-install

Status: open until the check is done.

The duplicate-code cleanup in `faceauth-cli` moved the step that adjusts the camera's exposure into `AutoExposure::track` in `faceauth-camera/src/calib.rs`, and the face box's metering window into `metering_window` beside it. Face authentication uses both: `IrCapture::next` steps the exposure and `IrCapture::meter_on` sets the window. A replay of scripted frames gave the same settings before and after, and unit tests cover both functions, but no test covers what those two pass to them, because that needs a real camera.

Before a build with this change becomes the one a live login relies on, check the exposure with the real camera in a dark room and in a bright one: the picture settles neither black nor washed out, and an enrolled face unlocks in both, with password login still working if it doesn't. The owner picks the time.

## keep-review-token-out-of-git-config

Status: unverified.

The pinned `anthropics/claude-code-action` (`bbf0250`, `v1.0.298`) writes the review job's read-only GitHub token into the base checkout's `.git/config` as the `origin` remote URL (`src/github/operations/git-config.ts`, `replaceCheckoutCredentials`). `.github/workflows/claude-review.yml` denies `Read`, `Grep`, and `Glob` on `./.git` and `./.git/**`, but a recursive `Grep` rooted at `.` (which `--allowedTools` approves) with a glob selecting `.git/config` names no protected path directly, so path-based deny rules alone cannot prove that recursive search results exclude protected descendants. Only `Grep` in content mode could return token text; `Glob` returns file names, not content. Whether Claude Code's `Grep` searches hidden folders when a glob asks for one, and whether it filters matched files against deny rules, is not verified. The output screen is the backstop: inside the URL the token keeps its `ghs_` prefix, so the screen withholds a review that quotes it whole, though not one that encodes it.

Recorded here on 2026-12-02 per owner ruling deferring this residual case until a live run on `main` can prove the fix: keep the token out of the working tree for the review session (for example, by removing the checkout's `.git` before the action step once live hosted reviews are running again, and confirming the review still completes and posts).

## check-the-camera-before-the-next-install

Status: open until the check is done.

Recent cleanup changed code that only a camera exercises, and no automated test covers these call sites:

- `faceauth-camera`: the name prefix `probe()` passes to `sys::dev_nodes`. The V4L2 calls themselves (`buffer_descriptor` in `v4l2.rs`) are covered by `tests/streaming.rs`, which needs a virtual or real camera and is ignored by default.
- `faceauth-daemon`: the two callers in `enrol/walk.rs` and the two in `presence/observe.rs` that build the "enrolled" and "could not check it" results.

Before a build with these changes becomes the one a live login relies on, check it against the real camera, in a dark room and a bright one: `faceauth cam probe` lists the video nodes, `faceauth doctor` finds the camera, a capture returns frames, and an enrolled face still unlocks, with password login still working if it doesn't. The owner picks the time.
