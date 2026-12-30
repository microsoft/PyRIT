# 13. Documentation Site

This page is for maintainers. It explains how the [documentation site](https://microsoft.github.io/PyRIT/) gets its versions, how it is built and published, and how to recover a failed deployment.

## Add a release

`.github/docs-versions.yml` lists the versions on the site. After a release, edit it on `main`:

- Add an entry directly below `latest`. The version picker shows the versions in this order. Copy `template` from the `latest` entry.
- Set `default` and `stable` to the new version, so the site root and `/stable/` lead to it.
- For a patch release, replace the entry of the version it patches.

For example, for `1.3.0`:

```yaml
default: "1.3.0"
stable: "1.3.0"

versions:
  - slug: latest
    # ...
  - slug: "1.3.0"
    name: "1.3.0"
    ref: releases/v1.3.0
    template: https://github.com/myst-templates/book-theme/archive/<commit>.zip
```

Once the PR merges, the site is rebuilt and every page of every version offers the new one.

## How the site is built and published

The `build-book` workflow validates ordinary PRs with a single `Build latest` job.
It checks out the PR's immutable tested merge commit, not `main` or the PR's moving
head branch. This also applies to PRs targeting release branches; `latest` is only
the validation artifact's slug and does not change what will be published.

PRs changing the version configuration, docs workflow, matrix/composition/manifest
helpers, or version-picker code also build every configured release and run the
read-only `Compose site` job. That checks the complete tree, default/stable redirects,
page manifests, and picker before publication. Ordinary content, API, or dependency
changes do not rebuild historical releases. Markdown-only documentation changes
trigger both PR validation and publication after merging.

Only a push to `main` or a manual run from `main` can deploy. Both publish the full
configured version list, with `latest` pinned to that run's commit. Release pushes
and manual runs from other refs remain validation-only. A listed release validates
its own version at the triggering commit. An unlisted release or manual ref validates
that commit under `latest`, while retaining all configured historical releases.
Production runs share a non-cancelling queue for the **whole pipeline**, so a slower earlier build cannot
overtake a later deployment. PRs have separate per-PR queues that cancel superseded
runs and never cancel a publication.

Rendered-site caches require an exact match on the tested workflow's hash, version
slug, and checked-out commit SHA. There are no partial-key fallbacks to a build of
`main`. Each release still uses its own build scripts and `uv.lock` with
`uv sync --frozen`; changing the pipeline invalidates old rendered-site caches.

## Recover a failed Pages deployment

The pinned `actions/deploy-pages` action has a hard ten-minute timeout. Raising its
`timeout` input or the job timeout cannot extend this limit. A timeout while Pages
reports `syncing_files` occurs after the book build, inside the deployment service;
it does not by itself identify why the service stalled.
The action requests cancellation on timeout, but that response alone does not
confirm that the deployment has stopped.

After `Deploy` completes, `Diagnose Pages deployment` reads its retained action log
and records the actual Pages deployment ID, source SHA, run/attempt, and status in
its summary. The ID is the value after `ID:` in the action's
`Created deployment for ..., ID: ...` log line; it is not necessarily the source
SHA. Inspect that log and the read-only status endpoint before recovery, replacing
`DEPLOYMENT_ID` with the logged ID:

```bash
gh api repos/microsoft/PyRIT/pages/deployments/DEPLOYMENT_ID
```

Only retry after a confirmed terminal failure or cancellation, and resolve any
artifact/content error first. An empty, unknown, missing, or active status is **not**
permission to retry. The status endpoint can return an empty status even for a
nonexistent deployment ID, so it cannot establish that no deployment exists.
If the status remains ambiguous after cancellation, retain the
run URL, SHA, deployment ID and logs for GitHub Support; do not loop deployment
attempts. A successful status needs no retry.

For the newest production `build-book` run, use **Re-run failed jobs**, not
**Re-run all jobs** or a new manual build, when only `Deploy` failed. GitHub reuses
the successful build/composition jobs and their `github-pages` artifact, which is
retained for seven days. The retry stays in the same whole-pipeline `pages` queue.
The preflight rejects an older production run even if a newer run used the same
main SHA, and rejects retries without a confirmed terminal failure/cancellation.
API failures also stop publication. There are no automatic retries or cross-run
artifact downloads.

If the artifact expired, a new manual run on `main` can rebuild after the previous
deployment is confirmed terminal and the service problem is resolved. A new run
at a SHA with an earlier production run also checks its Pages status, so manual
dispatch cannot bypass an active or ambiguous same-SHA deployment. Recovery uses
the latest deployment attempt's logged ID, not a guessed SHA-based ID. Missing,
expired, ambiguous, or mismatched logs also stop recovery. If the earlier
run never reached Pages and the API cannot confirm a terminal state, publication
requires a new main commit or a verified resolution from GitHub Support, not
repeated dispatches. Do not recover a superseded run. Runs created
before these guards landed keep their original workflow on rerun: do not rerun
those old production jobs as a way to acquire the new safety checks.
