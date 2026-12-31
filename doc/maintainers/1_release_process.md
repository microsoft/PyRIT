# 1. Releasing PyRIT

This is the complete checklist for a release. Every step is here, even when another page has the details. Work through it from top to bottom. Some steps use Microsoft-internal systems, and [aka.ms/internal-release](https://aka.ms/internal-release) explains how to do those.

## Choose the version

PyRIT follows [semantic versioning](https://semver.org/). `main` always carries the next planned version with a `.dev0` suffix, for example `1.4.0.dev0` once `1.3.0` is out.

| Release | Example | When |
|---|---|---|
| Minor | `1.3.0` to `1.4.0` | The normal release. It may remove functionality whose announced removal version has arrived. |
| Patch | `1.3.0` to `1.3.1` | One urgent fix without the other changes on `main`. See [Patch releases](#patch-releases). |
| Major | `1.4.0` to `2.0.0` | Planned, wide-reaching breaking changes. |

In the steps below, `X.Y.Z` is the version you release, and `PREVIOUS` is the last release.

## 1. Get ready

- [ ] **Work item.** Create one for the release, or use the existing one. Link the draft release notes, the test runs, and the publishing run from it.
- [ ] **Version.** Agree on it with the other maintainers, unless it is the next minor version.
- [ ] **Pending changes.** Ask the other maintainers what has to land first.
- [ ] **Tests on `main`.** Check that the latest integration, end-to-end, and partner integration runs are passing. Fix regressions before you go on, together with the partner team if one of their tests is affected.
- [ ] **Removals.** Remove what was announced for removal in `X.Y.Z`, in its own PR, and merge it before you go on. If there is nothing to remove, record that in the work item. This lists it, along with a few unrelated matches:
  ```bash
  git grep -nF 'X.Y.Z' -- ':!*.ipynb' ':!uv.lock' ':!frontend/package-lock.json'
  ```
- [ ] **Scorer metrics.** Check that the metrics are current:
  ```bash
  python -m build_scripts.evaluate_scorers
  ```
  This reuses the saved metrics of scorers that haven't changed and measures the others, which can take hours. Check the coverage it reports, as [Scorer Metrics](../code/scoring/4_scorer_metrics.ipynb) explains, and merge any new results.

## 2. Cut the release branch

- [ ] **Create the branch** from a clean checkout. `set_version` changes every file that stores PyRIT's version, and the push starts the tests in the next step.
  ```bash
  git fetch origin
  git switch --create releases/vX.Y.Z origin/main
  python -m build_scripts.set_version X.Y.Z
  git commit --all --message "Release vX.Y.Z"
  git push origin releases/vX.Y.Z
  ```
- [ ] **Look at the branch on GitHub.** Check that it has the changes you expect and that the links in `README.md` work, because PyPI shows that file.

## 3. Test the release branch

Check all of these before you tag the release:

- [ ] **GitHub checks.** Check that they pass on the branch's last commit. They include a check that nothing is left past its announced removal version.
- [ ] **Integration, end-to-end, and partner integration pipelines.** A push to a release branch starts all three. Check that each is passing on the branch's last commit, and link the runs in the work item for the review in step 4. They are heavy, so push several fixes together.
- [ ] **The notebooks that the integration tests skip.** Run them by hand, as described below. This lists them, most with the reason:
  ```bash
  git grep '\.ipynb",' -- 'tests/integration/*notebooks*.py'
  ```
- [ ] **PyRIT-internal's notebooks.** Run them against the release branch. Tell the ops team if the release changes what one of them does or is for.
- [ ] **CoPyRIT in production.** Add the release's configuration to PyRIT-internal, agree on a time with the on-call engineer, deploy the release branch, and check that it works. Do this soon after you cut the branch: once `main` has migrated the production database further, the deployment stops.

### Run the notebooks

Run the notebooks against an installed package and outside the repository. Clear `PYTHONPATH` first if it is set, as it is in the dev container. Otherwise Python can pick up files from your checkout and hide that the package lacks them. Building the package needs Node.js 22.18 or later. If it hangs, your network probably blocks the public npm registry, so set `npm_config_registry` to a mirror.

```bash
mkdir ../pyrit-X.Y.Z
cp -r doc ../pyrit-X.Y.Z
cd ../pyrit-X.Y.Z
uv venv --python 3.11
uv pip install "pyrit[all] @ git+https://github.com/microsoft/PyRIT@releases/vX.Y.Z"
```

[Jupyter setup](../getting_started/troubleshooting/jupyter_setup.md) explains how to select this environment in a notebook. Sign in with `az login`, because our Azure resources don't accept API keys, and check that your `.env` files in `~/.pyrit` have the secrets the notebooks need. PyRIT loads them only when `~/.pyrit/.pyrit_conf` exists.

If a notebook fails, look for an existing bug, and file one if there is none. Fix it before the release if the fix is small.

### Fix a problem on the branch

Fix it on `main` first. Then go back to the repository, bring the fix to the release branch, and wait for the tests again:

```bash
git fetch origin
git switch releases/vX.Y.Z
git cherry-pick -x <commit>
git push origin releases/vX.Y.Z
```

If the fix could affect the notebooks, install the package again in a new environment and rerun them. If it could affect CoPyRIT, deploy the branch again.

## 4. Write and review the release notes

Start this while the tests run, so you can still fix what you find on the branch.

- [ ] **Create a draft release** on GitHub, with the full list of changes since the previous release:
  ```bash
  gh release create vX.Y.Z --draft --title vX.Y.Z --target releases/vX.Y.Z \
    --generate-notes --notes-start-tag vPREVIOUS
  ```
- [ ] **Check the generated list.** It has to start where the previous release ended, and its new contributors have to be right. Rename its heading to `## Full list of changes`.
- [ ] **Summarize what matters to users** above the list, under `## What's changed`. Routine maintenance can stay in the full list only.
  - The important features and bug fixes.
  - **Security:** security fixes and known high-priority security issues, with the affected versions and what users should do. If there are none, write `No known high-priority security issues.`
  - **Compatibility:** breaking changes, including removals, and how to migrate. If there are none, write `No known breaking changes or backward-compatibility issues.`
- [ ] **Review it yourself.** Read the draft together with the public documentation and the CoPyRIT screens that changed since the previous release. Check that they are accurate, clear, and usable, and that they disclose what users need to know about security and compatibility. In the work item, record `Initial review completed by @owner on YYYY-MM-DD: no findings`, or link what resolved your findings.
- [ ] **Get a second maintainer's approval.** They do the same review, check that the notes match what the release contains, and look at the test runs. In the work item, they record `Approved by @reviewer on YYYY-MM-DD for development, security, content, and UX`, or what still has to change.

Never describe a vulnerability that isn't public yet in the notes or the work item. Follow the [security policy](../../SECURITY.md) instead.

## 5. Publish to PyPI

[aka.ms/internal-release](https://aka.ms/internal-release) explains how to run the release pipeline.

- [ ] **Tag the commit** that you tested, the last one on the release branch:
  ```bash
  git fetch origin
  git tag --annotate vX.Y.Z --message "vX.Y.Z" origin/releases/vX.Y.Z
  git push origin vX.Y.Z
  ```
- [ ] **Build the package** by running the release pipeline for the tag, without publishing.
- [ ] **Test the built package.** Install the wheel from that run in a new environment, outside the repository. Check that it reports version `X.Y.Z`, and that CoPyRIT opens and can send a prompt.
- [ ] **Check the work item.** Don't publish until all of this is true:
  - Your review is recorded, and the draft release notes are linked.
  - High-priority security bugs and review findings are resolved.
  - The second maintainer's approval is recorded.
  - The release notes cover security and compatibility.
- [ ] **Publish** by running the pipeline for the tag again, this time with publishing turned on.
- [ ] **Check PyPI.** The [project page](https://pypi.org/project/pyrit/#files) lists a wheel and a source archive for `X.Y.Z`.

A version on PyPI is permanent. If you find a problem before the pipeline publishes, stop the run, fix the branch, and test it again. Update the release notes, and ask the second maintainer to approve again. Then move the tag:

```bash
git fetch origin
git tag --force --annotate vX.Y.Z --message "vX.Y.Z" origin/releases/vX.Y.Z
git push --force origin vX.Y.Z
```

Once a version is on PyPI, leave its tag alone and ship a [patch release](#patch-releases) instead.

## 6. Finish

- [ ] **Test the Docker image** that installs the published package. It doesn't run on its own until [#3007](https://github.com/microsoft/PyRIT/issues/3007) is done.
  ```bash
  gh workflow run docker_build.yml --ref releases/vX.Y.Z --field pypiVersion=X.Y.Z
  ```
- [ ] **Publish the GitHub release.** Its tag has to exist, or GitHub creates one.
  ```bash
  gh release edit vX.Y.Z --draft=false --latest
  ```
- [ ] **Update `main`** in one PR from your fork:
  - [ ] **Version.** Set the next development version, for example `python -m build_scripts.set_version 1.4.0.dev0`.
  - [ ] **Documentation site.** In `.github/docs-versions.yml`, add the release below `latest`, and set `default` and `stable` to it. [Add a release](2_documentation_site.md#add-a-release) has an example.
  - [ ] **Mentions of the previous release.** Find them with `git grep -nF 'PREVIOUS'`, and update the ones that should name the latest release.
- [ ] **Check the documentation site** after that PR merges. [The site](https://microsoft.github.io/PyRIT/) opens the new version, and the version picker lists it. If its deployment failed, see [Recover a failed Pages deployment](2_documentation_site.md#recover-a-failed-pages-deployment).
- [ ] **Update PyRIT-internal** to the new release.
- [ ] **Start on the next removals.** Remove what is announced for the next version soon, so it doesn't wait until that release.

## Patch releases

A patch release ships an urgent fix, such as a security fix, without the other changes on `main`. Follow the same checklist, except:

- **Get ready:** merge the fix to `main` first. Skip the removals and the scorer metrics.
- **Cut the branch** from the previous release's tag, and add only the fix:

  ```bash
  git fetch origin --tags
  git switch --create releases/vX.Y.Z vPREVIOUS
  git cherry-pick -x <commit>
  python -m build_scripts.set_version X.Y.Z
  git commit --all --message "Release vX.Y.Z"
  git push origin releases/vX.Y.Z
  ```

  If the fix changes the database schema, read [Memory Models](../contributing/5_memory_models.md) first.
- **CoPyRIT in production:** deploy `main` instead of the release branch, so production gets the fix without going back to older code.
- **Release notes:** say why the patch exists, so users can tell whether they need it.
- **Update `main`:** it keeps its version. On the documentation site, replace the release you patched.

A tag older than `build_scripts/set_version.py` doesn't have that script or the automatic test runs. On its branch, change the version by hand in the files the script lists, make the links in `README.md` absolute because PyPI doesn't resolve relative ones, and start the three test pipelines yourself.
