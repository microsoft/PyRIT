# 10. Releasing PyRIT

This page is for maintainers. To reach them, file an issue or, for something private, use the email address in `pyproject.toml`.

A release takes six steps, in order. Steps 3 and 5, testing and publishing, use Microsoft-internal pipelines. [aka.ms/internal-release](https://aka.ms/internal-release) explains how to run those.

Keep one work item for the release, and link the draft release notes, the test runs, and the publishing run from it.

## Choose the version

PyRIT follows [semantic versioning](https://semver.org/). `main` always carries the next planned version with a `.dev0` suffix, for example `1.4.0.dev0` once `1.3.0` is out.

| Release | Example | When |
|---|---|---|
| Minor | `1.3.0` to `1.4.0` | The normal release. It may remove functionality whose announced removal version has arrived. |
| Patch | `1.3.0` to `1.3.1` | One urgent fix without the other changes on `main`. See [Patch releases](#patch-releases). |
| Major | `1.4.0` to `2.0.0` | Planned, wide-reaching breaking changes, agreed with the other maintainers first. |

In the steps below, `X.Y.Z` is the version you release.

## 1. Get ready

- **Pending changes.** Ask the other maintainers what has to land first.
- **Tests on `main`.** Look at the latest integration, end-to-end, and partner integration runs. Fix regressions before you go on, together with the partner team if one of their tests is affected.
- **Removals.** Remove what was announced for removal in `X.Y.Z`, in its own PR. This lists it:

  ```bash
  git grep -nF 'X.Y.Z' -- 'pyrit/*.py' .env_example
  ```

- **Scorer metrics.** Check that the metrics are current:

  ```bash
  python -m build_scripts.evaluate_scorers
  ```

  This reuses the saved metrics of scorers that haven't changed and measures the others, which can take hours. Check the coverage it reports, as [Scorer Metrics](../code/scoring/4_scorer_metrics.ipynb) explains, and merge any new results.

## 2. Cut the release branch

Start from a clean checkout:

```bash
git fetch origin
git switch --create releases/vX.Y.Z origin/main
python -m build_scripts.set_version X.Y.Z
git commit --all --message "Release vX.Y.Z"
git push origin releases/vX.Y.Z
```

`set_version` changes every file that stores PyRIT's version. The push starts the tests in the next step.

## 3. Test the release branch

Run all of these on the branch's last commit before you tag it:

- **GitHub checks.** They have to pass. They include a check that nothing is left past its announced removal version.
- **Integration and end-to-end pipelines.** A push to a release branch starts them. They don't have to pass. Link both runs in the work item and note what caused each failure, for the review in step 4. They are heavy, so push several fixes together.
- **Partner integration pipeline.** The same push starts it. It has to pass.
- **The notebooks that the integration tests skip.** Run them by hand. This lists them, most with the reason:

  ```bash
  git grep '\.ipynb",' -- 'tests/integration/*notebooks*.py'
  ```

Run the notebooks against an installed package and outside the repository. Otherwise Python can pick up files from your checkout and hide that the package lacks them. Building the package needs Node.js 22.18 or later.

```bash
mkdir ../pyrit-X.Y.Z
cp -r doc ../pyrit-X.Y.Z
cd ../pyrit-X.Y.Z
uv venv --python 3.11
uv pip install "pyrit[all] @ git+https://github.com/microsoft/PyRIT@releases/vX.Y.Z"
```

[Jupyter setup](../getting_started/troubleshooting/jupyter_setup.md) explains how to select this environment in a notebook.

If you find something to fix, fix it on `main` first. Then go back to the repository, bring the fix to the release branch, and wait for the tests again:

```bash
git fetch origin
git switch releases/vX.Y.Z
git cherry-pick -x <commit>
git push origin releases/vX.Y.Z
```

Install the package again in a new environment, and rerun the notebooks that the fix could affect.

## 4. Write and review the release notes

Create a draft release on GitHub, with the full list of changes since the previous release:

```bash
gh release create vX.Y.Z --draft --title vX.Y.Z --target releases/vX.Y.Z \
  --generate-notes --notes-start-tag vPREVIOUS
```

Rename the heading of the generated list to `## Full list of changes`. Above it, summarize what matters to users under `## What's changed`:

- The important features and bug fixes.
- **Security:** security fixes and known high-priority security issues, with the affected versions and what users should do. If there are none, write `No known high-priority security issues.`
- **Compatibility:** breaking changes and how to migrate. If there are none, write `No known breaking changes or backward-compatibility issues.`

Read the draft together with the public documentation and the CoPyRIT screens that changed since the previous release. Check that they are accurate, clear, and usable, and that they disclose what users need to know about security and compatibility. Fix what you find, and record in the work item that you reviewed them.

A second maintainer does the same review before publishing. They also look at the integration and end-to-end runs, and decide whether a failure should hold the release. They approve in the work item only when the notes match what the release contains and no high-priority security bug or review finding is open.

Never describe a vulnerability that isn't public yet in the notes or the work item. Follow the [security policy](../../SECURITY.md) instead.

## 5. Publish to PyPI

Tag the commit that you tested:

```bash
git tag --annotate vX.Y.Z --message "vX.Y.Z"
git push origin vX.Y.Z
```

Then run the internal release pipeline on that tag. It builds the package from the tag, checks it, and publishes it to PyPI. [aka.ms/internal-release](https://aka.ms/internal-release) has the steps.

A version on PyPI is permanent. If you find a problem before the pipeline publishes, stop the run, fix the branch, test it again, and move the tag. After that, leave the tag alone and ship a [patch release](#patch-releases).

## 6. Finish

1. **Publish the GitHub release.** Its tag has to exist, or GitHub creates one.

   ```bash
   gh release edit vX.Y.Z --draft=false --latest
   ```

2. **Test the Docker image** that installs the published package:

   ```bash
   gh workflow run docker_build.yml --ref releases/vX.Y.Z --field pypiVersion=X.Y.Z
   ```

3. **Update `main`** in one PR:
   - Set the next development version, for example `python -m build_scripts.set_version 1.4.0.dev0`.
   - Add the release to the [documentation site](13_documentation_site.md#add-a-release).

Start on the removals announced for that next version soon after, so they don't wait until its release week.

## Patch releases

A patch release ships an urgent fix, such as a security fix, without the other changes on `main`. Follow the same steps, except:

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

  If the fix changes the database schema, read [Memory Models](11_memory_models.md) first.
- **Release notes:** say why the patch exists, so users can tell whether they need it.
- **Finish:** `main` keeps its version. On the documentation site, replace the release you patched.

A tag older than `build_scripts/set_version.py` doesn't have that script or the automatic test runs. On its branch, change the version by hand in the files the script lists, make the links in `README.md` absolute because PyPI doesn't resolve relative ones, and start the three test pipelines yourself.
