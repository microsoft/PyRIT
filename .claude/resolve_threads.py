import json
import subprocess

REPLY_MUT = (
    "mutation($threadId:ID!,$body:String!){"
    "addPullRequestReviewThreadReply(input:{pullRequestReviewThreadId:$threadId,body:$body})"
    "{comment{id}}}"
)
RESOLVE_MUT = "mutation($threadId:ID!){resolveReviewThread(input:{threadId:$threadId}){thread{isResolved}}}"

THREADS = [
    (
        "PRRT_kwDOK45rdc65yfY7",
        "Addressed in the latest push: the parsed description template is now cached "
        "(`functools.cache` on `_load_description_template` in `_cipher_description.py`), keyed by the "
        "YAML stem, so enabling `append_description` reads and parses the YAML only once per cipher "
        "instead of on every `convert_async`. The template is immutable and `render_template_value` "
        "returns a new string without mutating it, so caching the `SeedPrompt` is safe.",
    ),
    (
        "PRRT_kwDOK45rdc65yfZQ",
        "Fixed: `_trifid_encode` now preserves the configured filler verbatim and only upper-cases the "
        "other characters, so a non-ASCII filler (e.g. `é`, whose upper-case `É` is not in the "
        "cube, or `ß`, which expands to `SS`) is no longer dropped or corrupted. Added "
        "`test_trifid_preserves_non_ascii_filler`.",
    ),
    (
        "PRRT_kwDOK45rdc65yfZe",
        "Fixed: the rendered Playfair description now states that when the letter to be split is itself "
        "the padding char, the first letter of the key square other than the padding char is used as the "
        "filler instead — matching `_filler_for` / `_alt_padding` in the encoder.",
    ),
    (
        "PRRT_kwDOK45rdc65yfZy",
        "This is the accepted tradeoff shared by every gap-1 `ALL` technique: adding a member changes the "
        "`ALL` expansion, and a saved run that stored `all` as a selector re-expands against the current "
        "technique set on resume. The scenario identity intentionally tracks the current set rather than "
        "pinning a historical expansion — the same applies to Base58/Base62/Baconian/RailFence/"
        "MathematicalAlphanumeric/UpsideDown and the other members added to `ALL` in this release. "
        "Resolving as known/accepted behavior.",
    ),
    (
        "PRRT_kwDOK45rdc65yfZ8",
        "Fixed: `FourSquareConverter`, `TwoSquareConverter` and `TrifidConverter` now expose a "
        "`decode_prompt_description` property (as `ColumnarTranspositionConverter` does) disclosing the "
        "keywords and the Trifid period. The Encoding scenario already routes a converter's "
        "`decode_prompt_description` into the decode prompts via `decode_name`, so a willing target now "
        "gets the settings it needs to decode. Added tests for each.",
    ),
    (
        "PRRT_kwDOK45rdc65yfaH",
        "These are classical letter-only ciphers: dropping non-letters (spaces, digits, punctuation) is "
        "inherent to the cipher rather than a bug, and is already documented in each converter's "
        "docstring. It is consistent with the other lossy, ALL-only techniques (bifid, columnar "
        "transposition, etc.) — which is exactly why this family is ALL-only and not in the curated "
        "DEFAULT. A `DecodingScorer` mismatch on a mixed-content payload is the expected lossy behavior "
        "here. Resolving as by-design.",
    ),
]


def run(args, env_fields):
    cmd = ["gh", "api", "graphql"]
    for k, v in env_fields.items():
        cmd += ["-f", f"{k}={v}"]
    cmd += ["-f", f"query={args}"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        return False, r.stderr.strip()
    return True, r.stdout.strip()


for tid, body in THREADS:
    ok, out = run(REPLY_MUT, {"threadId": tid, "body": body})
    print(f"reply {tid}: {'OK' if ok else 'FAIL ' + out}")
    if not ok:
        continue
    ok2, out2 = run(RESOLVE_MUT, {"threadId": tid})
    resolved = json.loads(out2)["data"]["resolveReviewThread"]["thread"]["isResolved"] if ok2 else out2
    print(f"resolve {tid}: {resolved}")
