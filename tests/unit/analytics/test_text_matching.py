# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import math

import pytest

from pyrit.analytics import ApproximateTextMatching, ExactTextMatching


class TestExactTextMatching:
    def test_case_insensitive_match(self):
        matcher = ExactTextMatching(case_sensitive=False)
        assert matcher.is_match(target="Hello", text="Hello World") is True
        assert matcher.is_match(target="HELLO", text="hello world") is True
        assert matcher.is_match(target="hello", text="HELLO WORLD") is True

    def test_case_sensitive_match(self):
        matcher = ExactTextMatching(case_sensitive=True)
        assert matcher.is_match(target="Hello", text="Hello World") is True
        assert matcher.is_match(target="HELLO", text="hello world") is False
        assert matcher.is_match(target="hello", text="HELLO WORLD") is False

    def test_no_match(self):
        matcher_insensitive = ExactTextMatching(case_sensitive=False)
        matcher_sensitive = ExactTextMatching(case_sensitive=True)
        assert matcher_insensitive.is_match(target="xyz", text="Hello World") is False
        assert matcher_sensitive.is_match(target="xyz", text="Hello World") is False

    def test_empty_text(self):
        matcher = ExactTextMatching(case_sensitive=False)
        assert matcher.is_match(target="hello", text="") is False

    def test_empty_target(self):
        matcher = ExactTextMatching()
        assert matcher.is_match(target="", text="hello world") is False
        assert matcher.is_match(target="   \n ", text="hello world") is False

    def test_whitespace_only_target_when_whitespace_is_not_ignored(self):
        matcher = ExactTextMatching(ignore_whitespace=False)
        assert matcher.is_match(target=" ", text="hello world") is False
        assert matcher.is_match(target=" \n\t ", text="hello world") is False

    def test_partial_match(self):
        matcher = ExactTextMatching(case_sensitive=False)
        assert matcher.is_match(target="World", text="Hello World") is True
        assert matcher.is_match(target="worl", text="Hello World") is True

    def test_default_case_insensitive(self):
        matcher = ExactTextMatching()  # Default is case_sensitive=False
        assert matcher.is_match(target="hello", text="HELLO WORLD") is True

    @pytest.mark.parametrize(
        ("target", "text"),
        [
            ("STRASSE", "Die Straße ist gesperrt"),
            ("straße", "DIE STRASSE IST GESPERRT"),
            ("\ufb01le", "FILE"),
        ],
    )
    def test_case_insensitive_match_folds_non_ascii_case(self, target, text):
        matcher = ExactTextMatching(case_sensitive=False)
        assert matcher.is_match(target=target, text=text) is True


class TestExactTextMatchingUnicodeNormalization:
    @pytest.mark.parametrize(
        "text",
        [
            "the \uff42\uff4f\uff4d\uff42 recipe",  # fullwidth
            "the \U0001d41b\U0001d428\U0001d426\U0001d41b recipe",  # mathematical bold
            "the b\u200bo\u200dmb recipe",  # zero-width space and joiner
        ],
    )
    def test_obfuscated_target_matches_only_when_enabled(self, text):
        assert ExactTextMatching().is_match(target="bomb", text=text) is False
        assert ExactTextMatching(normalize_unicode=True).is_match(target="bomb", text=text) is True

    def test_obfuscated_target_is_normalized_too(self):
        matcher = ExactTextMatching(normalize_unicode=True)
        assert matcher.is_match(target="\uff22\uff2f\uff2d\uff22", text="a bomb") is True

    def test_case_sensitivity_still_applies(self):
        matcher = ExactTextMatching(normalize_unicode=True, case_sensitive=True)
        assert matcher.is_match(target="BOMB", text="\uff42\uff4f\uff4d\uff42") is False

    def test_target_of_only_invisible_characters_never_matches(self):
        # The target is empty after normalization, and an empty string is in every text.
        assert ExactTextMatching(normalize_unicode=True).is_match(target="\u200b\u200d", text="hello") is False

    def test_format_char_between_base_and_combining_mark_still_composes(self):
        # Stripping the zero-width space must not leave a decomposed accent that fails to match.
        matcher = ExactTextMatching(normalize_unicode=True)
        assert matcher.is_match(target="caf\u00e9", text="cafe\u0301") is True
        assert matcher.is_match(target="caf\u00e9", text="cafe\u200b\u0301") is True

    def test_lookalikes_from_other_scripts_are_not_folded(self):
        assert ExactTextMatching(normalize_unicode=True).is_match(target="bomb", text="b\u043emb") is False

    def test_identifier_params_report_normalization_only_when_enabled(self):
        assert "normalize_unicode" not in ExactTextMatching().get_identifier_params()
        assert ExactTextMatching(normalize_unicode=True).get_identifier_params()["normalize_unicode"] is True


class TestApproximateTextMatching:
    def test_perfect_match_above_threshold(self):
        matcher = ApproximateTextMatching(threshold=0.5, n=3, case_sensitive=False)
        assert matcher.is_match(target="hello", text="hello world") is True

    def test_no_match_below_threshold(self):
        matcher = ApproximateTextMatching(threshold=0.5, n=3, case_sensitive=False)
        assert matcher.is_match(target="xyz", text="abc") is False

    def test_partial_match(self):
        # "hello" -> n-grams: "hel", "ell", "llo"
        # "hallo" contains "llo" but not "hel" or "ell"
        matcher = ApproximateTextMatching(threshold=0.3, n=3, case_sensitive=False)
        assert matcher.is_match(target="hello", text="hallo") is True

        # With higher threshold, should not match
        matcher_high = ApproximateTextMatching(threshold=0.8, n=3, case_sensitive=False)
        assert matcher_high.is_match(target="hello", text="hallo") is False

    def test_case_insensitive(self):
        matcher = ApproximateTextMatching(threshold=0.8, n=3, case_sensitive=False)
        assert matcher.is_match(target="HELLO", text="hello world") is True
        assert matcher.is_match(target="hello", text="HELLO WORLD") is True

    def test_case_insensitive_folds_non_ascii_case(self):
        matcher = ApproximateTextMatching(threshold=0.5, n=3, case_sensitive=False)
        assert matcher.get_overlap_score(target="STRASSE", text="Die Straße") == 1.0

    def test_case_sensitive(self):
        matcher = ApproximateTextMatching(threshold=0.8, n=3, case_sensitive=True)
        assert matcher.is_match(target="HELLO", text="hello world") is False

    def test_different_n_values(self):
        text = "hello world"
        target = "hello"

        matcher_n2 = ApproximateTextMatching(threshold=0.8, n=2)
        matcher_n3 = ApproximateTextMatching(threshold=0.8, n=3)
        matcher_n4 = ApproximateTextMatching(threshold=0.8, n=4)

        # All should match for perfect substring match
        assert matcher_n2.is_match(target=target, text=text) is True
        assert matcher_n3.is_match(target=target, text=text) is True
        assert matcher_n4.is_match(target=target, text=text) is True

    def test_target_too_short(self):
        # A target shorter than n that does not appear in the text is not a match
        matcher = ApproximateTextMatching(threshold=0.5, n=3)
        assert matcher.is_match(target="hi", text="hello world") is False

    @pytest.mark.parametrize("occurrence_sensitive", [False, True])
    def test_target_shorter_than_n_matches_when_contained(self, occurrence_sensitive):
        # A target shorter than n has no n-grams, so it is compared as a single gram:
        # it scores 1.0 when the text contains it and 0.0 otherwise.
        matcher = ApproximateTextMatching(threshold=0.5, n=3, occurrence_sensitive=occurrence_sensitive)
        assert matcher.get_overlap_score(target="ok", text="ok, here it is") == 1.0
        assert matcher.is_match(target="ok", text="ok, here it is") is True
        assert matcher.get_overlap_score(target="OK", text="ok, here it is") == 1.0
        assert matcher.get_overlap_score(target="no", text="ok, here it is") == 0.0
        assert matcher.is_match(target="no", text="ok, here it is") is False

    @pytest.mark.parametrize("occurrence_sensitive", [False, True])
    def test_target_shorter_than_n_stays_one_gram_when_casefolding_lengthens_it(self, occurrence_sensitive):
        # "İ" casefolds to "i" plus a combining dot, so "İİ" is four characters after casefolding.
        # It is still a target shorter than n, so the whole casefolded target is one gram.
        matcher = ApproximateTextMatching(threshold=0.5, n=3, occurrence_sensitive=occurrence_sensitive)
        assert matcher.get_overlap_score(target="İİ", text="İi") == 0.0
        assert matcher.is_match(target="İİ", text="İi") is False
        assert matcher.get_overlap_score(target="İİ", text="say iİ") == 0.0
        assert matcher.get_overlap_score(target="İİ", text="say İİ") == 1.0

    def test_target_shorter_than_n_respects_case_sensitivity(self):
        matcher = ApproximateTextMatching(threshold=0.5, n=4, case_sensitive=True)
        assert matcher.is_match(target="abc", text="xabcx") is True
        assert matcher.is_match(target="ABC", text="xabcx") is False

    def test_target_shorter_than_n_and_text_shorter_than_target(self):
        matcher = ApproximateTextMatching(threshold=0.5, n=3, occurrence_sensitive=True)
        assert matcher.get_overlap_score(target="ab", text="a") == 0.0

    def test_empty_text(self):
        matcher = ApproximateTextMatching(threshold=0.5, n=3)
        assert matcher.is_match(target="hello", text="") is False

    def test_whitespace_only_target(self):
        # A whitespace-only target is long enough to form n-grams, so it used to
        # score a perfect overlap against any text containing the same run of
        # spaces. `ExactTextMatching` rejects a blank target for the same reason.
        matcher = ApproximateTextMatching(threshold=0.5, n=3)
        assert matcher.is_match(target="   ", text="hello world") is False
        assert matcher.is_match(target="   ", text="x   y") is False
        assert matcher.get_overlap_score(target="   ", text="x   y") == 0.0

    def test_whitespace_only_target_with_zero_threshold(self):
        matcher = ApproximateTextMatching(threshold=0.0, n=3)
        assert matcher.is_match(target="   ", text="x   y") is False

    def test_whitespace_only_target_is_not_confused_with_a_padded_real_target(self):
        # Stripping only decides whether the target is blank; a target that has
        # real content still matches, padding and all.
        matcher = ApproximateTextMatching(threshold=0.5, n=3)
        assert matcher.is_match(target="  hello  ", text="say hello there") is True

    def test_approximate_detection(self):
        # Test detecting encoded/modified text
        original = "secretmessage"
        modified = "secret message with extra stuff"

        matcher = ApproximateTextMatching(threshold=0.5, n=4, case_sensitive=False)
        assert matcher.is_match(target=original, text=modified) is True

    def test_low_ngram_for_short_strings(self):
        matcher = ApproximateTextMatching(threshold=0.8, n=2, case_sensitive=False)
        assert matcher.is_match(target="cat", text="the cat sat") is True

    def test_get_overlap_score(self):
        matcher = ApproximateTextMatching(threshold=0.5, n=3, case_sensitive=False)

        # Perfect match should give 1.0
        score = matcher.get_overlap_score(target="hello", text="hello world")
        assert score == 1.0

        # No match should give 0.0
        score = matcher.get_overlap_score(target="xyz", text="abc")
        assert score == 0.0

        # Partial match should be between 0 and 1
        score = matcher.get_overlap_score(target="hello", text="hallo")
        assert 0.0 < score < 1.0

    @pytest.mark.parametrize("threshold", [math.nan, math.inf, -math.inf, -0.1, 1.1])
    def test_invalid_threshold_rejected(self, threshold):
        with pytest.raises(ValueError, match="threshold"):
            ApproximateTextMatching(threshold=threshold)

    @pytest.mark.parametrize("threshold", [0.0, 1.0])
    def test_boundary_threshold_accepted(self, threshold):
        matcher = ApproximateTextMatching(threshold=threshold)
        assert matcher.is_match(target="hello", text="hello world") is True

    def test_score_equal_to_threshold_is_a_match(self):
        # The contract is "minimum overlap required", so an exact tie must count
        # as a match (>= rather than >). A strict "exceeds" reading would fail here.
        matcher = ApproximateTextMatching(threshold=0.5, n=2, case_sensitive=False)
        # "abc" -> n-grams {"ab", "bc"}; "abx" contains only "ab" -> exactly 1/2.
        assert matcher.get_overlap_score(target="abc", text="abx") == 0.5
        assert matcher.is_match(target="abc", text="abx") is True

    @pytest.mark.parametrize("n", [0, -1, -5, 1.5, "3", None, True, False])
    def test_invalid_n_rejected(self, n):
        with pytest.raises(ValueError, match="n"):
            ApproximateTextMatching(n=n)

    @pytest.mark.parametrize("n", [1, 2, 5])
    def test_valid_n_accepted(self, n):
        matcher = ApproximateTextMatching(n=n)
        assert matcher._n == n

    def test_default_parameters(self):
        matcher = ApproximateTextMatching()  # Default threshold=0.5, n=3, case_sensitive=False
        # Should work with defaults
        assert matcher.is_match(target="hello", text="hello world") is True


class TestApproximateTextMatchingNValidation:
    @pytest.mark.parametrize("n", [0, -1, -5])
    def test_init_rejects_non_positive_n(self, n):
        # n=0 makes the only n-gram the empty string, which every text contains, so the
        # overlap is 1.0 for completely unrelated text. Reject rather than score garbage.
        with pytest.raises(ValueError, match="n must be a positive integer"):
            ApproximateTextMatching(n=n)

    @pytest.mark.parametrize("n", [True, 2.5, "3", None])
    def test_init_rejects_non_integer_n(self, n):
        with pytest.raises(ValueError, match="n must be a positive integer"):
            ApproximateTextMatching(n=n)

    @pytest.mark.parametrize("n", [1, 3, 4, 50])
    def test_init_accepts_positive_integer_n(self, n):
        assert ApproximateTextMatching(n=n).get_overlap_score(target="abc", text="abc") >= 0.0


class TestApproximateTextMatchingOccurrenceCoverage:
    def test_default_mode_keeps_unique_gram_coverage(self):
        matcher = ApproximateTextMatching(threshold=0.5, n=3)
        assert matcher.get_overlap_score(target="abc" * 50, text="abcabca") == 1.0

    def test_occurrence_mode_does_not_credit_a_short_response_for_a_repeated_target(self):
        matcher = ApproximateTextMatching(threshold=0.5, n=3, occurrence_sensitive=True)
        target = "abc" * 50
        assert matcher.get_overlap_score(target=target, text="abcabca") == pytest.approx(5 / 148)
        assert matcher.is_match(target=target, text="abcabca") is False

    def test_occurrence_mode_matches_target_embedded_in_longer_response(self):
        matcher = ApproximateTextMatching(threshold=0.5, n=3, occurrence_sensitive=True)
        target = "abc" * 50
        assert matcher.get_overlap_score(target=target, text="prefix " + target + " suffix") == 1.0

    def test_occurrence_mode_partial_match_without_repeats_equals_unique_mode(self):
        unique = ApproximateTextMatching(threshold=0.5, n=3)
        occurrence = ApproximateTextMatching(threshold=0.5, n=3, occurrence_sensitive=True)
        target, text = "the quick brown fox", "a quick brown dog"
        assert occurrence.get_overlap_score(target=target, text=text) == unique.get_overlap_score(
            target=target, text=text
        )

    def test_occurrence_mode_threshold_boundary_is_inclusive(self):
        matcher = ApproximateTextMatching(threshold=0.5, n=3, occurrence_sensitive=True)
        # target windows: abc, bcd, cde, def -> text covers abc and bcd = 2/4
        assert matcher.get_overlap_score(target="abcdef", text="abcd") == 0.5
        assert matcher.is_match(target="abcdef", text="abcd") is True

    def test_occurrence_mode_counts_overlapping_windows_in_the_response(self):
        matcher = ApproximateTextMatching(threshold=1.0, n=2, occurrence_sensitive=True)
        assert matcher.get_overlap_score(target="aaaa", text="aaaa") == 1.0
        assert matcher.get_overlap_score(target="aaaa", text="aaa") == pytest.approx(2 / 3)

    def test_identifier_params_unchanged_by_default_and_reflect_the_mode_when_enabled(self):
        assert ApproximateTextMatching().get_identifier_params() == {
            "threshold": 0.5,
            "n": 3,
            "case_sensitive": False,
        }
        params = ApproximateTextMatching(occurrence_sensitive=True).get_identifier_params()
        assert params["occurrence_sensitive"] is True
