#!/usr/bin/env python3
"""
Unit tests for ``cited_authors_all_strictly_match``.

This runs AFTER the lenient ``compare_authors`` confirms identity (via a
DOI/title match) and decides whether any cited author only matched through
typo tolerance — i.e. a real citation typo worth correcting.

Key property: it must be **order-insensitive**. Cited authors frequently
arrive in "Last, First" form while the authoritative record is "First Last"
(or vice-versa); that ordering difference is NOT a typo and must not flag.
Only a genuine surname misspelling should return False.
"""

from refchecker.utils.text_utils import cited_authors_all_strictly_match as strict


class TestOrderInsensitivity:
    def test_last_first_vs_first_last(self):
        # The regression this test guards: pre-normalizing stripped the comma
        # and made "Vaswani, Ashish" vs "Ashish Vaswani" read as a surname swap.
        assert strict(
            ["Vaswani, Ashish", "Shazeer, Noam"],
            ["Ashish Vaswani", "Noam Shazeer"],
        ) is True

    def test_first_last_vs_last_first(self):
        assert strict(
            ["Ashish Vaswani"],
            ["Vaswani, Ashish"],
        ) is True

    def test_same_order(self):
        assert strict(["Ashish Vaswani"], ["Ashish Vaswani"]) is True

    def test_initial_plus_reversed_order(self):
        # Cited "Surname Initial" vs authoritative "Given Surname".
        assert strict(["Vaswani A"], ["Ashish Vaswani"]) is True

    def test_dict_correct_authors(self):
        assert strict(
            ["Vaswani, Ashish"],
            [{"given": "Ashish", "family": "Vaswani"}],
        ) is True


class TestTypoStillCaught:
    def test_surname_typo_caught(self):
        # A genuine one-character surname slip must still be flagged, even
        # across an order difference.
        assert strict(["Matchison, J."], ["Jonathan Mitchison"]) is False

    def test_wrong_surname_caught(self):
        assert strict(["Ashish Vaswani", "Wrong Person"],
                      ["Ashish Vaswani", "Noam Shazeer"]) is False


class TestEdgeCases:
    def test_empty_correct_authors_is_true(self):
        # Nothing authoritative to compare against -> don't manufacture an error.
        assert strict(["Anyone"], []) is True

    def test_empty_cited_is_true(self):
        assert strict([], ["Ashish Vaswani"]) is True

    def test_blank_cited_entries_skipped(self):
        assert strict(["", "Ashish Vaswani"], ["Ashish Vaswani"]) is True
