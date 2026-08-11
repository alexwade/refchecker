#!/usr/bin/env python3
"""
Unit tests for the DataCite Reference Checker.

Tests cover:
- Title / year / URL extraction from DataCite ``attributes`` payloads
- Creator-name normalization for author comparison ("Family, Given" form)
- verify_reference happy path (DOI lookup), mismatch detection, and not-found

Network access is mocked — these tests never hit the live DataCite API.
"""

import pytest
from unittest.mock import patch, MagicMock

from refchecker.checkers.datacite import DataCiteReferenceChecker


def _mock_response(json_body, status_code=200):
    resp = MagicMock()
    resp.status_code = status_code
    resp.headers = {}
    resp.json.return_value = json_body
    resp.raise_for_status.return_value = None
    return resp


# A minimal DataCite DOI record (as returned by GET /dois/{doi})
SCHEMA_DOI_BODY = {
    "data": {
        "id": "10.14454/fxws-0523",
        "type": "dois",
        "attributes": {
            "doi": "10.14454/fxws-0523",
            "titles": [{"title": "DataCite Metadata Schema v4.4", "lang": None}],
            "creators": [
                {"name": "DataCite Metadata Working Group",
                 "nameType": "Organizational", "givenName": None, "familyName": None}
            ],
            "publicationYear": 2021,
            "publisher": "DataCite",
            "url": "https://schema.datacite.org/meta/kernel-4.4/",
            "types": {"resourceTypeGeneral": "Text"},
        },
    }
}


class TestFieldExtraction:
    @pytest.fixture
    def checker(self):
        return DataCiteReferenceChecker()

    def test_extract_title(self, checker):
        attrs = SCHEMA_DOI_BODY["data"]["attributes"]
        assert checker.extract_title(attrs) == "DataCite Metadata Schema v4.4"

    def test_extract_title_missing(self, checker):
        assert checker.extract_title({"titles": []}) is None
        assert checker.extract_title({}) is None

    def test_year_from_publication_year(self, checker):
        assert checker.extract_best_publication_year({"publicationYear": 2021}) == 2021

    def test_year_from_dates_fallback(self, checker):
        work = {"dates": [
            {"date": "2019-05-01", "dateType": "Available"},
            {"date": "2018-01-01", "dateType": "Issued"},
        ]}
        # Issued outranks Available
        assert checker.extract_best_publication_year(work) == 2018

    def test_year_none(self, checker):
        assert checker.extract_best_publication_year({}) is None

    def test_url_prefers_landing_page(self, checker):
        attrs = SCHEMA_DOI_BODY["data"]["attributes"]
        assert checker.extract_url_from_work(attrs) == "https://schema.datacite.org/meta/kernel-4.4/"

    def test_url_falls_back_to_doi(self, checker):
        url = checker.extract_url_from_work({"doi": "10.5281/zenodo.1"})
        assert url and "10.5281/zenodo.1" in url


class TestAuthorComparison:
    @pytest.fixture
    def checker(self):
        return DataCiteReferenceChecker()

    def test_given_family_match(self, checker):
        creators = [{"givenName": "Jane", "familyName": "Smith"}]
        match, _ = checker.compare_authors(["Jane Smith"], creators)
        assert match

    def test_family_comma_given_normalized(self, checker):
        # DataCite 'name' often stored as "Family, Given"
        creators = [{"name": "Smith, Jane"}]
        match, _ = checker.compare_authors(["Jane Smith"], creators)
        assert match

    def test_mismatch_detected(self, checker):
        creators = [{"givenName": "Jane", "familyName": "Smith"}]
        match, _ = checker.compare_authors(["Bob Jones"], creators)
        assert not match


class TestVerifyReference:
    @pytest.fixture
    def checker(self):
        return DataCiteReferenceChecker()

    @patch("refchecker.checkers.datacite.requests.get")
    def test_doi_lookup_clean(self, mock_get, checker):
        mock_get.return_value = _mock_response(SCHEMA_DOI_BODY)
        ref = {
            "title": "DataCite Metadata Schema v4.4",
            "authors": ["DataCite Metadata Working Group"],
            "year": 2021,
            "doi": "10.14454/fxws-0523",
        }
        verified, errors, url = checker.verify_reference(ref)
        assert verified is not None
        assert verified["doi"] == "10.14454/fxws-0523"
        assert url == "https://schema.datacite.org/meta/kernel-4.4/"
        assert errors == []

    @patch("refchecker.checkers.datacite.requests.get")
    def test_year_mismatch_flagged(self, mock_get, checker):
        mock_get.return_value = _mock_response(SCHEMA_DOI_BODY)
        ref = {
            "title": "DataCite Metadata Schema v4.4",
            "authors": ["DataCite Metadata Working Group"],
            "year": 2015,  # record says 2021
            "doi": "10.14454/fxws-0523",
        }
        verified, errors, _ = checker.verify_reference(ref)
        assert verified is not None
        assert any(e.get("warning_type") == "year" for e in errors)

    @patch("refchecker.checkers.datacite.requests.get")
    def test_not_found_returns_empty(self, mock_get, checker):
        mock_get.return_value = _mock_response({}, status_code=404)
        ref = {"title": "", "authors": [], "year": 0, "doi": "10.9999/does-not-exist"}
        verified, errors, url = checker.verify_reference(ref)
        assert verified is None
        assert errors == []
        assert url is None

    @patch("refchecker.checkers.datacite.requests.get")
    def test_title_correction(self, mock_get, checker):
        # Matched by DOI, but the cited title is wrong -> correct to DataCite's.
        mock_get.return_value = _mock_response(SCHEMA_DOI_BODY)
        ref = {
            "title": "A Completely Different Paper Title About Something Else",
            "authors": ["DataCite Metadata Working Group"],
            "year": 2021,
            "doi": "10.14454/fxws-0523",
        }
        verified, errors, _ = checker.verify_reference(ref)
        assert verified is not None
        title_errs = [e for e in errors if e.get("error_type") == "title"]
        assert title_errs, f"expected a title correction, got: {errors}"
        assert title_errs[0]["ref_title_correct"] == "DataCite Metadata Schema v4.4"

    @patch("refchecker.checkers.datacite.requests.get")
    def test_correct_title_no_error(self, mock_get, checker):
        mock_get.return_value = _mock_response(SCHEMA_DOI_BODY)
        ref = {
            "title": "DataCite Metadata Schema v4.4",
            "authors": ["DataCite Metadata Working Group"],
            "year": 2021,
            "doi": "10.14454/fxws-0523",
        }
        verified, errors, _ = checker.verify_reference(ref)
        assert not [e for e in errors if e.get("error_type") == "title"]


# A DataCite record for an arXiv preprint (10.48550 prefix).
ARXIV_DOI_BODY = {
    "data": {
        "id": "10.48550/arXiv.1706.03762",
        "type": "dois",
        "attributes": {
            "doi": "10.48550/arXiv.1706.03762",
            "titles": [{"title": "Attention Is All You Need", "lang": None}],
            "creators": [
                {"name": "Vaswani, Ashish", "givenName": "Ashish", "familyName": "Vaswani"},
            ],
            "publicationYear": 2017,
            "publisher": "arXiv",
            "url": "https://arxiv.org/abs/1706.03762",
            "types": {"resourceTypeGeneral": "Text"},
        },
    }
}


class TestArxivIdConstruction:
    @pytest.fixture
    def checker(self):
        return DataCiteReferenceChecker()

    def test_from_explicit_field(self, checker):
        assert checker._arxiv_doi_from_reference(
            {"arxiv_id": "1706.03762"}) == "10.48550/arXiv.1706.03762"

    def test_version_suffix_stripped(self, checker):
        assert checker._arxiv_doi_from_reference(
            {"arxiv_id": "1706.03762v5"}) == "10.48550/arXiv.1706.03762"

    def test_from_abs_url(self, checker):
        assert checker._arxiv_doi_from_reference(
            {"cited_url": "https://arxiv.org/abs/1706.03762"}) == "10.48550/arXiv.1706.03762"

    def test_from_raw_text_colon_form(self, checker):
        assert checker._arxiv_doi_from_reference(
            {"raw_text": "Vaswani et al. arXiv:1706.03762, 2017."}) == "10.48550/arXiv.1706.03762"

    def test_legacy_id_form(self, checker):
        assert checker._arxiv_doi_from_reference(
            {"arxiv_id": "math.GT/0309136"}) == "10.48550/arXiv.math.GT/0309136"

    def test_no_arxiv_id_returns_none(self, checker):
        assert checker._arxiv_doi_from_reference(
            {"title": "Some paper", "url": "https://example.com/x"}) is None


class TestArxivIdVerification:
    @pytest.fixture
    def checker(self):
        return DataCiteReferenceChecker()

    @patch("refchecker.checkers.datacite.requests.get")
    def test_bare_arxiv_id_matches_and_recommends_doi(self, mock_get, checker):
        mock_get.return_value = _mock_response(ARXIV_DOI_BODY)
        ref = {
            "title": "Attention Is All You Need",
            "authors": ["Ashish Vaswani"],
            "year": 2017,
            "arxiv_id": "1706.03762",  # cited by ID, no DOI
        }
        verified, errors, url = checker.verify_reference(ref)
        assert verified is not None
        assert verified["doi"] == "10.48550/arXiv.1706.03762"
        doi_recs = [e for e in errors if e.get("warning_type") == "doi"]
        assert doi_recs, f"expected a DOI recommendation, got: {errors}"
        assert doi_recs[0]["ref_doi_correct"] == "10.48550/arXiv.1706.03762"
        # It's a recommendation (warning), never a hard error.
        assert not [e for e in errors if e.get("error_type") == "doi"]

    @patch("refchecker.checkers.datacite.requests.get")
    def test_real_doi_does_not_trigger_arxiv_recommendation(self, mock_get, checker):
        # A reference with its own DOI must not get the arXiv-ID recommendation.
        mock_get.return_value = _mock_response(SCHEMA_DOI_BODY)
        ref = {
            "title": "DataCite Metadata Schema v4.4",
            "authors": ["DataCite Metadata Working Group"],
            "year": 2021,
            "doi": "10.14454/fxws-0523",
            "arxiv_id": "1706.03762",  # present but a real DOI wins
        }
        verified, errors, _ = checker.verify_reference(ref)
        assert verified is not None
        assert not [e for e in errors
                    if e.get("warning_type") == "doi"
                    and "arXiv ID" in (e.get("warning_details") or "")]
