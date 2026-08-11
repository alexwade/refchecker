#!/usr/bin/env python3
"""
DataCite API Client for Reference Verification

This module provides functionality to verify references using the DataCite API.
DataCite is the primary DOI registration agency for research data, software,
samples, preprints and other non-article research outputs — content that is
frequently under-represented in Crossref. It exposes a public REST API at
https://api.datacite.org with per-DOI lookup and full-text search.

DataCite and Crossref are complementary: Crossref covers publisher-registered
journal articles and conference papers, while DataCite covers datasets,
software (e.g. Zenodo, Dryad, figshare), and institutional repository outputs.
Adding DataCite lets RefChecker verify data/software citations that Crossref
alone cannot resolve.

Usage:
    from refchecker.checkers.datacite import DataCiteReferenceChecker

    checker = DataCiteReferenceChecker(email="your@email.com")  # polite pool

    reference = {
        'title': 'Title of the dataset',
        'authors': ['Author 1', 'Author 2'],
        'year': 2021,
        'doi': '10.5281/zenodo.1234567',
        'raw_text': 'Full citation text'
    }

    verified_data, errors, url = checker.verify_reference(reference)
"""

import requests
import time
import logging
from typing import Dict, List, Tuple, Optional, Any

from refchecker.utils.doi_utils import extract_doi_from_url
from refchecker.utils.text_utils import find_best_match, compare_authors, clean_title_for_search, cited_authors_all_strictly_match
from refchecker.utils.error_utils import format_year_mismatch, format_doi_mismatch
from refchecker.config.settings import get_config

# Set up logging
logger = logging.getLogger(__name__)

# Get configuration
config = get_config()
SIMILARITY_THRESHOLD = config["text_processing"]["similarity_threshold"]


class DataCiteReferenceChecker:
    """
    A class to verify references using the DataCite REST API.
    """

    def __init__(self, email: Optional[str] = None):
        """
        Initialize the DataCite API client

        Args:
            email: Optional email included in the User-Agent for the polite pool
        """
        self.base_url = "https://api.datacite.org"
        self.headers = {
            "Accept": "application/vnd.api+json",
            "User-Agent": "RefChecker/1.0.0 (https://github.com/markrussinovich/refchecker)",
        }
        if email:
            self.headers["User-Agent"] += f"; mailto:{email}"

        # Rate limiting parameters
        self.request_delay = 0.05  # 50ms between requests
        self.max_retries = 3
        self.backoff_factor = 2

    # ------------------------------------------------------------------ #
    # Search
    # ------------------------------------------------------------------ #
    def search_works(self, query: str, year: Optional[int] = None, limit: int = 5) -> List[Dict[str, Any]]:
        from refchecker.utils.cache_utils import cached_api_response, cache_api_response
        cache_q = f"{query}|{year}|{limit}"
        hit = cached_api_response(getattr(self, 'cache_dir', None), 'datacite', 'search_works', cache_q)
        if hit is not None:
            return hit
        result = self._search_works_uncached(query, year, limit)
        cache_api_response(getattr(self, 'cache_dir', None), 'datacite', 'search_works', cache_q, result)
        return result

    def _search_works_uncached(self, query: str, year: Optional[int] = None, limit: int = 5) -> List[Dict[str, Any]]:
        """
        Search DataCite for works matching a free-text query.

        Returns a list of DataCite ``attributes`` dicts (the metadata body of
        each matched DOI record). Year is intentionally NOT hard-filtered in the
        API: DataCite's corpus is smaller than Crossref's and an over-tight year
        filter drops legitimate matches (online-ahead-of-print, dataset re-
        releases). find_best_match() already scores year proximity, so we keep
        recall high here and let scoring decide.
        """
        endpoint = f"{self.base_url}/dois"
        params = {
            "query": query,
            "page[size]": min(limit, 25),
        }

        for attempt in range(self.max_retries):
            try:
                time.sleep(self.request_delay)
                response = requests.get(endpoint, headers=self.headers, params=params, timeout=30)

                if response.status_code == 429:
                    retry_after = response.headers.get('Retry-After')
                    if retry_after:
                        wait_time = int(retry_after) + 1
                    else:
                        wait_time = self.request_delay * (self.backoff_factor ** attempt) + 1
                    logger.debug(f"DataCite rate limit exceeded. Retrying in {wait_time} seconds...")
                    time.sleep(wait_time)
                    continue

                response.raise_for_status()
                data = response.json()
                items = data.get('data', [])
                # Each item is {id, type, attributes: {...}}. Return attributes,
                # but preserve the DOI id inside attributes for safety.
                results = []
                for item in items:
                    attrs = item.get('attributes', {})
                    if attrs:
                        attrs.setdefault('doi', item.get('id'))
                        results.append(attrs)
                logger.debug(f"DataCite search returned {len(results)} results for query: {query[:50]}...")
                return results

            except requests.exceptions.RequestException as e:
                wait_time = self.request_delay * (self.backoff_factor ** attempt) + 1
                logger.debug(f"DataCite request failed: {str(e)}. Retrying in {wait_time:.2f} seconds...")
                time.sleep(wait_time)

        logger.warning(f"Failed to search DataCite after {self.max_retries} attempts")
        return []

    # ------------------------------------------------------------------ #
    # Direct DOI lookup
    # ------------------------------------------------------------------ #
    def get_work_by_doi(self, doi: str) -> Optional[Dict[str, Any]]:
        from refchecker.utils.cache_utils import cached_api_response, cache_api_response
        hit = cached_api_response(getattr(self, 'cache_dir', None), 'datacite', 'get_by_doi', doi)
        if hit is not None:
            return hit
        result = self._get_work_by_doi_uncached(doi)
        cache_api_response(getattr(self, 'cache_dir', None), 'datacite', 'get_by_doi', doi, result)
        return result

    def _get_work_by_doi_uncached(self, doi: str) -> Optional[Dict[str, Any]]:
        clean_doi = doi
        if doi.startswith('doi:'):
            clean_doi = doi[4:]
        if doi.startswith('https://doi.org/'):
            clean_doi = doi[16:]
        if doi.startswith('http://doi.org/'):
            clean_doi = doi[15:]

        endpoint = f"{self.base_url}/dois/{clean_doi}"

        for attempt in range(self.max_retries):
            try:
                time.sleep(self.request_delay)
                response = requests.get(endpoint, headers=self.headers, timeout=30)

                if response.status_code == 429:
                    retry_after = response.headers.get('Retry-After')
                    if retry_after:
                        wait_time = int(retry_after) + 1
                    else:
                        wait_time = self.request_delay * (self.backoff_factor ** attempt) + 1
                    logger.debug(f"DataCite rate limit exceeded. Retrying in {wait_time} seconds...")
                    time.sleep(wait_time)
                    continue

                if response.status_code == 404:
                    logger.debug(f"Work with DOI {doi} not found in DataCite")
                    return None

                response.raise_for_status()
                data = response.json()
                attrs = data.get('data', {}).get('attributes', {})
                if attrs:
                    attrs.setdefault('doi', data.get('data', {}).get('id'))
                    logger.debug(f"Found work by DOI in DataCite: {doi}")
                    return attrs
                return None

            except requests.exceptions.RequestException as e:
                wait_time = self.request_delay * (self.backoff_factor ** attempt) + 1
                logger.warning(f"DataCite request failed: {str(e)}. Retrying in {wait_time:.2f} seconds...")
                time.sleep(wait_time)

        logger.error(f"Failed to get work by DOI from DataCite after {self.max_retries} attempts")
        return None

    # ------------------------------------------------------------------ #
    # arXiv-ID → DataCite DOI
    # ------------------------------------------------------------------ #
    # An arXiv identifier is either the modern YYMM.NNNNN form (4-digit month,
    # 4- or 5-digit sequence) or the legacy archive/YYMMNNN form, each with an
    # optional trailing version (vN).
    _ARXIV_ID_RE = r'\d{4}\.\d{4,5}|[a-z\-]+(?:\.[A-Z]{2})?/\d{7}'

    @classmethod
    def _arxiv_doi_from_reference(cls, reference: Dict[str, Any]) -> Optional[str]:
        """Construct the DataCite DOI for an arXiv preprint cited by ID.

        arXiv registers every preprint with DataCite under the ``10.48550``
        prefix (arXiv:1706.03762 → 10.48550/arXiv.1706.03762), so a reference
        cited by bare arXiv ID — with no resolvable DOI — can still be verified
        against the registry of record. Looks at the explicit ``arxiv_id``
        field first, then scans ``url`` / ``cited_url`` / ``raw_text`` for an
        arXiv identifier. Returns the constructed DOI, or None if there is no
        arXiv identifier present.
        """
        import re
        raw = str(reference.get('arxiv_id') or '').strip()
        if not raw:
            haystack = ' '.join(
                str(reference.get(k, '')) for k in ('url', 'cited_url', 'raw_text'))
            m = (re.search(rf'arxiv\.org/(?:abs|pdf)/({cls._ARXIV_ID_RE})(?:v\d+)?', haystack, re.I)
                 or re.search(rf'arxiv[:\s]\s*({cls._ARXIV_ID_RE})(?:v\d+)?', haystack, re.I))
            if m:
                raw = m.group(1)
        if not raw:
            return None
        # Drop any version suffix (v2) and validate the bare identifier.
        arxiv_id = re.sub(r'v\d+$', '', raw, flags=re.I)
        if not re.fullmatch(cls._ARXIV_ID_RE, arxiv_id, re.I):
            return None
        return f"10.48550/arXiv.{arxiv_id}"

    # ------------------------------------------------------------------ #
    # Field extraction / normalization
    # ------------------------------------------------------------------ #
    @staticmethod
    def extract_title(work_data: Dict[str, Any]) -> Optional[str]:
        """Extract the primary title from a DataCite work (titles[0].title)."""
        titles = work_data.get('titles') or []
        for entry in titles:
            if isinstance(entry, dict) and entry.get('title'):
                return entry['title']
            if isinstance(entry, str) and entry:
                return entry
        return None

    def extract_best_publication_year(self, work_data: Dict[str, Any]) -> Optional[int]:
        """
        Pick the publication year from a DataCite work. DataCite exposes a flat
        ``publicationYear`` integer (the canonical publication year), which is
        far cleaner than Crossref's several competing date stamps. Fall back to
        the ``dates`` array (Issued/Available) if publicationYear is absent.
        """
        if not work_data:
            return None

        year = work_data.get('publicationYear')
        if year:
            try:
                return int(year)
            except (TypeError, ValueError):
                pass

        # Fallback: scan the dates array for an Issued/Available date.
        dates = work_data.get('dates') or []
        preferred = {'Issued': 0, 'Available': 1, 'Created': 2, 'Updated': 3}
        best = None
        best_rank = 99
        for entry in dates:
            if not isinstance(entry, dict):
                continue
            date_val = entry.get('date')
            rank = preferred.get(entry.get('dateType'), 50)
            if date_val and rank < best_rank:
                parsed = self._year_from_date_string(str(date_val))
                if parsed:
                    best, best_rank = parsed, rank
        return best

    @staticmethod
    def _year_from_date_string(date_str: str) -> Optional[int]:
        """Pull a 4-digit year out of an ISO-ish date string."""
        import re
        m = re.search(r'\b(1\d{3}|20\d{2})\b', date_str)
        return int(m.group(1)) if m else None

    def extract_url_from_work(self, work_data: Dict[str, Any]) -> Optional[str]:
        """
        Extract the best URL from DataCite work data.

        DataCite records carry an explicit ``url`` (the resource landing page),
        which is preferred. Otherwise fall back to the doi.org URL.
        """
        if work_data.get('url'):
            return work_data['url']

        doi = work_data.get('doi')
        if doi:
            from refchecker.utils.doi_utils import construct_doi_url
            return construct_doi_url(doi)

        return None

    def compare_authors(self, cited_authors: List[str], datacite_creators: List[Dict[str, Any]]) -> Tuple[bool, str]:
        """
        Compare cited authors against DataCite ``creators`` (delegates to the
        shared utility).

        DataCite creator format:
            {"name": "Family, Given", "givenName": "Given",
             "familyName": "Family", "nameType": "Personal"|"Organizational"}
        """
        author_dicts = []
        for creator in datacite_creators:
            if not isinstance(creator, dict):
                continue
            given = creator.get('givenName')
            family = creator.get('familyName')
            if given and family:
                name = f"{given} {family}"
            else:
                # DataCite 'name' is often "Family, Given" — normalize to
                # "Given Family" so it matches the cited "Given Family" form.
                raw = creator.get('name')
                if raw and ',' in raw:
                    parts = [p.strip() for p in raw.split(',', 1)]
                    name = f"{parts[1]} {parts[0]}".strip() if len(parts) == 2 else raw
                else:
                    name = raw
            if name:
                author_dicts.append({'name': name})

        return compare_authors(cited_authors, author_dicts)

    def extract_correct_author_names(self, datacite_creators: List[Dict[str, Any]]) -> List[str]:
        """Human-readable creator names for error reporting."""
        names = []
        for creator in datacite_creators:
            if not isinstance(creator, dict):
                continue
            given = creator.get('givenName')
            family = creator.get('familyName')
            if given and family:
                names.append(f"{given} {family}")
            elif creator.get('name'):
                names.append(creator['name'])
        return names

    # ------------------------------------------------------------------ #
    # Verification
    # ------------------------------------------------------------------ #
    def verify_reference(self, reference: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], List[Dict[str, Any]], Optional[str]]:
        """
        Verify a reference using DataCite.

        Args:
            reference: Reference data dictionary

        Returns:
            Tuple of (verified_data, errors, url)
            - verified_data: DataCite attributes dict, or None if not found
            - errors: List of error/warning dictionaries
            - url: Landing-page URL of the work if found, else None
        """
        errors: List[Dict[str, Any]] = []

        title = reference.get('title', '')
        authors = reference.get('authors', [])
        year = reference.get('year', 0)
        url = reference.get('url', '')

        # Resolve a DOI from the reference or its URL.
        doi = None
        if reference.get('doi'):
            doi = reference['doi']
        elif url:
            doi = extract_doi_from_url(url)

        work_data = None
        # DOI constructed from a cited arXiv ID (10.48550/arXiv.*); set only when
        # that path is what produced the match, so we can recommend the DOI form.
        matched_arxiv_doi = None

        if doi:
            work_data = self.get_work_by_doi(doi)
            if work_data:
                logger.debug(f"Found work by DOI in DataCite: {doi}")
            else:
                logger.debug(f"Could not find work with DOI in DataCite: {doi}")

        # arXiv preprint cited by bare ID (no resolvable DOI): reconstruct the
        # DataCite DOI (arXiv mints its DOIs through DataCite) and look it up.
        if not work_data and not doi:
            arxiv_doi = self._arxiv_doi_from_reference(reference)
            if arxiv_doi:
                work_data = self.get_work_by_doi(arxiv_doi)
                if work_data:
                    matched_arxiv_doi = arxiv_doi
                    logger.debug(f"Found arXiv preprint in DataCite via constructed DOI: {arxiv_doi}")

        # Fall back to title search.
        if not work_data and title:
            cleaned_title = clean_title_for_search(title)
            search_results = self.search_works(cleaned_title, year)

            processed_results = []
            for result in search_results:
                result_title = self.extract_title(result)
                if result_title:
                    processed_result = dict(result)
                    processed_result['title'] = result_title
                    processed_result['publication_year'] = self.extract_best_publication_year(result)
                    processed_results.append(processed_result)

            if processed_results:
                best_match, best_score = find_best_match(processed_results, cleaned_title, year, authors)
                if best_match and best_score >= SIMILARITY_THRESHOLD:
                    work_data = best_match
                    logger.debug(f"Found work by title in DataCite with score {best_score:.2f}: {cleaned_title}")
                else:
                    logger.debug(f"No good title match found in DataCite (best score: {best_score:.2f})")
            else:
                logger.debug(f"No works found for title in DataCite: {cleaned_title}")

        # Bibliographic-string fallback: when the title path misses (mangled
        # title from PDF extraction), feed DataCite the raw citation text.
        if not work_data:
            bib_query = reference.get('raw_text') or ''
            if bib_query and len(bib_query) >= 20:
                logger.debug(f"Trying DataCite free-text fallback: {bib_query[:80]}...")
                bib_results = self.search_works(bib_query, year)
                processed_bib = []
                for result in bib_results:
                    result_title = self.extract_title(result)
                    if not result_title:
                        continue
                    processed_result = dict(result)
                    processed_result['title'] = result_title
                    processed_result['publication_year'] = self.extract_best_publication_year(result)
                    processed_bib.append(processed_result)
                if processed_bib:
                    if title:
                        cmp_title = clean_title_for_search(title)
                        threshold = SIMILARITY_THRESHOLD
                    else:
                        cmp_title = bib_query
                        threshold = 0.5
                    best_match, best_score = find_best_match(processed_bib, cmp_title, year, authors)
                    if best_match and best_score >= threshold:
                        work_data = best_match
                        logger.debug(f"Found work via DataCite free-text fallback (score {best_score:.2f})")

        if not work_data:
            logger.debug("Could not find matching work in DataCite")
            return None, [], None

        # --- Verify title ---
        # When matched by DOI, correct a divergent cited title to DataCite's
        # canonical title. (Title-search matches already cleared the similarity
        # threshold, so a real difference only surfaces on identifier matches.)
        authoritative_title = self.extract_title(work_data)
        if title and authoritative_title:
            from refchecker.utils.text_utils import compare_titles_with_latex_cleaning, strip_latex_commands, strip_html_markup
            from refchecker.utils.error_utils import format_title_mismatch
            if compare_titles_with_latex_cleaning(title, authoritative_title) < SIMILARITY_THRESHOLD:
                clean_correct = strip_html_markup(authoritative_title)
                errors.append({
                    'error_type': 'title',
                    'error_details': format_title_mismatch(strip_latex_commands(title), clean_correct),
                    'ref_title_correct': clean_correct,
                })

        # --- Verify authors ---
        if authors:
            datacite_creators = work_data.get('creators', [])
            authors_match, author_error = self.compare_authors(authors, datacite_creators)
            correct_author_names = self.extract_correct_author_names(datacite_creators)
            if not authors_match:
                errors.append({
                    'error_type': 'author',
                    'error_details': author_error,
                    'ref_authors_correct': ', '.join(correct_author_names),
                })
            elif not cited_authors_all_strictly_match(authors, correct_author_names):
                # Lenient match passed but a cited surname only matched via typo
                # tolerance; identity is confirmed by the DOI, so correct it.
                errors.append({
                    'error_type': 'author',
                    'error_details': (
                        "Author name likely misspelled:\n"
                        f"       cited:  {', '.join(authors)}\n"
                        f"       actual: {', '.join(correct_author_names)}"
                    ),
                    'ref_authors_correct': ', '.join(correct_author_names),
                })

        # --- Verify year ---
        work_year = self.extract_best_publication_year(work_data)
        if year and work_year and year != work_year:
            try:
                year_gap = abs(int(year) - int(work_year))
            except (TypeError, ValueError):
                year_gap = None
            # Suppress trivial 1-year gaps (online-ahead-of-print, re-release).
            if year_gap is None or year_gap > 1:
                errors.append({
                    'warning_type': 'year',
                    'warning_details': format_year_mismatch(year, work_year),
                    'ref_year_correct': work_year,
                })

        # --- Verify DOI ---
        work_doi = work_data.get('doi')
        if doi and work_doi:
            from refchecker.utils.doi_utils import compare_dois, validate_doi_resolves
            if not compare_dois(doi, work_doi):
                if validate_doi_resolves(doi):
                    errors.append({
                        'warning_type': 'doi',
                        'warning_details': format_doi_mismatch(doi, work_doi),
                        'ref_doi_correct': work_doi,
                    })
                else:
                    errors.append({
                        'error_type': 'doi',
                        'error_details': format_doi_mismatch(doi, work_doi),
                        'ref_doi_correct': work_doi,
                    })

        # --- Recommend the DOI form for bare arXiv-ID citations ---
        # We matched an arXiv preprint via its reconstructed DataCite DOI, which
        # means the reference was cited by arXiv ID with no DOI. Recommend the
        # registered DOI form: it's the persistent, resolvable identifier and
        # future-proofs the citation against arXiv URL changes.
        if matched_arxiv_doi and not reference.get('doi'):
            doi_url = f"https://doi.org/{matched_arxiv_doi}"
            errors.append({
                'warning_type': 'doi',
                'warning_details': (
                    "Reference is cited by arXiv ID; prefer the registered DOI form\n"
                    f"       so the citation resolves through the DOI system: {doi_url}"
                ),
                'ref_doi_correct': matched_arxiv_doi,
            })

        work_url = self.extract_url_from_work(work_data)
        return work_data, errors, work_url


if __name__ == "__main__":
    # Example usage
    checker = DataCiteReferenceChecker(email="test@example.com")

    reference = {
        'title': 'DataCite Metadata Schema for the Publication and Citation of Research Data and Other Research Outputs v4.4',
        'authors': ['DataCite Metadata Working Group'],
        'year': 2021,
        'doi': '10.14454/fxws-0523',
    }

    verified_data, errors, url = checker.verify_reference(reference)

    if verified_data:
        print(f"Found work: {DataCiteReferenceChecker.extract_title(verified_data)}")
        print(f"DOI: {verified_data.get('doi', 'None')}")
        print(f"URL: {url}")
        if errors:
            print("Issues found:")
            for error in errors:
                etype = error.get('error_type') or error.get('warning_type')
                print(f"  - {etype}: {error.get('error_details') or error.get('warning_details')}")
        else:
            print("No errors found")
    else:
        print("Work not found in DataCite")
