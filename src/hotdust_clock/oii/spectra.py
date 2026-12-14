"""Build normalized spectra while preserving source identifiers."""

from __future__ import annotations

from pathlib import Path

from qsokit.spectra.build import build_one_file, spectrum_path_for

from hotdust_clock.sample.table import SURVEY_DESI, SURVEY_SDSS


def assemble_spectrum(source_id, survey, *, spectrum_dir, sdss_rows):
    """Read and normalize a processed spectrum for either supported survey."""
    if survey not in (SURVEY_SDSS, SURVEY_DESI):
        raise ValueError(f"unsupported survey: {survey}")
    path, reason = spectrum_path_for(
        source_id, survey=survey, spec_dir=Path(spectrum_dir), sdss_rows=sdss_rows
    )
    if path is None:
        return None, None, reason
    return build_one_file(path, survey=survey)
