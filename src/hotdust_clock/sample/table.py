"""Column names of the per-source table.

Callers import these constants instead of spelling the strings. Bin columns
use ``OUT_OF_SAMPLE`` for a source that is not in the ranked sample.
"""

from __future__ import annotations

SOURCE_ID = "source_id"
SURVEY = "survey"
SURVEY_SDSS = "sdss"
SURVEY_DESI = "desi"

Z = "z"
LOG_LBOL = "log_lbol"
LOG_MBH = "log_mbh"
LOG_LEDD = "log_ledd"
LOG_L5100 = "log_l5100"
LOG_L3000 = "log_l3000"
LOG_CF = "log_cf"
LOG_CF_K_OII = "log_cf_k_oii"
LOG_CF_K_FIR = "log_cf_k_fir"

OII_BIN = "oii_bin"
FIR_BIN_MAIN8 = "fir_bin_main8"
FIR_BIN_ZMATCH = "fir_bin_zmatch"
FIR_BIN_ZSPLIT = "fir_bin_zsplit"
IN_OII_FINAL = "in_oii_final"
IN_FIR_FINAL = "in_fir_final"

# Integer bin id of a row that was not ranked.
OUT_OF_SAMPLE = -1

RA = "ra"
DEC = "dec"
FLAGS_COMPUTED = "flags_computed"
W12_COMPUTED = "w12_computed"
W12_AVAILABLE = "w12_available"
W1_SNR = "w1_snr"
W2_SNR = "w2_snr"
SPECM_COMPUTED = "specm_coverage_computed"
SPECM_AVAILABLE = "specm_available"
FIRST_RQ = "first_rq"
VLASS_RQ = "vlass_rq"
IN_HATLAS = "in_hatlas"
PSFMAG_OK = "psfmag_ok"
LOG_L3000_POSITIVE = "log_l3000_positive"
SNR_CONTI = "snr_conti"
IS_SDSS_DUPLICATE = "is_sdss_duplicate"
SUCCESS = "success"
AV_PHYSICAL = "av_physical"
CHI2 = "chi2"

PER_SOURCE_COLUMNS = (
    SOURCE_ID,
    SURVEY,
    Z,
    LOG_LBOL,
    LOG_MBH,
    LOG_LEDD,
    LOG_L5100,
    LOG_L3000,
    LOG_CF,
    LOG_CF_K_OII,
    LOG_CF_K_FIR,
    OII_BIN,
    FIR_BIN_MAIN8,
    FIR_BIN_ZMATCH,
    FIR_BIN_ZSPLIT,
    IN_OII_FINAL,
    IN_FIR_FINAL,
)
