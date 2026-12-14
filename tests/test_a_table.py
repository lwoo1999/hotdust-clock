"""Column-name contract of the per-source table."""

from hotdust_clock.sample.table import (
    FIR_BIN_MAIN8,
    FIR_BIN_ZMATCH,
    FIR_BIN_ZSPLIT,
    IN_FIR_FINAL,
    IN_OII_FINAL,
    LOG_CF,
    LOG_CF_K_FIR,
    LOG_CF_K_OII,
    LOG_L3000,
    LOG_L5100,
    LOG_LBOL,
    LOG_LEDD,
    LOG_MBH,
    OII_BIN,
    OUT_OF_SAMPLE,
    PER_SOURCE_COLUMNS,
    SOURCE_ID,
    SURVEY,
    SURVEY_DESI,
    SURVEY_SDSS,
    Z,
)


def test_interface_columns_are_the_shared_names():
    assert PER_SOURCE_COLUMNS == (
        "source_id",
        "survey",
        "z",
        "log_lbol",
        "log_mbh",
        "log_ledd",
        "log_l5100",
        "log_l3000",
        "log_cf",
        "log_cf_k_oii",
        "log_cf_k_fir",
        "oii_bin",
        "fir_bin_main8",
        "fir_bin_zmatch",
        "fir_bin_zsplit",
        "in_oii_final",
        "in_fir_final",
    )
    assert SOURCE_ID == "source_id"
    assert SURVEY == "survey"
    assert SURVEY_SDSS == "sdss"
    assert SURVEY_DESI == "desi"
    assert Z == "z"
    assert LOG_LBOL == "log_lbol"
    assert LOG_MBH == "log_mbh"
    assert LOG_LEDD == "log_ledd"
    assert LOG_L5100 == "log_l5100"
    assert LOG_L3000 == "log_l3000"
    assert LOG_CF == "log_cf"
    assert LOG_CF_K_OII == "log_cf_k_oii"
    assert LOG_CF_K_FIR == "log_cf_k_fir"
    assert OII_BIN == "oii_bin"
    assert FIR_BIN_MAIN8 == "fir_bin_main8"
    assert FIR_BIN_ZMATCH == "fir_bin_zmatch"
    assert FIR_BIN_ZSPLIT == "fir_bin_zsplit"
    assert IN_OII_FINAL == "in_oii_final"
    assert IN_FIR_FINAL == "in_fir_final"
    assert OUT_OF_SAMPLE == -1
