"""Parser tests for ``src/preprocessor.py`` (Phase 4, section 9 cases).

All inputs are small invented strings. Real files are only read in the
end-to-end tests at the bottom, and only counts / dates are asserted —
never message content.
"""

import pytest

from conftest import ANDROID_FILE, KAMYA_FILE, SAMPLE_FILE
from src.preprocessor import COLUMNS, parse_bytes, parse_file, parse_text

EXPECTED_COLUMNS = [
    "datetime", "date", "year", "month", "month_name", "day", "weekday",
    "hour", "minute", "period", "user", "is_system", "is_media",
    "is_deleted", "has_url", "url_count", "emoji_count", "word_count",
    "char_count", "message",
]


def test_output_columns_are_the_20_expected():
    df, report = parse_text("01/06/2026, 9:02 am - Ali Raza: Hello world\n")
    assert list(df.columns) == EXPECTED_COLUMNS
    assert list(df.columns) == COLUMNS
    assert len(df.columns) == 20
    assert report["messages_parsed"] == 1


def test_android_12h():
    df, report = parse_text("01/06/2026, 9:02 am - Ali Raza: Hello world\n")
    assert len(df) == 1
    assert report["format_detected"] == "android-12h"
    assert df.iloc[0]["datetime"].strftime("%Y-%m-%d %H:%M") == "2026-06-01 09:02"
    assert df.iloc[0]["hour"] == 9
    assert df.iloc[0]["user"] == "User_01"
    assert df.iloc[0]["word_count"] == 2
    assert not df.iloc[0]["is_system"]


def test_android_24h():
    df, report = parse_text("01/06/2026, 21:02 - Ali Raza: Hello world\n")
    assert len(df) == 1
    assert report["format_detected"] == "android-24h"
    assert df.iloc[0]["hour"] == 21
    assert df.iloc[0]["datetime"].strftime("%Y-%m-%d %H:%M") == "2026-06-01 21:02"


def test_android_2_digit_year_maps_to_2000s():
    df, _ = parse_text("01/06/26, 9:02 am - Ali Raza: Hello\n")
    assert len(df) == 1
    assert df.iloc[0]["year"] == 2026
    assert df.iloc[0]["datetime"].strftime("%Y-%m-%d") == "2026-06-01"


def test_ios_bracket_with_seconds():
    df, report = parse_text("[01/06/26, 9:02:15 AM] Ali Raza: Hello world\n")
    assert len(df) == 1
    assert report["format_detected"] == "ios"
    assert df.iloc[0]["datetime"].strftime("%Y-%m-%d %H:%M:%S") == "2026-06-01 09:02:15"


def test_am_pm_case_insensitive():
    df, _ = parse_text(
        "01/06/2026, 9:02 AM - Ali Raza: Morning note\n"
        "01/06/2026, 9:03 Pm - Sara Khan: Evening note\n"
    )
    assert len(df) == 2
    assert df.iloc[0]["hour"] == 9
    assert df.iloc[1]["hour"] == 21


def test_u200e_leading_mark_line_parses():
    df, _ = parse_text("\u200e01/06/2026, 9:02 am - Ali Raza: Hello\n")
    assert len(df) == 1
    assert df.iloc[0]["hour"] == 9


def test_u202f_narrow_nbsp_before_ampm_parses():
    df, _ = parse_text("01/06/2026, 9:02\u202fam - Ali Raza: Hello\n")
    assert len(df) == 1
    assert df.iloc[0]["hour"] == 9


def test_u00a0_normalisation_parses():
    df, _ = parse_text("01/06/2026,\u00a09:02 am - Ali Raza: Hello\n")
    assert len(df) == 1
    assert df.iloc[0]["hour"] == 9


def test_multiline_continuation():
    df, report = parse_text(
        "01/06/2026, 9:02 am - Ali Raza: line one\n"
        "line two\n"
        "line three\n"
        "01/06/2026, 9:03 am - Sara Khan: reply\n"
    )
    assert len(df) == 2
    assert report["multiline_messages"] == 1
    assert report["continuation_lines"] == 2
    assert "line two" in df.iloc[0]["message"]
    assert "line three" in df.iloc[0]["message"]
    assert df.iloc[0]["word_count"] == 6  # line one / line two / line three


def test_added_sugar_and_left_early_stay_messages():
    df, report = parse_text(
        "01/06/2026, 9:02 am - Ali Raza: I added sugar\n"
        "01/06/2026, 9:03 am - Ali Raza: I left early today\n"
    )
    assert len(df) == 2
    assert report["system_messages"] == 0
    assert not df["is_system"].any()


def test_real_system_line_detected_as_system():
    df, report = parse_text(
        "01/06/2026, 9:02 am - Amritaa Sethi Mam Gfg added Rajat Rajput\n"
    )
    assert len(df) == 1
    assert report["system_messages"] == 1
    assert bool(df.iloc[0]["is_system"])
    assert df.iloc[0]["user"] == "group_notification"


def test_media_variants():
    df, report = parse_text(
        "01/06/2026, 9:02 am - Ali Raza: <Media omitted>\n"
        "01/06/2026, 9:03 am - Ali Raza: <image omitted>\n"
        "01/06/2026, 9:04 am - Ali Raza: <video omitted>\n"
        "01/06/2026, 9:05 am - Ali Raza: <GIF omitted>\n"
    )
    assert len(df) == 4
    assert report["media_messages"] == 4
    assert df["is_media"].all()
    assert (df["word_count"] == 0).all()


def test_deleted_variants_counted_separately():
    df, report = parse_text(
        "01/06/2026, 9:02 am - Ali Raza: This message was deleted\n"
        "01/06/2026, 9:03 am - Ali Raza: You deleted this message\n"
    )
    assert len(df) == 2
    # Only "This message was deleted" counts as deleted (EDA ground truth).
    assert report["deleted_messages"] == 1
    assert bool(df.iloc[0]["is_deleted"])
    assert df.iloc[0]["word_count"] == 0
    # "You deleted this message" is a self-deletion, counted separately.
    assert report["self_deleted_messages"] == 1
    assert not bool(df.iloc[1]["is_deleted"])


def test_phone_number_sender_is_anonymised():
    df, report = parse_text("01/06/2026, 9:02 am - +92 300 1234567: Hello\n")
    assert len(df) == 1
    assert report["senders"] == 1
    assert df.iloc[0]["user"] == "User_01"
    assert "+92" not in df.iloc[0]["message"]
    assert "300" not in df.iloc[0]["message"]


def test_sender_name_containing_colon_splits_on_first_colon():
    # Documented rule: split on the FIRST ": " after the date.
    df, _ = parse_text("01/06/2026, 9:02 am - Dr: Ali: Hello there\n")
    assert len(df) == 1
    assert df.iloc[0]["message"] == "Ali: Hello there"


def test_anonymisation_hides_sender_name():
    df, _ = parse_text("01/06/2026, 9:02 am - Ali Raza: Hello world\n")
    assert df.iloc[0]["user"] == "User_01"
    assert "Ali Raza" not in df.iloc[0]["message"]


def test_url_stripped_before_word_count():
    df, _ = parse_text(
        "01/06/2026, 9:02 am - Ali Raza: check https://example.com/page now\n"
    )
    assert df.iloc[0]["word_count"] == 2  # "check" + "now", URL excluded
    assert df.iloc[0]["url_count"] == 1
    assert bool(df.iloc[0]["has_url"])


def test_empty_input():
    df, report = parse_text("")
    assert len(df) == 0
    assert list(df.columns) == EXPECTED_COLUMNS
    assert report["messages_parsed"] == 0
    assert report["date_range"] is None
    assert any("empty" in w for w in report["warnings"])


def test_file_with_no_dated_lines():
    df, report = parse_text("hello world\njust some plain text\n")
    assert len(df) == 0
    assert list(df.columns) == EXPECTED_COLUMNS
    assert report["messages_parsed"] == 0
    assert report["unparseable_lines"] == 2
    assert any("no dated lines" in w for w in report["warnings"])


def test_date_order_detected_dd_mm_from_day_over_12():
    df, report = parse_text(
        "13/01/2026, 9:02 am - Ali Raza: First note\n"
        "14/01/2026, 9:03 am - Sara Khan: Second note\n"
    )
    assert report["date_order"] == "DD/MM"
    assert report["date_order_confidence"] == "high"
    assert df.iloc[0]["datetime"].day == 13
    assert df.iloc[0]["datetime"].month == 1


def test_date_order_detected_mm_dd_from_day_over_12():
    df, report = parse_text(
        "01/13/2026, 9:02 am - Ali Raza: First note\n"
        "01/14/2026, 9:03 am - Sara Khan: Second note\n"
    )
    assert report["date_order"] == "MM/DD"
    assert report["date_order_confidence"] == "high"
    assert df.iloc[0]["datetime"].day == 13
    assert df.iloc[0]["datetime"].month == 1


def test_fully_ambiguous_file_falls_back_to_dd_mm_with_warning():
    df, report = parse_text(
        "01/02/2026, 9:02 am - Ali Raza: First note\n"
        "03/04/2026, 9:03 am - Sara Khan: Second note\n"
    )
    assert report["date_order"] == "DD/MM"
    assert report["date_order_confidence"] == "low"
    assert any("ambiguous" in w for w in report["warnings"])
    # Fallback interprets 01/02 as 1 Feb, not 2 Jan.
    assert df.iloc[0]["datetime"].strftime("%Y-%m-%d") == "2026-02-01"


def test_encoding_fallback_latin1_bytes_parse_without_crash():
    data = b"01/06/2026, 9:02 am - Ali Raza: caf\xe9 test\n"
    df, report = parse_bytes(data, "chat.txt")
    assert len(df) == 1
    assert report["encoding"] == "latin-1"
    assert df.iloc[0]["word_count"] == 2


def test_dedupe_counts_reported_and_rows_kept():
    df, report = parse_text(
        "01/06/2026, 9:02 am - Ali Raza: same text\n"
        "01/06/2026, 9:02 am - Ali Raza: same text\n"
        "01/06/2026, 9:03 am - Sara Khan: same text\n"
    )
    assert len(df) == 3  # rows are NOT dropped
    assert report["exact_duplicate_rows"] == 1
    assert report["duplicate_message_texts"] == 2


# ---------------------------------------------------------------------------
# End-to-end on the real files (read-only; counts / dates only)
# ---------------------------------------------------------------------------

def test_e2e_android_real_file():
    if not ANDROID_FILE.exists():
        pytest.skip("real Android export not in repo (private data, git-ignored)")
    df, report = parse_file(ANDROID_FILE)
    assert len(df) == 13655
    assert report["messages_parsed"] == 13655
    assert report["senders"] == 154
    assert report["system_messages"] == 276
    assert report["media_messages"] == 687
    assert report["deleted_messages"] == 311
    assert report["exact_duplicate_rows"] == 122
    assert report["duplicate_message_texts"] == 3266
    assert report["date_range"] == ["2020-01-24 20:25:00", "2020-10-02 10:13:00"]
    assert report["unparseable_lines"] == 0
    assert list(df.columns) == EXPECTED_COLUMNS
    # Text messages = non-system, non-media, non-deleted; URLs stripped
    # before word counting (section 9), so 98,631 — not the EDA raw 99,622.
    text = df[~(df["is_system"] | df["is_media"] | df["is_deleted"])]
    assert len(text) == 12381
    assert int(text["word_count"].sum()) == 98631


def test_e2e_kamya_real_file():
    if not KAMYA_FILE.exists():
        pytest.skip("real Kamya iOS export not in repo (private data, git-ignored)")
    df, report = parse_file(KAMYA_FILE)
    # EDA summary said 5,057, but the pipeline measured 5,414: 357 dated
    # lines start with U+200E and were missed by the Phase 3 count.
    assert len(df) == 5414
    assert report["messages_parsed"] == 5414
    assert report["deleted_messages"] == 220
    assert report["unparseable_lines"] == 0
    assert report["format_detected"] == "ios"


def test_e2e_sample_chat():
    df, report = parse_file(SAMPLE_FILE)
    assert len(df) == 29
    assert report["messages_parsed"] == 29
    assert report["senders"] == 4
