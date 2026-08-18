from voice import normalize_for_tts, normalize_stt_transcript, summarize_for_speech


def test_normalize_stt_transcript_fixes_error_codes() -> None:
    assert normalize_stt_transcript("Siemens xray error E 47 no image") == (
        "Siemens xray error E-47 no image"
    )
    assert normalize_stt_transcript("error e47 on tube") == "error E-47 on tube"


def test_normalize_for_tts_expands_technical_tokens() -> None:
    spoken = normalize_for_tts("Error E-47 at 12 V and 80 kV / 5 mA")
    assert "forty seven" in spoken.lower()
    assert "kilovolts" in spoken
    assert "milliamps" in spoken
    assert "12 volts" in spoken


def test_summarize_for_speech_limits_lines() -> None:
    answer = "\n".join(f"Line {index}" for index in range(1, 12))
    summary = summarize_for_speech(answer)
    assert summary.count("Line") <= 6
