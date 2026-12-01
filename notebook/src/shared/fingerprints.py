def ocr_fingerprint():
    """Fingerprint konfigurasi OCR untuk validasi cache/resume per chunk dan episode."""
    # roi harus list (bukan tuple) supaya sama setelah JSON round-trip.
    return {
        "profile": globals().get("PROFILE", "colab"),
        "ocr": globals().get("OCR_ENGINE", "rapidocr3-gpu"),
        "fps": FPS,
        "roi": list(ROI),
        "min_conf": MIN_CONF,
        "upscale": UPSCALE,
        "max_width": MAX_WIDTH,
        "gate": TEXT_GATE,
        "gate_min": TEXT_GATE_MIN_BRIGHT,
        "dedupe": float(globals().get("FRAME_DEDUPE_THRESHOLD", 2.0)),
        "batch": BATCH_SIZE,
    }


def whisper_fingerprint():
    """Fingerprint konfigurasi Whisper + fusi + re-scan untuk validasi resume."""
    return {
        "profile": globals().get("PROFILE", "colab"),
        "model": WHISPER_MODEL,
        "lang": WHISPER_LANG,
        "vad_mode": "per-chunk",
        "condition_on_previous_text": False,
        "temperature": globals().get("WHISPER_TEMPERATURES", [0.0, 0.2, 0.4]),
        "beam_size": WHISPER_BEAM,
        "word_timestamps": True,
        "no_speech_max": globals().get("NO_SPEECH_MAX", 0.5),
        "drop_repeat_asr": globals().get("DROP_REPEAT_ASR", 3),
        "drop_failed_asr": 1,
        "chunk_seconds": CHUNK_SECONDS,
        "rescan_step": RESCAN_STEP,
        "rescan_pad": RESCAN_PAD,
        "rescan_upscale": RESCAN_UPSCALE,
        "rescan_min_dur": RESCAN_MIN_DUR,
        "credit_filter": 1,
    }

