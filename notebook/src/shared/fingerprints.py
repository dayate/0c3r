def ocr_fingerprint():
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
        "multi_subtitle": bool(globals().get("MULTI_SUBTITLE", False)),
        "namecard_mode": str(globals().get("NAMECARD_MODE", "drop")),
        "dialog_band": list(globals().get("DIALOG_BAND")) if globals().get("DIALOG_BAND") else None,
        "overlay_roi": list(globals().get("OVERLAY_ROI")) if globals().get("OVERLAY_ROI") else None,
        "dialog_band_strict": 2,
    }


def whisper_fingerprint():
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
        "prompt_leak_filter": 1,
        "track_aware": 1,
    }
