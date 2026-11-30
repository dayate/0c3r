#!/usr/bin/env python3
"""Suba — GUI Gradio standalone untuk PC lokal.

Lapisan depan saja: TIDAK ada pipeline kedua. Semua kerja berat tetap
dikerjakan fungsi inti local_pipeline:
    lp.apply_profile(nama_profil)          -> terapkan profil profiles.yaml
    lp.process_episode(vid_path, render=True)  -> OCR+Whisper+translate+render
        (resume/fingerprint ditangani process_episode sendiri; GUI tidak
        menimpa/menghapus checkpoint apa pun)

Rantai translate sudah fixed (llama -> Gemini -> step) dan TIDAK ada
pilihan translate di GUI ini.

Job panjang (OCR + Whisper bisa menit) jalan di thread background supaya
UI tidak nge-freeze: tombol Run langsung kembali, status/progress
diperbarui lewat polling (gr.Timer tiap 2 detik) yang membaca file hasil
di per_episode dir (*_ocr.json = OCR selesai, *_id.srt = translate
selesai, *_id_hardsub.mp4 = render selesai) + ekor log.txt.

Privasi: share=False (tidak pernah ada link publik Gradio). API key
(CF_API_TOKEN / GEMINI_API_KEY / TIPROUTER_API_KEY) TIDAK PERNAH ditulis
di UI/kode — dibaca local_pipeline dari environment seperti biasa.

Jalankan:  python gradio_app.py
Lalu buka http://127.0.0.1:7860 di browser.
"""

import glob
import os
import shutil
import sys
import threading
import time

# --- Sanitasi NO_PROXY SEBELUM import gradio ---------------------------
# httpx (dipakai Gradio saat import) membaca NO_PROXY dan gagal total
# kalau ada entri IPv6 apa pun — telanjang "::1", "[::1]", maupun bentuk
# penuh (ada di env beberapa VM/sandbox):
#   httpx.InvalidURL: Invalid port: ':1]'
# Entri IPv6 dibuang; entri normal (localhost, 127.0.0.1, host:port)
# dipertahankan. Di PC/Colab biasa variabel ini tidak bermasalah, jadi
# sanitasi ini no-op di sana.
def _sanitize_no_proxy():
    for _key in ("NO_PROXY", "no_proxy"):
        _val = os.environ.get(_key)
        if not _val:
            continue
        _kept = []
        for _part in _val.split(","):
            _part = _part.strip()
            if not _part:
                continue
            # IPv6 apa pun (telanjang "::1", "[::1]", maupun bentuk penuh)
            # membuat httpx 0.29 gagal parse NO_PROXY saat import gradio
            # ("Invalid port: ':1]'" — "[::1]" dan "[fd8b:...::1]" pun kena).
            # Buang semua entri ber-":" kecuali host:port biasa
            # (satu ":" + port angka). Di PC/Colab biasa variabel ini tidak
            # bermasalah, jadi sanitasi ini no-op di sana.
            _pieces = _part.split(":")
            if len(_pieces) > 2:
                continue
            if len(_pieces) == 2 and not _pieces[1].isdigit():
                continue
            _kept.append(_part)
        os.environ[_key] = ",".join(_kept)


_sanitize_no_proxy()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import local_pipeline as lp  # noqa: E402  (butuh BASE_DIR di sys.path dulu)

import gradio as gr  # noqa: E402

VIDEO_EXTS = (".mp4", ".mkv", ".webm", ".mov", ".avi")
# Label blur: V0 = tanpa blur (default keputusan operator 2026-11-28).
BLUR_CHOICES = [
    ("V0 - tanpa blur (paling cepat)", "none"),
    ("Static - 1 band blur", "static"),
    ("Dynamic - box per segmen", "dynamic"),
]
POLL_SECONDS = 2


# ──────────────────────── state job (dibagi thread ↔ UI) ──────────────
_JOB = {
    "running": False,
    "stage": "idle",
    "message": "Belum ada job. Pilih episode lalu tekan Run.",
    "log_tail": "",
    "error": None,
    "done": False,
    "episode": None,   # stem episode terakhir yang selesai
    "srt": None,       # path *_id.srt terakhir
    "mp4": None,       # path *_id_hardsub.mp4 terakhir
    "finished": [],    # stem episode yang selesai di job ini
}
_JOB_LOCK = threading.Lock()


def _set_job(**kw):
    with _JOB_LOCK:
        _JOB.update(kw)


def _job_snapshot():
    with _JOB_LOCK:
        return dict(_JOB)


# ──────────────────────── helper path ──────────────────────────────────
def list_episodes():
    """Nama file video di folder input profil aktif (lp.INPUT_DIR)."""
    try:
        paths = [p for p in glob.glob(os.path.join(lp.INPUT_DIR, "*"))
                 if p.lower().endswith(VIDEO_EXTS)]
    except Exception:
        return []
    paths.sort(key=lambda p: os.path.basename(p).lower())
    return [os.path.basename(p) for p in paths]


def result_paths(stem):
    """(path SRT ID, path MP4 hardsub) untuk satu episode."""
    srt = os.path.join(lp.PER_EP_DIR, f"{stem}_id.srt")
    mp4 = os.path.join(lp.HARDSUB_DIR, f"{stem}_id_hardsub.mp4")
    return srt, mp4


def _log_tail(n_lines=25):
    try:
        with open(lp.LOG_FILE, encoding="utf-8", errors="replace") as f:
            lines = f.read().splitlines()
        return "\n".join(lines[-n_lines:])
    except Exception:
        return ""


def _stage_from_files(stem):
    """Tebak tahap dari file hasil yang sudah ada (dipakai polling)."""
    ocr_json = os.path.join(lp.PER_EP_DIR, f"{stem}_ocr.json")
    srt, mp4 = result_paths(stem)
    if os.path.exists(mp4) and os.path.getsize(mp4) > 0:
        return "render selesai"
    if os.path.exists(srt):
        return "translate selesai - render berjalan"
    if os.path.exists(ocr_json):
        return "OCR selesai - Whisper/translate berjalan"
    return "OCR/Whisper berjalan"


# ──────────────────────── worker (thread background) ───────────────────
def _run_job(profile, blur, selected, uploaded_path):
    """Jalankan semua episode terpilih. Jalan di thread sendiri."""
    _set_job(running=True, done=False, error=None, finished=[],
             srt=None, mp4=None, episode=None,
             stage="menyiapkan", message="Menerapkan profil...")
    try:
        lp.apply_profile(profile)
        # Profil lokal HANYA rapidocr1-cpu (sama seperti penolakan di
        # local_pipeline.main): profil colab/kaggle butuh GPU + onnxruntime-gpu.
        if lp.OCR_ENGINE != "rapidocr1-cpu":
            raise RuntimeError(
                f"profil '{profile}' pakai mesin OCR '{lp.OCR_ENGINE}', "
                "tapi pipeline lokal hanya mendukung rapidocr1-cpu. "
                "Pilih profil pc / vm / instabox untuk PC lokal.")
        # apply_profile() menimpa BLUR_MODE dari profil, jadi pilihan blur
        # GUI diterapkan SETELAH profil (menang atas profil).
        lp.BLUR_MODE = blur

        videos = []
        if uploaded_path:
            os.makedirs(lp.INPUT_DIR, exist_ok=True)
            dst = os.path.join(lp.INPUT_DIR, os.path.basename(uploaded_path))
            if os.path.abspath(uploaded_path) != os.path.abspath(dst):
                shutil.copy2(uploaded_path, dst)
            videos.append(dst)
        for name in (selected or []):
            videos.append(os.path.join(lp.INPUT_DIR, name))
        if not videos:
            raise RuntimeError("tidak ada episode dipilih / tidak ada file upload.")

        for idx, vid_path in enumerate(videos, 1):
            stem = os.path.splitext(os.path.basename(vid_path))[0]
            _set_job(episode=stem, stage="memproses",
                     message=f"[{idx}/{len(videos)}] {stem} - OCR/Whisper berjalan...")

            # process_episode monolitik: jalan di thread worker-nya sendiri
            # supaya thread ini bisa polling file hasil + log sambil jalan.
            worker_err = []

            def _worker():
                try:
                    lp.process_episode(vid_path, render=True)
                except Exception as e:  # noqa: BLE001 - diteruskan ke state
                    worker_err.append(e)

            t = threading.Thread(target=_worker, daemon=True)
            t.start()
            while t.is_alive():
                t.join(timeout=POLL_SECONDS)
                _set_job(stage=_stage_from_files(stem),
                         message=f"[{idx}/{len(videos)}] {stem} - "
                                 f"{_stage_from_files(stem)}",
                         log_tail=_log_tail())
            if worker_err:
                raise worker_err[0]

            srt, mp4 = result_paths(stem)
            _set_job(srt=srt if os.path.exists(srt) else None,
                     mp4=mp4 if os.path.exists(mp4) else None,
                     finished=_job_snapshot()["finished"] + [stem],
                     log_tail=_log_tail())

        _set_job(stage="selesai",
                 message=f"Selesai: {len(videos)} episode "
                         f"({', '.join(_job_snapshot()['finished'])}).",
                 done=True, log_tail=_log_tail())
    except Exception as e:  # noqa: BLE001 - tampilkan ke UI, jangan crash app
        _set_job(stage="gagal", error=str(e),
                 message=f"GAGAL: {e}", log_tail=_log_tail())
    finally:
        _set_job(running=False)


def _start_run(profile, blur, selected, uploaded):
    """Handler tombol Run: mulai thread, langsung kembali (UI tidak blok)."""
    if _job_snapshot()["running"]:
        return "Job masih berjalan, tunggu sampai selesai dulu."
    if not selected and not uploaded:
        return "Pilih minimal 1 episode dari folder, atau upload video baru."
    threading.Thread(target=_run_job,
                     args=(profile, blur, list(selected or []),
                           uploaded if isinstance(uploaded, str) else None),
                     daemon=True).start()
    return "Job dimulai di background. Status + log diperbarui otomatis."


def _refresh_status():
    """Dipanggil gr.Timer tiap POLL_SECONDS detik: tampilkan state job."""
    j = _job_snapshot()
    status = f"Tahap: {j['stage']}\n{j['message']}"
    if j["error"]:
        status += f"\nError: {j['error']}"
    return status, j["log_tail"], j["mp4"], j["srt"], j["mp4"]


# ──────────────────────── bangun app ───────────────────────────────────
def _profile_choices():
    try:
        profiles = lp.load_profiles()
        names = sorted(profiles)
    except Exception:
        names = ["pc", "vm", "instabox", "colab", "kaggle"]
    return names


def build_app():
    """Bangun dan kembalikan gr.Blocks. TIDAK launch (bisa diimpor/diuji)."""
    profiles = _profile_choices()
    default_profile = lp.PROFILE if lp.PROFILE in profiles else "pc"

    with gr.Blocks(title="Suba - Hardsub Mandarin ke Indonesia") as demo:
        gr.Markdown("# Suba — Hardsub Mandarin → Indonesia")
        gr.Markdown(
            "Rantai translate fixed: llama → Gemini → step. "
            "Job jalan di background; halaman ini tetap responsif selama "
            "OCR + Whisper berjalan (bisa menit per episode)."
        )
        with gr.Row():
            with gr.Column(scale=1):
                profile_dd = gr.Dropdown(
                    choices=profiles, value=default_profile,
                    label="Profil (profiles.yaml)")
                blur_radio = gr.Radio(
                    choices=BLUR_CHOICES, value="none",
                    label="Blur teks Mandarin asli")
                ep_dd = gr.Dropdown(
                    choices=list_episodes(), multiselect=True,
                    label="Episode dari folder input (bisa pilih banyak)")
                refresh_btn = gr.Button("🔄 Refresh daftar episode", size="sm")
                upload = gr.File(
                    label="…atau upload video baru (disalin ke folder input)",
                    file_types=["video"], type="filepath")
                run_btn = gr.Button("▶ RUN", variant="primary", size="lg")
                status_box = gr.Textbox(
                    label="Status", lines=3, interactive=False)
            with gr.Column(scale=1):
                log_box = gr.Textbox(
                    label="Log (ekor log.txt)", lines=12, interactive=False)
                video_out = gr.Video(label="Preview - MP4 hardsub")
                srt_out = gr.File(label="Unduh SRT Indonesia (.srt)")
                mp4_out = gr.File(label="Unduh MP4 hardsub (.mp4)")

        refresh_btn.click(fn=lambda: gr.update(choices=list_episodes()),
                          outputs=ep_dd)
        run_btn.click(fn=_start_run,
                      inputs=[profile_dd, blur_radio, ep_dd, upload],
                      outputs=status_box)
        timer = gr.Timer(value=POLL_SECONDS)
        timer.tick(fn=_refresh_status,
                   outputs=[status_box, log_box, video_out, srt_out, mp4_out])

    demo.queue()
    return demo


if __name__ == "__main__":
    demo = build_app()
    demo.launch(share=False, server_name="127.0.0.1", server_port=7860,
                allowed_paths=[lp.INPUT_DIR, lp.OUTPUT_DIR])
