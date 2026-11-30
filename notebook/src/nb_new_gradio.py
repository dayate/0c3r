"""Cell 10 — GUI Gradio untuk Suba (satu cell utuh, tempel apa adanya).

GUI hanya lapisan depan: TIDAK ada pipeline kedua. Per episode terpilih,
fungsi inti notebook yang sudah ada dipanggil berurutan:
    extract_episode -> ocr_episode -> whisper_episode
    -> translate_episode -> render_episode
Resume/fingerprint ditangani fungsi-fungsi itu sendiri; GUI tidak menimpa
atau menghapus checkpoint apa pun.

Rantai translate sudah fixed (llama -> Gemini -> step) dan TIDAK ada
pilihan translate di GUI ini. Key (CF_API_TOKEN / GEMINI_API_KEY /
TIPROUTER_API_KEY) dibaca dari Colab Secrets seperti biasa — kode cell
ini TIDAK PERNAH menyentuh key.

share=False: jangan pernah buat link publik Gradio. Tool pribadi,
privasi dijaga. Job panjang (OCR + Whisper bisa menit) jalan di thread
background + demo.queue(), jadi UI tidak nge-freeze; progress per tahap
diperbarui lewat polling (gr.Timer).

Cell ini diletakkan SETELAH cell render, karena memakai fungsi
per-episode + variabel config dari cell-cell sebelumnya (EPISODES_DIR,
PER_EP_DIR, HARDSUB_EP_DIR, PROFILE, PROFILES, apply_notebook_profile,
BLUR_MODE). Launch dijaga flag GRADIO_AUTOLAUNCH supaya cell bisa
di-exec/dites tanpa launch (set GRADIO_AUTOLAUNCH=False sebelum exec).
"""

import glob
import os
import shutil
import threading
import time

# --- Sanitasi NO_PROXY SEBELUM import gradio ---------------------------
# httpx (dipakai Gradio saat import) membaca NO_PROXY dan gagal total
# kalau ada entri IPv6 apa pun — telanjang "::1", "[::1]", maupun bentuk
# penuh (ada di env beberapa VM/sandbox):
# httpx.InvalidURL: Invalid port: ':1]'
# Entri IPv6 dibuang; entri normal dipertahankan. Di Colab biasa
# ini no-op.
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
            # (satu ":" + port angka). Di Colab biasa ini no-op.
            _pieces = _part.split(":")
            if len(_pieces) > 2:
                continue
            if len(_pieces) == 2 and not _pieces[1].isdigit():
                continue
            _kept.append(_part)
        os.environ[_key] = ",".join(_kept)


_sanitize_no_proxy()

import gradio as gr

VIDEO_EXTS = (".mp4", ".mkv", ".webm", ".mov", ".avi")
# Label blur: V0 = tanpa blur (default keputusan operator 2026-11-28).
BLUR_CHOICES = [
    ("V0 - tanpa blur (paling cepat)", "none"),
    ("Static - 1 band blur", "static"),
    ("Dynamic - box per segmen", "dynamic"),
]
POLL_SECONDS = 2
# Tahap berurutan per episode (dipakai status + progress).
STAGES = ["extract", "ocr", "whisper", "translate", "render"]

# ── state job (dibagi thread worker ↔ UI) ──
_JOB = {
    "running": False,
    "stage": "idle",
    "message": "Belum ada job. Pilih episode lalu tekan Run.",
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


def _list_episodes():
    """Nama file video di folder episode Drive (EPISODES_DIR)."""
    try:
        paths = [p for p in glob.glob(os.path.join(EPISODES_DIR, "*"))
                 if p.lower().endswith(VIDEO_EXTS)]
    except Exception:
        return []
    paths.sort(key=lambda p: os.path.basename(p).lower())
    return [os.path.basename(p) for p in paths]


def _result_paths(stem):
    """(path SRT ID, path MP4 hardsub) untuk satu episode."""
    srt = os.path.join(PER_EP_DIR, f"{stem}_id.srt")
    mp4 = os.path.join(HARDSUB_EP_DIR, f"{stem}_id_hardsub.mp4")
    return srt, mp4


def _run_job(profile, blur, selected, uploaded_path):
    """Jalankan semua episode terpilih. Jalan di thread background.

    Urutan per episode: extract -> ocr -> whisper -> translate -> render.
    BLUR_MODE diset SETELAH apply_notebook_profile, karena fungsi itu
    menimpa BLUR_MODE dari profil (defaults profiles.yaml: none) — jadi
    pilihan blur GUI harus menang atas profil.
    """
    global BLUR_MODE
    _set_job(running=True, done=False, error=None, finished=[],
             srt=None, mp4=None, episode=None,
             stage="menyiapkan", message="Menerapkan profil...")
    try:
        apply_notebook_profile(profile)
        BLUR_MODE = blur

        videos = []
        if uploaded_path:
            # Upload browser disimpan ke EPISODES_DIR supaya flow
            # berikutnya sama persis dengan episode yang sudah di Drive.
            os.makedirs(EPISODES_DIR, exist_ok=True)
            dst = os.path.join(EPISODES_DIR, os.path.basename(uploaded_path))
            if os.path.abspath(uploaded_path) != os.path.abspath(dst):
                shutil.copy2(uploaded_path, dst)
            videos.append(dst)
        for name in (selected or []):
            videos.append(os.path.join(EPISODES_DIR, name))
        if not videos:
            raise RuntimeError("tidak ada episode dipilih / tidak ada file upload.")

        for idx, vid_path in enumerate(videos, 1):
            stem = os.path.splitext(os.path.basename(vid_path))[0]
            _set_job(episode=stem)
            # Tiap tahap memanggil fungsi inti notebook yang sudah ada.
            # Tahap dilewati fungsi itu sendiri kalau checkpoint-nya sudah
            # ada dan fingerprint cocok (resume), jadi Run ulang itu aman.
            for stage in STAGES:
                _set_job(stage=stage,
                         message=f"[{idx}/{len(videos)}] {stem} - {stage}...")
                if stage == "extract":
                    extract_episode(vid_path, idx, len(videos))
                elif stage == "ocr":
                    ocr_episode(vid_path, idx, len(videos))
                elif stage == "whisper":
                    whisper_episode(vid_path, idx, len(videos))
                elif stage == "translate":
                    translate_episode(vid_path, idx, len(videos))
                elif stage == "render":
                    render_episode(vid_path, idx, len(videos))
            srt, mp4 = _result_paths(stem)
            _set_job(srt=srt if os.path.exists(srt) else None,
                     mp4=mp4 if os.path.exists(mp4) else None,
                     finished=_job_snapshot()["finished"] + [stem])

        _set_job(stage="selesai",
                 message=f"Selesai: {len(videos)} episode "
                         f"({', '.join(_job_snapshot()['finished'])}).",
                 done=True)
    except Exception as e:  # tampilkan ke UI, jangan crash cell
        _set_job(stage="gagal", error=str(e), message=f"GAGAL: {e}")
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
    return "Job dimulai di background. Progress diperbarui otomatis."


def _refresh_status():
    """Dipanggil gr.Timer tiap POLL_SECONDS detik: tampilkan state job."""
    j = _job_snapshot()
    status = f"Tahap: {j['stage']}\n{j['message']}"
    if j["error"]:
        status += f"\nError: {j['error']}"
    if j["finished"]:
        status += f"\nSelesai: {', '.join(j['finished'])}"
    return status, j["mp4"], j["srt"], j["mp4"]


def build_gradio_app():
    """Bangun dan kembalikan gr.Blocks. TIDAK launch (bisa dipanggil dites)."""
    profiles = [p for p in ("colab", "kaggle") if p in PROFILES] \
        or sorted(PROFILES)
    default_profile = PROFILE if PROFILE in profiles else profiles[0]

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
                    label="Profil")
                blur_radio = gr.Radio(
                    choices=BLUR_CHOICES,
                    value=globals().get("BLUR_MODE", "none"),
                    label="Blur teks Mandarin asli")
                ep_dd = gr.Dropdown(
                    choices=_list_episodes(), multiselect=True,
                    label="Episode dari folder Drive (bisa pilih banyak)")
                refresh_btn = gr.Button("🔄 Refresh daftar episode", size="sm")
                upload = gr.File(
                    label="…atau upload video baru (disimpan ke folder episode)",
                    file_types=["video"], type="filepath")
                run_btn = gr.Button("▶ RUN", variant="primary", size="lg")
                status_box = gr.Textbox(
                    label="Status (tahap: extract / ocr / whisper / "
                          "translate / render)",
                    lines=4, interactive=False)
            with gr.Column(scale=1):
                video_out = gr.Video(label="Preview - MP4 hardsub")
                srt_out = gr.File(label="Unduh SRT Indonesia (.srt)")
                mp4_out = gr.File(label="Unduh MP4 hardsub (.mp4)")

        refresh_btn.click(fn=lambda: gr.update(choices=_list_episodes()),
                          outputs=ep_dd)
        run_btn.click(fn=_start_run,
                      inputs=[profile_dd, blur_radio, ep_dd, upload],
                      outputs=status_box)
        timer = gr.Timer(value=POLL_SECONDS)
        timer.tick(fn=_refresh_status,
                   outputs=[status_box, video_out, srt_out, mp4_out])

    demo.queue()
    return demo


demo = build_gradio_app()
if globals().get("GRADIO_AUTOLAUNCH", True):
    demo.launch(share=False, allowed_paths=[EPISODES_DIR, BASE_OUT_DIR])
