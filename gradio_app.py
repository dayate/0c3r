import os
import shutil
import sys
import threading

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)
_SHARED_PARENT = os.path.join(BASE_DIR, "notebook", "src")
if _SHARED_PARENT not in sys.path:
    sys.path.insert(0, _SHARED_PARENT)

from shared.job_state import JobState, VIDEO_EXTS, list_video_files, sanitize_no_proxy

sanitize_no_proxy()

import local_pipeline as lp
import gradio as gr

BLUR_CHOICES = [
    ("V0 - tanpa blur (paling cepat)", "none"),
    ("Static - 1 band blur", "static"),
    ("Dynamic - box per segmen", "dynamic"),
]
POLL_SECONDS = 2

_JOB_STATE = JobState()


def _set_job(**kw):
    _JOB_STATE.update(**kw)


def _job_snapshot():
    return _JOB_STATE.snapshot()


def list_episodes():
    return list_video_files(lp.INPUT_DIR)


def result_paths(stem):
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
    ocr_json = os.path.join(lp.PER_EP_DIR, f"{stem}_ocr.json")
    srt, mp4 = result_paths(stem)
    if os.path.exists(mp4) and os.path.getsize(mp4) > 0:
        return "render selesai"
    if os.path.exists(srt):
        return "translate selesai - render berjalan"
    if os.path.exists(ocr_json):
        return "OCR selesai - Whisper/translate berjalan"
    return "OCR/Whisper berjalan"


def _run_job(profile, blur, selected, uploaded_path):
    _set_job(running=True, done=False, error=None, finished=[],
             srt=None, mp4=None, episode=None,
             stage="menyiapkan", message="Menerapkan profil...")
    try:
        lp.apply_profile(profile)
        if lp.OCR_ENGINE != "rapidocr1-cpu":
            raise RuntimeError(
                f"profil '{profile}' pakai mesin OCR '{lp.OCR_ENGINE}', "
                "tapi pipeline lokal hanya mendukung rapidocr1-cpu. "
                "Pilih profil pc / vm / instabox untuk PC lokal.")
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

            worker_err = []

            def _worker():
                try:
                    lp.process_episode(vid_path, render=True)
                except Exception as e:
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
    except Exception as e:
        _set_job(stage="gagal", error=str(e),
                 message=f"GAGAL: {e}", log_tail=_log_tail())
    finally:
        _set_job(running=False)


def _start_run(profile, blur, selected, uploaded):
    if not selected and not uploaded:
        return "Pilih minimal 1 episode dari folder, atau upload video baru."
    if not _JOB_STATE.try_start(
        done=False, error=None, finished=[], srt=None, mp4=None,
        episode=None, stage="menyiapkan", message="Memulai job...",
    ):
        return "Job masih berjalan, tunggu sampai selesai dulu."
    threading.Thread(target=_run_job,
                     args=(profile, blur, list(selected or []),
                           uploaded if isinstance(uploaded, str) else None),
                     daemon=True).start()
    return "Job dimulai di background. Status + log diperbarui otomatis."


def _refresh_status():
    j = _job_snapshot()
    status = f"Tahap: {j['stage']}\n{j['message']}"
    if j["error"]:
        status += f"\nError: {j['error']}"
    return status, j["log_tail"], j["mp4"], j["srt"], j["mp4"]


def _profile_choices():
    try:
        profiles = lp.load_profiles()
        names = sorted(
            k for k, v in profiles.items()
            if (v or {}).get("ocr_engine", "rapidocr1-cpu") == "rapidocr1-cpu"
        )
        if names:
            return names
    except Exception:
        pass
    return ["pc", "vm", "instabox"]


def build_app():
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
