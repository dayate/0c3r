import os
import shutil
import threading

# @include job_state.py
sanitize_no_proxy()

import gradio as gr

BLUR_CHOICES = [
    ("V0 - tanpa blur (paling cepat)", "none"),
    ("Static - 1 band blur", "static"),
    ("Dynamic - box per segmen", "dynamic"),
]
POLL_SECONDS = 2
STAGES = ["extract", "ocr", "whisper", "translate", "render"]

_JOB_STATE = JobState()


def _set_job(**kw):
    _JOB_STATE.update(**kw)


def _job_snapshot():
    return _JOB_STATE.snapshot()


def _list_episodes():
    return list_video_files(EPISODES_DIR)


def _result_paths(stem):
    srt = os.path.join(PER_EP_DIR, f"{stem}_id.srt")
    mp4 = os.path.join(HARDSUB_EP_DIR, f"{stem}_id_hardsub.mp4")
    return srt, mp4


def _run_job(profile, blur, selected, uploaded_path):
    global BLUR_MODE
    _set_job(running=True, done=False, error=None, finished=[],
             srt=None, mp4=None, episode=None,
             stage="menyiapkan", message="Menerapkan profil...")
    try:
        apply_notebook_profile(profile, preserve_overrides=True)
        BLUR_MODE = blur
        ep_dir = resolve_existing_path(EPISODES_DIR) if callable(globals().get("resolve_existing_path")) else EPISODES_DIR

        videos = []
        if uploaded_path:
            os.makedirs(ep_dir, exist_ok=True)
            dst = os.path.join(ep_dir, os.path.basename(uploaded_path))
            if os.path.abspath(uploaded_path) != os.path.abspath(dst):
                shutil.copy2(uploaded_path, dst)
            videos.append(dst)
        for name in (selected or []):
            videos.append(os.path.join(ep_dir, name))
        if not videos:
            raise RuntimeError("tidak ada episode dipilih / tidak ada file upload.")

        for idx, vid_path in enumerate(videos, 1):
            stem = os.path.splitext(os.path.basename(vid_path))[0]
            _set_job(episode=stem)
            for stage in STAGES:
                if stage == "ocr" and globals().get("PARALLEL_OCR_WHISPER", False):
                    continue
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
    except Exception as e:
        _set_job(stage="gagal", error=str(e), message=f"GAGAL: {e}")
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
    return "Job dimulai di background. Progress diperbarui otomatis."


def _refresh_status():
    j = _job_snapshot()
    status = f"Tahap: {j['stage']}\n{j['message']}"
    if j["error"]:
        status += f"\nError: {j['error']}"
    if j["finished"]:
        status += f"\nSelesai: {', '.join(j['finished'])}"
    return status, j["mp4"], j["srt"], j["mp4"]


def build_gradio_app():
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


def _allowed_launch_paths():
    cands = [EPISODES_DIR, BASE_OUT_DIR, globals().get("DUANJU_ROOT")]
    for _p in (PROFILES.values() if isinstance(PROFILES, dict) else ()):
        if isinstance(_p, dict):
            cands.extend([_p.get("episodes_dir"), _p.get("base_out_dir")])
    out = []
    for p in cands:
        if p and p not in out:
            out.append(p)
    return out


demo = build_gradio_app()
if globals().get("GRADIO_AUTOLAUNCH", True):
    demo.launch(share=False, allowed_paths=_allowed_launch_paths())
