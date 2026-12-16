# @include series_sync.py
# @include media.py
# @include batch_runner.py


def _is_batch_interactive():
    fn = globals().get("_is_interactive_notebook")
    if callable(fn):
        return fn()
    try:
        from IPython import get_ipython
        ip = get_ipython()
        return ip is not None and "IPKernelApp" in getattr(ip, "config", {})
    except Exception:
        return False


def build_batch_ui():
    if not _is_batch_interactive():
        return None
    try:
        import ipywidgets as widgets
        from IPython.display import display
    except Exception:
        return None

    if not globals().get("_SERIES_ENTRIES") and callable(globals().get("sync_all_series")):
        sync_all_series(quiet=True)

    w_header = widgets.HTML()
    w_select = widgets.SelectMultiple(
        options=[],
        value=(),
        rows=7,
        description="Series:",
        style={"description_width": "60px"},
        layout=widgets.Layout(width="100%"),
    )
    w_order = widgets.Dropdown(
        options=[
            ("Per Series urut penuh (series_first — hemat disk)", "series_first"),
            ("Per Tahap bergantian (stage_first)", "stage_first"),
        ],
        value=globals().get("BATCH_ORDER", "series_first")
        if globals().get("BATCH_ORDER") in BATCH_VALID_ORDERS else "series_first",
        description="Urutan:",
        style={"description_width": "60px"},
        layout=widgets.Layout(width="100%"),
    )

    cur_stages = set(normalize_batch_stages(globals().get("BATCH_STAGES")))
    stage_checks = {
        stg: widgets.Checkbox(
            value=(stg in cur_stages),
            description=stg,
            indent=False,
            layout=widgets.Layout(width="auto"),
        )
        for stg in BATCH_ALL_STAGES
    }
    w_retry = widgets.Checkbox(
        value=bool(globals().get("BATCH_AUTO_RETRY", True)),
        description="Auto-Retry 1x sebelum Merge",
        indent=False,
    )
    w_clean = widgets.Checkbox(
        value=bool(globals().get("BATCH_CLEAN_LOCAL", True)),
        description="Bersihkan salinan lokal setelah Render",
        indent=False,
    )

    btn_active = widgets.Button(description="Pilih Semua Aktif", button_style="info", layout=widgets.Layout(width="auto"))
    btn_all = widgets.Button(description="Pilih Semua", layout=widgets.Layout(width="auto"))
    btn_clear = widgets.Button(description="Kosongkan", layout=widgets.Layout(width="auto"))
    btn_sync = widgets.Button(description="Sync & Refresh", icon="refresh", layout=widgets.Layout(width="auto"))
    btn_run = widgets.Button(description="Jalankan Batch", button_style="success", icon="play", layout=widgets.Layout(width="180px"))
    w_out = widgets.Output()

    def _valid_entries():
        return [e for e in (globals().get("_SERIES_ENTRIES") or []) if not e.get("conflict")]

    def _render_header():
        entries = globals().get("_SERIES_ENTRIES") or []
        c_prog = sum(1 for e in entries if e.get("status") == "ON-PROGRESS")
        c_wait = sum(1 for e in entries if e.get("status") == "WAITING")
        c_done = sum(1 for e in entries if e.get("status") == "DONE")
        w_header.value = (
            "<div style='display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:8px'>"
            "<span style='font-size:13.5px;font-weight:600'>Batch Mode Auto-Run</span>"
            "<span style='font-size:12px'>"
            f"<span style='padding:2px 7px;border-radius:4px;background:rgba(243,156,18,0.18);margin-right:4px'>ON-PROGRESS: <b>{c_prog}</b></span>"
            f"<span style='padding:2px 7px;border-radius:4px;background:rgba(52,152,219,0.18);margin-right:4px'>WAITING: <b>{c_wait}</b></span>"
            f"<span style='padding:2px 7px;border-radius:4px;background:rgba(39,174,96,0.18)'>DONE: <b>{c_done}</b></span>"
            "</span></div>"
        )

    def _populate(select_active=False):
        _render_header()
        valid = _valid_entries()
        w_select.options = [(e["label"], e["key"]) for e in valid]
        if select_active:
            w_select.value = tuple(
                e["key"] for e in valid if e.get("status") in ("ON-PROGRESS", "WAITING")
            )
        else:
            valid_keys = {e["key"] for e in valid}
            w_select.value = tuple(k for k in (w_select.value or ()) if k in valid_keys)

    btn_active.on_click(lambda _b: _populate(select_active=True))
    btn_all.on_click(lambda _b: setattr(w_select, "value", tuple(k for _, k in w_select.options)))
    btn_clear.on_click(lambda _b: setattr(w_select, "value", ()))

    def _on_sync(_b):
        btn_sync.disabled = True
        try:
            if callable(globals().get("sync_all_series")):
                sync_all_series(quiet=True)
            _populate(select_active=False)
        finally:
            btn_sync.disabled = False

    def _on_run(_b):
        btn_run.disabled = True
        w_out.clear_output()
        try:
            with w_out:
                sel = list(w_select.value or ())
                picked_stages = [s for s in BATCH_ALL_STAGES if stage_checks[s].value]
                if not sel:
                    print("[batch] Pilih minimal 1 series terlebih dahulu.", flush=True)
                    return
                if not picked_stages:
                    print("[batch] Pilih minimal 1 stage terlebih dahulu.", flush=True)
                    return
                run_batch_pipeline(
                    globals(),
                    selection=sel,
                    order=w_order.value,
                    stages=picked_stages,
                    auto_retry=bool(w_retry.value),
                    clean_local=bool(w_clean.value),
                    include_done=True,
                )
        finally:
            btn_run.disabled = False

    btn_sync.on_click(_on_sync)
    btn_run.on_click(_on_run)
    _populate(select_active=True)

    box = widgets.VBox(
        [
            w_header,
            widgets.HBox([btn_active, btn_all, btn_clear, btn_sync], layout=widgets.Layout(flex_flow="row wrap", grid_gap="6px")),
            w_select,
            w_order,
            widgets.HBox(list(stage_checks.values()), layout=widgets.Layout(flex_flow="row wrap", grid_gap="10px")),
            widgets.HBox([w_retry, w_clean], layout=widgets.Layout(flex_flow="row wrap", grid_gap="12px")),
            btn_run,
            w_out,
        ],
        layout=widgets.Layout(
            width="100%",
            max_width="760px",
            padding="12px",
            border="1px solid rgba(128,128,128,0.3)",
            border_radius="8px",
            grid_gap="8px",
        ),
    )
    display(box)
    return box


_batch_sel = globals().get("BATCH_SERIES")
_batch_ord = globals().get("BATCH_ORDER", "series_first")
_batch_stg = globals().get("BATCH_STAGES", None)
_batch_retry = bool(globals().get("BATCH_AUTO_RETRY", True))
_batch_clean = bool(globals().get("BATCH_CLEAN_LOCAL", True))

if _batch_sel:
    _BATCH_RESULT = run_batch_pipeline(
        globals(),
        selection=_batch_sel,
        order=_batch_ord,
        stages=_batch_stg,
        auto_retry=_batch_retry,
        clean_local=_batch_clean,
    )
elif _is_batch_interactive():
    _batch_ui = build_batch_ui()
else:
    print("[batch] BATCH_SERIES kosong (non-interaktif) — isi BATCH_SERIES atau panggil run_batch_pipeline(...)", flush=True)
