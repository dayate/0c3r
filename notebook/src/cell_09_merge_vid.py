import glob, json, os, re, subprocess

if "dlog" not in globals():
    def dlog(msg):
        return None

MERGE_ALL_VIDEOS = True

# @include srt_utils.py


def probe_streams(path):
    out = subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries",
        "stream=codec_name,width,height,r_frame_rate,sample_rate",
        "-of", "json", path])
    return json.loads(out)["streams"]


def seragam(paths):
    if len(paths) <= 1:
        return True
    ref = probe_streams(paths[0])
    diff = [p for p in paths[1:] if probe_streams(p) != ref]
    if diff:
        dlog("[merge] parameter tidak seragam, encode ulang: "
             + ", ".join(os.path.basename(p) for p in diff))
        return False
    return True


if MERGE_ALL_VIDEOS:
    hard_vids = sorted(glob.glob(os.path.join(HARDSUB_EP_DIR, "*_id_hardsub.mp4")), key=natural_key)[:MAX_EPISODES]
    if hard_vids:
        list_path = os.path.join(WORK_DIR, "hardsub_concat.txt")
        with open(list_path, "w", encoding="utf-8") as f:
            for p in hard_vids:
                f.write("file '" + p.replace("'", "'\\''") + "'\n")
        out_merged_mp4 = os.path.join(MERGED_DIR, "merged_all_episodes_id_hardsub.mp4")
        if seragam(hard_vids):
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0",
                            "-i", list_path, "-c", "copy", out_merged_mp4], check=True)
        else:
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0",
                            "-i", list_path, "-c:v", "libx264", "-c:a", "aac",
                            "-movflags", "+faststart", out_merged_mp4], check=True)
        print("Video maraton hardsub selesai:", out_merged_mp4)
