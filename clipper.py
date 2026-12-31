"""Clipper: paste a video or live link, get up to 10 clips."""
import glob, io, json, re, os, subprocess, sys, threading, time, wave
import shutil, urllib.request, zipfile
import tkinter as tk
from tkinter import ttk, scrolledtext
import numpy as np
import requests

LLM = "qwen3.5:2b"      # low-end setting; "qwen3.5:4b" picks better with 8 GB RAM
WHISPER = "base"        # low-end setting; "small" is more accurate but slower
GROQ = "https://api.groq.com/openai/v1/"
# name: (API address, models to offer)
PROVIDERS = {
    "Offline (Ollama)": ("http://localhost:11434", ["qwen3.5:2b", "qwen3.5:4b", "qwen3.5:9b"]),
    "NVIDIA": ("https://integrate.api.nvidia.com/v1/",
               ["nvidia/nemotron-3-super-120b-a12b", "nvidia/nemotron-3-ultra-550b-a55b"]),
    "Groq": (GROQ, ["openai/gpt-oss-120b", "openai/gpt-oss-20b"]),
}
CFG = {"provider": "Offline (Ollama)", "model": LLM, "whisper": WHISPER, "keys": {}}
OUT = os.path.join(os.path.expanduser("~"), "Videos", "Clipper")
# use the tools installed next to the app
APPDIR = os.path.dirname(sys.executable if getattr(sys, "frozen", False) else os.path.abspath(__file__))
os.environ["PATH"] = APPDIR + os.pathsep + os.environ["PATH"]
YTDLP = ["yt-dlp", "--no-playlist"]
NOWIN = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def run(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True, errors="replace", creationflags=NOWIN)
    if p.returncode:
        raise RuntimeError(p.stderr[-600:])
    return p.stdout


def fetch(url, folder, minutes, log):
    info = json.loads(run(YTDLP + ["-J", url]))
    video = os.path.join(folder, "source.mp4")
    chat_cmd = YTDLP + ["--skip-download", "--write-subs", "--sub-langs", "live_chat",
                        "-o", os.path.join(folder, "chat"), url]
    youtube = "youtube" in info.get("extractor", "")
    if info.get("is_live"):
        log(f"Live stream found. Recording {minutes} minutes...")
        stream = run(YTDLP + ["-g", "-f", "best[height<=1080]/best", url]).split()[0]
        chat = None
        if youtube:
            chat = subprocess.Popen(chat_cmd, stdout=subprocess.DEVNULL,
                                    stderr=subprocess.DEVNULL, creationflags=NOWIN)
        start = time.time()
        try:
            run(["ffmpeg", "-y", "-i", stream, "-t", str(minutes * 60), "-c", "copy",
                 "-bsf:a", "aac_adtstoasc", video])
        finally:
            if chat:
                chat.terminate()
        return video, start
    log("Downloading video...")
    run(YTDLP + ["-f", "bv*[height<=1080]+ba/b", "--merge-output-format", "mp4", "-o", video, url])
    if youtube:
        try:
            run(chat_cmd)
        except RuntimeError:
            log("No chat replay, using audio only.")
    return video, None


def download(url, path, log):
    log(f"Downloading {os.path.basename(path)} (first time only)...")
    with urllib.request.urlopen(url, timeout=60) as r, open(path + ".part", "wb") as f:
        shutil.copyfileobj(r, f)
    os.replace(path + ".part", path)


def ensure_tools(log):
    gh = "https://github.com/"
    tools = [
        ("yt-dlp.exe", gh + "yt-dlp/yt-dlp/releases/latest/download/yt-dlp.exe"),
        ("deno.exe", gh + "denoland/deno/releases/latest/download/deno-x86_64-pc-windows-msvc.zip"),
        ("ffmpeg.exe", gh + "BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-win64-gpl.zip")]
    for name, url in tools:
        target = os.path.join(APPDIR, name)
        if os.path.exists(target):
            continue
        if url.endswith(".exe"):
            download(url, target, log)
            continue
        archive = target + ".zip"
        download(url, archive, log)
        with zipfile.ZipFile(archive) as z:
            member = next(m for m in z.namelist() if m.split("/")[-1] == name)
            with z.open(member) as src, open(target + ".part", "wb") as dst:
                shutil.copyfileobj(src, dst)
        os.replace(target + ".part", target)
        os.remove(archive)


def load_audio(video):
    p = subprocess.run(["ffmpeg", "-v", "error", "-i", video, "-ac", "1", "-ar", "16000",
                        "-f", "s16le", "-"], capture_output=True, creationflags=NOWIN)
    if p.returncode:
        raise RuntimeError(p.stderr[-600:].decode(errors="replace"))
    return np.frombuffer(p.stdout, np.int16).astype(np.float32) / 32768


def wav_bytes(audio):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes((np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes())
    return buf.getvalue()


def chat_counts(folder, start, length):
    counts = np.zeros(length)
    for path in glob.glob(os.path.join(folder, "chat*live_chat*")):
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                try:
                    item = json.loads(line)["replayChatItemAction"]
                    if start:  # live: use the wall clock
                        msg = item["actions"][0]["addChatItemAction"]["item"]
                        sec = int(next(iter(msg.values()))["timestampUsec"]) / 1e6 - start
                    else:
                        sec = int(item["videoOffsetTimeMsec"]) / 1000
                except (ValueError, KeyError, IndexError, StopIteration):
                    continue
                sec = int(sec) - 12  # viewers react a few seconds late
                if 0 <= sec < length:
                    counts[sec] += 1
    return counts


def peaks(audio, chat, n=25, gap=60):
    length = len(audio) // 16000
    loud = np.sqrt((audio[:length * 16000].reshape(length, 16000) ** 2).mean(axis=1))
    norm = lambda x: (x - x.mean()) / (x.std() + 1e-9)
    score = norm(loud)
    if chat.sum():
        score = 0.4 * score + 0.6 * norm(chat)
    score = np.convolve(score, np.ones(8) / 8, mode="same")[:length]
    picked = []
    for i in np.argsort(score)[::-1]:
        if all(abs(int(i) - p) >= gap for p, _ in picked):
            picked.append((int(i), float(score[i])))
        if len(picked) == n:
            break
    return picked


def cloud(provider, path, **kw):
    for _ in range(6):
        r = requests.post(PROVIDERS[provider][0] + path, timeout=300,
                          headers={"Authorization": "Bearer " + CFG["keys"].get(provider, "")}, **kw)
        wait = float(r.headers.get("retry-after", 20))
        if r.status_code != 429 or wait > 120:
            break
        time.sleep(wait + 1)
    if not r.ok:
        raise RuntimeError(f"{provider}: {r.status_code} {r.text[:300]}")
    return r.json()


def transcribe(model, audio):
    if CFG["keys"].get("Groq"):
        r = cloud("Groq", "audio/transcriptions", files={"file": ("a.wav", wav_bytes(audio))},
                  data={"model": "whisper-large-v3-turbo", "response_format": "verbose_json"})
        return [(x["start"], x["end"], x["text"]) for x in r.get("segments", [])]
    wav = os.path.join(APPDIR, "part.wav")
    with open(wav, "wb") as f:
        f.write(wav_bytes(audio))
    run(["whisper-cli", "-m", model, "-f", wav, "-l", "auto", "-oj", "-of", wav[:-4]])
    with open(wav[:-4] + ".json", encoding="utf-8", errors="replace") as f:
        data = json.load(f)
    return [(x["offsets"]["from"] / 1000, x["offsets"]["to"] / 1000, x["text"])
            for x in data["transcription"]]


def ask(prompt):
    messages = [{"role": "user", "content": prompt}]
    if CFG["provider"] == "Offline (Ollama)":
        r = requests.post(PROVIDERS[CFG["provider"]][0] + "/api/chat", timeout=600, json={
            "model": CFG["model"], "stream": False, "think": False, "format": "json",
            "options": {"num_ctx": 8192, "temperature": 0.2}, "messages": messages})
        r.raise_for_status()
        text = r.json()["message"]["content"]
    else:
        r = cloud(CFG["provider"], "chat/completions", json={
            "model": CFG["model"], "temperature": 0.2, "max_tokens": 4000, "messages": messages})
        text = r["choices"][0]["message"]["content"] or ""
    found = re.search(r"\{.*\}", text.split("</think>")[-1], re.S)
    try:
        return json.loads(found.group()) if found else {}
    except ValueError:
        return {}


def list_models(provider):
    if provider == "Offline (Ollama)":
        return PROVIDERS[provider][1]
    r = requests.get(PROVIDERS[provider][0] + "models", timeout=30,
                     headers={"Authorization": "Bearer " + CFG["keys"].get(provider, "")})
    r.raise_for_status()
    return sorted(m["id"] for m in r.json()["data"])


def make_clips(url, rules, shape, res, minutes, log):
    ensure_tools(log)
    folder = os.path.join(OUT, time.strftime("%Y%m%d-%H%M%S"))
    os.makedirs(folder)
    video, start = fetch(url, folder, minutes, log)

    lo, hi, manual = 20, 60, []
    if rules:
        log("Reading contest rules...")
        r = ask("Read these clipping contest rules. Reply as JSON: "
                '{"min_seconds": number or null, "max_seconds": number or null, '
                '"other_rules": [strings]}\n\n' + rules)
        lo = int(r.get("min_seconds") or lo)
        hi = int(r.get("max_seconds") or max(hi, lo))
        manual = r.get("other_rules") or []

    log("Finding big reactions...")
    audio = load_audio(video)
    total = len(audio) // 16000
    model = os.path.join(APPDIR, f"ggml-{CFG['whisper']}.bin")
    if not CFG["keys"].get("Groq") and not os.path.exists(model):
        download("https://huggingface.co/ggerganov/whisper.cpp/resolve/main/" + os.path.basename(model), model, log)
    found = []
    candidates = peaks(audio, chat_counts(folder, start, total), n=15)
    for n, (peak, energy) in enumerate(candidates, 1):
        log(f"Checking moment {n} of {len(candidates)}...")
        a = max(0, peak - int(hi * 0.7))
        b = min(total, a + hi)
        segs = transcribe(model, audio[a * 16000:b * 16000])
        lines = [f"[{x:.0f}-{y:.0f}] {t.strip()}" for x, y, t in segs]
        if not lines:
            continue
        r = ask(f"You pick short viral clips. The crowd reaction peaks near second {peak - a}. "
                f"Choose a complete moment {lo} to {hi} seconds long. Contest rules:\n{rules or 'none'}\n"
                'Reply as JSON: {"start": number, "end": number, "score": 0-100, '
                '"allowed": true or false, "title": "short title"}\n\nTranscript:\n' + "\n".join(lines))
        try:
            s = a + max(0, float(r["start"]))
            length = min(hi, max(lo, a + float(r["end"]) - s))
            s = max(0, min(s, total - length))
            if r.get("allowed", True) and total >= lo:
                found.append((float(r["score"]) + 5 * energy, s, length, str(r.get("title", ""))))
        except (KeyError, ValueError, TypeError):
            continue

    chosen = []
    for c in sorted(found, reverse=True):
        if all(c[1] + c[2] <= o[1] or o[1] + o[2] <= c[1] for o in chosen):
            chosen.append(c)
    chosen = chosen[:10]

    short, long_ = (720, 1280) if res == "720p" else (1080, 1920)
    if shape == "9:16":
        vf = f"crop='min(iw,ih*9/16)':ih,scale={short}:{long_},setsar=1"
    else:
        vf = (f"scale={long_}:{short}:force_original_aspect_ratio=decrease,"
              f"pad={long_}:{short}:(ow-iw)/2:(oh-ih)/2,setsar=1")
    notes = []
    for i, (score, s, length, title) in enumerate(chosen, 1):
        log(f"Exporting clip {i} of {len(chosen)}...")
        run(["ffmpeg", "-y", "-ss", str(s), "-i", video, "-t", str(length), "-vf", vf,
             "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-c:a", "aac",
             os.path.join(folder, f"clip_{i:02d}.mp4")])
        notes.append(f"clip_{i:02d}: {title} (score {score:.0f})")
    if manual:
        notes += ["", "Check these rules yourself:"] + [f"- {m}" for m in manual]
    with open(os.path.join(folder, "notes.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(notes))
    log(f"Done: {len(chosen)} clips in {folder}")
    if hasattr(os, "startfile"):
        os.startfile(folder)


def main():
    root = tk.Tk()
    root.title("Clipper")
    root.geometry("640x540")
    tabs = ttk.Notebook(root)
    tabs.pack(fill="both", expand=True)
    home, settings = ttk.Frame(tabs, padding=16), ttk.Frame(tabs, padding=16)
    tabs.add(home, text="Clip")
    tabs.add(settings, text="Settings")

    ttk.Label(home, text="Paste a video or live stream link").pack(anchor="w")
    url = ttk.Entry(home)
    url.pack(fill="x", pady=6)
    row = ttk.Frame(home)
    row.pack(fill="x", pady=6)
    shape, res = tk.StringVar(value="9:16"), tk.StringVar(value="1080p")
    ttk.Combobox(row, textvariable=shape, values=["9:16", "16:9"], width=6, state="readonly").pack(side="left")
    ttk.Combobox(row, textvariable=res, values=["1080p", "720p"], width=7, state="readonly").pack(side="left", padx=8)
    ttk.Label(row, text="Minutes to record if live").pack(side="left")
    minutes = tk.IntVar(value=30)
    ttk.Spinbox(row, from_=2, to=240, textvariable=minutes, width=5).pack(side="left", padx=4)
    status = tk.StringVar(value="Ready")

    ttk.Label(settings, text="Contest rules (leave empty if none)").pack(anchor="w")
    rules = scrolledtext.ScrolledText(settings, wrap="word")
    rules.pack(fill="both", expand=True)
    rules.config(height=6)

    cfgfile = os.path.join(OUT, "config.json")
    if os.path.exists(cfgfile):
        with open(cfgfile) as f:
            CFG.update(json.load(f))
    grid = ttk.Frame(settings)
    grid.pack(fill="x", pady=8)
    provider = tk.StringVar(value=CFG["provider"])
    model = tk.StringVar(value=CFG["model"])
    whisper = tk.StringVar(value=CFG["whisper"])
    key = tk.StringVar(value=CFG["keys"].get(CFG["provider"], ""))
    groq_key = tk.StringVar(value=CFG["keys"].get("Groq", ""))
    pick = ttk.Combobox(grid, textvariable=provider, values=list(PROVIDERS), state="readonly")
    models = ttk.Combobox(grid, textvariable=model, values=PROVIDERS[CFG["provider"]][1])
    fields = [("AI provider", pick), ("Model", models),
              ("API key for this provider", ttk.Entry(grid, textvariable=key, show="*")),
              ("Speech model (offline)", ttk.Combobox(grid, textvariable=whisper,
                                                      values=["tiny", "base", "small", "large-v3-turbo"])),
              ("Groq key for fast speech (optional)", ttk.Entry(grid, textvariable=groq_key, show="*"))]
    for i, (label, widget) in enumerate(fields):
        ttk.Label(grid, text=label).grid(row=i, column=0, sticky="w", pady=2)
        widget.grid(row=i, column=1, sticky="ew", padx=8)
    grid.columnconfigure(1, weight=1)

    def save():
        CFG.update(provider=provider.get(), model=model.get(), whisper=whisper.get())
        CFG["keys"]["Groq"] = groq_key.get().strip()
        if key.get().strip():
            CFG["keys"][provider.get()] = key.get().strip()
        os.makedirs(OUT, exist_ok=True)
        with open(cfgfile, "w") as f:
            json.dump(CFG, f)

    def switch(_):
        name = provider.get()
        models.config(values=PROVIDERS[name][1])
        model.set(PROVIDERS[name][1][0])
        key.set(CFG["keys"].get(name, ""))

    pick.bind("<<ComboboxSelected>>", switch)

    def get_models():
        save()
        try:
            if CFG["provider"] == "Offline (Ollama)":
                log(f"Downloading {CFG['model']}. This can take a while...")
                r = requests.post("http://localhost:11434/api/pull", timeout=7200,
                                  json={"model": CFG["model"], "stream": False})
                r.raise_for_status()
                log("Model downloaded.")
            else:
                names = list_models(CFG["provider"])
                root.after(0, lambda: models.config(values=names))
                log(f"{len(names)} models listed. Open the Model box to choose.")
        except Exception as e:
            log(f"Failed: {e}")

    ttk.Button(settings, text="Download model / load model list",
               command=lambda: threading.Thread(target=get_models, daemon=True).start()).pack(anchor="w")
    ttk.Label(settings, textvariable=status, wraplength=590).pack(anchor="w")

    def log(text):
        root.after(0, status.set, text)

    def go():
        args = (url.get().strip(), rules.get("1.0", "end").strip(), shape.get(), res.get(), minutes.get())
        if not args[0]:
            return log("Paste a link first.")
        button.config(state="disabled")
        save()

        def work():
            try:
                make_clips(*args, log)
            except Exception as e:
                log(f"Failed: {e}")
            root.after(0, lambda: button.config(state="normal"))

        threading.Thread(target=work, daemon=True).start()

    button = ttk.Button(home, text="Make clips", command=go)
    button.pack(anchor="w", pady=8)
    ttk.Label(home, textvariable=status, wraplength=590).pack(anchor="w")
    root.mainloop()


if __name__ == "__main__":
    main()
