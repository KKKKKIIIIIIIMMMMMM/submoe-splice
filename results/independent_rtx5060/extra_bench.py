"""Replicates the repo's MTP speculative sweep (results/local_rtx3050ti_128k_mtp.json) on this PC.

For each config: start llama-server, send code + Thai prompts (greedy, no thinking),
record decode tok/s and draft acceptance, stop the server.
"""
import json, subprocess, sys, time, urllib.request

LLAMA = r"E:\submoe-splice\llama\llama-server.exe"
MODEL = r"E:\submoe-splice\models\Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"
PORT = 8091
RUNS = 3
MAX_TOKENS = 256

BASE = ["-m", MODEL, "-ngl", "99", "-lzm", "auto", "-fa", "on", "-ctk", "q4_0", "-ctv", "q4_0",
        "-c", "131072", "-b", "1024", "-ub", "512", "-t", "8", "-np", "1",
        "--host", "127.0.0.1", "--port", str(PORT), "--no-webui"]
MTP = lambda n: ["--spec-type", "draft-mtp", "-ctkd", "q4_0", "-ctvd", "q4_0", "--spec-draft-n-max", str(n)]

CONFIGS_ALL = {
    # friend's 8 GB profile (what submoe-serve picks for this GPU)
    "8GB -ncmoe 24 | MTP off": ["-ncmoe", "24"],
    "8GB -ncmoe 24 | MTP n=1": ["-ncmoe", "24", *MTP(1)],
    "8GB -ncmoe 24 | MTP n=2": ["-ncmoe", "24", *MTP(2)],
    "8GB -ncmoe 24 | MTP n=3": ["-ncmoe", "24", *MTP(3)],
    # friend's 4 GB profile (closest to their RTX 3050 Ti numbers)
    "4GB -cmoe | MTP off": ["-cmoe"],
    "4GB -cmoe | MTP n=1": ["-cmoe", *MTP(1)],
    "4GB -cmoe | MTP n=3": ["-cmoe", *MTP(3)],
}
CONFIGS = {
    "4GB -cmoe | MTP n=3": ["-cmoe", *MTP(3)],
    "8GB -ncmoe 24 c32K | MTP off": ["-ncmoe", "24"],
    "8GB -ncmoe 24 c32K | MTP n=1": ["-ncmoe", "24", *MTP(1)],
}
PROMPTS = {
    "code": "Write a Python class implementing an LRU cache with get, put and a docstring for each method. Code only.",
    "thai": "เขียนบทความสั้นภาษาไทยเรื่องประวัติศาสตร์ของกรุงเทพมหานคร ประมาณ 3 ย่อหน้า",
}


def post(path, body=None, timeout=600):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}",
                                 data=json.dumps(body).encode() if body else None,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def vram_mib():
    out = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True)
    return int(out.strip().splitlines()[0])


def run_config(name, flags):
    if "c32K" in name:
        flags = flags + ["-c", "32768"]
    base_vram = vram_mib()
    log = open(f"E:/submoe-splice/bench/logx_{len(results)}.txt", "w", encoding="utf-8")
    proc = subprocess.Popen([LLAMA, *BASE, *flags], stdout=log, stderr=subprocess.STDOUT)
    try:
        for _ in range(240):
            if proc.poll() is not None:
                return {"error": f"server exited {proc.returncode}"}
            try:
                if post("/health", timeout=2).get("status") == "ok":
                    break
            except Exception:
                pass
            time.sleep(1)
        out = {"vram_mib": vram_mib() - base_vram}
        for pname, prompt in PROMPTS.items():
            tps, acc, dn = [], 0, 0
            for i in range(RUNS + 1):  # first run is warm-up
                r = post("/v1/chat/completions", {
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": MAX_TOKENS, "temperature": 0, "seed": 1,
                    "cache_prompt": False,
                    "chat_template_kwargs": {"enable_thinking": False}})
                t = r["timings"]
                if i == 0:
                    continue
                tps.append(t["predicted_per_second"])
                acc += t.get("draft_n_accepted") or 0
                dn += t.get("draft_n") or 0
            out[pname] = {"tps": round(sum(tps) / len(tps), 2), "runs": [round(x, 2) for x in tps],
                          "accept_pct": round(100 * acc / dn, 1) if dn else None}
            print(f"  {pname}: {out[pname]}", flush=True)
        return out
    finally:
        proc.terminate()
        try:
            proc.wait(30)
        except subprocess.TimeoutExpired:
            proc.kill()
        log.close()
        time.sleep(3)


results = {}
for name, flags in CONFIGS.items():
    print(name, flush=True)
    results[name] = run_config(name, flags)
    json.dump(results, open("E:/submoe-splice/bench/mtp_results_extra.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("DONE")
