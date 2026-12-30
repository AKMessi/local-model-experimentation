"""
Reproducible Experiment Runner for llama-server (Vulkan Dual-GPU + NVMe Engram + Speculation).
Measures:
  - Server startup time + parsed buffer memory breakdown (Vulkan0 / Vulkan1 / CPU / KV)
  - System RAM before/after load via psutil
  - Speed sweeps (short code, short reasoning, 4K filled context, 8K filled context)
  - Full 12-task deterministic quality + wall-clock gauntlet
Logs every single run to JSONL for paper-grade reproducibility.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import psutil
import requests

from eval_tasks import TASKS, detect_repetition_loop

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def parse_memory_log(stderr_text: str) -> dict:
    mem = {}
    for line in stderr_text.splitlines():
        # Match buffer sizes like: load_tensors: Vulkan0 model buffer size = 2850.12 MiB
        m = re.search(r"(Vulkan\d+|CPU_Mapped|CPU_REPACK|CPU)\s+(.+?)\s+buffer size\s*=\s*([\d.]+)\s*MiB", line)
        if m:
            key = f"{m.group(1)}_{m.group(2).strip().replace(' ', '_')}"
            mem[key] = float(m.group(3))
        m2 = re.search(r"llama_kv_cache:\s+(\S+)\s+KV buffer size\s*=\s*([\d.]+)\s*MiB", line)
        if m2:
            mem[f"KV_{m2.group(1)}"] = float(m2.group(2))
        m3 = re.search(r"offloaded\s+(\d+)/(\d+)\s+layers", line)
        if m3:
            mem["offloaded_layers"] = f"{m3.group(1)}/{m3.group(2)}"
    return mem


def clean_vulkan_env(extra_env: dict | None = None) -> dict:
    env = os.environ.copy()
    if sys.platform == "win32":
        env["VK_LOADER_LAYERS_DISABLE"] = "~implicit~"
        env.setdefault("GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM", "1")
    if extra_env:
        env.update(extra_env)
    return env


def wait_for_server(base_url: str, proc: subprocess.Popen, timeout: int = 240) -> float:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited prematurely with code {proc.returncode}")
        try:
            r = requests.get(f"{base_url}/health", timeout=2)
            if r.status_code == 200:
                return time.perf_counter() - t0
        except Exception:
            pass
        time.sleep(0.5)
    raise TimeoutError(f"llama-server did not become healthy within {timeout}s")


def chat_request(
    base_url: str,
    prompt: str,
    max_tokens: int = 256,
    temperature: float = 0.0,
    top_p: float = 0.95,
    top_k: int = 20,
    min_p: float = 0.0,
    presence_penalty: float = 0.0,
    chat_template_kwargs: dict | None = None,
    timeout: int = 600,
) -> dict:
    payload = {
        "model": "local",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "min_p": min_p,
        "presence_penalty": presence_penalty,
        "stream": False,
        "cache_prompt": False,
    }
    if chat_template_kwargs:
        payload["chat_template_kwargs"] = chat_template_kwargs

    t0 = time.perf_counter()
    r = requests.post(f"{base_url}/v1/chat/completions", json=payload, timeout=timeout)
    wall = time.perf_counter() - t0
    r.raise_for_status()
    data = r.json()
    msg = data["choices"][0]["message"]
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or ""
    timings = data.get("timings") or {}
    usage = data.get("usage") or {}
    return {
        "wall_s": round(wall, 3),
        "content": content,
        "reasoning": reasoning,
        "finish_reason": data["choices"][0].get("finish_reason"),
        "usage": usage,
        "timings": timings,
    }


def make_filler_prompt(target_words: int) -> str:
    # Deterministic non-trivial prose/code filler to avoid n-gram triviality
    base_chunks = [
        "In distributed consensus protocols, monotonic term counters prevent stale leaders from overwriting committed log entries during network partitions.",
        "Vulkan compute pipelines schedule subgroups across compute units; avoiding cross-device synchronization barriers minimizes pipeline bubbles on PCIe x4 links.",
        "Mixture-of-Experts routing exhibits heavy-tailed Zipf activation distributions across coding and mathematical reasoning workloads.",
        "Quantization error concentrates in outlier activation channels; importance-matrix calibration preserves high-curvature weight directions.",
        "Sliding-window attention caps local KV memory at O(W), leaving only sparse global layers to scale linearly with sequence length.",
    ]
    out = []
    i = 0
    words = 0
    while words < target_words:
        line = f"[Section {i:04d}] " + base_chunks[i % len(base_chunks)] + f" (ref_id={((i * 7919) % 99991)})."
        out.append(line)
        words += len(line.split())
        i += 1
    out.append(
        "\nNow write a clean Python function implementing binary search on a rotated sorted array with distinct integers, returning the index or -1."
    )
    return "\n".join(out)


PERF_PROBES = [
    (
        "code_short",
        "Write a clean, well-documented Python implementation of a Red-Black Tree supporting insert and search, with brief inline comments.",
        192,
    ),
    (
        "prose_short",
        "Explain in clear technical prose how memory bandwidth, cache hierarchy, and speculative block verification interact during autoregressive transformer decoding.",
        192,
    ),
    (
        "filled_1k",
        make_filler_prompt(650),
        128,
    ),
]


def get_gpu_mem() -> dict:
    """Query per-GPU VRAM/GTT telemetry (Linux sysfs DRM or Windows WDDM)."""
    if sys.platform.startswith("linux"):
        res = {}
        try:
            for card in sorted(Path("/sys/class/drm").glob("card[0-9]")):
                dev = card / "device"
                uevent = dev / "uevent"
                if not uevent.exists():
                    continue
                pci_id = ""
                for line in uevent.read_text().splitlines():
                    if line.startswith("PCI_ID="):
                        pci_id = line.split("=", 1)[1].strip()
                tag = "rx6400" if "743F" in pci_id.upper() else ("vega8" if "15D8" in pci_id.upper() else card.name)
                for fn in ("mem_info_vram_used", "mem_info_vram_total", "mem_info_gtt_used", "mem_info_gtt_total"):
                    fp = dev / fn
                    if fp.exists():
                        res[f"{tag}_{fn.replace('mem_info_', '')}_mb"] = round(int(fp.read_text().strip()) / (1024 * 1024), 1)
        except Exception:
            pass
        return res
    try:
        ps = (
            "Get-Counter '\\GPU Adapter Memory(*)\\Dedicated Usage','\\GPU Adapter Memory(*)\\Shared Usage' "
            "-ErrorAction SilentlyContinue | Select-Object -ExpandProperty CounterSamples | "
            "Where-Object { $_.CookedValue -gt 0 } | "
            "ForEach-Object { $p = $_.Path -replace '.*\\\\',''; \"$($_.InstanceName)|$p|$([math]::Round($_.CookedValue/1MB,1))\" }"
        )
        out = subprocess.check_output(["powershell", "-NoProfile", "-Command", ps], text=True, timeout=8)
        res = {}
        for line in out.strip().splitlines():
            parts = line.split("|")
            if len(parts) == 3:
                res[f"{parts[0]}_{parts[1].replace(' ', '_')}"] = float(parts[2])
        return res
    except Exception:
        return {}


def run_experiment(
    name: str,
    server_bin: str,
    server_args: list[str],
    extra_env: dict,
    mode: str = "perf",
    port: int = 18088,
    max_tokens_eval: int = 1536,
    temperature: float = 0.0,
    min_p: float = 0.0,
    presence_penalty: float = 0.0,
    reasoning_off_for_perf: bool = True,
    task_filter: str = "",
    out_jsonl: Path | None = None,
) -> dict:
    base_url = f"http://127.0.0.1:{port}"
    log_path = RESULTS_DIR / f"{name}.server.log"
    ram_before = psutil.virtual_memory()
    wddm_before = get_gpu_mem()
    cmd = [server_bin, "--host", "127.0.0.1", "--port", str(port), "--metrics", "-lv", "4", "--timeout", "900"] + server_args
    env = clean_vulkan_env(extra_env)

    print(f"\n=== EXP: {name} ===", flush=True)
    print("CMD:", " ".join(cmd), flush=True)
    log_f = open(log_path, "w", encoding="utf-8", errors="replace")
    scope_unit = None
    launch_cmd = cmd
    preexec = None
    if sys.platform.startswith("linux"):
        scope_unit = f"llama-exp-{os.getpid()}-{int(time.time()*1000)}.scope"
        launch_cmd = [
            "systemd-run", "--user", "--scope", "--quiet",
            f"--unit={scope_unit}",
            "-p", "Slice=background.slice",
            "-p", "ManagedOOMMemoryPressure=kill",
            "-p", "ManagedOOMSwap=kill",
            "--",
        ] + cmd

        def _set_oom():
            try:
                Path("/proc/self/oom_score_adj").write_text("900")
            except Exception:
                pass

        preexec = _set_oom

    proc = subprocess.Popen(launch_cmd, stdout=log_f, stderr=subprocess.STDOUT, env=env, preexec_fn=preexec)
    psi_stop = threading.Event()
    psi_tripped = {"tripped": False, "avg10": 0.0}

    def _psi_watchdog():
        psi_file = Path("/proc/pressure/memory")
        high_streak = 0
        while not psi_stop.is_set() and proc.poll() is None:
            try:
                vm = psutil.virtual_memory()
                sw = psutil.swap_memory()
                avail_mb = vm.available / (1024 * 1024)
                swap_used_mb = sw.used / (1024 * 1024)
                avg10 = 0.0
                avg60 = 0.0
                if psi_file.exists():
                    txt = psi_file.read_text()
                    ms = re.search(r"some avg10=([\d.]+) avg60=([\d.]+)", txt)
                    if ms:
                        avg10 = float(ms.group(1))
                        avg60 = float(ms.group(2))
                danger = (
                    (avail_mb < 1200.0)
                    or (swap_used_mb > 3100.0 and avail_mb < 2200.0)
                    or (avg60 >= 38.0 and avail_mb < 2500.0)
                )
                if danger:
                    high_streak += 1
                    if high_streak >= 3:
                        psi_tripped["tripped"] = True
                        psi_tripped["avg10"] = avg10
                        print(
                            f"  [MEM-GUARD] avail={avail_mb:.0f}MiB swap={swap_used_mb:.0f}MiB "
                            f"psi10={avg10:.1f}% psi60={avg60:.1f}% — SIGKILL llama-server to protect desktop/T3!",
                            flush=True,
                        )
                        try:
                            proc.kill()
                            if scope_unit:
                                subprocess.run(
                                    ["systemctl", "--user", "kill", "-s", "SIGKILL", scope_unit],
                                    stdout=subprocess.DEVNULL,
                                    stderr=subprocess.DEVNULL,
                                )
                                subprocess.run(
                                    ["systemctl", "--user", "stop", scope_unit],
                                    stdout=subprocess.DEVNULL,
                                    stderr=subprocess.DEVNULL,
                                )
                        except Exception:
                            pass
                        return
                else:
                    high_streak = 0
            except Exception:
                pass
            psi_stop.wait(1.0)

    wd_thread = threading.Thread(target=_psi_watchdog, daemon=True)
    if sys.platform.startswith("linux"):
        wd_thread.start()
    record = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "name": name,
        "mode": mode,
        "cmd": cmd,
        "extra_env": extra_env,
        "ram_before_free_mb": round(ram_before.available / (1024 * 1024), 1),
        "wddm_before": wddm_before,
        "status": "failed",
    }
    try:
        load_s = wait_for_server(base_url, proc, timeout=450)
        ram_after = psutil.virtual_memory()
        wddm_after = get_gpu_mem()
        proc_rss_mb = round(psutil.Process(proc.pid).memory_info().rss / (1024 * 1024), 1)
        record["load_s"] = round(load_s, 2)
        record["ram_after_free_mb"] = round(ram_after.available / (1024 * 1024), 1)
        record["server_rss_mb"] = proc_rss_mb
        record["wddm_after"] = wddm_after
        print(f"Loaded in {load_s:.2f}s | RSS={proc_rss_mb} MiB | FreeRAM={record['ram_after_free_mb']} MiB", flush=True)

        if mode == "perf":
            # Warmup 8 tokens
            _ = chat_request(base_url, "Say OK.", max_tokens=8, temperature=0.0)
            probes_out = {}
            record["probes"] = probes_out
            for pname, prompt, ntok in PERF_PROBES:
                kwargs = {"enable_thinking": False} if reasoning_off_for_perf else None
                res = chat_request(
                    base_url,
                    prompt,
                    max_tokens=ntok,
                    temperature=temperature,
                    min_p=min_p,
                    presence_penalty=presence_penalty,
                    chat_template_kwargs=kwargs,
                )
                t = res["timings"]
                summary = {
                    "wall_s": res["wall_s"],
                    "prompt_n": t.get("prompt_n"),
                    "prompt_tok_s": round(t.get("prompt_per_second", 0.0), 2),
                    "pred_n": t.get("predicted_n"),
                    "gen_tok_s": round(t.get("predicted_per_second", 0.0), 2),
                    "draft_n": t.get("draft_n"),
                    "draft_accepted": t.get("draft_n_accepted"),
                    "draft_acc_pct": round(
                        100.0 * t["draft_n_accepted"] / t["draft_n"], 1
                    )
                    if t.get("draft_n")
                    else None,
                    "loop": detect_repetition_loop(res["content"] + res["reasoning"]),
                    "sample_head": (res["content"] or res["reasoning"])[:140].replace("\n", " "),
                }
                probes_out[pname] = summary
                print(
                    f"  [{pname}] pp={summary['prompt_tok_s']} t/s ({summary['prompt_n']}t) | "
                    f"tg={summary['gen_tok_s']} t/s ({summary['pred_n']}t) | "
                    f"draft_acc={summary['draft_acc_pct']}% | wall={summary['wall_s']}s",
                    flush=True,
                )
            record["probes"] = probes_out
            record["status"] = "ok"

        elif mode == "eval":
            # Warmup
            _ = chat_request(base_url, "Reply with 1.", max_tokens=8, temperature=0.0)
            task_results = []
            record["eval"] = {"tasks": task_results}
            passed_cnt = 0
            total_wall = 0.0
            solved_walls = []
            if task_filter.startswith("!"):
                excl = task_filter[1:]
                selected_tasks = [t for t in TASKS if excl not in t["id"]]
            else:
                selected_tasks = [t for t in TASKS if not task_filter or task_filter in t["id"]]
            for task in selected_tasks:
                res = chat_request(
                    base_url,
                    task["prompt"],
                    max_tokens=max_tokens_eval,
                    temperature=temperature,
                    min_p=min_p,
                    presence_penalty=presence_penalty,
                    timeout=900,
                )
                full_out = res["content"] if res["content"].strip() else res["reasoning"]
                ok, detail = task["grade"](full_out)
                looped = detect_repetition_loop(res["reasoning"] + "\n" + res["content"])
                t = res["timings"]
                tr = {
                    "id": task["id"],
                    "category": task["category"],
                    "passed": ok,
                    "detail": detail,
                    "loop": looped,
                    "wall_s": res["wall_s"],
                    "prompt_n": t.get("prompt_n"),
                    "prompt_tok_s": round(t.get("prompt_per_second", 0.0), 2),
                    "pred_n": t.get("predicted_n"),
                    "gen_tok_s": round(t.get("predicted_per_second", 0.0), 2),
                    "reasoning_chars": len(res["reasoning"]),
                    "content_chars": len(res["content"]),
                    "draft_n": t.get("draft_n"),
                    "draft_accepted": t.get("draft_n_accepted"),
                    "finish_reason": res["finish_reason"],
                }
                task_results.append(tr)
                total_wall += res["wall_s"]
                if ok:
                    passed_cnt += 1
                    solved_walls.append(res["wall_s"])
                print(
                    f"  [{task['id']:25s}] {'PASS' if ok else 'FAIL'} | "
                    f"tg={tr['gen_tok_s']:5.1f} t/s | n={tr['pred_n']} | wall={tr['wall_s']:5.1f}s | {detail[:60]}",
                    flush=True,
                )
            record["eval"] = {
                "passed": passed_cnt,
                "total": len(selected_tasks),
                "pass_rate_pct": round(100.0 * passed_cnt / len(selected_tasks), 1) if selected_tasks else 0.0,
                "total_wall_s": round(total_wall, 1),
                "mean_wall_per_solved_s": round(sum(solved_walls) / len(solved_walls), 1)
                if solved_walls
                else None,
                "tasks": task_results,
            }
            record["status"] = "ok"
            print(
                f"==> EVAL SUMMARY: {passed_cnt}/{len(selected_tasks)} ({record['eval']['pass_rate_pct']}%) | "
                f"total_wall={record['eval']['total_wall_s']}s | mean_solved_wall={record['eval']['mean_wall_per_solved_s']}s",
                flush=True,
            )
    except Exception as e:
        if psi_tripped["tripped"]:
            record["error"] = f"PSI_GUARD_ABORT (avg10={psi_tripped['avg10']:.1f}%)"
        else:
            record["error"] = str(e)
        print(f"ERROR in {name}: {record['error']}")
    finally:
        psi_stop.set()
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
        if scope_unit:
            subprocess.run(["systemctl", "--user", "stop", scope_unit], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        log_f.close()
        time.sleep(2.0)
        stderr_txt = log_path.read_text(encoding="utf-8", errors="replace")
        record["memory_map"] = parse_memory_log(stderr_txt)
        record["log_tail"] = stderr_txt.splitlines()[-25:]

    target_file = out_jsonl or (RESULTS_DIR / f"{mode}_runs.jsonl")
    with open(target_file, "a", encoding="utf-8") as jf:
        jf.write(json.dumps(record) + "\n")
    return record


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--server-bin", default="llama-server")
    p.add_argument("--mode", choices=["perf", "eval"], default="perf")
    p.add_argument("--port", type=int, default=18088)
    p.add_argument("--max-tokens-eval", type=int, default=1536)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--min-p", type=float, default=0.0)
    p.add_argument("--presence-penalty", type=float, default=0.0)
    p.add_argument("--keep-thinking-perf", action="store_true")
    p.add_argument("--task-filter", default="")
    p.add_argument("--env", action="append", default=[], help="KEY=VAL")
    p.add_argument("--out-jsonl", default="")
    p.add_argument("server_args", nargs=argparse.REMAINDER)
    args = p.parse_args()

    sargs = args.server_args
    if sargs and sargs[0] == "--":
        sargs = sargs[1:]
    extra_env = {}
    for kv in args.env:
        k, v = kv.split("=", 1)
        extra_env[k] = v
    run_experiment(
        name=args.name,
        server_bin=args.server_bin,
        server_args=sargs,
        extra_env=extra_env,
        mode=args.mode,
        port=args.port,
        max_tokens_eval=args.max_tokens_eval,
        temperature=args.temperature,
        min_p=args.min_p,
        presence_penalty=args.presence_penalty,
        reasoning_off_for_perf=not args.keep_thinking_perf,
        task_filter=args.task_filter,
        out_jsonl=Path(args.out_jsonl) if args.out_jsonl else None,
    )


if __name__ == "__main__":
    main()
