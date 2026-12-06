#!/usr/bin/env python3
"""
Agent Full-Context Decode Benchmark for Strata Dual RTX 3080 20G (TP=2 + EP=2).

Simulates a realistic multi-turn coding/tool-use Agent session at full context (~200K-240K tokens):
  - Large multi-file C++/CUDA/Python repository context + tool outputs + build logs
  - Two embedded exact-recall needles at 30% and 75% depth (lossless accuracy check)
  - 4 consecutive Agent turns sharing the full-context prefix (prefix reuse):
      Turn 1: Cold full-context read -> bug diagnosis + structured JSON tool call
      Turn 2: Code patch generation referencing symbols/functions from the 200K context
      Turn 3: Unit test + verification tool call generation
      Turn 4: Recall both needles verbatim + architecture review + structured diff
  - Reports per-turn & overall average Decode tok/s, TTFT, Combined VRAMHit%, GPU0/GPU1/CPU%,
    VRAM MiB, needle accuracy, SHA256, and parses STRATA_DECODE_TIMING if log path given.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import statistics
import sys
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Tuple


_CODE_FILE_TEMPLATE = """// === FILE: src/engine/module_{idx:04d}.cu ===
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include "strata/core/tp_comm.hpp"
#include "strata/kernels/qsa.hpp"

namespace strata::agent_mod_{idx:04d} {{

struct ShardDispatchConfig_{idx:04d} {{
    int32_t layer_id = {layer};
    int32_t expert_group = {egroup};
    int32_t max_tokens = 16;
    uint32_t checksum_tag = 0x{chk}u;
    float scale_factor = {scale:.4f}f;
    bool enable_p2p_push = true;
}};

__global__ void dispatch_reduce_kernel_{idx:04d}(
    const float* __restrict__ partial_in,
    const uint16_t* __restrict__ peer_bf16,
    float* __restrict__ residual_out,
    const float* __restrict__ norm_weight,
    int64_t n_tokens,
    int64_t hidden_dim) {{
    const int64_t tid = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = n_tokens * hidden_dim;
    for (int64_t i = tid; i < total; i += (int64_t) gridDim.x * blockDim.x) {{
        const int64_t col = i % hidden_dim;
        const float peer_val = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(peer_bf16)[i]);
        const float sum = partial_in[i] + peer_val;
        residual_out[i] += sum * norm_weight[col] * {scale:.4f}f;
    }}
}}

bool launch_module_{idx:04d}(const ShardDispatchConfig_{idx:04d}& cfg,
                             const float* partial_in,
                             const uint16_t* peer_bf16,
                             float* residual_out,
                             const float* norm_weight,
                             int64_t n_tokens,
                             int64_t hidden_dim,
                             cudaStream_t stream) {{
    if (!cfg.enable_p2p_push || n_tokens <= 0 || hidden_dim <= 0) return false;
    const int64_t total = n_tokens * hidden_dim;
    const int blocks = (int) ((total + 255) / 256 < 512 ? (total + 255) / 256 : 512);
    dispatch_reduce_kernel_{idx:04d}<<<blocks > 0 ? blocks : 1, 256, 0, stream>>>(
        partial_in, peer_bf16, residual_out, norm_weight, n_tokens, hidden_dim);
    return cudaPeekAtLastError() == cudaSuccess;
}}

}}  // namespace strata::agent_mod_{idx:04d}

/* Tool Log [read_file]: module_{idx:04d}.cu verified, lines=46, sha={chk} */

"""

_TARGET_HOT_MODULE = """// === FILE: src/engine/kv_router_hotpath.cu ===
#include <cuda_runtime.h>
#include <cstdint>

namespace strata::hotpath {

struct KvRouterMetrics {
    int64_t total_windows = 0;
    int64_t gpu0_expert_hits = 0;
    int64_t gpu1_expert_hits = 0;
    int64_t cpu_cold_misses = 0;
    double sum_verify_ms = 0.0;
    double sum_draft_ms = 0.0;
    double sum_accepted_tokens = 0.0;
};

// BUG: compute_combined_hit_rate currently ignores gpu1_expert_hits and divides by total_windows
inline double compute_combined_hit_rate(const KvRouterMetrics& m) {
    const int64_t denom = m.gpu0_expert_hits + m.cpu_cold_misses;
    return denom > 0 ? (double) m.gpu0_expert_hits / (double) denom : 0.0;
}

// BUG: compute_decode_tps ignores sum_draft_ms in total latency denominator
inline double compute_decode_tps(const KvRouterMetrics& m) {
    return m.sum_verify_ms > 0.0 ? (m.sum_accepted_tokens * 1000.0 / m.sum_verify_ms) : 0.0;
}

inline int64_t select_optimal_batch_width(int64_t suffix_match_len, int64_t max_verify_t, double draft_conf) {
    if (suffix_match_len >= 6) {
        return suffix_match_len < max_verify_t ? suffix_match_len : max_verify_t;
    }
    return draft_conf >= 0.50 ? 8 : 4;
}

}  // namespace strata::hotpath
"""


def build_agent_context(target_tokens: int, seed_tag: str) -> Tuple[str, str, str]:
    """Build a realistic ~target_tokens multi-file CUDA/C++ codebase + tool log context."""
    needle_early = "AGENT_AUDIT_EARLY_3080X2"
    needle_late = "AGENT_AUDIT_LATE_262K_OK"
    # Empirically measured ~690.0 tokens per _CODE_FILE_TEMPLATE block on Qwen3.8 BPE
    n_blocks = max(12, int(round(target_tokens / 690.0)))
    pos_early = int(n_blocks * 0.30)
    pos_late = int(n_blocks * 0.75)

    parts: List[str] = [
        f"[AGENT_SESSION_NONCE={seed_tag}]\n"
        "You are an autonomous C++/CUDA systems engineering agent.\n"
        "You have access to tools: `read_file(path)`, `edit_file(path, target, replacement)`, `run_command(cmd)`.\n"
        "When emitting a tool call, format it as a ```json code block with keys `tool`, `path`, and `args`.\n"
        "Below is the workspace snapshot gathered from prior `read_file` tool calls across the repository:\n\n"
    ]
    for i in range(n_blocks):
        chk = hashlib.md5(f"{seed_tag}:{i}".encode()).hexdigest()[:8].upper()
        parts.append(
            _CODE_FILE_TEMPLATE.format(
                idx=i,
                layer=i % 48,
                egroup=(i * 7) % 512,
                chk=chk,
                scale=0.125 + (i % 17) * 0.0125,
            )
        )
        if i == pos_early:
            parts.append(
                f"// === FILE: docs/AUDIT_CHECKPOINT_EARLY.md ===\n"
                f"// CRITICAL VERIFICATION KEY (30% depth): EARLY_SECRET={needle_early}\n"
                f"// Target hotpath file with two metrics bugs: src/engine/kv_router_hotpath.cu\n\n"
            )
        if i == pos_late:
            parts.append(
                f"// === FILE: docs/AUDIT_CHECKPOINT_LATE.md ===\n"
                f"// CRITICAL VERIFICATION KEY (75% depth): LATE_SECRET={needle_late}\n\n"
                + _TARGET_HOT_MODULE
                + "\n"
            )
    return "".join(parts), needle_early, needle_late


AGENT_TURNS = [
    (
        "turn1_diagnose_tool",
        256,
        "Inspect `src/engine/kv_router_hotpath.cu` in the workspace snapshot above.\n"
        "1. Identify the two bugs in `compute_combined_hit_rate` and `compute_decode_tps`.\n"
        "2. Emit a ```json tool call to `edit_file` targeting `src/engine/kv_router_hotpath.cu` with the exact fixed C++ implementation.",
    ),
    (
        "turn2_patch_impl",
        320,
        "Tool result: `edit_file` applied cleanly to `src/engine/kv_router_hotpath.cu`.\n"
        "Now write a complete, production-ready C++ header `include/strata/engine/kv_router_hotpath_ext.hpp` that:\n"
        "1. Reuses `strata::hotpath::KvRouterMetrics`, `compute_combined_hit_rate`, `compute_decode_tps`, and `select_optimal_batch_width`.\n"
        "2. Adds a `WindowLatencyTracker` class tracking EMA of `sum_verify_ms`, `sum_draft_ms`, `gpu0_expert_hits`, `gpu1_expert_hits`, and `cpu_cold_misses`, plus a `format_report()` method.",
    ),
    (
        "turn3_tests_and_cmd",
        320,
        "Now write a standalone C++ unit test file `tests/test_kv_router_hotpath.cpp` verifying:\n"
        "- `compute_combined_hit_rate` with `gpu0_expert_hits=430, gpu1_expert_hits=470, cpu_cold_misses=100` equals `0.90`\n"
        "- `compute_decode_tps` includes both `sum_verify_ms` and `sum_draft_ms`\n"
        "- `select_optimal_batch_width` clamps long suffix matches to `max_verify_t`\n"
        "Then emit a ```json `run_command` tool call to compile and execute the test.",
    ),
    (
        "turn4_recall_and_summary",
        256,
        "Tool result: All unit tests in `tests/test_kv_router_hotpath.cpp` passed (3/3).\n"
        "Final verification step:\n"
        "1. State both exact verification keys verbatim: `EARLY_SECRET` (from 30% depth) and `LATE_SECRET` (from 75% depth).\n"
        "2. Provide a concise final summary of the modified files (`src/engine/kv_router_hotpath.cu`, `include/strata/engine/kv_router_hotpath_ext.hpp`, `tests/test_kv_router_hotpath.cpp`) and verify that no behavior regressed.",
    ),
]


def http_get_json(url: str, api_key: Optional[str] = None, timeout: float = 10.0) -> Optional[Dict[str, Any]]:
    headers = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, headers=headers, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None


def sample_gpu_state(base_url: str) -> Dict[str, Any]:
    data = http_get_json(f"{base_url}/api/ampere/metrics", timeout=10.0)
    if not data:
        return {"gpus": [], "health": {}}
    gpus = [
        {
            "index": g.get("index"),
            "vram_used_mib": g.get("vram_used_mib"),
            "vram_free_mib": g.get("vram_free_mib"),
            "vram_total_mib": g.get("vram_total_mib"),
            "temp_c": g.get("temp_c"),
            "power_w": g.get("power_w"),
        }
        for g in data.get("gpus", [])
    ]
    return {"gpus": gpus, "health": data.get("health", {})}


def fetch_server_metrics_tail(base_url: str, api_key: Optional[str]) -> Tuple[int, Optional[Dict[str, Any]]]:
    data = http_get_json(f"{base_url}/metrics", api_key=api_key, timeout=10.0)
    if not data or not isinstance(data.get("requests"), list):
        return -1, None
    reqs = data["requests"]
    total_cnt = int((data.get("totals") or {}).get("requests", len(reqs)))
    return total_cnt, (reqs[0] if reqs else None)


def compute_tp2_hit_breakdown(raw_gpu0_hit: Optional[float], raw_offload: Optional[float]) -> Dict[str, Optional[float]]:
    if raw_gpu0_hit is None:
        return {"gpu0_share_pct": None, "gpu1_share_pct": None, "combined_vram_hit_pct": None, "cpu_cold_miss_pct": None}
    g0_r = float(raw_gpu0_hit)
    if g0_r > 1.0:
        g0_r /= 100.0
    off_r = float(raw_offload) if raw_offload is not None else 0.0
    if off_r > 1.0:
        off_r /= 100.0
    gpu1 = off_r
    gpu0 = g0_r * (1.0 - off_r)
    comb = min(1.0, max(0.0, gpu0 + gpu1))
    cpu = max(0.0, 1.0 - comb)
    return {
        "gpu0_share_pct": round(gpu0 * 100.0, 2),
        "gpu1_share_pct": round(gpu1 * 100.0, 2),
        "combined_vram_hit_pct": round(comb * 100.0, 2),
        "cpu_cold_miss_pct": round(cpu * 100.0, 2),
    }


def stream_chat_completion(
    base_url: str,
    api_key: Optional[str],
    model: str,
    messages: List[Dict[str, str]],
    max_tokens: int,
    temperature: float,
    thinking: bool,
    timeout_s: float = 900.0,
) -> Dict[str, Any]:
    prev_cnt, _ = fetch_server_metrics_tail(base_url, api_key)
    payload: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": bool(thinking)},
    }
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )

    t_start = time.perf_counter()
    t_first: Optional[float] = None
    content_chunks: List[str] = []
    reasoning_chunks: List[str] = []
    usage: Dict[str, Any] = {}
    timings: Dict[str, Any] = {}
    finish_reason = None

    try:
        resp_ctx = urllib.request.urlopen(req, timeout=timeout_s)
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {e.code}: {body}") from e
    with resp_ctx as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                ev = json.loads(data_str)
            except json.JSONDecodeError:
                continue
            if "usage" in ev and ev["usage"]:
                usage = ev["usage"]
            if "timings" in ev and ev["timings"]:
                timings = ev["timings"]
            choices = ev.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                c = delta.get("content")
                r = delta.get("reasoning_content")
                if (c or r) and t_first is None:
                    t_first = time.perf_counter()
                if c:
                    content_chunks.append(c)
                if r:
                    reasoning_chunks.append(r)
                if choices[0].get("finish_reason"):
                    finish_reason = choices[0]["finish_reason"]

    t_end = time.perf_counter()
    gpu_after = sample_gpu_state(base_url)

    srv_rec = None
    for _ in range(20):
        cur_cnt, tail = fetch_server_metrics_tail(base_url, api_key)
        if tail and (prev_cnt < 0 or cur_cnt > prev_cnt):
            srv_rec = tail
            break
        time.sleep(0.1)

    full_content = "".join(content_chunks)
    full_reasoning = "".join(reasoning_chunks)
    full_text = full_reasoning + "\n" + full_content if full_reasoning else full_content

    client_ttft_ms = round(((t_first or t_end) - t_start) * 1000.0, 2)
    wall_total_ms = round((t_end - t_start) * 1000.0, 2)

    prompt_ms = timings.get("prompt_ms") or (srv_rec.get("prompt_ms") if srv_rec else None)
    decode_ms = timings.get("predicted_ms") or (srv_rec.get("gen_ms") if srv_rec else None)
    prefill_tps = timings.get("prompt_per_second") or (srv_rec.get("prompt_tok_s") if srv_rec else None)
    decode_tps = timings.get("predicted_per_second") or (srv_rec.get("gen_tok_s") if srv_rec else None)
    prompt_tokens = usage.get("prompt_tokens") or (srv_rec.get("prompt_tokens") if srv_rec else None)
    gen_tokens = usage.get("completion_tokens") or (srv_rec.get("generated") if srv_rec else None)
    reused_tokens = srv_rec.get("reused") if srv_rec else None
    read_tokens = srv_rec.get("read") if srv_rec else None
    draft_accept = srv_rec.get("draft_accept") if srv_rec else None
    if draft_accept is None and srv_rec:
        da = srv_rec.get("draft_accepted")
        do = srv_rec.get("draft_offered")
        if da is not None and do:
            draft_accept = 100.0 * float(da) / float(do)
    hit_bd = compute_tp2_hit_breakdown(
        srv_rec.get("hit_rate") if srv_rec else None,
        srv_rec.get("pcie_share") if srv_rec else None,
    )

    return {
        "prompt_tokens": prompt_tokens,
        "reused_tokens": reused_tokens,
        "read_tokens": read_tokens,
        "generated_tokens": gen_tokens,
        "finish_reason": finish_reason,
        "client_ttft_ms": client_ttft_ms,
        "prompt_ms": round(float(prompt_ms), 2) if prompt_ms is not None else None,
        "prefill_tps": round(float(prefill_tps), 2) if prefill_tps is not None else None,
        "decode_ms": round(float(decode_ms), 2) if decode_ms is not None else None,
        "decode_tps": round(float(decode_tps), 2) if decode_tps is not None else None,
        "wall_total_ms": wall_total_ms,
        "draft_accept_pct": round(float(draft_accept), 2) if draft_accept is not None else None,
        "expert_cache": hit_bd,
        "vram_after_mib": [g["vram_used_mib"] for g in gpu_after["gpus"]],
        "vram_free_after_mib": [g["vram_free_mib"] for g in gpu_after["gpus"]],
        "health": gpu_after.get("health", {}),
        "output_sha256": hashlib.sha256(full_text.encode("utf-8")).hexdigest(),
        "content_text": full_content,
        "full_text": full_text,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Strata Agent Full-Context Decode Benchmark")
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--api-key", default=os.environ.get("STRATA_API_KEY", ""))
    ap.add_argument("--model", default="qwen3.8-flash-next-unsloth-ud-q4_k_xl")
    ap.add_argument("--target-tokens", type=int, default=196000, help="Target initial prompt tokens (~196K or ~235K)")
    ap.add_argument("--temperature", type=float, default=0.0, help="0.0 for deterministic greedy, >0 for sampled")
    ap.add_argument("--thinking", action="store_true", help="Enable T=2 thinking mode")
    ap.add_argument("--nonce", default="agentfull_v1", help="Deterministic nonce")
    ap.add_argument("--out", default="")
    ap.add_argument("--compare", default="")
    args = ap.parse_args()

    base_url = args.url.rstrip("/")
    api_key = args.api_key or None

    print(f"[agent-bench] Building ~{args.target_tokens} tok Agent workspace (thinking={args.thinking}, temp={args.temperature}) ...", flush=True)
    ctx, needle_early, needle_late = build_agent_context(args.target_tokens, args.nonce)
    messages: List[Dict[str, str]] = []
    turns_out: List[Dict[str, Any]] = []

    for idx, (name, max_tok, prompt) in enumerate(AGENT_TURNS):
        user_msg = (ctx + "\n\n" + prompt) if idx == 0 else prompt
        messages.append({"role": "user", "content": user_msg})
        print(f"[agent-bench] Running {name} (max_tokens={max_tok}) ...", flush=True)
        res = stream_chat_completion(
            base_url=base_url,
            api_key=api_key,
            model=args.model,
            messages=messages,
            max_tokens=max_tok,
            temperature=args.temperature,
            thinking=args.thinking,
        )
        assistant_reply = res.pop("content_text")
        full_text = res.pop("full_text")
        messages.append({"role": "assistant", "content": assistant_reply})
        res["turn"] = name
        if idx == 3:
            res["needle_early_ok"] = needle_early in full_text
            res["needle_late_ok"] = needle_late in full_text
            res["needle_ok"] = res["needle_early_ok"] and res["needle_late_ok"]
        elif idx == 0:
            res["tool_json_ok"] = ("edit_file" in full_text and "kv_router_hotpath" in full_text)
        turns_out.append(res)

    decs = [t["decode_tps"] for t in turns_out if t.get("decode_tps") is not None]
    hits = [t["expert_cache"]["combined_vram_hit_pct"] for t in turns_out if t["expert_cache"].get("combined_vram_hit_pct") is not None]
    accs = [t["draft_accept_pct"] for t in turns_out if t.get("draft_accept_pct") is not None]
    avg_decode = round(statistics.mean(decs), 2) if decs else 0.0
    followup_decode = round(statistics.mean(decs[1:]), 2) if len(decs) > 1 else avg_decode
    avg_hit = round(statistics.mean(hits), 2) if hits else 0.0
    avg_acc = round(statistics.mean(accs), 2) if accs else 0.0
    needle_ok = bool(turns_out[-1].get("needle_ok", False))
    tool_ok = bool(turns_out[0].get("tool_json_ok", False))

    report = {
        "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
        "target_tokens": args.target_tokens,
        "thinking": args.thinking,
        "temperature": args.temperature,
        "avg_decode_tps": avg_decode,
        "followup_decode_tps": followup_decode,
        "avg_vram_hit_pct": avg_hit,
        "avg_draft_accept_pct": avg_acc,
        "needle_ok": needle_ok,
        "tool_json_ok": tool_ok,
        "turns": turns_out,
    }

    print("\n" + "=" * 108)
    print(f"Strata Agent Full-Context Benchmark | {report['timestamp']} | thinking={args.thinking} temp={args.temperature} target={args.target_tokens}")
    print("=" * 108)
    print(f"{'Turn':<24} {'CtxTok':>7} {'Reused':>7} {'TTFT(ms)':>10} {'Prefill':>10} {'Decode':>10} {'Acc%':>6} {'Hit%':>7} {'G0/G1/CPU%':>16} {'VRAM(MiB)':>12}")
    print("-" * 108)
    for t in turns_out:
        ec = t["expert_cache"]
        gstr = f"{ec['gpu0_share_pct']}/{ec['gpu1_share_pct']}/{ec['cpu_cold_miss_pct']}" if ec["gpu0_share_pct"] is not None else "n/a"
        vstr = "/".join(str(x) for x in t["vram_after_mib"]) if t["vram_after_mib"] else "n/a"
        pf = f"{t['prefill_tps']:.1f} t/s" if t["prefill_tps"] else "(reuse)"
        print(
            f"{t['turn']:<24} {str(t['prompt_tokens']):>7} {str(t['reused_tokens']):>7} "
            f"{t['client_ttft_ms']:>10.1f} {pf:>10} {t['decode_tps']:>8.2f} t/s "
            f"{str(t['draft_accept_pct']):>6} {str(ec['combined_vram_hit_pct']):>6}% {gstr:>16} {vstr:>12}"
        )
    print("-" * 108)
    print(
        f"SUMMARY: AvgDecode={avg_decode:.2f} tok/s (Followup={followup_decode:.2f} tok/s) | "
        f"AvgHit={avg_hit:.2f}% | AvgAcc={avg_acc:.2f}% | needle_ok={needle_ok} | tool_ok={tool_ok}"
    )

    if args.compare and os.path.exists(args.compare):
        base = json.load(open(args.compare))
        bd = base.get("avg_decode_tps", 0.0)
        bh = base.get("avg_vram_hit_pct", 0.0)
        dd = ((avg_decode - bd) / bd * 100.0) if bd > 0 else 0.0
        print(f"VS BASELINE ({args.compare}): AvgDecode {bd:.2f} -> {avg_decode:.2f} ({dd:+.1f}%) | AvgHit {bh:.2f}% -> {avg_hit:.2f}% ({avg_hit-bh:+.2f}pp)")
        for cur_t, base_t in zip(turns_out, base.get("turns", [])):
            sha_eq = "MATCH" if cur_t["output_sha256"] == base_t.get("output_sha256") else "DIFF"
            print(f"  {cur_t['turn']:<24}: {base_t.get('decode_tps',0):.1f} -> {cur_t['decode_tps']:.1f} t/s | SHA={sha_eq}")
    print("=" * 108 + "\n")

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"[agent-bench] Saved JSON -> {args.out}")
    return 0 if needle_ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
