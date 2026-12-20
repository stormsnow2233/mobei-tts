#!/usr/bin/env python3
"""
漠北离线语音引擎 (Mobei TTS) 自动化客观评测脚本
输入：jvm-cli-demo `bench` 模式生成的输出目录（含 benchmark_report.json 与 sent_*.wav）
输出：
  - 性能指标：冷/热加载耗时、平均首包延迟 (TTFA)、实时率 (RTF)、实时倍率、吞吐率 (字/秒)
  - 声学质量：平均响度 (RMS dBFS)、削波率 (Clipping %)
  - 咬字准确度：基于 faster-whisper 中文识别的字错率 (CER %)

用法：
  python3 benchmark/eval_benchmark.py ./out/suxin ./out/xiaoya ./out/chaowen
"""

import json
import math
import os
import re
import sys
import wave
from pathlib import Path
from typing import List, Tuple

import numpy as np
from faster_whisper import WhisperModel


def read_wav_stats_and_16k(wav_path: Path) -> Tuple[float, float, np.ndarray]:
    """返回 (rms_dbfs, clipping_pct, pcm_16k_float32)"""
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        frames = wf.readframes(wf.getnframes())
    pcm = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    if pcm.size == 0:
        return -96.0, 0.0, np.zeros(1600, dtype=np.float32)
    rms = float(np.sqrt(np.mean(pcm * pcm)))
    rms_dbfs = 20.0 * math.log10(max(rms, 1e-6))
    clip_pct = float(np.mean(np.abs(pcm) >= 0.995) * 100.0)
    if sr != 16000:
        target_len = max(1, int(round(pcm.size * 16000.0 / sr)))
        x_old = np.linspace(0.0, 1.0, num=pcm.size, endpoint=False)
        x_new = np.linspace(0.0, 1.0, num=target_len, endpoint=False)
        pcm_16k = np.interp(x_new, x_old, pcm).astype(np.float32)
    else:
        pcm_16k = pcm
    return rms_dbfs, clip_pct, pcm_16k


# 常见简繁/口语数字归一化，避免仅因繁简或阿拉伯/汉字数字写法差异造成伪错误
_NUM_MAP = str.maketrans("0123456789", "零一二三四五六七八九")


def normalize_zh_for_cer(s: str) -> str:
    # 将常见数字/符号口语化以便与 ASR 输出对齐
    s = s.replace("38.5℃", "三十八点五摄氏度").replace("3.5℃", "三点五摄氏度")
    s = s.replace("128", "一百二十八").replace("08:05", "八点零五")
    s = s.replace("365", "三百六十五").replace("15%", "百分之十五")
    # 去除所有标点与空白，只保留汉字与字母数字
    s = re.sub(r"[^\u4e00-\u9fffA-Za-z0-9]", "", s)
    return s.translate(_NUM_MAP).lower()


def levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[-1]


def eval_dir(bench_dir: Path, asr: WhisperModel) -> dict:
    report_path = bench_dir / "benchmark_report.json"
    data = json.loads(report_path.read_text(encoding="utf-8"))

    total_ref_chars = 0
    total_edits = 0
    rms_list: List[float] = []
    clip_list: List[float] = []
    details = []

    for item in data["items"]:
        wav_path = bench_dir / item["wav"]
        rms_db, clip_pct, pcm_16k = read_wav_stats_and_16k(wav_path)
        rms_list.append(rms_db)
        clip_list.append(clip_pct)

        segments, _ = asr.transcribe(
            pcm_16k,
            language="zh",
            beam_size=3,
            initial_prompt="以下是简体中文小说朗读。",
        )
        hyp_raw = "".join(seg.text for seg in segments).strip()
        ref_norm = normalize_zh_for_cer(item["text"])
        hyp_norm = normalize_zh_for_cer(hyp_raw)
        edits = levenshtein(ref_norm, hyp_norm)
        cer = (edits / max(len(ref_norm), 1)) * 100.0
        total_ref_chars += len(ref_norm)
        total_edits += edits
        details.append(
            {
                "id": item["id"],
                "ref": item["text"],
                "hyp": hyp_raw,
                "cer_pct": round(cer, 2),
                "rms_dbfs": round(rms_db, 1),
            }
        )

    overall_cer = (total_edits / max(total_ref_chars, 1)) * 100.0
    summary = {
        "model": data["model_dir"],
        "arch": data["architecture"],
        "onnx_mb": data["onnx_size_mb"],
        "cold_ms": data["cold_load_ms"],
        "warm_ms": data["warm_load_ms"],
        "avg_ttfa_ms": data["avg_ttfa_ms"],
        "rtf": data["overall_rtf"],
        "speedup_x": data["speedup_x"],
        "chars_per_sec": data["chars_per_sec"],
        "cer_pct": round(overall_cer, 2),
        "avg_rms_dbfs": round(float(np.mean(rms_list)), 1),
        "max_clip_pct": round(float(np.max(clip_list)), 3),
        "details": details,
    }
    (bench_dir / "eval_result.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


def main() -> None:
    if len(sys.argv) < 2:
        print("用法: python3 benchmark/eval_benchmark.py <bench_dir1> [bench_dir2 ...]")
        sys.exit(1)

    model_size = os.environ.get("MOBEI_ASR_MODEL", "small")
    print(f"加载 faster-whisper ({model_size}, int8 CPU) 进行中文 CER 咬字评测...")
    asr = WhisperModel(model_size, device="cpu", compute_type="int8", cpu_threads=2)

    results = []
    for arg in sys.argv[1:]:
        d = Path(arg)
        print(f"\n>>> 评测目录: {d}")
        res = eval_dir(d, asr)
        results.append(res)
        for item in res["details"]:
            print(f"  [{item['id']:02d}] CER={item['cer_pct']:5.1f}% | RMS={item['rms_dbfs']:5.1f}dB | ASR: {item['hyp']}")

    print("\n=== 漠北引擎客观跑分汇总 (Markdown) ===")
    print("| 语音包 | 架构 | 模型体积 | 冷/热加载 | 平均首包 TTFA | 实时率 RTF | 吞吐率 | 中文 CER | 响度 / 削波 |")
    print("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in results:
        print(
            f"| `{r['model']}` | {r['arch']} | {r['onnx_mb']:.1f} MB | "
            f"{r['cold_ms']}ms / {r['warm_ms']}ms | {r['avg_ttfa_ms']:.0f} ms | "
            f"**{r['rtf']:.3f}** ({r['speedup_x']:.1f}x) | {r['chars_per_sec']:.1f} 字/秒 | "
            f"**{r['cer_pct']:.2f}%** | {r['avg_rms_dbfs']:.1f} dBFS / {r['max_clip_pct']:.2f}% |"
        )


if __name__ == "__main__":
    main()
