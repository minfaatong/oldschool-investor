#!/usr/bin/env python3
"""
Head-to-head benchmark of LLM models for investment analysis quality.
Tests: Gemma 4B, Phi-4-mini 3.8B, BitNet b1.58 2B
Metrics: speed, VRAM/RAM usage, analysis quality
"""

import json
import os
import subprocess
import sys
import time
from collections import OrderedDict
from pathlib import Path

PROJECT_DIR = Path.home() / "Documents/trading-library-rag"
RESULTS_FILE = PROJECT_DIR / "benchmark_results.json"
TICKERS = ["SCHD", "BAC", "SPYD"]
MODEL_DIR = Path.home() / "Documents/llama-cpp-models"

MODELS = OrderedDict()
MODELS["phi-4-mini"] = {
    "path": str(MODEL_DIR / "Phi-4-mini-instruct-Q4_K_M.gguf"),
    "label": "Phi-4-mini 3.8B (Q4_K_M)",
    "gpu": -1,
    "size_gb": 2.3,
    "rank": 1,  # expected quality rank
}
MODELS["gemma-4b"] = {
    "path": str(MODEL_DIR / "gemma-4-E4B-it-Q4_K_M.gguf"),
    "label": "Gemma 4B (Q4_K_M)",
    "gpu": -1,
    "size_gb": 4.7,
    "rank": 2,
}
MODELS["qwen-1.5b"] = {
    "path": str(MODEL_DIR / "Qwen2.5-1.5B-Instruct-Q4_K_M.gguf"),
    "label": "Qwen2.5-1.5B (Q4_K_M)",
    "gpu": 0,  # CPU-only, small enough to test
    "size_gb": 1.1,
    "rank": 3,
}


def measure_quality(model_name: str, model_path: str, gpu_layers: int) -> dict:
    """Run analysis on 3 tickers and measure quality metrics."""
    results = {"model": model_name, "tickers": {}}
    
    for ticker in TICKERS:
        print(f"  Testing {ticker} with {model_name}...")
        
        # Build command
        cmd = [
            sys.executable, "-u",
            str(PROJECT_DIR / "analyze.py"),
            ticker,
            "--model", model_path,
            "--quiet",
        ]
        if gpu_layers == 0:
            cmd.append("--cpu")
        else:
            cmd.extend(["--gpu-layers", str(gpu_layers)])
        
        # Time it and capture output + memory
        start = time.time()
        
        # Run with memory tracking
        mem_cmd = ["/usr/bin/time", "-v"] + cmd
        try:
            result = subprocess.run(
                mem_cmd,
                capture_output=True, text=True, timeout=600
            )
            elapsed = time.time() - start
            
            # Parse memory from stderr
            max_mem_mb = 0
            for line in result.stderr.split("\n"):
                if "Maximum resident set size" in line:
                    max_mem_mb = int(line.split(":")[-1].strip()) // 1024  # KB -> MB
            
            stdout = result.stdout
            stderr = result.stderr
            
            # Check for errors
            has_error = result.returncode != 0
            error_msg = result.stderr[:500] if has_error else ""
            
            # Parse verdict + confidence from the full output (not just --quiet)
            # --quiet emits the analysis text directly with **Verdict:** and **Confidence:**
            full_output = stdout + stderr
            verdict = "?"
            confidence = 0
            for line in full_output.split("\n"):
                if "Verdict:" in line or "结论：" in line:
                    v = line.split(":")[-1].strip().upper()
                    for vv in ["BUY", "SELL", "HOLD", "TRIM", "ACCUMULATE"]:
                        if vv in v:
                            verdict = vv
                            break
                if "Confidence:" in line or "信心：" in line:
                    c = line.split(":")[-1].strip().upper()
                    if "HIGH" in c or "高" in c: confidence = 85
                    elif "MODERATE" in c or "中" in c: confidence = 65
                    elif "LOW" in c or "低" in c: confidence = 45
            
            results["tickers"][ticker] = {
                "time_seconds": round(elapsed, 1),
                "max_ram_mb": max_mem_mb,
                "verdict": verdict,
                "confidence": confidence,
                "has_error": has_error,
                "output_length": len(stdout),
                "error": error_msg if has_error else "",
            }
            
            status = "✓" if not has_error else "✗"
            print(f"    {status} {elapsed:.0f}s | {max_mem_mb}MB | {verdict} {confidence}%")
            
        except subprocess.TimeoutExpired:
            print(f"    ⏰ TIMEOUT (>600s)")
            results["tickers"][ticker] = {
                "time_seconds": 600,
                "max_ram_mb": 0,
                "verdict": "TIMEOUT",
                "confidence": 0,
                "has_error": True,
                "output_length": 0,
                "error": "timeout",
            }
        except Exception as e:
            print(f"    ❌ {e}")
            results["tickers"][ticker] = {
                "time_seconds": 0,
                "max_ram_mb": 0,
                "verdict": "ERROR",
                "confidence": 0,
                "has_error": True,
                "output_length": 0,
                "error": str(e),
            }
    
    return results


def compute_scores(results: dict) -> dict:
    """Compute aggregate quality and efficiency scores."""
    scores = {}
    
    for model_name, data in results.items():
        tickers = data["tickers"]
        total_time = sum(t["time_seconds"] for t in tickers.values())
        total_ram = max(t["max_ram_mb"] for t in tickers.values())
        errors = sum(1 for t in tickers.values() if t["has_error"])
        avg_conf = sum(t["confidence"] for t in tickers.values()) / max(len(tickers), 1)
        
        # Speed score: relative (lower is better, max 100)
        # Quality: higher average confidence is better
        # Efficiency: quality / (time * ram)
        
        quality_score = avg_conf  # 0-100
        
        scores[model_name] = {
            "total_time_s": total_time,
            "avg_time_s": total_time / len(tickers),
            "peak_ram_mb": total_ram,
            "errors": errors,
            "avg_confidence": round(avg_conf, 1),
            "quality_score": round(quality_score, 1),
            "model_size_gb": MODELS[model_name]["size_gb"],
        }
    
    return scores


def print_report(results: dict, scores: dict):
    """Print formatted comparison table."""
    print(f"\n{'='*80}")
    print(f"  MODEL BENCHMARK: Investment Analysis Quality & Performance")
    print(f"{'='*80}")
    print()
    
    # Model specs
    print(f"{'Model':<30} {'Size':<8} {'Params':<12} {'GPU':<8}")
    print("-" * 58)
    for key, m in MODELS.items():
        gpu = "Yes" if m["gpu"] == -1 else "CPU"
        params = {"gemma-4b": "4B", "phi-4-mini": "3.8B", "bitnet-2b": "2B"}.get(key, "?")
        print(f"{m['label']:<30} {m['size_gb']:.1f}GB{'':<4} {params:<12} {gpu:<8}")
    print()
    
    # Speed & memory
    print(f"{'Model':<25} {'Time/ticker':<15} {'Peak RAM':<12} {'RAM/GB':<10}")
    print("-" * 62)
    for key, s in sorted(scores.items(), key=lambda x: x[1]["avg_time_s"]):
        label = MODELS[key]["label"][:23]
        ram_per_gb = s["peak_ram_mb"] / MODELS[key]["size_gb"]
        ram_str = f"{s['peak_ram_mb']}MB" if s["peak_ram_mb"] > 0 else "N/A"
        print(f"{label:<25} {s['avg_time_s']:>5.0f}s{'':<10} {ram_str:<12} {ram_per_gb:>4.1f}x{'':<8}")
    print()
    
    # Quality
    print(f"{'Model':<25} {'Avg Confidence':<18} {'Quality':<10} {'Errors':<8}")
    print("-" * 61)
    for key, s in sorted(scores.items(), key=lambda x: x[1]["quality_score"], reverse=True):
        label = MODELS[key]["label"][:23]
        print(f"{label:<25} {s['avg_confidence']:>5.1f}%{'':<12} {s['quality_score']:>5.1f}{'':<8} {s['errors']}")
    print()
    
    # Per-ticker detail
    for model_name, data in results.items():
        label = MODELS[model_name]["label"][:30]
        print(f"\n  ── {label}")
        for ticker, t in data["tickers"].items():
            status = "✓" if not t["has_error"] else "✗"
            print(f"     {status} {ticker}: {t['verdict']:12s} | {t['confidence']:2d}% | {t['time_seconds']:>5.0f}s | {t['max_ram_mb']:>5}MB | {t['output_length']:>5} chars")
    
    # Verdict
    print(f"\n{'='*80}")
    print(f"  RECOMMENDATION")
    print(f"{'='*80}")
    print()
    
    # Winner by category
    fastest = min(scores, key=lambda k: scores[k]["avg_time_s"])
    best_quality = max(scores, key=lambda k: scores[k]["quality_score"])
    best_efficiency = max(scores, key=lambda k: (scores[k]["quality_score"] / max(scores[k]["avg_time_s"] * scores[k]["peak_ram_mb"] / 1000, 1)))
    
    print(f"  🏆 Fastest:       {MODELS[fastest]['label']} ({scores[fastest]['avg_time_s']:.0f}s/ticker)")
    print(f"  🏆 Best Quality:  {MODELS[best_quality]['label']} ({scores[best_quality]['quality_score']:.0f}/100)")
    print(f"  🏆 Best Efficiency: {MODELS[best_efficiency]['label']}")
    
    # Default recommendation
    if scores[best_quality]["peak_ram_mb"] <= 6000:  # fits in 6GB VRAM
        rec = best_quality
        rec_reason = "highest quality within VRAM budget"
    elif scores[best_efficiency]["quality_score"] >= 0.7 * scores[best_quality]["quality_score"] and scores[best_efficiency]["peak_ram_mb"] <= 4000:
        rec = best_efficiency
        rec_reason = "best quality-per-resource ratio"
    else:
        rec = best_quality
        rec_reason = "best quality, despite resource usage"
    
    print(f"\n  ✅ Default model: {MODELS[rec]['label']}")
    print(f"     Reason: {rec_reason}")
    print(f"\n  💡 For CPU-only (no GPU): {MODELS[fastest]['label'] if MODELS[fastest]['size_gb'] <= 2.5 else 'Use BitNet 2B or download a smaller model'}")
    print()


def main():
    print(f"Model benchmark: {len(MODELS)} models × {len(TICKERS)} tickers each")
    print(f"Tickers: {', '.join(TICKERS)}")
    print()
    
    all_results = {}
    
    for model_key, model_info in MODELS.items():
        print(f"{'='*60}")
        print(f"  {model_info['label']}")
        print(f"{'='*60}")
        print(f"  Path: {model_info['path']}")
        print(f"  GPU layers: {model_info['gpu']}")
        print()
        
        model_results = measure_quality(model_key, model_info["path"], model_info["gpu"])
        all_results[model_key] = model_results
        
        # Save intermediate results
        with open(RESULTS_FILE, "w") as f:
            json.dump({"results": all_results, "models": MODELS}, f, indent=2, default=str)
        
        print()
    
    scores = compute_scores(all_results)
    
    # Save final results
    with open(RESULTS_FILE, "w") as f:
        json.dump({"results": all_results, "scores": scores, "models": MODELS}, f, indent=2, default=str)
    
    print_report(all_results, scores)


if __name__ == "__main__":
    main()
