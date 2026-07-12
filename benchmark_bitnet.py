#!/usr/bin/env python3
"""
BitNet b1.58 2B benchmark — compares against Qwen2.5-1.5B results.
Run after BitNet.cpp is built at ~/Documents/BitNet/build/bin/llama-cli
"""

import json, os, subprocess, sys, time
from pathlib import Path

BITNET_BIN = Path.home() / "Documents/BitNet/build/bin/llama-cli"
BITNET_MODEL = Path.home() / "Documents/llama-cpp-models/bitnet-b1.58-2B-i2s.gguf"
TICKERS = ["SCHD", "BAC", "SPYD"]
TEMP_FILE = "/tmp/bitnet_bench.json"

def run_bitnet_inference(prompt: str, n_predict: int = 100) -> dict:
    """Run BitNet via llama-cli and measure performance."""
    start = time.time()
    
    # Measure with /usr/bin/time for RAM
    cmd = [
        "/usr/bin/time", "-v",
        str(BITNET_BIN),
        "-m", str(BITNET_MODEL),
        "-p", prompt,
        "-n", str(n_predict),
        "--temp", "0",
        "-t", "4",  # 4 threads
        "-c", "1024",
    ]
    
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    elapsed = time.time() - start
    
    max_ram_mb = 0
    for line in result.stderr.split("\n"):
        if "Maximum resident set size" in line:
            max_ram_mb = int(line.split(":")[-1].strip()) // 1024
    
    return {
        "stdout": result.stdout,
        "stderr": result.stderr,
        "time_seconds": round(elapsed, 1),
        "max_ram_mb": max_ram_mb,
        "exit_code": result.returncode,
        "output_length": len(result.stdout),
    }


def main():
    print("=" * 60)
    print("BitNet b1.58 2B Benchmark")
    print("=" * 60)
    
    if not BITNET_BIN.exists():
        print(f"ERROR: BitNet binary not found at {BITNET_BIN}")
        print("Build it first: cd ~/Documents/BitNet && mkdir build && cd build && cmake .. && make -j4")
        sys.exit(1)
    
    if not BITNET_MODEL.exists():
        print(f"ERROR: BitNet model not found at {BITNET_MODEL}")
        sys.exit(1)
    
    print(f"Binary: {BITNET_BIN}")
    print(f"Model:  {BITNET_MODEL} ({BITNET_MODEL.stat().st_size / 1024 / 1024:.0f} MB)")
    print()
    
    results = {}
    for ticker in TICKERS:
        print(f"Testing {ticker}...")
        prompt = f"Analyze stock {ticker}. Market data shows 52-week range. Provide verdict."
        r = run_bitnet_inference(prompt, n_predict=100)
        results[ticker] = r
        print(f"  Time: {r['time_seconds']}s | RAM: {r['max_ram_mb']}MB | Exit: {r['exit_code']} | Out: {r['output_length']} chars")
    
    # Summary
    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)
    
    for ticker, r in results.items():
        status = "✓" if r["exit_code"] == 0 else "✗"
        print(f"{status} {ticker}: {r['time_seconds']}s | {r['max_ram_mb']}MB | {r['output_length']} chars")
    
    # Save
    with open(TEMP_FILE, "w") as f:
        # Only save the summary, not full output
        summary = {t: {k: v for k, v in r.items() if k != "stdout"} for t, r in results.items()}
        json.dump(summary, f, indent=2)
    print(f"\nSaved to {TEMP_FILE}")
    
    # Comparison with Qwen
    print("\n" + "=" * 60)
    print("COMPARISON")
    print("=" * 60)
    print(f"{'Metric':<20} {'BitNet 2B':<16} {'Qwen2.5-1.5B':<16}")
    print("-" * 52)
    
    qwen_time = 55  # from previous benchmark
    bitnet_time = sum(r["time_seconds"] for r in results.values()) / len(results)
    print(f"{'Avg time/ticker':<20} {bitnet_time:>5.0f}s{'':<10} {qwen_time:>5.0f}s{'':<10}")


if __name__ == "__main__":
    main()
