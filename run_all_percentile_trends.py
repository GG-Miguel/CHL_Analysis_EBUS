"""
Run cluster trend analysis for all percentile thresholds
"""
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.utils.config import CLUSTER_PERCENTILES

percentiles = CLUSTER_PERCENTILES

print("=" * 70)
print("RUNNING CLUSTER TREND ANALYSIS FOR ALL PERCENTILE THRESHOLDS")
print("=" * 70)
print(f"\nPercentiles: {percentiles}")
print("\n")

results = {}

for pct in percentiles:
    print(f"\n{'=' * 70}")
    print(f"Processing P{pct}")
    print(f"{'=' * 70}\n")
    
    # Run the notebook; the percentile is passed via CHL_PERCENTILE
    env = {**os.environ, "CHL_PERCENTILE": str(pct)}
    result = subprocess.run([sys.executable, 'notebooks/09_cluster_trends.py'], env=env,
                          capture_output=True, text=True)
    
    if result.returncode != 0:
        print(f"ERROR for P{pct}:")
        print(result.stderr)
        results[pct] = {'status': 'error', 'error': result.stderr}
    else:
        # Extract summary from output
        output = result.stdout
        if '=== SUMMARY ===' in output:
            summary_start = output.find('=== SUMMARY ===')
            results[pct] = {'status': 'success', 'summary': output[summary_start:]}
            print(f"P{pct} completed successfully")
        else:
            results[pct] = {'status': 'success', 'summary': 'No summary found'}

print("\n" + "=" * 70)
print("FINAL SUMMARY - ALL PERCENTILES")
print("=" * 70)

for pct in percentiles:
    print(f"\n{'=' * 70}")
    print(f"P{pct}")
    print(f"{'=' * 70}")
    if pct in results:
        if results[pct]['status'] == 'error':
            print(f"ERROR: {results[pct]['error'][:500]}")
        else:
            print(results[pct]['summary'][:1000])
    else:
        print("Not processed")

print("\n" + "=" * 70)
print("Analysis complete for all percentiles")
print("=" * 70)
