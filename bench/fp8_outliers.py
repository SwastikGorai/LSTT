import json

d = json.load(open("results/fp8_scales_stats.json", encoding="utf-8"))
rows = d["rows"]
for th in (20, 50, 100, 200):
    sel = [r for r in rows if r["scale"] > th]
    print("threshold", th, "count", len(sel))
sel = [r for r in rows if r["scale"] > 50]
for r in sorted(sel, key=lambda r: -r["scale"]):
    print(f"  layer {r['layer']:2d} {r['component']:26s} {r['scale']:9.2f}")
downs = [r for r in rows if r["component"].endswith("down_proj")]
spike = [r for r in downs if r["scale"] > 50]
print("down_proj scales >50:", len(spike), "layers:", sorted({r["layer"] for r in spike}),
      "components:", sorted({r["component"] for r in spike}))
print("bytes for those down_proj tensors at F16: %.2f MiB (params %d)" % (len(spike) * 2304 * 768 * 2 / 2**20, len(spike) * 2304 * 768))
print("median of down_proj scales: %.3f" % sorted(r["scale"] for r in downs)[len(downs) // 2])
print("max/median(down_proj): %.1f" % (max(r["scale"] for r in downs) / sorted(r["scale"] for r in downs)[len(downs) // 2]))
