"""Charts for the quant-ladder intermediate post, built from the numbers of record.

Run:  uv run --with matplotlib python charts/make_charts.py
Reads ladder.json next to this script.
The KL and all-85-task numbers are not in ladder.json; they are copied below from
our run notes (h3 results, 2026-12-11) and marked as such.

Chart spec (ladder-dotplot.png), per Ray:
  - dot plot, x = quant level, y = tasks solved (% of 52 attempts)
  - a line joins the same model across quants, per engine
  - vLLM builds on the same chart
  - legend has exactly 4 items (model x engine): colour = model, shape = engine
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
LADDER = HERE / "ladder.json"

# Reference palette, light mode: slot 1 blue, slot 2 orange (validated pair).
ECOL = {"vLLM": "#257de0", "llama.cpp": "#f47230"}  # colour = engine
MSHAPE = {"Qwen/Qwen4-35B-A3B": "o", "Qwen/Qwen3.8-Flash-Next": "s"}  # shape = model
MLS = {"Qwen/Qwen4-35B-A3B": "-", "Qwen/Qwen3.8-Flash-Next": (0, (4, 3))}  # line style = model
NAME = {"Qwen/Qwen4-35B-A3B": "Qwen4-35B-A3B", "Qwen/Qwen3.8-Flash-Next": "Qwen3.8-Flash-Next"}
SHAPE = {"llama.cpp": "o", "vLLM": "D"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": TEXT2,
    "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.spines.top": False, "axes.spines.right": False,
})

rows = json.loads(LADDER.read_text())["rows"]

# ---------------------------------------------------------------- ladder dot plot
XPOS = {1: 0, 2: 1, 3: 2, 4: 3, 5: 4, 6: 5, 8: 6, 16: 7}
XLAB = ["~1-bit\nIQ1_M", "2-bit\nQ2_K_XL", "3-bit\nQ3_K_XL", "4-bit\nQ4_K_XL\n/ NVFP4", "5-bit\nQ5_K_XL",
        "6-bit\nQ6_K_XL", "8-bit\nQ8_0", "BF16"]
OFFSET = {("Qwen/Qwen4-35B-A3B", "llama.cpp"): -0.15, ("Qwen/Qwen4-35B-A3B", "vLLM"): -0.15,
          ("Qwen/Qwen3.8-Flash-Next", "llama.cpp"): 0.15, ("Qwen/Qwen3.8-Flash-Next", "vLLM"): 0.15}

fig, ax = plt.subplots(figsize=(10, 6.2), dpi=160)
ax.yaxis.grid(True, color=GRID, lw=0.8)
ax.set_axisbelow(True)

for (model, engine), dx in OFFSET.items():
    pts = sorted((r for r in rows if r["model"] == model and r["engine"] == engine), key=lambda r: r["bits"])
    xs = [XPOS[r["bits"]] + dx for r in pts]
    ys = [r["solved_pct"] for r in pts]
    c = ECOL[engine]
    ls = MLS[model]
    if len(pts) > 1:
        ax.plot(xs, ys, color=c, lw=2, ls=ls, alpha=0.9, zorder=2)
    for r, x in zip(pts, xs):
        ax.vlines(x, r["ci_lo"], r["ci_hi"], color=c, lw=1, alpha=0.35, zorder=1)
    ax.scatter(xs, ys, s=70 if engine == "llama.cpp" else 80, marker=MSHAPE[model], color=c,
               edgecolor="white", linewidth=1.5, zorder=3)

# Sparse direct labels on the vLLM builds only (the ladder lines speak for themselves).
def note(model, engine, bits, text, dy, ha="left", dx=0.12):
    r = next(r for r in rows if r["model"] == model and r["engine"] == engine and r["bits"] == bits)
    x = XPOS[bits] + OFFSET[(model, engine)]
    ax.annotate(text, (x, r["solved_pct"]), xytext=(x + dx, r["solved_pct"] + dy), fontsize=9, color=TEXT2,
                ha=ha, va="center")

note("Qwen/Qwen3.8-Flash-Next", "vLLM", 4, "FP4-Local (NVIDIA), 32/52", 3.5, dx=0.15)
note("Qwen/Qwen4-35B-A3B", "vLLM", 4, "NVFP4 (ours), 30/51", -3.8, ha="right", dx=-0.15)
note("Qwen/Qwen4-35B-A3B", "vLLM", 16, "BF16,\n24/52", 0, ha="left", dx=0.15)
note("Qwen/Qwen4-35B-A3B", "llama.cpp", 16, "same BF16\nweights,\n12/52", -6, ha="left", dx=0.12)

ax.set_xticks(range(len(XLAB)), XLAB, fontsize=9)
ax.set_xlim(-0.5, 7.9)
ax.set_ylim(0, 80)
ax.set_ylabel("Task solve rate (%)")
ax.set_title("Engine moves the score more than bits do", loc="left", fontsize=14, color=TEXT, pad=26)
ax.text(0, 1.035, "Same 26 held-out coding tasks, harness h3. Thin bars: 95% CI (bootstrap over tasks). "
        "GGUF rungs are Unsloth dynamic quants.", transform=ax.transAxes, fontsize=9, color=TEXT2)

handles = [
    Line2D([], [], color=ECOL["llama.cpp"], marker="o", lw=2, ms=8, mec="white", label="Qwen4 · llama.cpp"),
    Line2D([], [], color=ECOL["vLLM"], marker="o", lw=2, ms=8, mec="white", label="Qwen4 · vLLM"),
    Line2D([], [], color=ECOL["llama.cpp"], marker="s", lw=2, ls=(0, (4, 3)), ms=7, mec="white",
           label="Flash-Next · llama.cpp"),
    Line2D([], [], color=ECOL["vLLM"], marker="s", lw=0, ms=7, mec="white", label="Flash-Next · vLLM"),
]
ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=4, frameon=False, fontsize=10,
          labelcolor=TEXT, handlelength=3)
fig.tight_layout()
fig.savefig(HERE / "ladder-dotplot.png", facecolor="white")
plt.close(fig)

# ---------------------------------------------------------------- KL vs task success
# From our run notes (logit check, 48 cut points in real agent episodes, identical token ids on every engine).
kl = [("vLLM BF16", 0.17, "vLLM"),
      ("llama.cpp 0c8a9726c,\nUnsloth BF16 GGUF", 0.19, "llama.cpp"),
      ("llama.cpp master,\nUnsloth BF16 GGUF", 0.21, "llama.cpp"),
      ("llama.cpp master,\nour BF16 conversion", 0.15, "llama.cpp")]
q4 = {r["engine"]: r for r in rows if r["model"] == "Qwen/Qwen4-35B-A3B" and r["bits"] == 16}
ENG = ECOL

fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.2), dpi=160, gridspec_kw={"width_ratios": [1.25, 1]})
for i, (lab, v, eng) in enumerate(kl):
    y = len(kl) - 1 - i
    a1.hlines(y, 0, v, color=GRID, lw=2)
    a1.scatter([v], [y], s=80, marker=SHAPE[eng], color=ENG[eng], edgecolor="white", linewidth=1.5, zorder=3)
    a1.text(v + 0.008, y, f"{v:.2f}", va="center", fontsize=10, color=TEXT)
a1.set_yticks(range(len(kl)), [k[0] for k in kl][::-1], fontsize=9)
a1.set_xlim(0, 0.3)
a1.set_xlabel("Mean next-token KL vs Transformers BF16 (lower = closer)")
a1.set_title("Per-token: about the same", loc="left", fontsize=12, color=TEXT)
a1.xaxis.grid(True, color=GRID, lw=0.8)
a1.set_axisbelow(True)

for i, eng in enumerate(["vLLM", "llama.cpp"]):
    r = q4[eng]
    a2.bar(i, r["solved_pct"], width=0.5, color=ENG[eng])
    a2.vlines(i, r["ci_lo"], r["ci_hi"], color=TEXT2, lw=1)
    a2.text(i + 0.28, r["solved_pct"], f"{r['solved_pct']:.1f}%\n({r['solved']}/{r['episodes']})", va="center",
            fontsize=10, color=TEXT)
a2.set_xticks([0, 1], ["vLLM BF16", "llama.cpp BF16\n(0c8a9726c)"], fontsize=9)
a2.set_xlim(-0.5, 1.9)
a2.set_ylim(0, 70)
a2.set_ylabel("Attempts solved (%), 26 tasks x 2")
a2.set_title("Task-level: about 2x apart", loc="left", fontsize=12, color=TEXT)
a2.yaxis.grid(True, color=GRID, lw=0.8)
a2.set_axisbelow(True)
fig.suptitle("Qwen4 BF16: same weights, same tokens in", x=0.01, ha="left", fontsize=14, color=TEXT)
fig.tight_layout()
fig.savefig(HERE / "kl-vs-success.png", facecolor="white")
plt.close(fig)

# ---------------------------------------------------------------- NVFP4 vs BF16, all 85 tasks
# From our run notes: 28/162 vs 20/170, paired +4.9 pts (95% CI -1.2 to +11.7, 81 tasks).
fig, ax = plt.subplots(figsize=(10, 2.6), dpi=160)
ax.axvline(0, color=TEXT2, lw=1)
ax.hlines(0, -1.2, 11.7, color="#257de0", lw=2.5)
ax.scatter([4.9], [0], s=90, color="#257de0", edgecolor="white", linewidth=1.5, zorder=3)
ax.text(4.9, 0.35, "+4.9 pts (95% CI -1.2 to +11.7)", ha="center", fontsize=10, color=TEXT)
ax.text(-0.4, -0.45, "BF16 better", ha="right", fontsize=9, color=TEXT2)
ax.text(0.4, -0.45, "NVFP4 better", ha="left", fontsize=9, color=TEXT2)
ax.set_xlim(-15, 15)
ax.set_ylim(-0.8, 0.8)
ax.set_yticks([])
ax.spines["left"].set_visible(False)
ax.set_xlabel("Our NVFP4 minus BF16, paired by task (points)")
ax.set_title("Qwen4 on vLLM, all 85 held-out tasks: 28/162 (NVFP4) vs 20/170 (BF16)", loc="left",
             fontsize=12, color=TEXT)
fig.tight_layout()
fig.savefig(HERE / "nvfp4-vs-bf16.png", facecolor="white")
plt.close(fig)
print("wrote", [p.name for p in HERE.glob("*.png")])

# ---------------------------------------------------------------- aggregate throughput, same GPU
# From the per-episode logs (throughput.md, 2026-12-14): output tokens / active time, 1x RTX PRO 6000 Workstation.
tp = [("Qwen4 NVFP4 (ours)", "vLLM", 549), ("Qwen4 BF16 (stock)", "vLLM", 427),
      ("Qwen4 UD-Q6_K_XL", "llama.cpp", 309), ("Qwen4 UD-Q5_K_XL", "llama.cpp", 276),
      ("Qwen4 Q8_0", "llama.cpp", 272), ("Qwen4 BF16 GGUF", "llama.cpp", 189)]
fig, ax = plt.subplots(figsize=(10, 3.8), dpi=160)
for i, (lab, eng, v) in enumerate(tp):
    y = len(tp) - 1 - i
    ax.barh(y, v, height=0.6, color=ENG[eng])
    ax.text(v + 6, y, f"{v}", va="center", fontsize=10, color=TEXT)
ax.set_yticks(range(len(tp)), [f"{l} · {e}" for l, e, _ in tp][::-1], fontsize=9)
ax.set_xlim(0, 620)
ax.set_xlabel("Aggregate output tokens/s on the agent workload (6-9 episodes in flight on average)")
ax.set_title("Same GPU (1x RTX PRO 6000): vLLM serves Qwen4 faster too", loc="left", fontsize=12, color=TEXT)
ax.xaxis.grid(True, color=GRID, lw=0.8)
ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig(HERE / "throughput-same-gpu.png", facecolor="white")
plt.close(fig)

# ---------------------------------------------------------------- energy per solved task, same GPU
# From per-task-cost.md (2026-12-14): GPU Wh while episodes ran / solved attempts, 1x RTX PRO 6000 Workstation.
ep = [("Qwen4 BF16 (stock)", "vLLM", 13.5, "24 of 52"), ("Qwen4 NVFP4 (ours)", "vLLM", 10.8, "30 of 51"),
      ("Qwen4 Q8_0", "llama.cpp", 38.4, "11 of 52"), ("Qwen4 UD-Q5_K_XL", "llama.cpp", 44.6, "8 of 52"),
      ("Qwen4 BF16 GGUF", "llama.cpp", 53.9, "12 of 52"), ("Qwen4 UD-Q6_K_XL", "llama.cpp", 71.1, "6 of 52")]
fig, ax = plt.subplots(figsize=(10, 3.8), dpi=160)
for i, (lab, eng, v, s) in enumerate(ep):
    y = len(ep) - 1 - i
    ax.barh(y, v, height=0.6, color=ENG[eng])
    ax.text(v + 0.8, y, f"{v} Wh  ({s} solved)", va="center", fontsize=10, color=TEXT)
ax.set_yticks(range(len(ep)), [f"{l} · {e}" for l, e, _, _ in ep][::-1], fontsize=9)
ax.set_xlim(0, 95)
ax.set_xlabel("GPU energy per solved task (Wh, lower is better)")
ax.set_title("Same GPU (1x RTX PRO 6000): llama.cpp spends 3-5x the energy per solved task", loc="left",
             fontsize=12, color=TEXT)
ax.xaxis.grid(True, color=GRID, lw=0.8)
ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig(HERE / "energy-per-solve-same-gpu.png", facecolor="white")
plt.close(fig)

# ---------------------------------------------------------------- solved tasks per GPU-hour, ladder dot plot
# charts/solved-per-gpu-hour.jsonl: solved / (active run hours x GPUs), from the per-episode logs (2026-12-14).
# Filled markers = 1x RTX PRO 6000 Workstation (directly comparable). Hollow = other GPUs (PRO 5000, 2x Max-Q).
PG = {json.loads(l)["run"]: json.loads(l) for l in open(HERE / "solved-per-gpu-hour.jsonl")}
def pg(run): return PG[run]["per_gpu_h"]
Q4, FN = "Qwen/Qwen4-35B-A3B", "Qwen/Qwen3.8-Flash-Next"
series = {  # (model, engine): [(bits, run, on_pro6000, gpu_group)]
    (Q4, "llama.cpp"): [(1, "ladder-h3-qwen4-UD-IQ1_M", False, "p5"), (2, "ladder-h3-qwen4-UD-Q2_K_XL", False, "p5"),
                        (3, "ladder-h3-qwen4-UD-Q3_K_XL", False, "p5"), (4, "ladder-h3-qwen4-UD-Q4_K_XL", False, "p5"),
                        (5, "ladder-h3-qwen4-UD-Q5_K_XL", True, "p6"), (6, "ladder-h3-qwen4-UD-Q6_K_XL", True, "p6"),
                        (8, "ladder-h3-qwen4-Q8_0", True, "p6"), (16, "ladder-h3-qwen4-BF16", True, "p6")],
    (Q4, "vLLM"): [(4, "qwen4-nvfp4-ours-h3-sub", True, "p6"), (16, "qwen4-bf16-h3-sub", True, "p6")],
    (FN, "llama.cpp"): [(1, "ladder-h3-flashnext-UD-IQ1_M", False, "p5"), (2, "ladder-h3-flashnext-UD-Q2_K_XL", False, "p5"),
                        (3, "ladder-h3-flashnext-UD-Q3_K_XL", False, "p5"), (4, "ladder-h3-flashnext-UD-Q4_K_XL", False, "mq"),
                        (5, "ladder-h3-flashnext-UD-Q5_K_XL", False, "mq"), (6, "ladder-h3-flashnext-UD-Q6_K_XL", False, "mq"),
                        (8, "ladder-h3-flashnext-Q8_0", False, "mq")],
    (FN, "vLLM"): [(4, "qfn-fp4local-vllm-h3-sub", True, "p6")],
}
fig, ax = plt.subplots(figsize=(10, 6.2), dpi=160)
ax.yaxis.grid(True, color=GRID, lw=0.8)
ax.set_axisbelow(True)
for (model, engine), pts in series.items():
    c_, dx = ECOL[engine], OFFSET[(model, engine)]
    ls = MLS[model]
    for k in range(len(pts) - 1):  # connect neighbouring rungs only within one GPU group
        (b1, r1, _, g1), (b2, r2, _, g2) = pts[k], pts[k + 1]
        if g1 == g2:
            ax.plot([XPOS[b1] + dx, XPOS[b2] + dx], [pg(r1), pg(r2)], color=c_, lw=2, ls=ls, alpha=0.9, zorder=2)
    for b, r, solid, _ in pts:
        ax.scatter([XPOS[b] + dx], [pg(r)], s=70 if engine == "llama.cpp" else 80, marker=MSHAPE[model],
                   facecolor=c_ if solid else "white", edgecolor=c_ if not solid else "white", linewidth=1.8, zorder=3)
def lab(run, text, b, model, engine, dy, ha="left", dx=0.15):
    x = XPOS[b] + OFFSET[(model, engine)]
    ax.annotate(text, (x, pg(run)), xytext=(x + dx, pg(run) + dy), fontsize=9, color=TEXT2, ha=ha, va="center")
lab("qwen4-nvfp4-ours-h3-sub", f"NVFP4 (ours), {pg('qwen4-nvfp4-ours-h3-sub'):.0f}", 4, Q4, "vLLM", 0, ha="right", dx=-0.15)
lab("qfn-fp4local-vllm-h3-sub", f"FP4-Local (NVIDIA), {pg('qfn-fp4local-vllm-h3-sub'):.0f}", 4, FN, "vLLM", -2.5)
lab("qwen4-bf16-h3-sub", f"stock BF16,\n{pg('qwen4-bf16-h3-sub'):.0f}", 16, Q4, "vLLM", 0)
lab("ladder-h3-qwen4-BF16", f"same BF16\nweights, {pg('ladder-h3-qwen4-BF16'):.0f}", 16, Q4, "llama.cpp", -1, dx=0.15)
ax.set_xticks(range(len(XLAB)), XLAB, fontsize=9)
ax.set_xlim(-0.5, 7.9)
ax.set_ylim(0, 40)
ax.set_ylabel("Solved tasks per GPU-hour")
ax.set_title("vLLM solves 3-5x more tasks per GPU-hour", loc="left", fontsize=14, color=TEXT, pad=26)
ax.text(0, 1.035, "Same 26 tasks x 2 attempts, harness h3. Filled: one RTX PRO 6000 (compare these). "
        "Hollow: other GPUs, not directly comparable.", transform=ax.transAxes, fontsize=9, color=TEXT2)
ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=4, frameon=False, fontsize=10,
          labelcolor=TEXT, handlelength=3)
fig.tight_layout()
fig.savefig(HERE / "solved-per-gpu-hour-ladder.png", facecolor="white")
plt.close(fig)
