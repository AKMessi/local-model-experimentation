"""
Generate 5 publication-grade vector PDF figures (plus PNG previews) — polished for zero label overlap.
Every single data point is taken verbatim from verified Windows & Linux JSONL logs and PR #36197.
"""

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

OUT_DIR = Path(__file__).resolve().parent / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.8,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.8,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.4,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.8,
    "grid.color": "#cbd5e1",
    "grid.linestyle": "--",
    "grid.linewidth": 0.55,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_BLUE = "#1d4ed8"
C_TEAL = "#0f766e"
C_AMBER = "#d97706"
C_RED = "#dc2626"
C_PURPLE = "#6d28d9"
C_SLATE = "#475569"
C_BORDER = "#94a3b8"


def save_fig(fig, stem: str):
    fig.savefig(OUT_DIR / f"{stem}.pdf", bbox_inches="tight", dpi=300)
    fig.savefig(OUT_DIR / f"{stem}.png", bbox_inches="tight", dpi=220)
    plt.close(fig)
    print(f"Saved {stem}.pdf & .png")


def make_fig1_architecture():
    """Fig 1: Clean 2-panel architecture schematic with generous spacing and zero overlap."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.35), gridspec_kw={"wspace": 0.14})

    for ax in (ax1, ax2):
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10.2)
        ax.axis("off")

    def draw_box(ax, x, y, w, h, title, lines, fc, ec, title_c="#0f172a"):
        box = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.12,rounding_size=0.22",
            facecolor=fc, edgecolor=ec, linewidth=1.25
        )
        ax.add_patch(box)
        ax.text(x + w / 2, y + h - 0.30, title, ha="center", va="top",
                fontsize=7.7, fontweight="bold", color=title_c)
        body = "\n".join(lines)
        ax.text(x + w / 2, y + h - 0.78, body, ha="center", va="top",
                fontsize=6.8, color="#1e293b", linespacing=1.35)

    # Panel A: Windows 11
    ax1.text(5.0, 10.05, "(a) Windows 11 (HDMI on RX 6400): 4-Tier Hot-Spine + CRF",
             ha="center", va="top", fontsize=8.8, fontweight="bold", color="#0f172a")
    ax1.text(5.0, 9.48, "RX 6400 WDDM Cliff ~2.1 GiB  |  82 Splits OK (AMDVLK)  |  11.20 tok/s",
             ha="center", va="top", fontsize=7.1, color=C_SLATE)

    draw_box(ax1, 0.20, 6.25, 4.25, 2.70, "Tier 0: RX 6400 (128 GB/s)",
             ["100% Hot Spine (1,641 MiB)", "+ 160-200 MiB CRF>=12 Cache", "61.2% hit rate, <=2.05 GiB", "(Zero WDDM spill)"],
             "#eff6ff", C_BLUE, C_BLUE)
    draw_box(ax1, 5.55, 6.25, 4.25, 2.70, "Tier 1: Vega 8 (40 GB/s)",
             ["35/40 Routed MoE Layers", "(7,418 MiB, <7,450 MiB safe)", "Native 26 tok/s prefill", "O(1) GDN + sparse QSA"],
             "#f0fdfa", C_TEAL, C_TEAL)
    draw_box(ax1, 0.20, 2.55, 4.25, 2.65, "Tier 2: CPU / DDR4-3200",
             ["token_embd + 5/40 MoE Layers", "95.2% cold misses in-place", "Only 0.65 MiB/tok PCIe", "(18.6x less PCIe churn!)"],
             "#fffbeb", C_AMBER, "#b45309")
    draw_box(ax1, 5.55, 2.55, 4.25, 2.65, "Tier 3: C: NVMe (113 us)",
             ["20.5B Engram (10.73 GiB)", "IQ4_NL via --ple -lzm on", "0 MiB VRAM / 0 MiB RAM", "1,573 MB/s DirectIO seq"],
             "#f5f3ff", C_PURPLE, C_PURPLE)

    ax1.annotate("", xy=(5.40, 7.60), xytext=(4.60, 7.60), arrowprops=dict(arrowstyle="<->", color=C_SLATE, lw=1.2))
    ax1.text(5.00, 7.98, "82\nsplits", fontsize=6.4, color=C_SLATE, ha="center", va="bottom")
    ax1.annotate("", xy=(2.32, 6.10), xytext=(2.32, 5.34), arrowprops=dict(arrowstyle="->", color=C_AMBER, lw=1.35))
    ax1.text(2.50, 5.72, "CRF>=12 (4.8% misses)", fontsize=6.4, color="#b45309", va="center", ha="left")
    ax1.annotate("", xy=(4.60, 3.85), xytext=(5.40, 3.85), arrowprops=dict(arrowstyle="->", color=C_PURPLE, lw=1.2))
    ax1.text(5.00, 4.18, "O(1)\nlookup", fontsize=6.3, color=C_PURPLE, ha="center", va="bottom")

    ax1.text(5.0, 1.15, "Result: 55.5B beats 3B in speed (11.1 vs 10.5 t/s),\naccuracy (70% vs 60%), & wall time (88.2s vs 95.5s).",
             ha="center", va="center", fontsize=7.2, bbox=dict(boxstyle="round,pad=0.32", fc="#f1f5f9", ec=C_BORDER, lw=0.8))

    # Panel B: Ubuntu 26.04
    ax2.text(5.0, 10.05, "(b) Ubuntu 26.04 (HDMI on Vega 8): 100%-GPU Low-Split",
             ha="center", va="top", fontsize=8.8, fontweight="bold", color="#0f172a")
    ax2.text(5.0, 9.48, "RX 6400 99.5% Free (4,077 MiB)  |  RADV ~2ms/split -> 4 Splits  |  12.20 tok/s",
             ha="center", va="top", fontsize=7.1, color=C_SLATE)

    draw_box(ax2, 0.20, 6.25, 4.25, 2.70, "Tier 0: Headless RX 6400",
             ["Qwen4: 12-13 full L + ^output$", "(3,639-3,796 MiB, ZERO spill)", "Muse: 14L + DFlash-2 Q3_K_S", "(100% GPU, 4.41 t/s peak!)"],
             "#eff6ff", C_BLUE, C_BLUE)
    draw_box(ax2, 5.55, 6.25, 4.25, 2.70, "Tier 1: HDMI Vega 8",
             ["Qwen4: 27-28 full L (<=7.0 GiB)", "Muse: 38L (<=7.1 GiB swap-free)", "Inkling: 16L w/ layer_reuse fix", "FreeRAM: 5.3-6.6 GiB safe!"],
             "#f0fdfa", C_TEAL, C_TEAL)
    draw_box(ax2, 0.20, 2.55, 4.25, 2.65, "Tier 2: CPU (0 MoE Layers!)",
             ["token_embd lookup ONLY", "Zero CPU GEMV on Qwen4/Muse", "Isolated in background.slice", "+ 1-sec MEM-GUARD watchdog"],
             "#f1f5f9", C_SLATE, C_SLATE)
    draw_box(ax2, 5.55, 2.55, 4.25, 2.65, "Tier 3: NVMe ntfs3 (155 us)",
             ["20.5B Engram (10.73 GiB)", "Streams at 0 MiB VRAM/RAM", "75.8-76.0 tok/s pp (-ub 256)", "32K ctx @ 11.89 tok/s!"],
             "#f5f3ff", C_PURPLE, C_PURPLE)

    ax2.annotate("", xy=(5.40, 7.60), xytext=(4.60, 7.60), arrowprops=dict(arrowstyle="<->", color=C_BLUE, lw=1.6))
    ax2.text(5.00, 7.98, "Only 4\nsplits", fontsize=6.6, color=C_BLUE, ha="center", va="bottom", fontweight="bold")
    ax2.annotate("", xy=(4.60, 3.85), xytext=(5.40, 3.85), arrowprops=dict(arrowstyle="->", color=C_PURPLE, lw=1.2))
    ax2.text(5.00, 4.18, "O(1)\nlookup", fontsize=6.3, color=C_PURPLE, ha="center", va="bottom")

    ax2.text(5.0, 1.15, "Result: 55.5B @ 12.20 t/s & 76.0 t/s 10.6K pp (2/2 Repo PASS);\nMuse-30B + DFlash-2 hits 10/10 (100%) Core-10 @ 2.8-4.4 t/s!",
             ha="center", va="center", fontsize=7.2, bbox=dict(boxstyle="round,pad=0.32", fc="#ecfdf5", ec=C_TEAL, lw=0.9))

    save_fig(fig, "fig1_architecture")


def make_fig2_radv_and_scaling():
    """Fig 2: (a) RADV vs AMDVLK Multi-Split Law, (b) Qwen4 55.5B -ub & 32K Scaling."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.6), gridspec_kw={"wspace": 0.30})

    # Panel A
    splits_lx = np.array([3, 4, 18, 66])
    tg_lx = np.array([12.06, 12.20, 6.78, 4.84])
    ax1.plot(splits_lx, tg_lx, marker="o", lw=2.0, markersize=6.5, color=C_BLUE, label="Ubuntu 26.04 RADV (100% GPU)")
    s_curve = np.linspace(3, 84, 100)
    t_curve = 1000.0 / (80.0 + 1.98 * np.maximum(0, s_curve - 4))
    ax1.plot(s_curve, t_curve, linestyle=":", color=C_BLUE, alpha=0.55, lw=1.2, label="RADV model (~2.0 ms/split)")

    ax1.scatter([11, 82], [11.12, 11.20], marker="s", s=55, color=C_AMBER, zorder=5, label="Windows 11 AMDVLK")
    ax1.plot([11, 82], [11.12, 11.20], linestyle="--", color=C_AMBER, alpha=0.75, lw=1.3)
    ax1.scatter([3], [4.70], marker="X", s=70, color=C_RED, zorder=6, label="Linux RX GTT Spill (>4.07 GiB)")

    ax1.annotate("12.20 t/s (4 splits)", xy=(4, 12.20), xytext=(15, 13.0),
                 fontsize=7.3, fontweight="bold", color=C_BLUE,
                 arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.85))
    ax1.annotate("6.78 t/s (18 splits)", xy=(18, 6.78), xytext=(28, 8.2),
                 fontsize=7.2, color=C_BLUE, arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.85))
    ax1.annotate("4.84 t/s (66 splits)", xy=(66, 4.84), xytext=(52, 2.35),
                 fontsize=7.2, color=C_BLUE, arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.85))
    ax1.annotate("Win 82 splits: 11.20 t/s", xy=(82, 11.20), xytext=(45, 9.7),
                 fontsize=7.2, fontweight="bold", color="#b45309",
                 arrowprops=dict(arrowstyle="->", color=C_AMBER, lw=0.85))
    ax1.annotate("RX GTT Spill\n(4.70 t/s, -61%)", xy=(3, 4.70), xytext=(13, 2.75),
                 fontsize=7.1, fontweight="bold", color=C_RED,
                 arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.85))

    ax1.set_title("(a) Driver Placement Inversion: RADV vs. AMDVLK", pad=38)
    ax1.set_xlabel("Cross-GPU Graph Splits per Token")
    ax1.set_ylabel("Decode Throughput (tok/s)")
    ax1.set_xlim(-2, 88)
    ax1.set_ylim(1.5, 14.3)
    ax1.grid(True, alpha=0.45)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, 1.18), ncol=2, frameon=True, framealpha=0.95, fontsize=6.6)

    # Panel B
    cfgs = ["Win CRF=12\n8K ub128", "Lx IQ1_M\n8K ub128", "Lx IQ1_M\n8K ub256", "Lx IQ1_M\n32K ub256", "Lx IQ2_XXS\n16K ub256"]
    pp_vals = [25.94, 56.87, 75.76, 74.25, 61.84]
    tg_vals = [11.12, 12.15, 12.20, 11.89, 11.28]
    x = np.arange(len(cfgs))
    w = 0.36

    b1 = ax2.bar(x - w / 2, pp_vals, w, color=C_TEAL, alpha=0.88, label="1.46K Prefill (tok/s, left)")
    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.spines["right"].set_color(C_BLUE)
    b2 = ax2_r.bar(x + w / 2, tg_vals, w, color=C_BLUE, alpha=0.85, label="Peak Decode (tok/s, right)")

    for rect, v in zip(b1, pp_vals):
        ax2.text(rect.get_x() + rect.get_width() / 2 - 0.04, v + 1.5, f"{v:.1f}", ha="center", va="bottom",
                 fontsize=6.6, fontweight="bold", color=C_TEAL)
    for rect, v in zip(b2, tg_vals):
        ax2_r.text(rect.get_x() + rect.get_width() / 2 + 0.06, v + 0.28, f"{v:.2f}", ha="center", va="bottom",
                   fontsize=6.6, fontweight="bold", color=C_BLUE)

    ax2.set_title("(b) 55.5B Qwen4: Prefill (-ub) & 32K 100%-GPU Scaling", pad=38)
    ax2.set_xticks(x)
    ax2.set_xticklabels(cfgs, fontsize=7.2)
    ax2.set_ylabel("Prompt Prefill (tok/s)", color=C_TEAL)
    ax2_r.set_ylabel("Decode Speed (tok/s)", color=C_BLUE)
    ax2.set_ylim(0, 96)
    ax2_r.set_ylim(0, 15.6)
    ax2.grid(True, axis="y", alpha=0.45)

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=2, frameon=True, framealpha=0.95, fontsize=6.8)

    save_fig(fig, "fig2_radv_splits_and_wddm")


def make_fig3_crf_and_mmvskip():
    """Fig 3: (a) CRF-Gated MoE Cache Promotion, (b) PR #36197 MMV_SKIP_EXPERT Kernel Speedup."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.65), gridspec_kw={"wspace": 0.34})

    # Panel A
    labels = ["Stock\n($\\tau=0$)", "MMV_SKIP\n($\\tau=0$)", "CRF\n$\\tau=1.8$", "CRF\n$\\tau=6.0$", "CRF\n$\\tau=12.0$", "52.5K Eval\n($\\tau=12.0$)"]
    pcie_mib_tok = [12.10, 12.10, 13.18, 5.27, 0.81, 0.65]
    prose_tg = [10.18, 10.41, 9.70, 10.74, 11.20, 11.10]
    x = np.arange(len(labels))

    bars = ax1.bar(x, pcie_mib_tok, width=0.50, color=[C_SLATE, C_SLATE, C_RED, C_AMBER, C_TEAL, C_TEAL], alpha=0.80,
                   label="PCIe Upload (MiB/tok, left)")
    for rect, v in zip(bars, pcie_mib_tok):
        ax1.text(rect.get_x() + rect.get_width() / 2, v + 0.28, f"{v:.2f}", ha="center", va="bottom",
                 fontsize=7.0, fontweight="bold", color="#1e293b")

    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.spines["right"].set_color(C_BLUE)
    ax1_r.plot(x, prose_tg, marker="o", lw=2.0, markersize=6, color=C_BLUE, label="Decode Speed (tok/s, right)", zorder=6)
    offsets = [-0.28, 0.16, -0.32, 0.18, 0.16, 0.16]
    for xi, yi, dy in zip(x, prose_tg, offsets):
        ax1_r.text(xi, yi + dy, f"{yi:.2f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=C_BLUE,
                   bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.75))

    ax1.annotate("18.6x less PCIe\n(95.2% cold blocked,\n61.2% hit rate!)", xy=(5, 1.35), xytext=(3.65, 5.2),
                 fontsize=6.9, fontweight="bold", color=C_TEAL,
                 bbox=dict(boxstyle="round,pad=0.25", fc="#f0fdfa", ec=C_TEAL, lw=0.85),
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.1))

    ax1.set_title("(a) CRF-Gated MoE Cache: PCIe Traffic vs. Speed", pad=26)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=6.9)
    ax1.set_ylabel("PCIe 3.0 x4 Upload (MiB / token)")
    ax1_r.set_ylabel("Decode Speed (tok/s)", color=C_BLUE)
    ax1.set_ylim(0, 15.6)
    ax1_r.set_ylim(8.6, 12.1)
    ax1.grid(True, axis="y", alpha=0.45)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=2, frameon=True, framealpha=0.95, fontsize=6.8)

    # Panel B: PR #36197 MMV_SKIP_EXPERT test-backend-ops speedups (n=2, 68.75% skipped)
    quants = ["F16\n512x2048", "Q4_0\n512x2048", "Q4_K\n512x2048", "IQ1_M\n512x2048", "IQ1_M\n2048x512", "IQ4_XS\n2048x512"]
    rx_speedup = [79.99 / 28.95, 61.64 / 25.42, 63.34 / 30.10, 49.00 / 19.01, 133.84 / 55.55, 241.83 / 133.47]
    v8_speedup = [992.79 / 322.92, 275.72 / 109.10, 275.84 / 100.81, 360.82 / 131.73, 1231.31 / 439.19, 837.19 / 317.40]
    x2 = np.arange(len(quants))
    w2 = 0.37

    r1 = ax2.bar(x2 - w2 / 2, rx_speedup, w2, color=C_BLUE, alpha=0.88, label="RX 6400 (RDNA 2, warp 32)")
    r2 = ax2.bar(x2 + w2 / 2, v8_speedup, w2, color=C_TEAL, alpha=0.88, label="Vega 8 (GCN 5, warp 64)")
    ax2.axhline(1.0, color=C_SLATE, ls="--", lw=1.0)
    for rect, v in zip(r1, rx_speedup):
        ax2.text(rect.get_x() + rect.get_width() / 2 - 0.04, v + 0.07, f"{v:.2f}x", ha="center", va="bottom",
                 fontsize=5.8, fontweight="bold", color=C_BLUE)
    for i, (rect, v) in enumerate(zip(r2, v8_speedup)):
        dy = 0.14 if i == 1 else 0.07
        ax2.text(rect.get_x() + rect.get_width() / 2 + 0.05, v + dy, f"{v:.2f}x", ha="center", va="bottom",
                 fontsize=5.8, fontweight="bold", color=C_TEAL)

    ax2.set_title("(b) PR #36197 MMV_SKIP_EXPERT Speedup (n=2)", pad=26)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(quants, fontsize=6.9)
    ax2.set_ylabel("Kernel Speedup (before / after)")
    ax2.set_ylim(0, 3.55)
    ax2.grid(True, axis="y", alpha=0.45)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=2, frameon=True, framealpha=0.95, fontsize=6.8)

    save_fig(fig, "fig3_crf_and_mmvskip")


def make_fig4_speculative_laws():
    """Fig 4: (a) Vulkan B=8->9 Dispatch Cliff, (b) Dense vs MoE Expert-Union Amplification Law."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.6), gridspec_kw={"wspace": 0.30})

    # Panel A
    ks = ["Raw\n(B=1)", "K=2\n(B=3)", "K=4\n(B=5)", "K=6\n(B=7)", "K=8\n(B=9)"]
    f1k_tg = [2.78, 3.78, 4.41, 4.28, 1.77]
    acc = [np.nan, 100.0, 92.6, 88.3, 92.5]
    x = np.arange(len(ks))
    colors = [C_SLATE, C_BLUE, C_TEAL, C_BLUE, C_RED]

    bars = ax1.bar(x, f1k_tg, width=0.52, color=colors, alpha=0.88, label="filled_1k Decode (tok/s, left)")
    for rect, v in zip(bars, f1k_tg):
        # Put value cleanly inside top of tall bars (white), above short red/gray bars
        if v >= 3.5:
            ax1.text(rect.get_x() + rect.get_width() / 2, v - 0.35, f"{v:.2f}", ha="center", va="top",
                     fontsize=7.6, fontweight="bold", color="white")
        else:
            ax1.text(rect.get_x() + rect.get_width() / 2, v + 0.12, f"{v:.2f}", ha="center", va="bottom",
                     fontsize=7.6, fontweight="bold", color="#0f172a")

    ax1.axvline(3.5, color=C_RED, ls="--", lw=1.4)
    ax1.text(3.57, 2.75, "Vulkan B>8\nTiled GEMM\nCliff (-59%!)", fontsize=7.0, fontweight="bold", color=C_RED,
             bbox=dict(boxstyle="round,pad=0.18", fc="#fef2f2", ec=C_RED, lw=0.7))

    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.spines["right"].set_color(C_AMBER)
    ax1_r.plot(x[1:], acc[1:], marker="D", lw=1.8, markersize=5.5, color=C_AMBER, label="Draft Acceptance (%, right)", zorder=6)
    for xi, yi in zip(x[1:], acc[1:]):
        ax1_r.text(xi, yi + 3.0, f"{yi:.1f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#b45309")

    ax1.set_title("(a) Dense 30B + DFlash-2: Vulkan $B=8\\to 9$ Cliff", pad=26)
    ax1.set_xticks(x)
    ax1.set_xticklabels(ks, fontsize=7.5)
    ax1.set_ylabel("Decode Throughput (tok/s)")
    ax1_r.set_ylabel("Draft Acceptance (%)", color="#b45309")
    ax1.set_ylim(0, 6.2)
    ax1_r.set_ylim(15, 118)
    ax1.grid(True, axis="y", alpha=0.45)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=2, frameon=True, framealpha=0.95, fontsize=6.7)

    # Panel B
    B = np.arange(1, 10)
    amp_dense = np.ones_like(B, dtype=float)
    amp_128 = 128.0 * (1.0 - (120.0 / 128.0) ** B) / 8.0
    amp_256 = 256.0 * (1.0 - (248.0 / 256.0) ** B) / 8.0

    ax2.plot(B, amp_256, marker="o", lw=1.9, markersize=5, color=C_RED, label="256-Exp MoE (k=8): Qwen4")
    ax2.plot(B, amp_128, marker="s", lw=1.9, markersize=5, color=C_PURPLE, label="128-Exp MoE (k=8): Inkling-2")
    ax2.plot(B, amp_dense, marker="^", lw=2.0, markersize=5.5, color=C_TEAL, label="Dense 30B (1.0x BW): Muse-30B")

    ax2.annotate("Qwen4 MTP K=2 (B=3, 88% acc):\n0.96x vs B=1 (2.9x exp BW)", xy=(3, amp_256[2]), xytext=(1.1, 6.3),
                 fontsize=6.8, color=C_RED, bbox=dict(boxstyle="round,pad=0.22", fc="#fef2f2", ec=C_RED, lw=0.75),
                 arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.95))
    ax2.annotate("Inkling DSpark K=4 (B=5, 46% acc):\n0.70x vs B=1 (4.4x exp BW)", xy=(5, amp_128[4]), xytext=(5.55, 2.75),
                 fontsize=6.6, color=C_PURPLE, bbox=dict(boxstyle="round,pad=0.22", fc="#f5f3ff", ec=C_PURPLE, lw=0.75),
                 arrowprops=dict(arrowstyle="->", color=C_PURPLE, lw=0.95))
    ax2.annotate("Muse DFlash-2 K=4 (B=5, 93% acc):\n1.59x Linux / 1.92x Win!", xy=(5, 1.05), xytext=(1.1, 1.85),
                 fontsize=6.6, fontweight="bold", color=C_TEAL,
                 bbox=dict(boxstyle="round,pad=0.22", fc="#f0fdfa", ec=C_TEAL, lw=0.85),
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.95))

    ax2.set_title("(b) MoE Expert-Union Bandwidth Amplification Law", pad=38)
    ax2.set_xlabel("Verification Batch Size $B = K + 1$")
    ax2.set_ylabel("Expected Weight BW Multiplier ($\\mathbb{E}[U(B)] / k$)")
    ax2.set_xticks(B)
    ax2.set_ylim(0.5, 8.7)
    ax2.grid(True, alpha=0.45)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, 1.18), ncol=2, frameon=True, framealpha=0.95, fontsize=6.5)

    save_fig(fig, "fig4_speculative_laws")


def make_fig5_pareto_and_longctx():
    """Fig 5: (a) 3-Tier Quality x Speed Frontier, (b) 10.6K Multi-File Repo Scaling."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.6), gridspec_kw={"wspace": 0.28})

    # Panel A: Exact Table-6 Core-10 Accuracy vs. Eval Decode Speed (100% consistent)
    ax1.plot([3.3, 11.1], [100, 70], ls="--", lw=1.2, color=C_TEAL, alpha=0.55, zorder=1)
    ax1.annotate("", xy=(3.15, 99.0), xytext=(2.35, 91.2), arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.5))

    # Plot markers (every y matches Table 6 Core-10 exact %)
    ax1.scatter([3.3], [100], c=C_BLUE, marker="*", s=185, zorder=6, edgecolors="#0f172a", linewidths=0.5)
    ax1.scatter([2.25], [90], c=C_SLATE, marker="^", s=70, zorder=5, edgecolors="#0f172a", linewidths=0.5)
    ax1.scatter([5.6], [70], c=C_PURPLE, marker="P", s=95, zorder=5, edgecolors="#0f172a", linewidths=0.5)
    ax1.scatter([11.1], [70], c=C_TEAL, marker="s", s=85, zorder=6, edgecolors="#0f172a", linewidths=0.5)
    ax1.scatter([11.2], [60], c="#ca8a04", marker="D", s=65, zorder=5, edgecolors="#0f172a", linewidths=0.5)
    ax1.scatter([10.5], [60], c=C_RED, marker="X", s=80, zorder=5, edgecolors="#0f172a", linewidths=0.5)
    ax1.scatter([11.8], [50], facecolors="#f0fdfa", edgecolors=C_TEAL, marker="o", s=95, zorder=6, linewidths=1.8)

    # Carefully placed zero-overlap annotations
    ax1.annotate("Lx Muse-30B + DFlash-2 (K=4)\n10/10 (100%) · 2.8-4.4 t/s · 207s",
                 xy=(3.55, 100), xytext=(4.6, 98.5), fontsize=6.8, fontweight="bold", color=C_BLUE)
    ax1.annotate("Win Muse-30B Raw\n(9/10, 2.2 t/s, 255s)",
                 xy=(2.25, 89), xytext=(1.1, 79), fontsize=6.5, color=C_SLATE,
                 arrowprops=dict(arrowstyle="->", color=C_SLATE, lw=0.75))
    ax1.annotate("Lx Inkling-2-Mini (Loop-Aware)\n7/10 Core · 8/12 All · 5.6 t/s",
                 xy=(5.6, 68.8), xytext=(1.1, 56.5), fontsize=6.7, fontweight="bold", color=C_PURPLE,
                 arrowprops=dict(arrowstyle="->", color=C_PURPLE, lw=0.85))
    ax1.annotate("Win Qwen4-55.5B UD-IQ1_M\n7/10 Core · 8/12 All · CRF=12\n(11.1 t/s · 88.2s solved wall)",
                 xy=(11.1, 71.5), xytext=(6.6, 81.0), fontsize=6.6, fontweight="bold", color=C_TEAL,
                 bbox=dict(boxstyle="round,pad=0.22", fc="#f0fdfa", ec=C_TEAL, lw=0.75),
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.9))
    ax1.annotate("Win 3B Baseline\n(6/10, 10.6K T/O)",
                 xy=(10.35, 60.4), xytext=(6.2, 63.5), fontsize=6.3, color=C_RED,
                 arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.75))
    ax1.annotate("Lx Qwen4 IQ2_XXS\n(6/10*, 7/12, 89s)",
                 xy=(11.08, 59.2), xytext=(6.8, 52.8), fontsize=6.3, color="#a16207",
                 arrowprops=dict(arrowstyle="->", color="#ca8a04", lw=0.75))
    ax1.annotate("Lx Qwen4 IQ1_M (5/10* fence trunc;\n2/2 10.6K Repo @ 12.1 t/s, 32K ctx)",
                 xy=(11.6, 49.8), xytext=(1.1, 45.0), fontsize=6.2, fontweight="bold", color=C_TEAL,
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.85))

    ax1.set_title("(a) Core-10 Accuracy vs. Real-World Eval Speed")
    ax1.set_xlabel("Real-World Eval Decode Speed (tok/s)")
    ax1.set_ylabel("Core-10 Auto-Graded Accuracy (%)")
    ax1.set_xlim(0.7, 13.4)
    ax1.set_ylim(43, 108)
    ax1.grid(True, alpha=0.45)

    # Panel B: 10.6K Multi-File Repo Prefill & Wall Time
    models_lc = ["Win 3B\nNanbeige\n(T/O >900s)", "Lx Inkling\nLoop-Aware\n(1/2 PASS)", "Win Qwen4\nIQ1_M\n(1/2 PASS)", "Win Qwen4\nIQ2_XXS\n(1/2 PASS)", "Lx Qwen4\nIQ2_XXS\n(1/2 PASS)", "Lx Qwen4\nIQ1_M\n(2/2 PASS!)"]
    pp_lc = [4.45, 16.4, 20.9, 28.5, 62.5, 76.0]
    walls_lc = [900.0, 733.7, 525.0, 384.0, 152.1, 129.7]
    x2 = np.arange(len(models_lc))
    cols_lc = [C_RED, C_PURPLE, C_AMBER, C_AMBER, C_BLUE, C_TEAL]

    bars2 = ax2.bar(x2, pp_lc, width=0.56, color=cols_lc, alpha=0.88)
    for rect, p, w_s in zip(bars2, pp_lc, walls_lc):
        tag = f"{p:.1f} t/s\n({w_s:.0f}s)" if w_s < 900 else f"{p:.2f} t/s\n(>900s)"
        ax2.text(rect.get_x() + rect.get_width() / 2, p + 1.8, tag, ha="center", va="bottom",
                 fontsize=6.5, fontweight="bold", color="#0f172a")

    ax2.annotate("17x faster pp than 3B!\n4.05x faster than Win!\n1st to PASS 10.6K bug-fix",
                 xy=(4.85, 76.5), xytext=(0.05, 63.0),
                 fontsize=6.9, fontweight="bold", color=C_TEAL,
                 bbox=dict(boxstyle="round,pad=0.25", fc="#f0fdfa", ec=C_TEAL, lw=0.85),
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.1))

    ax2.set_title("(b) 10,586-Token Multi-File Repo Prefill & Wall Time")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(models_lc, fontsize=6.7)
    ax2.set_ylabel("10.6K Prompt Prefill Speed (tok/s)")
    ax2.set_ylim(0, 95)
    ax2.grid(True, axis="y", alpha=0.45)

    save_fig(fig, "fig5_pareto_gauntlet")


if __name__ == "__main__":
    make_fig1_architecture()
    make_fig2_radv_and_scaling()
    make_fig3_crf_and_mmvskip()
    make_fig4_speculative_laws()
    make_fig5_pareto_and_longctx()
    print("ALL 5 POLISHED VECTOR FIGURES GENERATED!")
