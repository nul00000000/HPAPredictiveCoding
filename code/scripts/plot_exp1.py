"""Plot experiment 1 results: rolling test accuracy and (correct - wrong) label spikes.

usage: python3 scripts/plot_exp1.py output/out.csv [more.csv ...] [-o exp1.png]
Each CSV has rows of step,correct,wrong,diff (a header line is optional).
"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load(path):
    rows = []
    with open(path) as f:
        for line in f:
            parts = line.strip().split(",")
            if len(parts) == 4 and parts[0].lstrip("-").isdigit():
                rows.append([int(p) for p in parts])
    return np.array(rows)


def main():
    args = sys.argv[1:]
    out = "exp1.png"
    if "-o" in args:
        i = args.index("-o")
        out = args[i + 1]
        del args[i:i + 2]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    win = 50
    for path in args:
        d = load(path)
        step, diff = d[:, 0], d[:, 3]
        hit = (d[:, 1] > d[:, 2]).astype(float)
        acc = np.convolve(hit, np.ones(win) / win, mode="valid")
        ax1.plot(step[win - 1:], 100 * acc, label=path)
        ax2.plot(step, diff, ".", ms=2, alpha=0.4, label=path)
    ax1.axhline(50, color="gray", lw=1, ls="--")
    ax1.set_ylabel(f"accuracy, rolling {win} tests (%)")
    ax1.set_ylim(0, 102)
    ax1.legend(fontsize=8)
    ax2.axhline(0, color="gray", lw=1)
    ax2.set_ylabel("correct - wrong label spikes")
    ax2.set_xlabel("training step")
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    print("wrote", out)


if __name__ == "__main__":
    main()
