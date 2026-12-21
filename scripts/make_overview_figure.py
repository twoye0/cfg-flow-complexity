"""Builds results/figures/overview.png from the saved Exp 2, 3 and 6 outputs."""
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.size": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
})

exp02 = np.load("results/exp02_operator_norms.npz")
exp03 = np.load("results/exp03_mapping_complexity.npz")
exp06 = np.load("results/exp06_cfg_mechanism.npz")

fig, axes = plt.subplots(1, 3, figsize=(10.5, 2.9), constrained_layout=True)

# (a) operator norm of the re-mapping
ax = axes[0]
w = exp02["omegas"]
ax.axhline(1.0, color="0.6", lw=0.8, ls="--")
keep = w >= 1.0
ax.plot(w[keep], exp02["mean"][keep], "o-", color="#1f4e79", ms=3.5, lw=1.4)
ax.set_xlabel(r"CFG scale $\omega$")
ax.set_ylabel(r"mean $\|J_{g_\omega}\|_{op}$")
ax.set_title("(a) re-mapping contracts for $\\omega>1$", loc="left", fontsize=9)
ax.set_ylim(0.95, 1.01)

# (b) mapping complexity over the CFG family
ax = axes[1]
w = exp03["omegas"]
c = exp03["mean_complexities"]
keep = w >= 1.0
ax.plot(w[keep], c[keep], "o-", color="#b03a2e", ms=3.5, lw=1.4)
ax.set_xlabel(r"CFG scale $\omega$")
ax.set_ylabel(r"$\mathcal{C}(f^{(\omega)})$")
ax.set_title("(b) mapping complexity", loc="left", fontsize=9)
for wi, ci in zip(w[keep], c[keep]):
    if wi in (1.0, 2.0, 4.0):
        ax.annotate(f"{ci:.2f}", (wi, ci), textcoords="offset points", xytext=(4, 4), fontsize=8)

# (c) complexity along the flow, omega = 1 vs 2
ax = axes[2]
t = exp06["times"]
ax.plot(t, exp06["complexity_omega1"], color="0.35", lw=1.4, label=r"$\omega=1$")
ax.plot(t, exp06["complexity_omega2"], color="#b03a2e", lw=1.4, label=r"$\omega=2$")
ax.set_xlabel("flow time $t$")
ax.set_ylabel(r"$\mathcal{C}_t=\mathbb{E}\|J_t\|_F^2$")
ax.set_title("(c) where the gap opens", loc="left", fontsize=9)
ax.legend(frameon=False, fontsize=8)

fig.savefig("results/figures/overview.png", dpi=200)
print("wrote results/figures/overview.png")
