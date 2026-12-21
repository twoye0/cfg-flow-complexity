<h1 align="center">Does CFG Make a Flow Map Simpler?<br>Mapping Complexity over the Guidance Family</h1>

<p align="center">
  Yeyeong Lee<br>
  VGILab, Seoul National University<br>
  Undergraduate research project · Oct – Nov 2026
</p>

<p align="center">
  <img src="results/figures/overview.png" width="100%" alt="Overview: contraction, mapping complexity and its time evolution">
</p>

<p align="center"><i>Analytic 2D Gaussian mixture, no neural network anywhere. (a) The re-mapping between the guided and the
unguided flow contracts for ω > 1 (Exp 2). (b) The flow map itself gets simpler as guidance grows (Exp 3). (c) The gap
is built up along the flow: guidance contracts harder early and re-expands less late (Exp 6).</i></p>

**TL;DR** Classifier-free guidance helps flow-map and consistency models train, and the usual explanation is that it
hides errors of the velocity network. We ask whether guidance also makes the map itself easier, with the velocity known
in closed form. In a 2D toy it does: the mapping complexity C(f) = E‖∇f‖²_F drops from 1.25 at ω = 1 to 0.76 at ω = 2
and 0.58 at ω = 4. Contraction of the guided-to-unguided re-mapping is real but does not explain the drop (the bound it
gives is loose by up to 2×, and a stronger decoupling test failed). What does explain it is how the velocity gradient
lines up with the deformation the flow has already accumulated, d/dt C_t = 2 E[tr(S_t M_t)].

## Setup

```bash
git clone https://github.com/twoye0/cfg-flow-complexity && cd cfg-flow-complexity
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt   # numpy, torch (CPU is enough), matplotlib
```

## Run

Every experiment is one script and writes `results/expXX_*.npz` plus its figures in `results/figures/`.

```bash
python -m experiments.exp02_contraction          # re-mapping operator norm
python -m experiments.exp03_mapping_complexity   # C(f) over the CFG family
python -m experiments.exp04_decoupling           # contraction vs. complexity, per sample
python -m experiments.exp06_cfg_mechanism        # complexity rate along the flow, ω = 1 vs 2
python scripts/make_overview_figure.py           # the figure above
```

The saved outputs are already in `results/`, so the figure script runs without re-running anything. The
experiment scripts integrate the flow and its Jacobian with float64 on the CPU and take more than ten minutes each.

## Results

Two class-conditional Gaussians with means ±2. The velocity of every flow is analytic, so nothing below is affected by
estimation error.

| Exp | Question | Result |
| --- | --- | --- |
| 1 | Does the re-mapping g_ω = f^(ω) ∘ f⁻¹ contract? | Only partly. With isotropic classes one direction stays the identity, so ‖J_g‖_op = 1; σ_min falls 0.869 → 0.565. |
| 2 | Without that identity direction? | Yes, locally. With Σ₀ = diag(.25, 1), Σ₁ = diag(1, .25) the mean ‖J_g‖_op is 0.988 at ω = 1.25 and 0.965 at ω = 4. |
| 3 | Is the guided flow map simpler? | Yes. C(f^(ω)) = 1.25, 1.02, 0.90, 0.76, 0.64, 0.58 for ω = 1, 1.25, 1.5, 2, 3, 4. The chain-rule bound ‖GF‖² ≤ ‖G‖²‖F‖² holds but its tightness falls from 0.83 to 0.49. |
| 4 | Can complexity fall without global contraction? | The mean-level criterion we fixed in advance failed. Per sample it happens in 3–8.5% of points, always as expansion along a low-energy direction plus contraction along the high-energy one. |
| 5 | What decides the final complexity? | Not the endpoints, not the marginal path alone (same path, different coupling gives a different C), and not a scalar summary of ∇v. Mostly negative; kept as boundary tests. |
| 6 | How does ω = 2 end lower than ω = 1? | Integrating the exact rate R_t = 2 E[tr(S_t M_t)] reproduces the gap ΔC = −0.489. Guidance contracts more early, stays in the contracting phase longer, and re-expands less late. |

<details>
<summary><b>More details</b></summary>

- **Complexity.** C(f) = E_z ‖∇f(z)‖²_F over 200 latent samples, the Frobenius energy of the flow Jacobian.
- **Jacobian dynamics.** Along a trajectory dJ_t/dt = ∇v_t J_t, so d/dt ‖J_t‖²_F = 2 tr(S_t J_t J_tᵀ) with
  S_t the symmetric part of ∇v_t. Averaging gives d/dt C_t = 2 E[tr(S_t M_t)], M_t = J_t J_tᵀ.
- **Why the operator-norm story is loose.** Directions carry very different shares of the reference Jacobian energy.
  The ones that carry most of it contract strongly under guidance; the bound is set by the one that contracts least.
- **Exp 5 sub-tests.** 5-A rotating linear-Gaussian path (C fixed by the endpoint covariance), 5-B transport coupling
  with the same marginal path, 5-C scalar velocity statistics (trace-based gave the wrong ordering), 5-D
  interpolation family (C essentially unchanged).
- **Scope.** Low Jacobian energy is a geometric measure. Whether it means a finite network learns the map more easily
  was not tested here.
- **Follow-up, not started.** Replace C with a weak/strong deformation energy, add a distribution regulariser λ, and
  look for the velocity field and interpolation that minimise it.

</details>

## Repository

```
src/            distributions.py · velocity.py (analytic CFG velocity) · flow.py (ODE + Jacobian) · remapping.py
experiments/    one script per experiment, exp01 – exp06 (exp03_* and exp05_pre_* are the diagnostics)
results/        saved .npz outputs; figures/ holds every plot
scripts/        make_overview_figure.py
```

## Related work

- Stage-wise Dynamics of Classifier-Free Guidance in Diffusion Models
- Overshoot and Shrinkage in Classifier-Free Guidance: From Theory to Practice
- [What does guidance do? A fine-grained analysis in a simple setting](https://arxiv.org/abs/2409.13074) (NeurIPS 2024)
