What Governs the Training Dynamics of Diffusion Models?
Research proposal, 8 November 2026.

Build with standard TeX Live:
  pdflatex -no-shell-escape main.tex
  bibtex main
  pdflatex -no-shell-escape main.tex
  pdflatex -no-shell-escape main.tex

The official ICLR 2027 style and bibliography files are included unchanged.
Source: https://github.com/ICLR/Master-Template/tree/master/iclr2027
The proposal changes the running header to 'Research proposal' so it does not
claim publication or submission. Body typography and page dimensions are those
of the official style. The main text is limited to three pages; references
start on a separate page and are excluded from that limit.

This is a research plan. The proposed experiments have not been performed,
and expected findings are hypotheses rather than established results.

Scope: feature acquisition rates, noise/objective/model effects, onset of
generalization and memorization, and downstream generation. Cross-noise
sharing is one factor within this broader research question.

Experimental design: one shared experimental framework followed by four
coordinated experiments: (1) mode-specific convergence rates; (2) influence
between noise levels; (3) noise sampling, loss weighting, and architecture;
(4) generalization and memorization across training. The interventions reuse
common data splits, baselines, checkpoint schedules, and evaluation protocols
to test joint predictions rather than four disconnected explanations.

Mechanistic framing: the opening decomposes the loss gradient into the data
and noise expectation, loss weight, parameter Jacobian, and current residual.
The approach derives prediction dynamics by the chain rule, explains the
shared-parameter kernel, and maps its factors to the four experiments.
The function-dynamics identity assumes ordinary gradient flow; fixed-feature
rates and practical SGD/Adam comparisons are qualified separately.

Statement structure: state the common governing mechanism first, then map
data statistics/model sensitivity to convergence, parameter sharing/residuals
to cross-noise transfer, and finite-sample discrepancies to statistical
transitions. Sampling and weights are controls that modulate this mechanism.
The abstract, opening explanation, and approach use the same framing.

Directional sensitivity: denoising-function directions are specified function
perturbations probing statistical components, such as covariance or higher-
order dependence. Their coupling to parameter changes is expressed through
the weighted Jacobian adjoint. These probes are not assumed to be kernel
eigenmodes or semantic scales.
