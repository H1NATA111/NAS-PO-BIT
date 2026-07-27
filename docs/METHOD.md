# Method

NAS-PO uses the model's own final-layer causal attention as a training signal.
It does not treat attention as a complete post-hoc explanation; attention is
used as a differentiable routing statistic anchored by the verifier reward.

## Native attention strategy

For response token \(t\), let \(a_{i,t}(j)\) be the final decoder layer's
head-averaged causal attention to context token \(j\), and let
\(\mathcal V_i\) denote the image-token positions. NAS-PO factorizes the
visual component into:

\[
m_{i,t}=\sum_{j\in\mathcal V_i}a_{i,t}(j),\qquad
q_{i,t}=[m_{i,t},1-m_{i,t}],
\]

\[
\rho_{i,t}(j)=\frac{a_{i,t}(j)}{m_{i,t}},\quad j\in\mathcal V_i.
\]

Here, \(q\) is the **visual-mass policy**: it represents the allocation
between visual and non-visual context. \(\rho\) is the **conditional visual
policy**: it represents spatial routing conditioned on attending to the
image. The visual factorization \(a=m\rho\) is exact.

Queries and keys are captured after Q/K normalization and rotary position
embedding. The old-policy summaries are detached; the current-policy
summaries remain differentiable. Capture and reconstruction are implemented
in [`verl/trainer/attention_utils.py`](../verl/trainer/attention_utils.py) and
installed by [`verl/workers/fsdp_workers.py`](../verl/workers/fsdp_workers.py).

## Native Attention-Strategy Advantage Shaping

NAS-AS first computes a per-batch visual-mass floor \(\kappa\), using the
\(\delta=0.25\) quantile of valid old-policy response-token visual mass.
Tokens above the floor are active:

\[
c_{i,t}=M_{i,t}\mathbf 1[m^{\mathrm{old}}_{i,t}>\kappa].
\]

The trajectory reliance score combines visual coverage \(b_i\) and the
average square-root excess mass \(u_i\):

\[
b_i=\frac{\sum_t c_{i,t}}{T_i},\qquad
u_i=\frac{\sum_t c_{i,t}\sqrt{m^{\mathrm{old}}_{i,t}-\kappa}}
{\sum_t c_{i,t}+\epsilon},\qquad
s_i=b_i u_i.
\]

After min-max normalization to \(z_i\), the trajectory scale is

\[
\alpha_i=\beta_{\min}+z_i(\beta_{\max}-\beta_{\min}),\qquad
\widetilde A_i=\alpha_i A_i,
\]

with \(\beta_{\min}=0.9\). \(\beta_{\max}\) is selected dynamically so that
the batch-average scale remains close to one. NAS-AS therefore redistributes
signed policy-gradient credit according to visual engagement without
inflating the average update.

## Adaptive Attention-Coupled loss

AAC aligns current routing with the successful old-policy routing:

\[
D_{i,t}=
\operatorname{JSD}(q^\theta_{i,t}\Vert q^{\mathrm{old}}_{i,t})
+c^\rho_{i,t}
\operatorname{JSD}(\rho^\theta_{i,t}\Vert\rho^{\mathrm{old}}_{i,t}).
\]

The \(q\) branch is defined on all valid response tokens. The \(\rho\) branch
is applied only when old-policy visual mass is above \(\kappa\) and the
current visual mass is nontrivial. Both branch weights are one.

\[
L^+_{\mathrm{AAC}}=
\mathbb E\left[
M_{i,t}[A_i]_+\operatorname{sg}(w^+_{i,t})D_{i,t}
\right].
\]

The gate uses the **unshaped** positive advantage. Failed trajectories are not
used as negative attention targets. AAC's coefficient adapts to the policy
loss:

\[
\eta=\operatorname{clip}\left(
0.3\frac{|\operatorname{sg}(L_{\mathrm{PG}})|}
{|\operatorname{sg}(L^+_{\mathrm{AAC}})|+10^{-8}},0,10\right).
\]

The minimized objective is

\[
L_{\mathrm{PG}}(\widetilde A)+\eta L^+_{\mathrm{AAC}}+0.12L_{\mathrm{ent}},
\]

with reference-policy KL disabled. The actor update is implemented in
[`verl/workers/actor/dp_actor.py`](../verl/workers/actor/dp_actor.py).

## What NAS-PO adds

- No perturbed or corrupted image rollouts.
- No extra verifier or reward-model calls.
- Two post-RoPE captures and one final-layer attention reconstruction per
  update.
- Compatibility with the GRPO, DAPO and GSPO policy objectives released here.

The paper's perturbation experiments are evaluation-only analyses of routing
sensitivity. They are not part of the training objective or the public
training pipeline.
