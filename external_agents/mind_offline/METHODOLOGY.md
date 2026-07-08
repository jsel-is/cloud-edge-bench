# Offline MIND: Distributional Robust Reinforcement Learning with Wasserstein Ambiguity and Lipschitz Regularization

This document describes the methodology implemented in `external_agents/mind_offline/` for training a **distributionally robust offline policy** for cloud–edge autoscaling. It is written for inclusion in a research paper (methodology / system design section).

---

## 1. Motivation

Cloud–edge orchestration policies are typically learned from **logged controller decisions** collected under a narrow set of operating conditions. At deployment time, telemetry distributions shift: load spikes, node failures, flash crowds, and idle periods produce state embeddings that differ from the training log. Standard offline Q-learning fits the empirical Bellman target on the logged data but offers **no guarantee** that value estimates remain accurate under such shifts.

**Distributionally robust reinforcement learning (DR-RL)** addresses this by optimizing performance against a **worst-case distribution** inside an ambiguity set around the nominal (logged) state distribution. We adopt the **MIND** (Model-based distributional robust RL with Wasserstein ambiguity) formulation, instantiated here as:

1. A **latent state encoder** that maps high-dimensional telemetry to a compact representation \(z\).
2. A **Wasserstein ball** in latent space that models plausible distributional perturbations.
3. A **Lipschitz penalty** on the Q-function in \(z\), bounding sensitivity to those perturbations.

Together, these components yield a policy that is less brittle when the live cluster state drifts away from the offline dataset.

---

## 2. Problem Formulation

### 2.1 Offline dataset

We assume a fixed offline dataset of transitions

\[
\mathcal{D} = \{(s_t, a_t, r_t, s_{t+1})\}_{t=1}^{N},
\]

collected from a cloud–edge testbed controller (e.g., Dueling DDQN) during experiments. Each state \(s_t \in \mathbb{R}^{d_s}\) is a **32-dimensional telemetry proxy** (utilization, latency indicators, replica counts, etc.). Actions are discrete scaling commands:

| Index | Action       |
|------:|--------------|
| 0     | `scale_down` |
| 1     | `maintain`   |
| 2     | `scale_up`   |

Training uses a **repurposed, class-balanced** transition set (`repurposed_balanced_transitions.csv`) so that scaling actions are not drowned out by `maintain` labels (~50% / 26% / 24% split vs. ~96% maintain in the raw log).

### 2.2 Latent representation

A neural encoder \(f_\phi : \mathbb{R}^{d_s} \to \mathbb{R}^{d_z}\) maps raw telemetry to a latent embedding

\[
z_t = f_\phi(s_t), \quad d_z = 64.
\]

A **Dueling Double-DQN** head \(Q_\theta(z, a)\) operates on \(z\) rather than on raw \(s\), decoupling representation learning from value estimation and providing a smooth space in which Wasserstein ambiguity is defined.

---

## 3. Distributional Robustness via Wasserstein Ambiguity

### 3.1 From distribution shift to an ambiguity set

Let \(P_0\) denote the empirical distribution of latent states induced by \(\mathcal{D}\). In deployment, the true latent distribution \(P\) may differ from \(P_0\) due to covariate shift. **Distributionally robust optimization (DRO)** seeks a policy that minimizes risk under the **worst-case** distribution in an ambiguity set \(\mathcal{U}(P_0)\):

\[
\min_\theta \; \sup_{P \in \mathcal{U}(P_0)} \; \mathbb{E}_{(z,a,r,z') \sim P}\!\left[\ell_\text{TD}(\theta; z, a, r, z')\right].
\]

We instantiate \(\mathcal{U}(P_0)\) as a **Wasserstein ball** of radius \(\rho > 0\) around \(P_0\). With the ground metric on latent space given by Euclidean distance \(c(z, z') = \|z - z'\|_2\), the 1-Wasserstein ball is:

\[
\mathcal{W}_\rho(P_0) = \left\{ P : W_1(P, P_0) \le \rho \right\}.
\]

### 3.2 Tractable ball in latent space

For a **fixed nominal latent** \(z\) (a single transition in a batch), the local ambiguity set of perturbations is the norm ball

\[
\Delta_\rho(z) = \left\{ z + \delta \;:\; \|\delta\|_2 \le \rho \right\}.
\]

This is the standard **Wasserstein-1 ball under an \(\ell_2\) ground metric** on a single support point: all mass can be transported at most distance \(\rho\). Robustness is enforced by evaluating the TD error not only at \(z\) but at the **worst-case** point inside \(\Delta_\rho(z)\).

**Intuition for cloud–edge control:** if telemetry noise, missing metrics, or unseen workload phases move the observed state within a \(\rho\)-neighborhood of the training embedding, the robust term forces \(Q_\theta\) to remain accurate across that entire neighborhood—not just at the logged point.

### 3.3 Robust TD loss (inner maximization)

Let \(y_t\) be the Double-DQN Bellman target for transition \((s_t, a_t, r_t, s_{t+1})\):

\[
y_t = r_t + \gamma \, Q_{\bar{\theta}}\!\left(z_{t+1}, \arg\max_{a'} Q_\theta(z_{t+1}, a')\right),
\]

where \(\bar{\theta}\) are slowly updated target-network parameters and \(\gamma = 0.95\).

The **Wasserstein-robust TD loss** for a batch is:

\[
\mathcal{L}_\text{rob} = \frac{1}{|\mathcal{B}|} \sum_{(s,a) \in \mathcal{B}} \max_{\delta \in \Delta_\rho(z)} \left( Q_\theta(z + \delta, a) - y \right)^2, \quad z = f_\phi(s).
\]

The inner \(\max\) is the **adversarial latent** that maximizes squared TD error inside the ball—the distributional robustness mechanism.

### 3.4 Approximating the inner max

The constraint \(\|\delta\|_2 \le \rho\) is enforced via **projected gradient ascent (PGD)** on \(\delta\):

1. Initialize \(\delta \leftarrow 0\).
2. For \(K\) steps: compute \(\nabla_\delta (Q_\theta(z+\delta,a)-y)^2\), update \(\delta \leftarrow \Pi_{\Delta_\rho}(\delta + \eta \rho \nabla_\delta)\), where \(\Pi_{\Delta_\rho}\) projects onto the \(\ell_2\) ball of radius \(\rho\).

Additionally, we draw **Monte Carlo uniform samples** \(\delta_k \sim \mathrm{Unif}(\Delta_\rho)\) and retain the candidate with the largest per-sample TD error among PGD and MC points. Default hyperparameters: \(\rho = 0.1\), \(K = 5\) PGD steps, 4 MC samples.

This hybrid search is critical: PGD finds boundary adversaries; MC covers interior perturbations that PGD may miss.

---

## 4. Lipschitz Regularization

Wasserstein DRO is related to **Lipschitz continuity** of the value function: if \(Q_\theta(z, a)\) is \(L\)-Lipschitz in \(z\), then small Wasserstein shifts in state distribution cannot arbitrarily inflate expected loss. We impose an explicit **gradient penalty** on \(Q\) with respect to latent \(z\) (analogous to Eq. 29 in the MIND formulation):

\[
\mathcal{L}_\text{lip} = \frac{1}{|\mathcal{B}|} \sum_{(s,a) \in \mathcal{B}} \left\| \nabla_z Q_\theta(f_\phi(s), a) \right\|_2^2.
\]

**Effect:** penalizing large \(\|\nabla_z Q\|\) flattens the Q-surface in latent space, so adversarial points inside \(\Delta_\rho(z)\) cannot induce sharp value spikes. Together with \(\mathcal{L}_\text{rob}\), this couples **worst-case robustness** (explicit ball search) with **global smoothness** (gradient regularization).

**Practical benefit:** without \(\mathcal{L}_\text{lip}\), the network can overfit the robust term by creating sharp ridges that PGD exploits at train time but that behave unpredictably at test time. The Lipschitz term encourages a Q-function that is both robust and smooth—desirable for stable scaling decisions.

---

## 5. Full Training Objective

The total offline loss per mini-batch is:

\[
\mathcal{L} = \mathcal{L}_\text{TD} + \lambda_\text{rob} \, \mathcal{L}_\text{rob} + \lambda_\text{lip} \, \mathcal{L}_\text{lip},
\]

where the **nominal TD loss** is standard Double-DQN regression:

\[
\mathcal{L}_\text{TD} = \frac{1}{|\mathcal{B}|} \sum_{(s,a) \in \mathcal{B}} \left( Q_\theta(f_\phi(s), a) - y \right)^2.
\]

| Symbol | Default | Role |
|--------|---------|------|
| \(\gamma\) | 0.95 | Discount factor |
| \(\rho\) | 0.1 | Wasserstein ball radius in latent space |
| \(\lambda_\text{rob}\) | 1.0 | Weight on robust TD term |
| \(\lambda_\text{lip}\) | 0.01 | Weight on Lipschitz penalty |
| Learning rate | \(10^{-3}\) | Adam on \(\phi, \theta\) |
| Target update | \(\tau = 0.01\) | Polyak averaging each step |

Training runs for 50 epochs with batch size 32–64, 90/10 train–validation split, and checkpoint selection by lowest validation \(\mathcal{L}\).

---

## 6. Network Architecture

```
Telemetry state s ∈ R^32
        │
        ▼
  StateEncoder f_φ
  (32 → 128 → 128 → 64)
        │
        ▼
   Latent z ∈ R^64  ◄──── Wasserstein ball Δ_ρ(z)
        │
        ▼
  Dueling DQN head
  shared(128) → V(z) + A(z,a)
        │
        ▼
   Q_θ(z,a) ∈ R^3
```

The dueling decomposition \(Q = V + (A - \bar{A})\) reduces variance in value estimation when many actions have similar scaling effects—a common situation in cluster control.

---

## 7. Deployment: Confidence-Aware Action Selection

At inference, the policy does not blindly take \(\arg\max_a Q_\theta(z,a)\). It computes a **softmax distribution** over Q-values (temperature \(\tau = 1\)) and derives:

- **Entropy** \(H(\pi)\) — uncertainty over actions  
- **Confidence** \(\max_a \pi(a)\) — peakedness of the distribution  

If \(H > H_\max\) or confidence \(< c_\min\) (defaults: \(H_\max = 1.2\), \(c_\min = 0.35\)), the policy falls back to **`maintain`**—a safe action when the offline-trained value function is uncertain. This is especially important under distributional shift: high entropy signals that the current \(z\) lies outside the regime seen during training.

---

## 8. Why This Helps Cloud–Edge Control

| Challenge | Mechanism |
|-----------|-----------|
| **Covariate shift** in telemetry | Wasserstein ball \(\Delta_\rho(z)\) models local distributional perturbations around logged states |
| **Overfitting to narrow logs** | Robust TD trains on worst-case latents, not only nominal ones |
| **Unstable Q under noise** | Lipschitz penalty bounds \(\|\nabla_z Q\|\), limiting sensitivity to embedding noise |
| **Action imbalance** (mostly `maintain`) | Balanced repurposed dataset ensures scale-up/down labels are represented |
| **Unsafe actions when uncertain** | Entropy/confidence gating defaults to `maintain` |

Formally, the method approximates a **DR-RL objective** over a Wasserstein ambiguity set in latent space. The nominal term \(\mathcal{L}_\text{TD}\) fits the logged cloud–edge data; the robust and Lipschitz terms regularize the solution so that **small Wasserstein shifts in state distribution do not catastrophically inflate Bellman error**—the central guarantee sought in distributional robust RL.

---

## 9. Evaluation Artifacts

After training, the pipeline exports figures suitable for a paper (`storage/logs/agents/mind_offline/figures/`):

| Figure | Content |
|--------|---------|
| Training losses | \(\mathcal{L}_\text{TD}\), \(\mathcal{L}_\text{rob}\), \(\mathcal{L}_\text{lip}\), total — train vs. validation |
| Dataset composition | Action balance, scenario phases, reward buckets |
| Wasserstein ball (PCA) | Nominal \(z_t\) vs. worst-case \(z_t^\text{adv}\) inside \(\Delta_\rho(z)\) |
| Lipschitz analysis | Histogram of \(\|\nabla_z Q\|\); Lipschitz term over epochs |
| Robustness gap | Nominal vs. worst-case squared TD error per transition |
| \(\rho\) sensitivity | Mean robust TD error as ambiguity radius varies |

These plots verify that (i) perturbations respect \(\|\delta\|_2 \le \rho\), (ii) robust error exceeds nominal error inside the ball (non-trivial gap), and (iii) Lipschitz regularization evolves jointly with the robust term.

---

## 10. Relation to Prior Work (Suggested Citations)

When writing the paper, position this method relative to:

- **MIND / Wasserstein DR-RL** — ambiguity sets in representation space with robust Bellman backups.
- **CQL / conservative offline RL** — penalizes over-estimation on OOD actions; complementary to Wasserstein robustness on states.
- **Wasserstein DRO** (e.g., Blanchet & Murthy; Esfahani & Kuhn) — theoretical foundation for \(\mathcal{W}_\rho\) balls.
- **Spectral normalization / gradient penalties** — Lipschitz control in deep networks (cf. \(\mathcal{L}_\text{lip}\)).

Our cloud–edge instantiation is **offline**, uses a **telemetry encoder**, and couples DR-RL with **production-safe gating**—design choices motivated by the testbed rather than the generic tabular setting.

---

## 11. Reproducibility

```bash
# Train with default balanced dataset and figure export
make train-mind-offline

# Or explicitly:
python -m external_agents.mind_offline.main \
  --epochs 50 \
  --batch-size 32 \
  --rho 0.1 \
  --lambda-rob 1.0 \
  --lambda-lip 0.01
```

**Outputs:**

- Checkpoint: `storage/logs/agents/mind_offline/checkpoint.pt`
- Training log / metrics: `storage/logs/agents/mind_offline/training_meta.json`
- Figures: `storage/logs/agents/mind_offline/figures/fig*.png`

**Implementation entry points:**

| Module | Role |
|--------|------|
| `wasserstein.py` | \(\Delta_\rho(z)\), PGD, MC sampling, projection |
| `losses.py` | \(\mathcal{L}_\text{TD}\), \(\mathcal{L}_\text{rob}\), \(\mathcal{L}_\text{lip}\) |
| `model.py` | Encoder + Dueling DQN |
| `trainer.py` | Training loop, checkpointing, plot export |
| `inference.py` | `MindOfflinePolicy` with confidence gating |
| `plots.py` | Journal-style evaluation figures |

---

## 12. Suggested Paper Paragraph (Copy-Ready)

> We train an offline scaling policy using distributionally robust reinforcement learning with Wasserstein ambiguity in a learned latent space. A telemetry encoder maps 32-dimensional cluster observations to 64-dimensional embeddings, on which a Dueling Double-DQN estimates action values. To mitigate covariate shift between logged experiments and live deployment, we augment the standard Bellman loss with a worst-case TD term over an \(\ell_2\) Wasserstein ball of radius \(\rho\) around each latent state, approximated by projected gradient ascent and Monte Carlo sampling, and a Lipschitz penalty on \(\|\nabla_z Q\|\) that limits value sensitivity to perturbations. The combined objective \(\mathcal{L} = \mathcal{L}_\text{TD} + \lambda_\text{rob}\mathcal{L}_\text{rob} + \lambda_\text{lip}\mathcal{L}_\text{lip}\) is optimized on a class-balanced offline dataset of 316 controller transitions covering diverse workload phases. At deployment, actions are accepted only when the induced softmax policy exhibits sufficiently low entropy and high confidence; otherwise the controller defaults to `maintain`. This design explicitly targets distributional robustness—policies that remain Bellman-consistent under small Wasserstein shifts in latent state distribution—rather than mere empirical fit to the training log.
