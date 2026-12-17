# Probabilistic Machine Learning Projects

Three hands-on projects in probabilistic modelling and Bayesian inference, implemented from scratch in NumPy and PyTorch. Together they trace the main ways of answering one question: *given what has been observed, what should be believed about what has not?*

## Background

Many real problems share the same structure. Something important cannot be seen directly, such as the true digit behind a blurry scan, the clean version of a noisy photo or the real strength of a football team. What can be seen is evidence that depends on it. Probabilistic machine learning makes this structure explicit. It writes down a model of how the observed data could have been generated from the hidden quantities, and then uses Bayes' rule to reason backwards. The result is a full distribution over possibilities rather than a single guess, which shows both what is most likely and how confident to be.

The catch is computational. For all but the simplest models, the exact posterior requires summing or integrating over an enormous number of hidden configurations. A 100×100 binary image alone has 2^10,000 of them. Most of modern probabilistic ML is therefore about approximation, and these projects cover the three main strategies:

- **Simplifying assumptions** that make exact inference cheap, as in Naive Bayes.
- **Message passing**, where variables exchange local beliefs with their neighbours in a graph until the whole system agrees.
- **Sampling and optimisation.** MCMC draws samples from the posterior, while variational inference fits the closest simple distribution to it.

The projects build on each other. Projects 2 and 3 tackle the same football-rating problem with MCMC and with variational inference, so the two approaches can be compared directly.

---

## 1. Classifying Pokémon Glyphs with Naive Bayes

The project starts with the simplest setting, where exact Bayesian inference is possible. The first part is a decision problem: given an estimated probability that a document was written by a language model, which of five actions, from accepting it to escalating a report, minimises the expected cost? Deriving the decision thresholds by hand shows how the "best" action shifts as uncertainty changes.

The main part builds a generative classifier for **Unown-MNIST**, 28×28 images of the Pokémon Unown alphabet. Each pixel is modelled as an independent coin flip whose bias depends on the letter. Because the model describes how images are *generated*, it can do more than classify. It can sample new glyphs, and it can fill in missing pixels by asking which values are most plausible given the visible ones.

**Methods**
- Bayes decision theory with expected-loss minimisation
- Bernoulli Naive Bayes trained by maximum likelihood and by MAP with a Beta prior
- Sampling and missing-pixel imputation from the generative model
- A Gaussian Naive Bayes variant with closed-form maximum-likelihood estimates
- Conditional independence in directed graphs with the Bayes-ball algorithm

**Key results**
- The MAP classifier reaches **99.0% test accuracy**, and the Gaussian variant reaches **99.6%**.
- With a uniform prior (α = 1), some pixels get probability exactly 0 or 1, and the log-likelihood breaks down (accuracy ≈ 3%). A weak prior (α = 2) fixes this. The comparison shows why smoothing matters for count-based models.

📓 [`project1/generative_models_and_decisions.ipynb`](project1/generative_models_and_decisions.ipynb)

---

## 2. Belief Propagation & MCMC: Image Denoising and Football Ratings

**Image denoising.** A binary image is corrupted by randomly flipping 20% of its pixels. To recover it, the image is modelled as a grid in which neighbouring pixels prefer to agree, with the strength of that preference set by a coupling parameter *J*. Loopy belief propagation then lets every pixel repeatedly exchange messages with its four neighbours until the beliefs settle. The project also adds momentum to the message updates for stability, and studies how the noise level and *J* interact.

<img src="assets/p2_bp_denoising.png" width="560" alt="Original, noisy and denoised image">

*Original image, 20% noise, and the loopy BP reconstruction.*

**Football ratings with TrueSkill.** The second part infers the latent "skill" of each of 33 Premier League teams from 2,500 match results. Under the TrueSkill model, the probability that one team beats another depends on the gap between their skills. Since the posterior over 33 correlated skills has no closed form, it is explored with Markov chain Monte Carlo: Metropolis–Hastings, Hamiltonian Monte Carlo (HMC) and Langevin Monte Carlo.

**Methods**
- Loopy belief propagation on an Ising-style grid, with message momentum
- Sensitivity analysis over the noise level and the coupling strength *J*
- A Bayesian TrueSkill model with a logistic win likelihood
- Metropolis–Hastings, Hamiltonian and Langevin Monte Carlo
- Posterior predictive probabilities estimated by Monte Carlo

**Key findings**
- Small *J* keeps fine detail but leaves noise behind. Large *J* removes noise but over-smooths the image, so the best value balances the two.
- The inferred top five teams are **Manchester City, Liverpool, Manchester United, Tottenham and Arsenal**, which closely matches the real league standings.
- Langevin MC is cheaper per step, since it needs one gradient instead of a full HMC trajectory. However, it mixes more slowly and produces more correlated samples.

📓 [`project2/bp_denoising_and_mcmc_trueskill.ipynb`](project2/bp_denoising_and_mcmc_trueskill.ipynb) · supporting walkthrough: [`project2/mcmc_tutorial.ipynb`](project2/mcmc_tutorial.ipynb)

---

## 3. Variational Inference: Football Ratings and a VAE

The project returns to the TrueSkill model from Project 2, but replaces sampling with **stochastic variational inference (SVI)**. Instead of drawing samples from the posterior, SVI fits an independent Gaussian for each team's skill by maximising the evidence lower bound (ELBO) with gradient descent. It is fast and scalable, but it cannot represent correlations between teams. The project measures exactly what that trade-off costs.

The second part applies the same idea to deep generative modelling. A **variational autoencoder (VAE)** is trained on a synthetic 2-D dataset of three curved clusters. Its encoder learns to map each point to a latent code, and its decoder learns to map codes back to data. The trained model can then generate new points that resemble the training data.

**Methods**
- Stochastic variational inference with the reparameterisation trick
- Monte Carlo estimation of the ELBO
- Mean-field (diagonal Gaussian) posterior approximations
- Closed-form and Monte Carlo win probabilities
- A variational autoencoder with neural encoder and decoder networks

**Key findings**
- SVI recovers a sensible ranking: Manchester City, Liverpool, Manchester United, Arsenal and Tottenham lead.
- The derived closed-form win probability agrees closely with Monte Carlo. For example, P(Arsenal stronger than Liverpool) is 0.039 exactly and 0.043 by sampling.
- Compared with HMC from Project 2, SVI is much cheaper but less accurate. HMC captures correlations between teams that the mean-field approximation ignores.
- The VAE separates the three clusters in latent space without ever seeing cluster labels.

📓 [`project3/svi_trueskill_and_vae.ipynb`](project3/svi_trueskill_and_vae.ipynb)

---

## Getting Started

```bash
pip install numpy scipy torch pandas matplotlib seaborn scikit-learn tqdm wget
jupyter notebook
```

All notebooks are saved with their outputs, so they can be read without re-running.

**Stack:** Python · NumPy · SciPy · PyTorch · pandas · Matplotlib · Seaborn · scikit-learn
**Data:** [Unown-MNIST](https://github.com/lopeLH/unown-mnist) · [Premier League Matches 1992–2022](https://www.kaggle.com/datasets/evangower/premier-league-matches-19922022) (Kaggle)
**License:** [LICENSE](LICENSE)
