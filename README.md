# Probabilistic Machine Learning Projects

Three projects on probabilistic modelling and Bayesian inference, built from scratch in NumPy and PyTorch.

## Background

A lot of interesting problems involve something that can't be observed directly, such as the clean version of a noisy image or how strong a football team really is. Probabilistic ML handles this by modelling how the observed data was generated, then working backwards with Bayes' rule. The result is a full picture of what's likely, including how uncertain it is.

The hard part is that the exact answer is usually too expensive to compute. These projects explore the main workarounds: simple models where exact inference is cheap, message passing on graphs, MCMC sampling, and variational inference. Projects 2 and 3 apply different methods to the same football-rating problem, so they can be compared side by side.

## 1. Naive Bayes on Pokémon Glyphs

The project starts with a model simple enough to solve exactly. A Naive Bayes classifier learns to recognise Unown letters (28×28 Pokémon glyphs). Because it models how the images are generated, it can also create new glyphs and fill in missing pixels. A shorter warm-up part covers Bayesian decision-making and independence in graphical models.

**Methods**

- Bernoulli Naive Bayes with maximum-likelihood and MAP (Beta prior) estimates
- Sampling new images and imputing missing pixels
- Gaussian Naive Bayes and decision theory

**Highlights:** The classifier reaches 99.0% test accuracy, and the Gaussian version 99.6%. Without a proper prior, some pixel probabilities hit exactly 0 or 1 and accuracy drops to about 3%. It's a nice demonstration of why smoothing matters.

📓 [Notebook](project1/generative_models_and_decisions.ipynb)

## 2. Belief Propagation & MCMC

**Denoising an image.** A binary image has 20% of its pixels flipped at random. Each pixel is treated as preferring to agree with its neighbours, and loopy belief propagation lets the pixels pass messages until the image settles back into shape.

<img src="assets/p2_bp_denoising.png" width="520" alt="Original, noisy and denoised image">

**Rating football teams.** The TrueSkill model estimates a hidden skill for each of 33 Premier League teams from 2,500 match results. The skills are sampled with MCMC.

**Methods**

- Loopy belief propagation with momentum on the messages
- Metropolis–Hastings, Hamiltonian Monte Carlo and Langevin Monte Carlo

**Highlights:** The smoothing strength needs balance. Too little leaves noise behind, and too much blurs out detail. The inferred top five teams are Man City, Liverpool, Man United, Tottenham and Arsenal, which is close to the real table.

📓 [Notebook](project2/bp_denoising_and_mcmc_trueskill.ipynb) · [MCMC walkthrough](project2/mcmc_tutorial.ipynb)

## 3. Variational Inference & VAEs

The project revisits the football ratings, but swaps MCMC for stochastic variational inference (SVI). SVI fits a simple Gaussian to each team's skill instead of sampling. The second part trains a variational autoencoder on a small 2-D dataset with three clusters.

**Methods**

- SVI with the reparameterisation trick and a Monte Carlo ELBO
- Closed-form win probabilities, checked against sampling
- A variational autoencoder in PyTorch

**Highlights:** SVI is much faster than HMC but less accurate, because it ignores correlations between teams. The closed-form estimate of P(Arsenal is stronger than Liverpool) is 0.039 and sampling gives 0.043, so they agree closely. The VAE separates the three clusters without ever seeing their labels.

📓 [Notebook](project3/svi_trueskill_and_vae.ipynb)

## Running the notebooks

```bash
pip install numpy scipy torch pandas matplotlib seaborn scikit-learn tqdm wget
jupyter notebook
```

All outputs are saved, so there's no need to re-run anything just to read them.

**Data:** [Unown-MNIST](https://github.com/lopeLH/unown-mnist) · [Premier League Matches](https://www.kaggle.com/datasets/evangower/premier-league-matches-19922022) (Kaggle) · **License:** [LICENSE](LICENSE)
