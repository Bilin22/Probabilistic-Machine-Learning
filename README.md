# Probabilistic Machine Learning Projects

Three short projects on probabilistic modelling and approximate inference, from exact Bayesian classifiers to MCMC and variational methods. Each one is a self-contained Jupyter notebook with its outputs already rendered.

## 1. Bayes Decision Theory & Naive Bayes on Pokémon Unown Glyphs
I choose actions under uncertainty by minimising expected loss, build a generative Naive Bayes classifier for Unown-MNIST glyphs, and reason about conditional independence in DAGs.

**Methods:** Bayes decision theory · Bernoulli Naive Bayes (MLE and Beta-prior MAP) · imputing missing pixels · Gaussian Naive Bayes · Bayes ball

<img src="assets/p1_unown_imputation.png" width="420" alt="Missing-pixel imputation">

*Imputation with 70% of the pixels hidden: the model fills them in with p(x_j = 1 | observed pixels).*
→ [`project1/generative_models_and_decisions.ipynb`](project1/generative_models_and_decisions.ipynb)

## 2. Belief Propagation & MCMC: Image Denoising and TrueSkill Ratings
I denoise a binary image with loopy belief propagation, then infer team skills from Premier League results with a Bayesian TrueSkill model sampled by MCMC.

**Methods:** loopy BP with message momentum · effect of noise level and coupling strength · Metropolis–Hastings · Hamiltonian MC · Langevin MC

<img src="assets/p2_bp_denoising.png" width="520" alt="Loopy BP denoising">

*Left to right: the true image, the image with 20% noise, and the result after loopy BP.*
→ [`project2/bp_denoising_and_mcmc_trueskill.ipynb`](project2/bp_denoising_and_mcmc_trueskill.ipynb) · supporting walkthrough: [`project2/mcmc_tutorial.ipynb`](project2/mcmc_tutorial.ipynb)

## 3. Variational Inference: TrueSkill Ratings and a VAE
I fit the TrueSkill model with stochastic variational inference and compare the closed-form win probability with Monte Carlo estimates. I then train a variational autoencoder on synthetic 2-D clusters.

**Methods:** SVI with the reparameterisation trick · Monte Carlo ELBO · diagonal Gaussian posteriors · VAE with an amortised encoder/decoder

<img src="assets/p3_vae_latent_space.png" width="420" alt="VAE latent space">

*VAE latent space: the encoder means for the three clusters, which the model separates without seeing the labels.*
→ [`project3/svi_trueskill_and_vae.ipynb`](project3/svi_trueskill_and_vae.ipynb)

---

**Stack:** Python, NumPy, SciPy, PyTorch, pandas, Matplotlib/Seaborn, scikit-learn
**Run:** `pip install numpy scipy torch pandas matplotlib seaborn scikit-learn tqdm wget`, then open any notebook. They are pre-executed, so re-running is optional.
**Data:** [Unown-MNIST](https://github.com/lopeLH/unown-mnist) · [Premier League matches 1992–2022](https://www.kaggle.com/datasets/evangower/premier-league-matches-19922022) (Kaggle)
**License:** see [LICENSE](LICENSE).
