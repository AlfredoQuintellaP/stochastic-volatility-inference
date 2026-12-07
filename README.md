# ABC-filter ML for asymmetric SV models (SP500)
Reproduction of Mao, Czellar, Ruiz & Veiga (2016) + comparison with other estimation methods.

The main objective of the paper is to propose a model to the return volatility and a method to estimate their parameters. As the paper does, we are going to reproduce some results using the S&P 500 results.

## The problem, the method and the whys

The model assumes that volatility exists, but no one sees it. Volatility is like a measure of how nervous the market is: how much the prices fluctuate. What we get as data is just the return, a single number each day. A given return doesn't necessarily say much about the volatility, a high return, for example, can come from a high volatility or a rare draw with low volatility.
In SV models the volatility is a hidden variable that runs by itself and has its own noise. We can only infer it by the returns, just like we can only see the mood of someone by their actions. This is the main difference between SV and models like GARCH, where the volatility is exaclty determined by past returns.

We want the model to capture three main things (as observed in the S&P500 returns):
- Volatile days tend to be followed by volatile days (volatility persistence or clustering).
- Extreme price movements occur more frequently than expected under a normal distribution (fat tails).
- Price drops tend to be followed by higher volatility than price increases of the same magnitude (the leverage effect).

A model in which volatility is hidden, persistent over time and reacts to the previous day's return can reproduce these three facts. The price of this flexibility is that, since volatility is never observed, estimating the model is hard.

-------------------------------

## Basic structure of the project

```
.
├── README.md
├── requirements.txt
├── data
│   └── sp500.csv
├── experiments
│   ├── descriptive_statistics.py
│   └── theorical_properties.py
├── results
│   ├── images
│   │   ├── figure1_rho2_rho21_vs_alpha_gamma1.png
│   │   ├── figure2_theoretical_acf_ccf_by_nu.png
│   │   ├── figure3_volatility_response_surfaces.png
│   │   ├── figure5a_sp500_daily_returns.png
│   │   ├── figure5b_sample_acf_ccf_in_sample.png
│   │   └── figure5b_sample_vs_plugin_acf_ccf.png
│   └── tables
│       ├── figure5b_sample_acf_ccf_in_sample.csv
│       ├── table2_reproduced.csv
│       └── table2_sample_moments_sp500.csv
└── src
    ├── data_utils.py
    ├── download_data.py
    ├── __init__.py
    ├── stats_utils.py
    └── theory.py

```

-------------------------------

# Reproducing the Results
 
## Statistical Properties of GA-SV Models
 
### The basics and what makes GA-SV different
 
A classical Stochastic Volatility (SV) model assumes that financial returns have a time-varying, unobservable variance. The observed returns are modeled as
 
$$
y_t = \exp\left(\frac{h_t}{2}\right)\epsilon_t
$$
 
where:
 
- $y_t$: observed financial return.
- $h_t$: latent log-volatility (the log of the variance).
- $\epsilon_t \sim \mathcal{N}(0,1)$: observation noise.
The latent log-volatility evolves according to an autoregressive process
 
$$
h_t - \mu = \phi(h_{t-1} - \mu) + \eta_{t-1},
$$
 
where:

- $\mu$ is the reference level of the log-volatility. Basically, the level towards which the autoregressive component pulls log-volatility
- $\eta_t \sim \mathcal{N}(0,\sigma_\eta^2)$ is the volatility noise, independent of $\epsilon_t$.
- $\phi$ controls the rate of decay towards zero of the autocorrelations of power-transformed absolute returns, hence, the persistence of volatility shocks.

 
This means volatility tends to persist over time: periods of high volatility tend to be followed by high volatility, while quiet periods tend to remain quiet.
 
The key difference of the GA-SV family is the additional function $f$, which introduces a dependence between past return shocks and future volatility:
 
$$
h_t - \mu = \phi(h_{t-1} - \mu) + f(\epsilon_{t-1};\theta) + \eta_{t-1}.
$$
 
Here:
 
- $f(\epsilon_{t-1};\theta)$ captures the impact of the past *standardized shock* $\epsilon_{t-1}$ (the return divided by its volatility) on current volatility.
- $\eta_t \sim \mathcal{N}(0,\sigma_\eta^2)$ is additional Gaussian noise, independent of $\epsilon_t$.
This allows the model to capture the leverage effect: negative returns tend to increase future volatility more than positive returns of the same magnitude.
- $\theta$ is the set of parameters that define the function f.
 
A second difference is that, in the GA-SV family, $\epsilon_t$ does not need to be Gaussian: it can be any i.i.d. sequence with mean zero and variance one. The paper uses a standardized Generalized Error Distribution (GED), which allows for heavier tails than the Normal.

### Parameter Estimation and Latent States

The basic data we have is the temporal series of returns:

$$
y_{1:T} = (y_1,y_2,\cdots,y_T).
$$

Since the volatility $h_t$ is latent (unobserved), we need to estimate the model parameters to infer its evolution over time.

$$
\psi = (\mu,\phi,\theta,\sigma_\eta^2).
$$

A standard approach to estimate these parameters is Maximum Likelihood Estimation (MLE):

$$
\hat{\psi}_{MLE}=\underset{\psi}{\mathrm{arg\,max}}\; p(y_{1:T}\mid\psi).
$$

The problem is that the volatility is a latent state, i.e., we don't observe it directly from our data, it's a intern variable. So, to compute this likelihood, we need to consider possible values of the latent states through time:

$$
p(y_{1:T}\mid\psi) =\int p(y_{1:T},h_{1:T}\mid\psi)\,dh_{1:T}
$$

This integral generally doesn't have an analytical simple solution for the GA-SV, that's why we normally use a numerical method to solve it.

### Moments, Autocorrelation, Cross-Correlation and propostions from the paper

First thing, most of the math steps needed will be upload as photos in the results folder. This markdown is more focussed in the replication, propositons and comparisons then with the direct math results from the theorems of the paper. Since the readability here would not be so good, I'll upload just the photos of what I've done and the middle results can be checked there.

#### Moments of returns 

The paper first establishes conditions under which the GA-SV process is striclty stationary and ergodic. In particular, Theorem 2.1 states that these properties 

$$
|\phi|<1,\qquad\mathrm{Var}(f(\epsilon_t;\theta))<\infty.
$$

Under additional moment-existence conditions on the innovation distribution and the function $f$, the process has finite, time-invariant moments. The paper derives the following general expression for the moments of returns:

$$
E(y_t^c) = \exp\left(\frac{c\mu}{2}\right) E(\epsilon_t^c)\exp\left(\frac{c^2\sigma_\eta^2}{8(1-\phi^2)}\right) P\left(\frac{c}{2},\phi\right),
$$

where

$$
P(a,b)\equiv\prod_{i=1}^{\infty}E\left[\exp\left(ab^{i-1}f(\epsilon_{t-i};\theta)\right)\right].
$$

A similar expression holds for the absolute moments:

$$
E(|y_t|^c)=\exp\left(\frac{c\mu}{2}\right)E(|\epsilon_t|^c)\exp\left(\frac{c^2\sigma_\eta^2}{8(1-\phi^2)}\right)P\left(\frac{c}{2},\phi\right).
$$

#### Autocorrelation of power-transformed absolute returns

The paper also derives the theoretical autocorrelation function of power-transformed absolute returns. For a positive integer $c$, it is defined as

$$
\rho_c(\tau)=\mathrm{Corr}\left(|y_t|^c,\,|y_{t+\tau}|^c\right),
$$

where $\tau$ is the time lag.

This measures how strongly the magnitude of returns at time $t$ is related to the magnitude of returns $\tau$ periods later.

For our purposes, the most relevant case is $c=2$ and $\tau=1$:

$$
\rho_2(1)=\mathrm{Corr}(y_t^2,y_{t+1}^2).
$$

This quantity measures the persistence of squared returns and is commonly used to study volatility clustering. A positive value indicates that large squared returns tend to be followed by large squared returns, while small squared returns tend to be followed by small ones.

Theorem 2.2 in the paper provides a theoretical expression for this autocorrelation as a function of the model parameters and the innovation distribution.

#### Cross-correlation and the leverage effect

To study the asymmetric relationship between returns and future volatility, the paper also considers the cross-correlation between returns and future power-transformed absolute returns:

$$
\rho_{c1}(\tau)=\mathrm{Corr}\left(y_t,\,|y_{t+\tau}|^c\right),\qquad \tau>0.
$$

Unlike the autocorrelation above, this quantity relates the sign of today's return to the magnitude of future returns.

For $c=2$ and $\tau=1$, we obtain

$$
\rho_{21}(1)=\mathrm{Corr}(y_t,y_{t+1}^2).
$$

A negative value indicates that negative returns tend to be followed by larger squared returns than positive returns. This is the characteristic pattern associated with the leverage effect.

Theorem 2.3 derives the theoretical expression for these cross-correlations. Together, $\rho_2(1)$ and $\rho_{21}(1)$ allow us to study two distinct properties of the model:

- **Volatility clustering:** how persistent the magnitude of returns is over time.
- **Leverage effect:** how the sign of past returns is related to future return magnitudes.

### How the leverage and the threshold change the correlations
 
The first thing the paper does is to show how the parameters of $f$ change two quantities that we can also measure in the data:
 
- $\rho_2(1) = \mathrm{Corr}(y_t^2, y_{t+1}^2)$: the first-order autocorrelation of squared returns (volatility clustering).
- $\rho_{21}(1) = \mathrm{Corr}(y_t, y_{t+1}^2)$: the first-order cross-correlation between the return today and the squared return tomorrow (leverage effect).

Figure 1 shows both for a Gaussian TGA-SV model ($\phi = 0.98$, $\sigma_\eta^2 = 0.05$) as a function of the threshold $\alpha$ and the leverage parameter $\gamma_1$, for $\gamma_2 = 0$ (dark blue) and $\gamma_2 = 0.1$ (green).
 
![Figure 1](results/images/figure1_rho2_rho21_vs_alpha_gamma1.png)
 
*Figure 1. First-order autocorrelation of squared returns $\rho_2(1)$ (left) and first-order cross-correlation $\rho_{21}(1)$ (right) as a function of $(\alpha,\gamma_1)$.*
 
What we see:
- $\rho_2(1)$ (left) is fairly flat in $(\alpha,\gamma_1)$ and gets larger with $\gamma_2$.
- $\rho_{21}(1)$ (right) does not depend on $\gamma_2$, changes almost linearly with $|\gamma_1|$, and shows a nonlinear effect from $\alpha$ that is clearest when $\gamma_1=0$.


### Nested models

The most general specification we consider is the **Threshold GA-SV (TGA-SV)**, in which the effect of the shock $\epsilon_t$ on next-day log-volatility is

$$
f(\epsilon_t;\theta) = \alpha\,\mathbb{1}(\epsilon_t<0) + \gamma_1\epsilon_t + \gamma_2\left(|\epsilon_t| - E|\epsilon_t|\right).
$$

Each term plays a different role:

- $\gamma_1\epsilon_t$ is the *classical leverage*: with $\gamma_1<0$ a negative shock raises future volatility and a positive one lowers it.
- $\alpha\,\mathbb{1}(\epsilon_t<0)$ is a *threshold*: negative shocks shift the volatility by a fixed amount, whatever their size.
- $\gamma_2(|\epsilon_t|-E|\epsilon_t|)$ is the *EGARCH term*: large shocks of either sign change volatility (the constant $E|\epsilon_t|$ is subtracted so the term has mean zero).

Setting some of these parameters to zero gives well-known models, all nested in the TGA-SV:

| Model | Restrictions | Idea |
|---|---|---|
| TGA-SV | none | leverage + threshold + EGARCH term |
| E-SV | $\alpha = 0$ | EGARCH plus an extra noise term |
| A-ARSV | $\alpha=\gamma_2=0$ | only classical leverage ($f=\gamma_1\epsilon_t$) |
| ARSV | $\alpha=\gamma_1=\gamma_2=0$ | symmetric SV, no leverage ($f=0$) |
| RT-SV | $\gamma_1=\gamma_2=0$ | only the threshold: constant shift when the shock is negative |

$\text{TGA-SV} \supset \text{E-SV} \supset \text{A-ARSV} \supset \text{ARSV}$, and $\text{RT-SV}$ is a different branch inside the $\text{TGA-SV}$.


The shock $\epsilon_t$ can be Gaussian (suffix **-N**) or follow a standardized GED($\nu$) (suffix **-G**), which gives heavier tails when $\nu<2$. The Gaussian is the case $\nu=2$, so every "-N" model is nested in its "-G" version. In the empirical application this gives the 8 models of Table 3, and the nesting allows likelihood-ratio tests against the TGA-SV-G.

#### What the nested models imply for the moments

![Figure 2](results/images/figure2_theoretical_acf_ccf_by_nu.png)

*Figure 2. Theoretical ACF of squared returns (top) and CCF between returns and future squared returns (bottom) for TGA-SV, A-ARSV, E-SV and RT-SV, for different GED parameters $\nu$ ($\phi=0.98$, $\sigma_\eta^2=0.05$).*

Reading the figure:
- **Effect of $\nu$.** Within each panel, heavier tails (smaller $\nu$) give smaller autocorrelations of squared returns, but have almost no effect on the cross-correlations.
- **Effect of $f$.** Adding $\gamma_2$ (A-ARSV $\to$ E-SV) increases the autocorrelations of squares but leaves the cross-correlations almost unchanged, since $|\epsilon|$ is symmetric and does not depend on the sign of the return. Adding $\alpha$ (E-SV $\to$ TGA-SV) barely changes the autocorrelations but makes the cross-correlations more negative. The RT-SV, with only the threshold, has the weakest cross-correlations.
- **Identification.** The E-SV with $\nu=2$ and the A-ARSV with $\nu=2.5$ have almost the same ACF and CCF, but different kurtosis. When $\nu$ is free, the correlations alone cannot separate $\gamma_2$ and $\sigma_\eta^2$; the distribution of the returns also has to be used.

#### How past shocks move tomorrow's volatility

To see how the choice of $f$ matters for the dynamics, the paper plots the *volatility response surface*

$$
V_t = \exp\left((1-\phi)\mu\right)\sigma_y^{2\phi}\,\exp\left(f(\epsilon_{t-1};\theta) + \eta_{t-1}\right).
$$

It is obtained by taking the exponential of the log-volatility equation and evaluating the lagged volatility at its average level (the marginal variance of the returns, $\sigma_y^2$). So $V_t$ shows how the variance today changes with the two shocks of yesterday: the return shock $\epsilon_{t-1}$ and the volatility shock $\eta_{t-1}$. We set $\phi=0.98$, $\sigma_\eta^2=0.05$ and $\exp((1-\phi)\mu)\sigma_y^{2\phi}=1$. The shape of the surface does not depend on the distribution of $\epsilon_t$ (except through the constant $E|\epsilon_t|$), since it only depends on $f$ and $\eta_{t-1}$.

![Figure 3](results/images/figure3_volatility_response_surfaces.png)

*Figure 3. Volatility response $V_t$ as a function of $(\epsilon_{t-1},\eta_{t-1})$ for TGA-SV with $(\alpha,\gamma_1,\gamma_2)=(0.07,-0.08,0.1)$ (top), A-ARSV with $(0,-0.08,0)$ (middle) and E-SV with $(0,-0.08,0.1)$ (bottom).*

What we see:
- **TGA-SV (top):** the surface *jumps* at $\epsilon_{t-1}=0$, because of the indicator in $f$. The variance is a factor $e^{\alpha}\approx 1.07$ higher just below zero than just above it.
- **A-ARSV (middle):** the surface is smooth, since $f=\gamma_1\epsilon_{t-1}$ is linear in the shock: a negative shock raises $V_t$ and a positive one lowers it, with no kink.
- **E-SV (bottom):** there is no jump, but a kink at $\epsilon_{t-1}=0$ because of $|\epsilon_{t-1}|$. With $\gamma_1=-0.08$ and $\gamma_2=0.1$ the log-response is steep for negative shocks (slope $-0.18$) and almost flat for positive ones (slope $0.02$).
- In all panels the effect of $\epsilon_{t-1}$ is larger when $\eta_{t-1}$ is positive. This is because $V_t = \exp(f)\exp(\eta)$: the shocks multiply each other, so the same change in $f$ is a larger change in $V_t$ when volatility is already high.

-------------------------------

## I'll finish the middle part later because I have to deliver the final part :(

-------------------------------

## Alternative estimation methods: bootstrap particle filter + ML and PMMH

This part of the project asks: given that the ABC filter-ML of the paper is one way to estimate the TGA-SV model, what happens if we use other estimators on the same model and the same data? We study two of them, both built on a standard (bootstrap) particle filter.

Here, $\psi=(\mu,\phi,\theta,\sigma_\eta^2)$ is the full parameter vector, with $\theta=(\alpha,\gamma_1,\gamma_2)$ the parameters of $f$. (In the code, the variable called `theta` is the whole vector $\psi=(\mu,\phi,\alpha,\gamma_1,\gamma_2,\sigma_\eta^2)$.) The model, as we have seen, is

$$
y_t=e^{h_t/2}\epsilon_t,\qquad
h_{t+1}=\mu+\phi(h_t-\mu)+f(\epsilon_t;\theta)+\eta_t,\qquad \eta_t\sim\mathcal{N}(0,\sigma_\eta^2),
$$

with $f(\epsilon;\theta)=\alpha\mathbb{1}(\epsilon<0)+\gamma_1\epsilon+\gamma_2(|\epsilon|-E|\epsilon|)$, $\epsilon_t$ i.i.d. with density $p_\epsilon$ (Normal or standardized GED), independent of $\eta_t$. Here $y_{1:T}$ is observed and $h_{1:T}$ is not. We write $m(h,\epsilon)=\mu+\phi(h-\mu)+f(\epsilon;\theta)$.

---

## 1. The state-space form and the likelihood

### 1.1 The observation density and the transition

The key observation of this part is that, if we know the pair $(h_t,y_t)$, then the shock is known:

$$
\epsilon_t=y_te^{-h_t/2}.
$$

Consider the joint density of $(y_t,h_{t+1})$ given $h_t$. Since $(\epsilon_t,\eta_t)$ are independent of each other and of the past, and $(\epsilon_t,\eta_t)\mapsto(y_t,h_{t+1})$ is a one-to-one map for fixed $h_t$ (first $\epsilon_t=y_te^{-h_t/2}$, then $\eta_t=h_{t+1}-m(h_t,\epsilon_t)$, with Jacobian determinant $e^{h_t/2}\cdot1$), the change-of-variables formula gives

$$
p(y_t,h_{t+1}\mid h_t)=\underbrace{p_\epsilon\left(y_te^{-h_t/2}\right)e^{-h_t/2}}_{p(y_t\mid h_t)}\;\cdot\;
\underbrace{\mathcal{N}\Big(h_{t+1};\,m\big(h_t,\,y_te^{-h_t/2}\big),\,\sigma_\eta^2\Big)}_{g(h_{t+1}\mid h_t,y_t)} .
\tag{1}
$$

Integrating (1) over $h_{t+1}$ gives the first factor. Dividing (1) by it gives the second. Both are available in closed form:

* **observation density** $p(y_t\mid h_t)=p_\epsilon(y_te^{-h_t/2})e^{-h_t/2}$ (the factor $e^{-h_t/2}$ is the Jacobian of $\epsilon_t\mapsto y_t$).
* **transition** $g(h_{t+1}\mid h_t,y_t)=\mathcal{N}\big(\mu+\phi(h_t-\mu)+f(y_te^{-h_t/2};\theta),\ \sigma_\eta^2\big)$.

The unusual feature, compared with a textbook SV model, is that the transition depends on the current observation $y_t$ (this is the leverage mechanism: yesterday's return moves today's volatility). This is harmless for a particle filter, because when we move the particles from $t$ to $t+1$ we already know $y_t$. Using (1) at every date, the joint density of states and observations is

$$
p(h_{1:T},y_{1:T}\mid\psi)=p(h_1\mid\psi)\prod_{t=1}^{T}p(y_t\mid h_t,\psi)\prod_{t=1}^{T-1}g(h_{t+1}\mid h_t,y_t,\psi).
\tag{2}
$$

### 1.2 The likelihood, and why it is hard

The likelihood integrates the hidden path out of (2):

$$
L(\psi)=p(y_{1:T}\mid\psi)=\int p(h_{1:T},y_{1:T}\mid\psi)\,dh_{1:T},
$$

a $T$-dimensional integral (here $T=500$) with no closed form. The standard way to attack it is the prediction-error decomposition:

$$
L(\psi)=\prod_{t=1}^{T}p(y_t\mid y_{1:t-1},\psi),\qquad
p(y_t\mid y_{1:t-1})=\int p(y_t\mid h_t)\,p(h_t\mid y_{1:t-1})\,dh_t .
\tag{3}
$$

and the filtering recursions that produce $p(h_t\mid y_{1:t-1})$, one date at a time:

$$
\begin{aligned}
\text{update:}\quad & p(h_t\mid y_{1:t})=\frac{p(y_t\mid h_t)\,p(h_t\mid y_{1:t-1})}{p(y_t\mid y_{1:t-1})},\\
\text{prediction:}\quad & p(h_{t+1}\mid y_{1:t})=\int g(h_{t+1}\mid h_t,y_t)\,p(h_t\mid y_{1:t})\,dh_t .
\end{aligned}
\tag{4}
$$

In a linear Gaussian model these integrals are Kalman-filter formulas. Here $f$ is nonlinear in $\epsilon_t=y_te^{-h_t/2}$, so $g$ is not linear in $h_t$ and neither integral has a closed form. A particle filter approximates the two distributions in (4) by a cloud of $N$ weighted points.

### 1.3 Why this is different from the state used in the paper

The paper takes as state $x_t=(h_{t+1},h_t)$, so that $\epsilon_t$ is "part of the dynamics". Then the observation density needed is

$$
p(y_t\mid h_{t+1},h_t)=\frac{p(y_t,h_{t+1}\mid h_t)}{p(h_{t+1}\mid h_t)}
=\frac{p_\epsilon(\epsilon_t)e^{-h_t/2}\,\mathcal{N}(h_{t+1};m(h_t,\epsilon_t),\sigma_\eta^2)}{\displaystyle\int p_\epsilon(e)\,\mathcal{N}\big(h_{t+1};m(h_t,e),\sigma_\eta^2\big)\,de},
$$

and the denominator is an integral over $\epsilon$ that has no closed form (because of $f$). Without $f(y_t\mid x_t)$ a standard particle filter cannot weight its particles. The ABC filter works around this: it only needs to simulate $\tilde y_t$ from the model, and it replaces the missing density by a kernel density estimate (section 5). Our alternative state $h_t$ avoids that integral, because the transition conditions on $y_t$ and (1) factorizes into two closed-form densities. The price is requirement R: we must be able to evaluate $p_\epsilon$ (true for the Normal and the GED).

---

## 2. The bootstrap particle filter

### 2.1 One step as importance sampling

Suppose that at date $t$ we have $N$ equally weighted particles $h_t^{(1)},\dots,h_t^{(N)}$ that approximate the predictive distribution $p(h_t\mid y_{1:t-1})$. Then (3) is an expectation of $p(y_t\mid h_t)$ under that distribution, which we estimate by the sample mean

$$
\widehat p(y_t\mid y_{1:t-1})=\frac1N\sum_{i=1}^{N}w_t^{(i)},\qquad w_t^{(i)}=p\big(y_t\mid h_t^{(i)}\big).
\tag{5}
$$

The weight of a particle says how well that hypothesis for $h_t$ explains the return $y_t$: a particle with $h_t$ very small cannot explain a huge $|y_t|$ (its $\epsilon^{(i)}=y_te^{-h^{(i)}/2}$ is far in the tail), so its weight is tiny. The weighted cloud $\lbrace (h_t^{(i)},W_t^{(i)})\rbrace$, with $W_t^{(i)}=w_t^{(i)}/\sum_jw_t^{(j)}$, approximates the filtering distribution $p(h_t\mid y_{1:t})$ of the update in (4).

### 2.2 The full algorithm

Bootstrap means that the proposal for the next particle is the transition itself, $q(h_{t+1}\mid h_t,y_t)=g(h_{t+1}\mid h_t,y_t)$. (Note that this is the transition given $y_t$, as in (1), it is not the unconditional transition of the usual SV model.) Then the incremental importance weight is exactly the observation density.

1. **Initialize.** Draw $h_1^{(i)}\sim p(h_1)$, $i=1,\dots,N$ (section 2.5).
2. **For $t=1,\dots,T$:**
   1. Weight: $\epsilon_t^{(i)}=y_te^{-h_t^{(i)}/2}$, $w_t^{(i)}=p_\epsilon(\epsilon_t^{(i)})e^{-h_t^{(i)}/2}$.
   2. Likelihood increment: $\widehat p_t=\frac1N\sum_iw_t^{(i)}$, as in (5).
   3. Resample: draw $N$ particles $\tilde h_t^{(i)}$ from the weighted cloud $\lbrace (h_t^{(i)},W_t^{(i)})\rbrace$ (section 2.4). Now all particles have equal weight $1/N$.
   4. Propagate: $h_{t+1}^{(i)}=\mu+\phi(\tilde h_t^{(i)}-\mu)+f\big(y_te^{-\tilde h_t^{(i)}/2};\theta\big)+\sigma_\eta z_t^{(i)}$, $z_t^{(i)}\sim\mathcal{N}(0,1)$.
3. **Output:** $\widehat\ell(\psi)=\sum_{t=1}^{T}\log\widehat p_t$ and $\widehat L(\psi)=\prod_t\widehat p_t$.

At step 2.4 the shock used in $f$ is not freshly drawn: it is $\epsilon=y_te^{-\tilde h_t^{(i)}/2}$, the one implied by the observed return and the particle. The only new randomness is $z_t^{(i)}$ (the volatility innovation $\eta_t$).

### 2.3 The likelihood estimate is unbiased

**Claim.** For multinomial (or systematic) resampling, $E[\widehat L(\psi)]=L(\psi)$.

Proof sketch. Let $\gamma_t(dh)=p(h_t=dh,\,y_{1:t-1})$ be the unnormalized predictive measure and $\widehat\gamma_t^N=\big(\prod_{s<t}\widehat p_s\big)\frac1N\sum_i\delta_{h_t^{(i)}}$ its particle approximation. We show $E[\widehat\gamma_t^N(\varphi)]=\gamma_t(\varphi)$ for every bounded $\varphi$, by induction on $t$.

Fix $\varphi$ and write $P\varphi(h_t)=E[\varphi(h_{t+1})\mid h_t,y_t]$. Conditional on the particles at date $t$, the resampled-and-propagated particles have conditional mean $\sum_jW_t^{(j)}P\varphi(h_t^{(j)})$ (this is where unbiased resampling is used). Hence

$$
E\left[\widehat\gamma_{t+1}^N(\varphi)\,\Big|\,\mathcal{F}_t\right]
=\Big(\prod_{s<t}\widehat p_s\Big)\Big(\frac1N\sum_iw_t^{(i)}\Big)\sum_jW_t^{(j)}P\varphi(h_t^{(j)})
=\widehat\gamma_t^N\big(w_t\,P\varphi\big).
$$

Taking expectations and using the induction hypothesis, $E[\widehat\gamma_{t+1}^N(\varphi)]=\gamma_t(p(y_t\mid\cdot)\,P\varphi)=\gamma_{t+1}(\varphi)$. Taking $\varphi\equiv1$ at date $T+1$ gives $E[\widehat L]=\gamma_{T+1}(1)=p(y_{1:T})=L$. $\square$

Two consequences matter for the rest of the project.

* The likelihood estimate is unbiased, but the log-likelihood estimate is not. By Jensen, $E[\log\widehat L]\le\log L$. If $\widehat L/L$ is approximately log-normal with $E[\widehat L/L]=1$ and $\mathrm{Var}[\log\widehat L]=\tau^2$, then $E[\log\widehat L]\approx\log L-\tau^2/2$. The bias is of the order of the noise variance.
* The noise $\tau^2$ grows with $T$ (roughly linearly) and falls like $1/N$, so the number of particles required for a given accuracy grows with the sample size.

### 2.4 Degeneracy, effective sample size and resampling schemes

Without resampling, the weights multiply from date to date, $W_t\propto W_{t-1}w_t$ and after a few dates one particle carries almost all the mass (weight degeneracy). The effective sample size

$$
\mathrm{ESS}_t=\frac{1}{\sum_i\big(W_t^{(i)}\big)^2}\in[1,N]
$$

equals $N$ for equal weights and $1$ when one particle has all the weight, it drops when $y_t$ is an outlier for most hypotheses. Resampling every date, as above, resets the weights to $1/N$ and gives (5) directly. Three schemes are used:

* **Multinomial:** $N$ independent draws from $\lbrace (h^{(i)},W^{(i)})\rbrace$. Unbiased, the noisiest.
* **Systematic:** one uniform $U\sim\mathcal{U}(0,1)$ and the $N$ equally spaced points $(k-1+U)/N$ compared with the cumulative weights. Unbiased, less noisy.
* **Continuous** (Malik and Pitt, 2011, used by the paper): sort the particles, $h_{(1)}\le\dots\le h_{(N)}$, with normalized weights $W_{(i)}$ and cumulative sums $C_i=\sum_{j\le i}W_{(j)}$. Define the knots $\kappa_i=C_i-W_{(i)}/2$ and set the new particles to the linear interpolation

  $$
  \tilde h^{(k)}=\mathrm{interp}\big(u_k;\ \kappa,\ h_{(\cdot)}\big),\qquad u_k=\frac{k-1+U_k}{N}.
  $$

  The new particles are no longer copies of old ones. This matters for maximization.

### 2.5 The initial distribution

The model does not specify $p(h_1)$. We use the Gaussian with the stationary mean and variance of $h_t$. Since $h_{t+1}-\mu=\phi(h_t-\mu)+u_t$ with $u_t=f(\epsilon_t)+\eta_t$ i.i.d., $h_t$ is an AR(1) and

$$
E[h]=\mu+\frac{E[f]}{1-\phi},\qquad \mathrm{Var}[h]=\frac{\mathrm{Var}[f]+\sigma_\eta^2}{1-\phi^2}.
$$

For a symmetric $\epsilon$ with $m_1=E|\epsilon|$ (so $E[\mathbb{1}(\epsilon<0)]=\frac12$, $\mathrm{Cov}(\mathbb{1}(\epsilon<0),\epsilon)=-m_1/2$, $\mathrm{Cov}(\mathbb{1}(\epsilon<0),|\epsilon|)=0$, $\mathrm{Var}|\epsilon|=1-m_1^2$):

$$
E[f]=\frac{\alpha}{2},\qquad
\mathrm{Var}[f]=\frac{\alpha^2}{4}+\gamma_1^2+\gamma_2^2(1-m_1^2)-\alpha\gamma_1m_1 .
$$

Therefore $\mu$ is not the mean of $h_t$ when $\alpha\ne0$: the threshold shifts the average level of log-volatility by $\frac{\alpha/2}{1-\phi}$ (with the paper's values, $0.035/0.02=1.75$). This reappears in section 4.3, because it is the reason why $\mu$ and $\alpha$ cannot be identified separately.

The true law of $h_1$ is not exactly Gaussian, but the effect of this approximation fades quickly with $t$.

---

## 3. Maximum likelihood with the particle filter

### 3.1 The estimator

$$
\widehat\psi=\arg\max_\psi\ \widehat\ell(\psi),\qquad \widehat\ell(\psi)=\sum_{t=1}^T\log\widehat p_t(\psi).
$$

To enforce $|\phi|<1$ and $\sigma_\eta^2>0$, and because the paper does the same following Harvey and Shephard, we optimize over the unconstrained vector

$$
\xi=\big(c,\ a,\ \alpha,\ \gamma_1,\ \gamma_2,\ s\big),\qquad c=\mu(1-\phi),\quad a=\mathrm{atanh}\,\phi,\quad s=\log\sigma_\eta^2 ,
$$

with the inverse map $\mu=c/(1-\phi)$, $\phi=\tanh a$, $\sigma_\eta^2=e^s$.

### 3.2 Why the objective is delicate: noise and discontinuity

The function $\xi\mapsto\widehat\ell(\psi(\xi))$ is random and a numerical optimizer treats every bump as a feature. Two separate problems appear.

1. Fresh random numbers at every evaluation add noise of standard deviation $\tau$ to every value. The remedy is common random numbers (CRN): fix all the random inputs of the filter (the initial normals, the $z_t^{(i)}$ and the uniforms of the resampling) once and reuse them at every $\psi$. The estimate $\widehat\ell(\psi)$ is then a deterministic function of $\psi$.
2. Even with CRN, multinomial and systematic resampling make $\widehat\ell$ discontinuous. Multinomial resampling picks particle $j$ when the uniform $u$ falls in the interval $(C_{j-1},C_j]$, so the selected index is a step function of the weights, hence of $\psi$. A small change of $\psi$ makes a different particle be copied, and $\widehat\ell$ jumps. Continuous resampling replaces the step by the linear interpolation of section 2.4, which varies continuously with $\psi$.

The paper's solution is exactly fixed seed + continuous resampling: the first removes the noise between evaluations and the second removes the jumps, so that $\widehat\ell(\psi)$ becomes a smooth function that a standard optimizer can handle. The price is that continuous resampling is slightly biased, which is harmless for optimization but not for PMMH (section 4.3).

### 3.3 An exact reference: the grid filter

Because the state $h_t$ is one-dimensional, the recursions (3)-(4) can be solved numerically with no Monte Carlo noise. Discretize $h$ on a grid $h_1<\dots<h_M$ with trapezoidal weights $a_k$ and let $\pi_t(k)$ be the predictive mass at $h_k$. Then

$$
\widehat p_t=\sum_{k}a_k\,p(y_t\mid h_k)\,\pi_t(k),\qquad
\pi_{t+1}(l)\propto\sum_{k}a_k\,g(h_l\mid h_k,y_t)\,p(y_t\mid h_k)\,\pi_t(k),
$$

at cost $O(TM^2)$. This is not an option for the paper's two-dimensional state and it gives a ground truth against which the particle filter can be judged: its unbiasedness (section 2.3), its noise, and the likelihood of any estimate.

### 3.4 Standard errors

At the optimum, the (numerical) Hessian $H=-\nabla^2_\xi\widehat\ell(\widehat\xi)$ estimates the observed information, and the asymptotic covariance of $\widehat\xi$ is $H^{-1}$. By the delta method,

$$
\widehat{\mathrm{Cov}}(\widehat\psi)=J\,H^{-1}J^{\top},\qquad J=\frac{\partial\psi}{\partial\xi}\Big|_{\widehat\xi}.
$$

$H$ must be positive definite at a maximum (a necessary condition). Caution: $H$ is a finite difference of a noisy function with step $\delta$, so noise of size $\tau$ in $\widehat\ell$ becomes noise of order $\tau/\delta^2$ in $H$. The interval $\widehat\psi\pm1.96\,\mathrm{se}$ relies on a quadratic approximation of the likelihood, which is poor when the likelihood is flat or skewed.

### 3.5 Known weaknesses

(i) Weak identification: it is a property of the model and the sample size, not of the algorithm. The exact grid likelihood is also flat in those directions.
(ii) Optimizer's curse: the maximum of a noisy function is biased upward, so the particle-filter value at $\widehat\psi$ is expected to exceed the exact value.
(iii) Sensitivity to the smoothness of the objective (section 3.2).
(iv) The Hessian standard errors are only a local quadratic summary.

---

## 4. PMMH: a Bayesian alternative

### 4.1 Posterior and priors

Instead of one value of $\psi$, we want the posterior

$$
p(\psi\mid y_{1:T})=\frac{L(\psi)\,\pi(\psi)}{p(y_{1:T})}\ \propto\ L(\psi)\,\pi(\psi),
$$

which says which values of the parameters remain plausible after seeing the returns. The priors are weakly informative:

| parameter | prior |
|---|---|
| $\mu$ | $\mathcal{N}(0,3^2)$ |
| $\phi$ | $\mathcal{U}(-1,1)$ |
| $\alpha,\gamma_1,\gamma_2$ | $\mathcal{N}(0,0.5^2)$ each |
| $\sigma_\eta^2$ | Inverse-Gamma$(2,\,0.1)$ |

The sampler moves in $\xi$ of section 3.1. The density of $\xi$ is $\pi(\psi(\xi))\,\lvert\det\partial\psi/\partial\xi\rvert$. Since $\mu=c/(1-\phi)$ depends on $(c,a)$, $\phi=\tanh a$ and $\sigma_\eta^2=e^s$, the Jacobian matrix is triangular and

$$
\left|\frac{\partial\psi}{\partial\xi}\right|=\frac{1}{1-\phi}\cdot(1-\phi^2)\cdot\sigma_\eta^2=(1+\phi)\,\sigma_\eta^2 .
$$

### 4.2 Metropolis-Hastings, and what is missing

Metropolis-Hastings proposes $\psi'\sim q(\cdot\mid\psi)$ and accepts with probability

$$
\alpha_{\mathrm{MH}}=\min\left\lbrace 1,\ \frac{L(\psi')\,\pi(\psi')\,q(\psi\mid\psi')}{L(\psi)\,\pi(\psi)\,q(\psi'\mid\psi)}\right\rbrace.
$$

It needs $L(\psi)$ at every proposal, and we do not have it. The idea of Andrieu, Doucet and Holenstein (2010) is to put the particle-filter estimate in its place, in a way that keeps the exact posterior as the limit.

### 4.3 The pseudo-marginal argument

Let $\mathbf{u}$ denote all the random numbers used by the filter, with density $p(\mathbf{u})$, and write $\widehat L(\psi,\mathbf{u})$ for the resulting estimate. Unbiasedness says $\int\widehat L(\psi,\mathbf{u})\,p(\mathbf{u})\,d\mathbf{u}=L(\psi)$. Define the extended target on $(\psi,\mathbf{u})$:

$$
\widetilde\pi(\psi,\mathbf{u})=\frac{\pi(\psi)\,\widehat L(\psi,\mathbf{u})\,p(\mathbf{u})}{p(y_{1:T})}.
$$

Its marginal in $\psi$ is

$$
\int\widetilde\pi(\psi,\mathbf{u})\,d\mathbf{u}=\frac{\pi(\psi)L(\psi)}{p(y_{1:T})}=p(\psi\mid y_{1:T}),
$$

the exact posterior, whatever $N$ is. Run ordinary Metropolis-Hastings on $(\psi,\mathbf{u})$ with proposal $q(\psi'\mid\psi)\,p(\mathbf{u}')$ (a new $\psi'$ and fresh random numbers). The $p(\mathbf{u})$ factors cancel and the acceptance probability is

$$
\alpha_{\mathrm{PM}}=\min\left\lbrace 1,\ \frac{\pi(\psi')\,\widehat L(\psi',\mathbf{u}')\,q(\psi\mid\psi')}{\pi(\psi)\,\widehat L(\psi,\mathbf{u})\,q(\psi'\mid\psi)}\right\rbrace.
$$

Two practical rules follow from the derivation.

* **The estimate $\widehat L(\psi,\mathbf{u})$ attached to the current state is part of the state: it is stored and reused, never recomputed.** Recomputing it would change the target.
* $\widehat L$ must be unbiased, so we use systematic resampling in PMMH (the smooth continuous resampling that helps the optimizer is slightly biased).

### 4.4 The algorithm

Start from $\xi^{(0)}$ and compute $\widehat\ell^{(0)}$ with a filter run. For $k=1,2,\dots$:

1. Propose $\xi'=\xi^{(k-1)}+Lz$, $z\sim\mathcal{N}(0,I)$, with $LL^\top=\Sigma$ (random walk, symmetric $\Rightarrow q$ cancels).
2. Run a filter at $\psi(\xi')$ with fresh random numbers and get $\widehat\ell'$.
3. With $\log r=\big[\widehat\ell'+\log\pi(\xi')\big]-\big[\widehat\ell^{(k-1)}+\log\pi(\xi^{(k-1)})\big]$, accept if $\log U<\log r$, $U\sim\mathcal{U}(0,1)$: then $(\xi^{(k)},\widehat\ell^{(k)})=(\xi',\widehat\ell')$. Otherwise keep $(\xi^{(k-1)},\widehat\ell^{(k-1)})$ (including the old estimate).

### 4.5 Tuning and diagnostics

**Number of particles.** If $\widehat\ell$ is too noisy, a lucky overestimate at the current state makes almost every later proposal be rejected and the chain sticks. If $N$ is large, each iteration is slow. The literature (Pitt et al., 2012, and Doucet et al., 2015) recommends choosing $N$ so that $\mathrm{sd}(\log\widehat L)$ is of order 1 to 2 around the posterior region. The noise depends on $\psi$, so it should be assessed at several points of the posterior region (for example the MLE and a preliminary posterior mean) rather than at a single one, and then balanced against the number of effective draws per unit of computing time.

**Proposal.** A random-walk proposal is efficient when $\Sigma\approx\frac{2.38^2}{d}\,\mathrm{Cov}(\xi\mid y)$ (Roberts, Gelman and Gilks, 1997, with $d=6$). The posterior covariance is unknown, so it is learned in two short pilot runs (the first with a small diagonal $\Sigma$, the second with the covariance learned from the first).

**Convergence.** We run several chains from dispersed starts. With $n$ draws in each of $M$ (half-)chains, $W$ the mean within-chain variance and $B$ the between-chain variance of the means,

$$
\widehat R=\sqrt{\frac{\frac{n-1}{n}W+\frac1nB}{W}}\qquad(\text{split-}\widehat R,\ \text{values}\lesssim1.05\text{ are good}),
\qquad
\mathrm{ESS}=\frac{Mn}{1+2\sum_{k\ge1}\widehat\rho_k},
$$

where $\widehat\rho_k$ is the autocorrelation at lag $k$ and the sum is truncated at the first negative pair (Geyer). The ESS is the number of independent draws the correlated chain is worth.

### 4.6 Correlations and identification

The posterior also shows which combinations of parameters the data cannot separate. Three mechanisms are expected from the structure of the model.

* **$\mu$ and $\alpha$: the volatility level.** Both move the average level $E[h]=\mu+\frac{\alpha/2}{1-\phi}$ (section 2.5). One unit of $\alpha$ is worth $\frac{1}{2(1-\phi)}$ units of $\mu$, a factor that is large when $\phi$ is close to one. The data inform the level $E[h]$ well, but the split between $\mu$ and $\alpha$ is informed only through the relation $\mu+\frac{\alpha}{2(1-\phi)}=\text{const}$, a ridge in the $(\mu,\alpha)$ plane. Since the slope depends on $\phi$, the ridge is expected to be curved, not a straight line.
* **$\alpha$ and $\gamma_1$: two substitutes for the same asymmetry.** After a negative return, volatility rises because of $\alpha$ (a jump) and because of $\gamma_1<0$ (linear leverage). The sample mostly sees the net asymmetry (compare Figure 1: $\rho_{21}(1)$ depends on both), so a larger $\alpha$ is offset by a less negative $\gamma_1$, which gives a positive correlation. Through $\alpha$, $\gamma_1$ also inherits a link with $\mu$.
* **$\phi$ and $\sigma_\eta^2$: persistence against noise.** More persistent log-volatility with smaller shocks, or less persistent with larger shocks, produce similar return series, a classical difficulty of SV models.

**A correlation coefficient is only a linear summary.** It does not show whether a relation is straight, curved (as the $1/(1-\phi)$ factor above suggests) or multimodal. Scatterplots of the joint posterior with conditional means are the appropriate tool. Also, a ridge that appears in the posterior but not in a two-dimensional slice of the likelihood with the other parameters held fixed is a sign that the dependence involves several parameters at once.

**Reparametrization.** Estimating $c=\mu(1-\phi)$, as the paper does (following Harvey and Shephard), is designed to decouple $\mu$ from $\phi$. It does not remove the dependence on $\alpha$, because

$$
E[h]=\frac{c+\alpha/2}{1-\phi},
$$

so the data fix the combination $c+\alpha/2$, and $c$ and $\alpha$ are expected to be negatively correlated. A parametrization that includes the mean level $m=E[h]=\mu+\frac{\alpha/2}{1-\phi}$ directly, $(m,\phi,\alpha,\gamma_1,\gamma_2,\log\sigma_\eta^2)$, separates the level of volatility from the shape of the response. What remains ($\alpha$ with $\gamma_1$) is not a matter of coordinates but of the information in the data. It can only be reduced with more observations, an informative prior or a restriction (the nested models of the paper, such as $\alpha=0$).

**Consequences.** (i) Marginal intervals of $\mu$, $\alpha$ and $\gamma_1$ are wide even if the model is correctly specified, and only their combinations (the level and the net asymmetry) are reliably estimated. (ii) The random-walk proposal should use the full covariance, not a diagonal one. (iii) Hessian standard errors are marginal summaries of a surface that can be curved and correlated.

### 4.7 What to expect

| Property | Expectation |
|---|---|
| Exactness | The chain targets the exact posterior for any $N$, provided $\widehat L$ is unbiased |
| Number of particles | $\mathrm{sd}(\log\widehat L)$ of order 1 to 2 around the posterior region, and too few particles make the chain stick |
| Acceptance | About 15-25% with a well-tuned random walk |
| Mixing | Strongly autocorrelated chains, so the ESS is much smaller than the number of iterations |
| Uncertainty | Posterior intervals wider than Hessian-based ones where the likelihood is skewed or curved |
| Prior influence | Small where the data are informative and visible for weakly identified parameters |
| Cost | Thousands of filter runs, much more than one maximum-likelihood fit |

---

## 5. Comparison with the paper's method

| | ABC filter-ML (paper) | Bootstrap PF-ML (this work) | PMMH (this work) |
|---|---|---|---|
| State | $(h_{t+1},h_t)$, dimension 2 | $h_t$, dimension 1 | $h_t$ |
| Observation density | not available, replaced by a kernel on simulated $\tilde y$ | closed form $p_\epsilon(y_te^{-h_t/2})e^{-h_t/2}$ | closed form |
| Extra tuning | kernel, bandwidth $h_t^*$ | none | proposal covariance, $N$, priors |
| Bias of the likelihood | small bias from the bandwidth, on top of the Monte Carlo noise | none (unbiased $\widehat L$, and $\log\widehat L$ down-biased by $\approx\tau^2/2$) | none (exact posterior) |
| Requirement | only needs to simulate the model | needs to evaluate $p_\epsilon$ and recover $\epsilon_t$ from $(y_t,h_t)$ | same as bootstrap PF |
| Exact reference | no | yes (grid filter, 1-D state) | yes |
| Output | point estimate + s.e. (Hessian) | point estimate + s.e. (Hessian) | full posterior (correlations, curvature) |
| Typical cost | one optimization | one optimization | thousands of filter runs |
| Smoothness trick | fixed seed + continuous resampling | fixed seed + continuous resampling | fresh numbers, systematic resampling |

The ABC filter is more general (it works whenever the model can be simulated), while the bootstrap filter is simpler and exact, but only because here $\epsilon_t$ can be recovered from $(y_t,h_t)$.
