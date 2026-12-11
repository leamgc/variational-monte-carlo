# Theory
## Background
 
In quantum mechanics, systems are described by a wavefunction $\Psi(\mathbf{R},t)$, which is in general complex. The square of the amplitude of this wavefunction, $|\Psi|^2 = \Psi \Psi^*$, gives the probability density of finding the system at position $\mathbf{R}$.
 
The evolution of a quantum system is governed by the time-dependent Schrödinger equation:
 
```math
i\hbar \frac{\partial \Psi(\mathbf{R},t)}{\partial t} = \hat{H} \Psi(\mathbf{R},t)
```
 
where
 
```math
\hat{H} = -\frac{\hbar^2}{2m}\nabla^2 + V(\mathbf{R},t) \quad (1)
```
 
is the Hamiltonian - an operator which corresponds to the total energy of the system. The first term corresponds to the kinetic energy operator and $V(\mathbf{R},t)$ is the potential energy of the system.
 
For a special but common case of systems where the Hamiltonian is fixed with time (i.e. $V(\mathbf{R},t) = V(\mathbf{R})$), the solutions are of the form $\Psi(\mathbf{R}, t) = \psi(\mathbf{R})e^{-iEt/\hbar}$, where $\psi(\mathbf{R})$ satisfies the time-independent Schrödinger equation (TISE):
 
```math
\hat{H}\psi(\mathbf{R}) = E \psi(\mathbf{R}) \quad (2)
```
 
where $E$ is the exact energy eigenvalue associated with $\psi(\mathbf{R})$. While $\Psi(\mathbf{R}, t)$ depends on time, the probability density $|\Psi(\mathbf{R}, t)|^2 = \psi(\mathbf{R})^2$ is time-independent. Additionally, since the time-varying complex phase $e^{-iEt/\hbar}$ is not measurable, for time-independent states $\psi$ can always be chosen as real.
 
## Variational Method
 
The exact form of $\psi$ for a quantum system is found by solving the Schrödinger equation. However, it is in general not possible to obtain analytical solutions, with the exception of a select few systems such as the quantum harmonic oscillator. Various numerical methods are therefore necessary to study more complex quantum systems. One such method is Variational Monte Carlo, which allows one to find the ground state energy and wavefunction of a quantum system and hinges on the variational principle of quantum mechanics.
 
The variational principle states that for any trial wavefunction $\psi_{trial}$, the corresponding expectation value of the energy $E_{trial}$ will always satisfy $E_{trial} \ge E_{0}$, where $E_{0}$ is the true ground state energy of the system, with equality if and only if $\psi_{trial} = \psi_{0}$ (up to a multiplicative constant). This turns the problem of finding the ground state into a variational problem over $E_{trial}$. An appropriate form for the trial ground state wavefunction $\psi_{trial}$ is guessed, motivated by the system's physical properties, and associated parameters $\boldsymbol{\alpha}$ are varied to minimise the expectation value of the energy, $E_{trial}$. The minimum value for the energy obtained and the associated wavefunction - $E_{min}$, $\psi_{min}$ - are then the best approximation to the true ground state achievable within the chosen form of the trial wavefunction.
 
There is a range of commonly used minimisation algorithms for VMC, the choice between which depends mostly on the dimensionality and complexity of the trial wavefunction. In this case for the quantum harmonic oscillator, a simple linear gradient descent algorithm is used because the system's low parameter count and smooth energy landscape do not require complex/second-order optimisation techniques.
 
## Monte Carlo Integration
 
Central to the application of the VMC method is the determination of $E_{trial}$, the expectation value of the energy associated with each trial wavefunction $\psi_{trial}$. This is calculated via:
 
```math
E_{trial} = \frac{\langle \psi_{trial} | \hat{H} | \psi_{trial} \rangle}{\langle \psi_{trial} | \psi_{trial} \rangle} = \frac{\int d\mathbf{R}\, \psi_{trial}(\mathbf{R})^2 E_{loc}(\mathbf{R})}{\int d\mathbf{R}\, \psi_{trial}(\mathbf{R})^2} = \int d\mathbf{R}\, \rho_{trial}(\mathbf{R}) E_{loc}(\mathbf{R}) \quad (3)
```
 
where
 
```math
\rho_{trial}(\mathbf{R}) = \frac{\psi_{trial}(\mathbf{R})^2}{\int d\mathbf{R}\, \psi_{trial}(\mathbf{R})^2}
```
 
is the probability density function associated with the trial wavefunction $\psi_{trial}$, and $E_{loc}(\mathbf{R})$ is the local energy of the trial wavefunction at a particular point, calculated via the TISE:
 
```math
E_{loc}(\mathbf{R}) = \frac{\hat{H}\psi_{trial}(\mathbf{R})}{\psi_{trial}(\mathbf{R})} \quad (4)
```
 
Evaluating equation (3) is usually performed using Monte Carlo integration, especially in the common case of systems where the normalising integral of $\psi_{trial}^2$ is computationally intensive or intractable, and hence the pdf $\rho_{trial}$ associated with the trial wavefunction is only known up to some normalising constant. Metropolis sampling is then used as a means to sample from such a distribution, and an array of $N$ samples $\mathbf{x} = (x_{1}, x_{2}, \dots, x_{i}, \dots, x_{N})$ is drawn from $\rho_{trial}$. Because the samples are already drawn according to $\rho_{trial}$, the probability weighting is implicit in the density of the sample points themselves, and so an estimate for $E_{trial}$ can be found simply as the unweighted mean of $E_{loc}$ evaluated at each sample $x_i$:
 
```math
E_{trial} \approx \frac{1}{N}\sum_{i=1}^{N} E_{loc}(x_i)
```
 
## Metropolis Sampling
 
Metropolis sampling is a Markov Chain Monte Carlo method that generates random samples from a target distribution without requiring direct sampling or explicit normalisation of that distribution. It is commonly used in VMC methods, where the trial wavefunction (and hence its associated probability density $\rho_{trial}$) can be arbitrarily complex, and where, as mentioned above, the normalising integral is typically computationally intractable.
 
Metropolis sampling builds up a chain of samples using an iterative process. At each step, a candidate point $x_{cand}$ is proposed by drawing a random point from a Gaussian centred on the previous point $x_i$, with some arbitrary width $\sigma_{proposal}$:
 
```math
x_{cand} \sim \mathcal{N}(\mu = x_i,\ \sigma = \sigma_{proposal})
```
 
The ratio of probability density under $\rho_{trial}$ at $x_{cand}$ and $x_i$ is calculated, and the probability of accepting the move to $x_{cand}$ is $p_{accept}$:
 
```math
p_{accept} = \min\left(1,\ \frac{\rho_{trial}(x_{cand})}{\rho_{trial}(x_i)}\right)
```
 
That is, moves to higher density regions are always accepted and moves to lower density regions are accepted with probability proportional to how much less probable they are than the current position $x_i$. If the move to $x_{cand}$ is rejected, new candidate points are generated until a move is successful. Since only the ratio $\rho_{trial}(x_{cand})/\rho_{trial}(x_i)$ ever enters the acceptance decision, any overall normalising constant in $\rho_{trial}$ cancels, meaning the chain can be constructed without ever needing $\rho_{trial}$ explicitly normalised, and therefore more generally allows for the sampling of probability distributions which are known only up to a multiplicative constant. After discarding an initial burn-in period, where the chain is still influenced by its arbitrary starting point, the resulting sequence of points is distributed according to $\rho_{trial}$. Here the choice of $\sigma_{proposal}$ is arbitrary and only affects the acceptance rate of proposed candidate points. For best efficiency of the Metropolis algorithm, we aim for an acceptance rate in the range 20–50%.
 
# Quantum Harmonic Oscillator
 
## Theory
 
As one of the few quantum systems which is analytically solvable, the quantum harmonic oscillator is commonly used to validate the VMC method, since its result can be verified against the exact solution. Additionally, both its coordinate space and the parameter space of the trial wavefunction are one-dimensional. This simplicity makes it a natural starting point to develop the VMC procedure without the unnecessary computational complexity introduced by higher dimensionality.
 
The harmonic oscillator describes the position $x$ of a particle existing within a potential $V(x) = \frac{1}{2}m \omega^2 x^2$. Before examining the quantum counterpart it is helpful to consider the classical solution. Classically, the lowest energy state or 'ground state' analogue of this system is the solution where the particle remains at rest at the potential minimum with zero energy:
 
```math
x_0(t) = 0, \quad E_0^{classical} = 0
```
 
However, in the quantum case, the uncertainty principle prevents the particle from having both a precisely defined position $(x=0)$ and momentum $(p=0)$. Instead, the quantum ground state of the system must have a non-zero energy, which prevents the particle from being perfectly localised at the bottom of the potential well. The analytic solution to the problem via solving the Schrödinger equation yields:
 
```math
\psi_0 (x) = \left(\frac{m\omega}{\pi \hbar}\right)^{1/4} e^{-\frac{m\omega}{2 \hbar} x^2}, \quad E_0 = \frac{1}{2}\hbar \omega
```
 
In this project I implement the VMC method to obtain these results numerically, developing the framework that extends to more complex quantum systems where analytic solutions are not available.
 
## Implementation
 
The chosen form for the trial wavefunction is motivated by four physical requirements of the system: $\psi_{trial}$ must be normalisable (i.e. $\int_{-\infty}^{+\infty} |\psi_{trial}|^2 dx$ is finite), $\psi_{trial}$ must be even since the potential $V(x) = \frac{1}{2}m \omega^2 x^2$ is even ($V(-x) = V(x)$), $\psi_{trial}$ must be peaked at the potential minimum $x=0$ (highest likelihood of observing the particle at the point of lowest potential), and $\psi_{trial}$ must be nodeless (no points where $\psi_{trial} = 0$). Motivated by these requirements, for the quantum harmonic oscillator the form
 
```math
\psi_{trial}(x; \alpha) = e^{-\alpha x^2}
```
 
is chosen. While in this case the guessed trial form is equal to the true analytic solution, this equivalence is not typical - for most systems, no choice of trial wavefunction form will match the true wavefunction exactly. The VMC method still converges to the best approximation of the ground state achievable within the chosen functional form, with an unknown systematic error.
 
Substituting the potential $V(x) = \frac{1}{2}m \omega^2 x^2$ into equation (1), we obtain the Hamiltonian for the quantum harmonic oscillator:
 
```math
\hat{H} = -\frac{\hbar^2}{2m}\frac{d^2}{dx^2} + \frac{1}{2}m \omega^2 x^2
```
 
Applying this Hamiltonian to equation (4) with trial wavefunctions of the form $e^{-\alpha x^2}$, we obtain an expression for the local energy:
 
```math
E_{loc}(x) = \frac{\hat{H}\psi_{trial}(x)}{\psi_{trial}(x)} = \frac{-\frac{\hbar^2}{2m} \frac{d^2}{dx^2}e^{-\alpha x^2} + \frac{1}{2}m \omega^2 x^2 e^{-\alpha x^2}}{e^{-\alpha x^2}} = \frac{\hbar^2 \alpha}{m} + \left(\frac{1}{2}m\omega^2 - \frac{2 \hbar^2 \alpha^2}{m}\right)x^2
```
 
The probability density $\rho_{trial}$ can be found:
 
```math
\rho_{trial} = \frac{\psi_{trial}^2}{\int_{-\infty}^{+\infty}\psi_{trial}^2\, dx} = \frac{e^{-2 \alpha x^2}}{\int_{-\infty}^{+\infty} e^{-2 \alpha x^2}\, dx}
```
 
In this case the normalising factor is analytically solvable, and $\rho_{trial}$ is a Gaussian, so it could be sampled from directly using established algorithms such as the Box-Muller transform, via `numpy.random.normal`. However, for the purpose of demonstrating the VMC method, we set the normalising factor as an unknown constant $K$ and use the Metropolis algorithm to sample from
 
```math
\rho_{trial} = \frac{e^{-2 \alpha x^2}}{K}
```
 
The samples produced by the Metropolis sampler, $\mathbf{x} = (x_{1}, x_{2}, \dots, x_{N})$, are used to form a Monte Carlo estimate of the variational energy $E_{trial}$ at a given $\alpha$:
 
```math
E_{trial} \approx \frac{1}{N}\sum_{i=1}^{N} E_{loc}(x_i) = \frac{1}{N}\sum_{i=1}^{N}\left[\frac{\hbar^2 \alpha}{m} + \left(\frac{1}{2}m\omega^2 - \frac{2 \hbar^2 \alpha^2}{m}\right)x_i^2\right]
```
 
This is evaluated across a range of $\alpha$, and a minimisation algorithm is used to locate the minimum of $E_{trial}(\alpha)$. The position of this minimum, $\alpha_{min}$, and the corresponding energy give the final estimates of the ground state energy and wavefunction:
 
```math
E_0 = E_{trial}(\alpha_{min}), \quad \psi_0 = \psi_{trial}(x;\alpha_{min}) = e^{-\alpha_{min}x^2}
```
 
## Results
 
### 1. Metropolis Sampler
 
The Metropolis sampler produces points distributed according to the target distribution
 
```math
\rho_{trial} = \frac{e^{-2 \alpha x^2}}{K}
```
 
Figure (1) shows a histogram of the sampled points at $\alpha = 0.5$ against the analytic form of $\rho_{trial}(x)$, confirming that the sampler reproduces $\rho_{trial}$.
 
<p align="center">
  <img src="Plots/sampler_validation.png" width="70%"><br>
  <em>Figure 1: Metropolis samples against the analytic density with N = 200,000 samples at α = 0.5.</em>
</p>
 
The sampler must function across the range of $\alpha$ encountered during optimisation and from an arbitrary starting point $x_0$. A key diagnostic for sampler performance is the acceptance rate, which should be in the range 20–50% for optimal efficiency. The acceptance rate is determined by the relationship between the width of the target distribution, in this case $\sigma_{target} = \frac{1}{2\sqrt{\alpha}}$, and the width of the proposal distribution, $\sigma_{proposal}$. To keep the acceptance rate constant and within this desirable range across the parameter space of $\alpha$, a scaling of
 
```math
\sigma_{proposal} = \frac{1.629}{\sqrt{\alpha}}
```
 
was used, with the factor 1.629 chosen as it was found to keep the sampler at an ideal acceptance rate of ~35% across the range of $\alpha$ explored by the minimiser, as shown in Figure (2).
 
<p align="center">
  <img src="Plots/acceptance_rate.png" width="70%"><br>
  <em>Figure 2: Acceptance rate of the Metropolis sampler with proposal width ∝ 1/√α.</em>
</p>
 
Since the minimiser was found in practice to remain within roughly $0 \lt \alpha \lt 6$, the acceptance rate was tested only across this range rather than for arbitrarily large $\alpha$; however, the $1/\sqrt{\alpha}$ scaling and constancy of the acceptance rate are expected to hold more generally.
 
<p align="center">
  <img src="Plots/burn_in.png" width="70%"><br>
  <em>Figure 3: Metropolis chain trajectories at α = 0.5 initialised at x₀ = ±2 and ±6. All four converge to the same region within ~100 steps, comfortably inside the 1000 samples discarded as burn-in (shaded).</em>
</p>
 
A burn-in phase of `burn_in = 1000` samples is used to discard the initial portion of the chain, during which the sampled points are still influenced by the arbitrary choice of $x_0$ and do not yet represent $\rho_{trial}$. Since the chain is inexpensive to extend, this cut is chosen generously; Figure (3) shows chains from starting points $x_0 = \pm 2, \pm 6$ converging to the same region within $\lesssim 100$ steps, comfortably inside the discarded window.
 
### 2. Uncertainty Estimation & Autocorrelation
 
Since each $E_{trial}$ value is the result of a Monte Carlo integration, it carries an inherent statistical uncertainty. The central limit theorem gives the uncertainty on the mean of $N$ samples as
 
```math
\sigma[E_{trial}] = \frac{\mathrm{std}(E_{loc})}{\sqrt{N}}
```
 
however this expression assumes the samples are statistically independent. Successive Metropolis samples are not; each candidate point is proposed as a displacement from the previous one, so nearby samples in the chain are correlated and the effective number of independent samples is smaller than $N$. The expression above therefore underestimates the true uncertainty. To correct for this we must consider the autocorrelation time $\tau$ of the samples, which is the number of steps the chain must make before a sample becomes effectively independent of an earlier one. The effective number of independent samples is then $N/2\tau$, and the true uncertainty is scaled by an autocorrelation factor of $\sqrt{2\tau}$; that is:
 
```math
\sigma[E_{trial}]_{true} = \frac{\mathrm{std}(E_{loc})}{\sqrt{N/2\tau}} = \sigma[E_{trial}]_{naive} \cdot \sqrt{2\tau}
```
 
This autocorrelation factor can be determined by a process called blocking, where the Metropolis chain is split into consecutive blocks of length $L$. When $L \gg \tau$, the block means act as $N/L$ independent samples, and the standard expression can be applied to them:
 
```math
\sigma[E_{trial}]_{true} = \frac{\mathrm{std}\left(\bar{E}_{loc}^{(1)},\ \dots,\ \bar{E}_{loc}^{(N/L)}\right)}{\sqrt{N/L}}
```
 
The appropriate block length is found by evaluating this quantity across a range of $L$. For small $L$ the block means remain correlated and the uncertainty is underestimated; as $L$ increases the estimate rises and then plateaus, indicating that $L$ has exceeded $\tau$. Beyond the plateau the number of blocks becomes too small for $\mathrm{std}$ to be estimated reliably and the curve becomes noise-dominated. The plateau value is taken as the corrected uncertainty $\sigma_{plateau}$, and the autocorrelation factor `AUTOCORR_FACTOR` follows as the ratio of the corrected uncertainty to the naive estimate at $L = 1$ ($\sigma_{naive}$).
 
<p align="center">
  <img src="Plots/blocking_analysis.png" width="70%"><br>
  <em>Figure 4: Blocking analysis at α = 6, showing the blocked uncertainty on E_trial against log₂(block length). The plateau region (16 &lt; L &lt; 64, shaded) gives the autocorrelation-corrected uncertainty (σ_plateau = 0.0030).</em>
</p>
 
Figure (4) shows a demonstrative blocking analysis carried out on a set of Metropolis samples at $\alpha = 6$. The corrected uncertainty $\sigma_{plateau}$ was taken as the mean of the plateau region ($16 \lt L \lt 64$), and the autocorrelation factor follows as $\sigma_{plateau}/\sigma_{naive}$.
 
Although this plot is shown for a single value of $\alpha$, the autocorrelation time is expected to be approximately independent of $\alpha$: the proposal width is scaled as $\sigma_{proposal} \propto 1/\sqrt{\alpha}$ to hold the ratio of proposal width to distribution width fixed, keeping both the acceptance rate, as previously discussed, and the autocorrelation time of the samples constant. A single correction factor was therefore determined by averaging the result of the blocking analysis over 100 sets of Metropolis samples spanning the relevant range of $\alpha$, and applied to $\sigma_{naive}$ throughout the minimisation, rather than repeating the blocking analysis at every step of the trajectory. This gave `AUTOCORR_FACTOR = 2.1`, corresponding to an autocorrelation time of $\tau \approx 2.2$ steps under the convention $N_{\text{eff}} = N/2\tau$.
 
### 3. Variational Energy across Parameter Space
 
With a validated sampler and a reliable uncertainty estimate, the variational energy can be evaluated across the parameter space. Figure 5 shows $E_{trial}$ computed at a range of $\alpha$, with autocorrelation-corrected error bars, with the analytic form of $E_{trial}(\alpha)$ overlaid. For the Gaussian trial wavefunction the expectation value in equation (3) can also be evaluated analytically, giving $E_{trial}(\alpha) = \frac{\hbar^2\alpha}{2m} + \frac{m\omega^2}{8\alpha}$. Natural units were used throughout, with $\hbar = m = \omega = 1$, giving $E_{trial}(\alpha) = \frac{\alpha}{2} + \frac{1}{8\alpha}$. This provides an exact reference curve against which the Monte Carlo estimates can be checked at every point in parameter space, rather than only at the minimum.
 
<p align="center">
  <img src="Plots/energy_vs_alpha.png" width="70%"><br>
  <em>Figure 5: Variational energy E_trial against α, with autocorrelation-corrected error bars. The analytic curve E_trial(α) = α/2 + 1/(8α) is overlaid, along with the theoretical minimum at α₀ = 0.5, E₀ = 0.5. The Monte Carlo estimates are consistent with the analytic result across the full range of α sampled.</em>
</p>
 
Another useful way to find the minimum in VMC problems is via the zero-variance property. At the ground state (or any other eigenstate of the system), the local energy of the trial wavefunction collapses to a single value for all $x$, and hence the standard deviation of $E_{loc}$ across the sampled points, $\mathrm{std}(E_{loc})$, collapses to zero. This is often used in other quantum methods to find the higher energy levels of the system, as the zero-variance property applies to all energy eigenstates of the system and not just the ground state. By plotting $\mathrm{std}(E_{loc})$ against $\alpha$ we can again verify that the VMC method is consistent with theoretical expectation via the zero-variance property (Figure 6).
 
<p align="center">
  <img src="Plots/zero_variance.png" width="70%"><br>
  <em>Figure 6: Standard deviation of the local energy across samples against α, with the analytic prediction overlaid. The spread collapses to zero at α₀ = 0.5, as expected from the zero-variance property.</em>
</p>
 
### 4. Optimisation and Convergence
 
<p align="center">
  <img src="Plots/optimisation_trajectory.png" width="70%"><br>
  <em>Figure 7: Variational energy E_trial and trial wavefunction parameter α against iteration of the optimisation trajectory, for different starting values α₁. The parameter α was updated via linear gradient descent, with the gradient dE_trial/dα calculated via a stochastic estimate of the analytic gradient (Eq. 7).</em>
</p>
 
The minimum $\min(E_{trial})$ was approached via linear gradient descent, using an update rule for $\alpha$:
 
```math
\alpha_{i+1} = \alpha_{i} - k\left.\frac{dE_{trial}}{d\alpha}\right\rvert_{\alpha_i} \quad (5)
```
 
where $k=0.1$ is the gradient descent coefficient, tuned to maximise the efficiency of the minimisation. The gradient at each $\alpha_i$ was calculated via the analytic gradient formula:
 
```math
\frac{dE_{trial}}{d\alpha} = 2 \left\langle (E_{loc} - \langle E_{loc} \rangle) \frac{\partial \ln \psi_{trial}}{\partial \alpha} \right\rangle \quad (6)
```
 
For $\psi_{trial} = e^{-\alpha x^2}$ we have $\partial \ln \psi_{trial}/\partial \alpha = -x^2$. The gradient was therefore calculated via a stochastic estimate of Eq. (6):
 
```math
\frac{dE_{trial}}{d\alpha} \approx -\frac{2}{N} \sum_{j=1}^N \left(E_{loc}(x_j) - E_{trial}\right)x_j^2 \quad (7)
```
 
where $E_{trial}$ is the Monte Carlo estimate of the variational energy at $\alpha_i$. This was chosen instead of a finite-differences approach, i.e. computing $(E_{trial}(\alpha + \Delta \alpha) - E_{trial}(\alpha))/\Delta \alpha$, for two reasons. Firstly, near the minimum the signal-to-noise ratio of the computed gradient degrades, since the true difference between $E_{trial}(\alpha + \Delta \alpha)$ and $E_{trial}(\alpha)$ shrinks but their uncertainties do not shrink in proportion, and dividing by $\Delta\alpha$ amplifies the resulting noise. Secondly, it increases the computational cost, as for $M$ iterations of the optimisation trajectory, $2M$ Monte Carlo integrations must be carried out. This scales even worse for quantum systems with more than one variational parameter, as a separate integration is required for each parameter.
 
The number of samples $N$ used for the stochastic estimates of $E_{trial}$ and its gradient at each iteration was set to $N = 20,000$, $N = 50,000$ or $N = 300,000$, determined by thresholds on the spread of $E_{trial}$ over the last 5 iterations. This was done to avoid unnecessary computational cost far from the minimum, while reducing the statistical error in estimates near it.
 
The convergence condition of the optimisation trajectory was set to when the absolute values of the gradients over the last 15 iterations were all below a threshold of $|dE_{trial}/d\alpha| \lt 10^{-5}$. The initial approach taken was to compare the spread in $E_{trial}$ over the last 20 iterations to the mean of their errors, in order to quantify when the motion of $E_{trial}$ was negligible compared to its uncertainty. However, this criterion proved too loose, and was falsely satisfied by sets of iterations where the mean $\alpha_{i}$ was as much as 15% away from the true minimum. This is because around the minimum,
 
```math
E_{trial} \approx E_0 + \frac{1}{2}E''_0(\alpha - \alpha_0)^2
```
 
where $`E''_0`$ is the second derivative of $E_{trial}$ evaluated at the minimum. Since this is quadratic in $\alpha - \alpha_0$, significant deviations in $\alpha$ are suppressed into negligible changes in $E_{trial}$. A convergence condition based on $dE_{trial}/d\alpha$, which is linear in $\alpha - \alpha_0$, was therefore more suitable, as it does not suffer from this degeneracy.
 
The linear gradient descent update rule means that $\alpha_{i}$ approaches $\alpha_0$ in a geometric progression:
 
```math
(\alpha_{i+1}-\alpha_0) = (1-kE''_0)(\alpha_i - \alpha_0)
```
 
so each step reduces the offset by a constant factor $`(1-kE''_0)`$. After a finite number of steps $n$, the remaining offset can be calculated via:
 
```math
\delta\alpha_{offset} = \frac{1}{E''_0}\left.\frac{dE_{trial}}{d\alpha}\right\rvert_{\alpha_n}
```
 
where $`E''_0`$ is obtained from the gradient of a linear fit of $dE_{trial}/d\alpha$ against $\alpha$ near the minimum, since $`dE_{trial}/d\alpha \approx E''_0 (\alpha - \alpha_0)`$.
 
To calculate the final result for $\alpha_0$, the final value of the converged sequence, $\alpha_n$, was taken and the remaining offset subtracted:
 
```math
\alpha_0 = \alpha_n - \delta\alpha_{offset}
```
 
The statistical uncertainty on $\alpha_0$ is obtained by propagating the mean uncertainty of the last 10 gradient estimates through $\delta\alpha_{offset}$, giving $`\sigma_{\alpha_0} = \sigma_g / E''_0`$. The uncertainty on $`E''_0`$ from the linear fit was not propagated.
 
The corresponding ground state energy was calculated from one final, high-statistics Monte Carlo integration with $N = 5,000,000$ samples at the obtained $\alpha_0$: $E_0 = E_{trial}(\alpha_0)$.
 
### 5. Final Results
 
The final results obtained were $\alpha_0 = 0.5 - 2.35\times 10^{-9} \pm 5.40 \times 10^{-9}$ and $E_0 = 0.5 + 1.51\times 10^{-12} \pm 3.12 \times10^{-12}$, with uncertainties quoted at the $1\sigma$ level. The obtained values lie within $0.43\sigma$ and $0.48\sigma$ of the analytic value of $0.5$ respectively.
 
The uncertainty on $E_0$ is three orders of magnitude smaller than that on $\alpha_0$. This is a consequence of the zero-variance property shown in Figure 6: at $\alpha_0$ the local energy is almost constant across all samples, so $\mathrm{std}(E_{loc})$, and hence the statistical uncertainty on $E_0$, collapses towards zero.
 
### 6. Limitations and Extensions
 
This project was used as a proof of concept of the Variational Monte Carlo method, establishing the method on a simple system with a known analytic solution. The calculated values agree with the analytic values to within $\sim 10^{-9}$ in $\alpha_0$ and $\sim 10^{-12}$ in $E_0$, and are consistent with the true values within their uncertainties. However, the absence of a remaining systematic error is a special case, arising because the chosen trial form contains the exact ground state. This would not generally be the case for a more complex quantum system, where the form of the trial wavefunction ansatz does not match the true wavefunction. In this case, the VMC method still provides an upper bound on the ground state energy, but cannot reach the true value unless the trial form can represent the exact ground state.
 
Additionally, the problem here is simplified by the fact that $E_{trial}(\alpha)$ has only a single minimum. This is not always the case, and in a more complex problem the minimiser could converge to a local rather than global minimum, giving a poorer estimate of $E_0$. The autocorrelation correction was also applied as a single fixed factor, assumed independent of $\alpha$, rather than recomputed at each step of the optimisation.
 
Extensions of this project include scaling to more complex quantum systems with multiple coordinates and more complex wavefunction ansätze with a higher-dimensional parameter space, such as the helium atom. Another extension is to replace the fixed functional form with a neural network, using its weights as the variational parameters. This removes the systematic error introduced by restricting the search to a fixed functional form.
 
## References
 
1. J. Toulouse, R. Assaraf and C. J. Umrigar, "Introduction to the Variational and Diffusion Monte Carlo Methods," *Advances in Quantum Chemistry* **73**, 285–314 (2016). [arXiv:1508.02989](https://arxiv.org/abs/1508.02989)
 
2. R. Peng and G. K.-L. Chan, "First- and quasi-second-order optimization algorithms in variational Monte Carlo," *Physical Review Research* **7**, 043351 (2025). [doi:10.1103/r7c3-zq4b](https://doi.org/10.1103/r7c3-zq4b)
 
3. TU Delft Computational Physics, "Variational Quantum Monte Carlo," course project notes. [compphys.quantumtinkerer.tudelft.nl/proj2-intro-vqmc](https://compphys.quantumtinkerer.tudelft.nl/proj2-intro-vqmc/)
 
4. ritvikmath, "Metropolis - Hastings : Data Science Concepts," YouTube video. [youtube.com/watch?v=yCv2N7wGDCw](https://www.youtube.com/watch?v=yCv2N7wGDCw)