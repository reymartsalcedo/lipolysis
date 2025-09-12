# Lipolysis

The repository contains the supplementary materials for the dissertation "Lipolysis on Lipid Droplets: Mathematical Modelling, Analysis, and Numerical Simulations" and the paper "Lipolysis on lipid droplets: Mathematical Modelling and Numerical Discretisations".

**Reaction-Diffusion-Interface Model**\
The reaction-diffusion-interface model reads:
```math
\begin{equation*}
	\begin{split}
		\begin{cases}
			\partial_{t} q_{3i} - d_{3} \Delta q_{3i}  = 0, & x \in \Omega_{1}, \\
			d_{3} \partial_{\eta} q_{3i} = \mu[q_{3} - q_{3i}], & x \in \Gamma, \\
			\partial_{t} q_{3} - d_{3} \Delta q_{3} = - \dfrac{v_{3}a(x) q_{3}}{k_{3} + q_{3}} + \sigma a(x)q_{2}^{2}, & x \in \Omega_{2}, \\
			d_{3} \partial_{\eta} q_{3} = \mu[q_{3} - q_{3i}], & x \in \Gamma, \\
			d_{3} \partial_{\eta} q_{3} = 0, & x \in \partial\Omega, \\
			\partial_{t} q_{2} - d_{2} \Delta q_{2} = +\dfrac{v_{3}a(x) q_{3}}{k_{3} + q_{3}} - \dfrac{v_{2} h q_{2}}{k_{2} + q_{2}} - 2\sigma a(x) q_{2}^{2}, & x \in \Omega_{2}, \\
			d_{2} \partial_{\eta} q_{2} = 0, & x \in \Gamma \cup \partial\Omega, \\
			\partial_{t} q_{1} - d_{1} \Delta q_{1} = -\dfrac{v_{1} m q_{1}}{k_{1} + q_{1}} + \dfrac{v_{2} h q_{2}}{k_{2} + q_{2}} + \sigma a(x) q_{2}^{2}, & x \in \Omega_{2}, \\
			d_{1} \partial_{\eta} q_{1} = 0, & x \in \Gamma \cup \partial\Omega, \\
			\partial_{t} q_{0} - d_{0} \Delta q_{0} = +\dfrac{v_{1} m q_{1}}{k_{1} + q_{1}}, & x \in \Omega_{2}, \\
			d_{0} \partial_{\eta} q_{0} = 0, & x \in \Gamma,\\
			d_{0} \partial_{\eta} q_{0} = -\gamma q_{0}, & x \in \partial\Omega,
		\end{cases}
	\end{split}
\end{equation*}
```
where the ATGL profile $a(x) = a_{3}^{(1)}(r,\theta)$ is a radially homogeneous Gaussian distribution defined below.

**ATGL-Clustering Model**\
The reaction-diffusion model for ATGL-clustering reads:
```math
\begin{equation*}
	\begin{split}
		\begin{cases}
			\partial_{t} q_{3i} - d_{3} \Delta q_{3i}  = 0, & x \in \Omega_{1}, \\
			d_{3} \partial_{\eta} q_{3i} = \mu[q_{3} - q_{3i}], & x \in \Gamma, \\
			\partial_{t} q_{3} - d_{3} \Delta q_{3} = - \dfrac{v_{3}a(x) q_{3}}{k_{3} + q_{3}} + \sigma a(x)q_{2}^{2}, & x \in \Omega_{2}, \\
			d_{3} \partial_{\eta} q_{3} = \mu[q_{3} - q_{3i}], & x \in \Gamma, \\
			d_{3} \partial_{\eta} q_{3} = 0, & x \in \partial\Omega, \\
			\partial_{t} q_{2} - d_{2} \Delta q_{2} = +\dfrac{v_{3}a(x) q_{3}}{k_{3} + q_{3}} - \dfrac{v_{2} h q_{2}}{k_{2} + q_{2}} - 2\sigma a(x) q_{2}^{2}, & x \in \Omega_{2}, \\
			d_{2} \partial_{\eta} q_{2} = 0, & x \in \Gamma \cup \partial\Omega, \\
			\partial_{t} q_{1} - d_{1} \Delta q_{1} = -\dfrac{v_{1} m q_{1}}{k_{1} + q_{1}} + \dfrac{v_{2} h q_{2}}{k_{2} + q_{2}} + \sigma a(x) q_{2}^{2}, & x \in \Omega_{2}, \\
			d_{1} \partial_{\eta} q_{1} = 0, & x \in \Gamma \cup \partial\Omega, \\
			\partial_{t} q_{0} - d_{0} \Delta q_{0} = +\dfrac{v_{1} m q_{1}}{k_{1} + q_{1}}, & x \in \Omega_{2}, \\
			d_{0} \partial_{\eta} q_{0} = 0, & x \in \Gamma \cup \partial\Omega,
		\end{cases}
	\end{split}
\end{equation*}
```
where we use the following three radial Gaussian profiles of ATGL concentration $a(x)=a_{3}(r, \theta)$ to study the effects of clustering: the radially homogeneous distribution,
```math
\begin{equation*}
	a_{3}^{(1)}(r,\theta) = \frac{1}{s\sqrt{2\pi}} e^{-\frac{1}{2}\left(\frac{r - \overline{r}}{s}\right)}, \quad \theta \in [0, 2\pi],
\end{equation*}
```
the two clusters distribution,
```math
\begin{equation*}
	a_{3}^{(2)}(r,\theta) =
	\begin{cases}
		\frac{\alpha_{1}}{s\sqrt{2\pi}} e^{-\frac{1}{2}\left(\frac{r - \overline{r}}{s}\right)}, & \theta \in [-\pi/8, \pi/8] \cup [7\pi/8, 9\pi/8], \\
		0, & \text{elsewhere},
	\end{cases}
\end{equation*}
```
and the four clusters distribution,
```math
\begin{equation*}
	a_{3}^{(4)}(r,\theta) =
	\begin{cases}
		\frac{\alpha_{2}}{s\sqrt{2\pi}} e^{-\frac{1}{2}\left(\frac{r - \overline{r}}{s}\right)}, & \theta \in [0, \pi/4] \cup [\pi/2, 3\pi/4] \cup [\pi, 5\pi/4] \cup [3\pi/2, 7\pi/4], \\
		0, & \text{elsewhere},
	\end{cases}
\end{equation*}
```
where the constants $\alpha_{1}$, $\alpha_{2}$ are chosen so that the total mass of ATGL is equal in each profile, i.e.
```math
\int_{\Omega_{2}} a_{3}^{(1)} \textrm{d}x = \int_{\Omega_{2}} a_{3}^{(2)} \textrm{d}x = \int_{\Omega_{2}} a_{3}^{(4)} \textrm{d}x.
```