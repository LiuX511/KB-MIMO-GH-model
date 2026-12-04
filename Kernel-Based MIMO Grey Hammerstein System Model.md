# KGHSM: Kernel-Based MIMO Grey Hammerstein System Model

## 1 Representation of the KGHSM(1, $m$, $n$) model

Define the whitening equation of the KGHSM(1, $m$, $n$) model as

$$
\frac{d\mathbf{X}^{(1)}(t)}{dt} = \mathbf{A} \mathbf{X}^{(1)}(t) + \boldsymbol{f}(\mathbf{U}^{(1)}(t)) + \mathbf{B},
$$

where

$$
\mathbf{A} = 
\begin{pmatrix} 
a_{11} & a_{12} & \dots & a_{1m} \\ 
a_{21} & a_{22} & \dots & a_{2m} \\ 
\vdots & \vdots & \ddots & \vdots \\ 
a_{m1} & a_{m2} & \dots & a_{mm} 
\end{pmatrix}, \quad 
\boldsymbol{B} = 
\begin{pmatrix} 
b_{1} \\ 
b_{2} \\ 
\vdots \\ 
b_{m} 
\end{pmatrix}
.
$$

Here, $a_{ij}$ and $b_j$, with $i,j=1,2,\ldots,m$, are model parameters. Unlike the linear driving term in MGMC(1, $m$, $n$), $\boldsymbol{f}(\cdot)$ is an unknown nonlinear function.

System includes $m$ feature sequences $\mathbf{X}^{(0)} = (\mathbf{X}_1^{(0)}, \mathbf{X}_2^{(0)}, \ldots, \mathbf{X}_m^{(0)})^{\top}\in \mathbb{R}^{m \times N}$, here $\mathbf{X}_i^{(0)}$ represents the observation sequence of the $i$th variable at time step $k = 1, 2, \ldots, N$. Concretely,

$$
\mathbf{X}_i^{(0)} = (x_i^{(0)}(1), x_i^{(0)}(2), \ldots, x_i^{(0)}(N)), \quad i = 1, 2, \ldots, m.
$$

and $n-1$ drive sequence $\mathbf{U}^{(0)} = (\mathbf{U}_2^{(0)}, \mathbf{U}_3^{(0)}, \ldots, \mathbf{U}_n^{(0)})^{\top}\in \mathbb{R}^{(n-1) \times N}$, here $\mathbf{U}_j^{(0)}$ represents the observation sequence of the $j$th factor at time $k = 1, 2, \ldots, N$. Concretely,

$$
\mathbf{U}_j^{(0)} = (u_j^{(0)}(1), u_j^{(0)}(2), \ldots, u_j^{(0)}(N)), \quad j = 2, 3, \ldots, n.
$$

The first-order accumulated generating operation (1-AGO) is defined as

$$
x_i^{(1)}(k)=\sum_{t=1}^{k}x_i^{(0)}(t),\qquad
u_j^{(1)}(k)=\sum_{t=1}^{k}u_j^{(0)}(t),\qquad k=1,\ldots,N.
$$

This gives the accumulated sequences $\mathbf{X}_i^{(1)}=(x_i^{(1)}(1),\ldots,x_i^{(1)}(N))$ for $i=1,\ldots,m$ and $\mathbf{U}_j^{(1)}=(u_j^{(1)}(1),\ldots,u_j^{(1)}(N))$ for $j=2,\ldots,n$.

## 2 Solution of the whitening equation for the $\hat{\mathbf{X}}^{(1)}$ and $\hat{\mathbf{X}}^{(0)}$

Left-multiply the whitening equation by the integrating factor $e^{-\mathbf{A}t}$, and integrate over $[1,t]$:

$$
\int_{1}^{t} \frac{d}{d\tau}\left( e^{-\mathbf{A}\tau} \mathbf{X}^{(1)}(\tau) \right) d\tau = \int_{1}^{t} e^{-\mathbf{A}\tau} \boldsymbol{f}(\mathbf{U}^{(1)}(\tau)) d\tau + \int_{1}^{t} e^{-\mathbf{A}\tau} \mathbf{B} d\tau,
$$

notice the left integral item meet $\left[ e^{-\mathbf{A}\tau} \mathbf{X}^{(1)}(\tau) \right]_{1}^{t}=e^{-\mathbf{A}t} \mathbf{X}^{(1)}(t) - e^{-\mathbf{A}} \mathbf{X}^{(1)}(1)$, finishing available for continuous time response equation

$$
\mathbf{X}^{(1)}(t) = e^{\mathbf{A}(t-1)} \mathbf{X}^{(1)}(1) + \int_{1}^{t} e^{\mathbf{A}(t-\tau)} \boldsymbol{f}(\mathbf{U}^{(1)}(\tau)) d\tau + \int_{1}^{t} e^{\mathbf{A}(t-\tau)} \mathbf{B} d\tau.
$$

For the constant term in the continuous time response, the substitution $s=t-\tau$ gives:

$$
\int_{1}^{t} e^{\mathbf{A}(t-\tau)}\mathbf{B}\,d\tau
=\left(\int_{0}^{t-1} e^{\mathbf{A}s}\,ds\right)\mathbf{B}
=\left(\sum_{k=0}^{\infty} \mathbf{A}^{k}\frac{(t-1)^{k+1}}{(k+1)!}\right)\mathbf{B},
$$

which holds for any $\mathbf{A}$, since the series converges absolutely.In grey models, $\mathbf{A}$ is estimated from noisy data and is nonsingular except in degenerate cases, so this expression can also be written as $\int_{1}^{t} e^{\mathbf{A}(t-\tau)}\mathbf{B}\,d\tau=\mathbf{A}^{-1}\left(e^{\mathbf{A}(t-1)}-\mathbf{I}\right)\mathbf{B}$.

Therefore, it can be obtained

$$
\mathbf{X}^{(1)}(t) = e^{\mathbf{A}(t-1)} \mathbf{X}^{(1)}(1) + \mathbf{A}^{-1} \left( e^{\mathbf{A}(t-1)} - \mathbf{I} \right) \mathbf{B} + \int_{1}^{t} e^{\mathbf{A}(t-\tau)} \boldsymbol{f}(\mathbf{U}^{(1)}(\tau)) d\tau,
$$

The nonlinear integral is discretized using the midpoint formula. Define the driving background value as

$$
(z_u^{(1)})_j(t) = \frac{ u_j^{(1)}(t) + u_j^{(1)}(t-1) }{2},
$$

Then, let $\mathbf{Z}_u^{(1)}(t) = \left( (z_u^{(1)})_2(t), (z_u^{(1)})_3(t), \dots, (z_u^{(1)})_n(t) \right)^{\top}$, the general solution of the continuous form with finite convolution can be further solved as

$$
\hat{\mathbf{X}}^{(1)}(t) = e^{\mathbf{A}(t-1)}\mathbf{X}^{(1)}(1) +\mathbf{A}^{-1} \left[ e^{\mathbf{A}(t-1)} - \mathbf{I} \right] \mathbf{B} + \sum_{\tau=2}^{t} e^{\mathbf{A}(t-\tau+\frac{1}{2})} \boldsymbol{f}(\mathbf{Z}_u^{(1)}(\tau)) .
$$

The matrix exponential $e^{\mathbf{A}t}$ is evaluated using the Padé approximation:

$$
e^{\mathbf{A}t} \approx \frac{\sum_{i=0}^{p} \frac{(p+q-i)! p!}{(p+q)! i! (p-i)!} (\mathbf{A}t)^i}{\sum_{j=0}^{q} \frac{(p+q-j)! q!}{(p+q)! j! (q-j)!} (-\mathbf{A}t)^j}.
$$

Finally, by using the response function and estimating the model parameters, the grey system model can make predictions by differentiating the estimated cumulative sequence

$$
\begin{cases}
\hat{\mathbf{X}}^{(0)}(1) = \hat{\mathbf{X}}^{(1)}(1) \\[4pt]
\hat{\mathbf{X}}^{(0)}(t) = \hat{\mathbf{X}}^{(1)}(t) - \hat{\mathbf{X}}^{(1)}(t-1), \quad t = 2, 3, \ldots, N.
\end{cases}
$$

## 3 Parameter estimation of the proposed model

Let $\xi$ denote the number of training observations and $M=\xi-1$ the number of discrete fitting equations. This subsection describes model parameter estimation. The parameter estimation problem is transformed into a convex quadratic programming problem. By using the KKT conditions and kernel methods, the parameters are finally obtained by solving a system of linear equations.

### (1) Primal problem of the grey system model

Since the whitening equation of KGHSM(1,$m$,$n$) is a differential equation and cannot be directly used for parameter estimation, the whitening equation needs to be discretized first. Integrate both sides of the whitening equation over the interval $[t-1,t]$:

$$
\int_{t-1}^{t} \frac{d(\mathbf{X}^{(1)}(\tau))}{d\tau} d\tau = \mathbf{A} \int_{t-1}^{t} \mathbf{X}^{(1)}(\tau) d\tau + \int_{t-1}^{t} \boldsymbol{f}(\mathbf{U}^{(1)}(\tau)) d\tau + \int_{t-1}^{t} \mathbf{B} d\tau
$$

Notice the $\int_{t-1}^{t} d(\mathbf{X}^{(1)}(\tau)) = \mathbf{X}^{(1)}(t) - \mathbf{X}^{(1)}(t-1) = \mathbf{X}^{(0)}(t),$ and $\int_{t-1}^{t} \mathbf{B} d\tau = \mathbf{B}.$ At the same time, the other integral terms are discretized respectively using the two-point trapezoidal formula and the midpoint formula to obtain

$$
\mathbf{Z}_x^{(1)}(t) = \int_{t-1}^{t} \mathbf{X}^{(1)}(\tau) d\tau = \frac{1}{2} (\mathbf{X}^{(1)}(t) + \mathbf{X}^{(1)}(t-1)),\quad 
\int_{t-1}^{t} \boldsymbol{f}(\mathbf{U}^{(1)}(\tau)) d\tau = \boldsymbol{f}(\mathbf{Z}_u^{(1)}(t)),
$$

Therefore, the discrete whitening equation is

$$
\mathbf{X}^{(0)}(t) = \mathbf{A} \mathbf{Z}_x^{(1)}(t) + \boldsymbol{f}(\mathbf{Z}_u^{(1)}(t)) + \mathbf{B},
$$

where $\mathbf{Z}_x^{(1)}(t) = \left( (z_x^{(1)})_1(t), (z_x^{(1)})_2(t), \dots, (z_x^{(1)})_m(t) \right)^{\top}$, defined as the background value sequence

$$
(z_x^{(1)})_i(t) = \frac{ x_i^{(1)}(t) + x_i^{(1)}(t-1) }{2}.\quad
$$

The unknown nonlinear function $\boldsymbol{f}(\cdot)$ can be represented as a linear function in a feature space:

$$
\boldsymbol{f}(\cdot) = \mathbf{W}^{\top}\varphi(\cdot),
$$

where $\mathbf{W} = (\mathbf{w}_1, \mathbf{w}_2, \dots, \mathbf{w}_{m})$. The nonlinear mapping $\varphi$ is defined by the following formula

$$
\varphi: \mathbb{R}^{n-1} \to \mathcal{F},
$$

here $\mathcal{F}$ is a high-dimensional feature space, and $\mathbf{W}$ is a vector in the feature space. Under this nonlinear mapping, the discrete model becomes

$$
\mathbf{X}^{(0)}(t) = \mathbf{A} \mathbf{Z}_x^{(1)}(t) + \mathbf{W}^{\top}\varphi(\mathbf{Z}_u ^{(1)}(t)) + \mathbf{B}.
$$

Expanding the discrete model for output $s=1,2,\dots,m$ gives

$$
x_s^{(0)}(t) = \mathbf{A}(s,:)\mathbf{Z}_x^{(1)}(t) + \mathbf{w}_s^{\top}\varphi(\boldsymbol{Z}_u^{(1)}(t)) + b_s,
$$

here, $x_s^{(0)}(t)$is the value of the $s$th output at time $t$; $\mathbf{A}(s,:)= (a_{s1}, a_{s2}, \dots, a_{sm})\in \mathbb{R}^{1 \times m}$, is matrix $\mathbf {A}$ first $s$ line; $\mathbf{w}_s$ is the weight vector corresponding to the $s$th output; $b_s \in \mathbb{R}$ is the $s$th component of the constant term $\mathbf{B}$.

The residual for the $s$th output is defined as

$$
e_s(t)= x_s^{(0)}(t)-\mathbf{A}(s,:)\mathbf{Z}_x^{(1)}(t) - \mathbf{w}_s^{\top}\varphi(\boldsymbol{Z}_u^{(1)}(t)) - b_s.
$$

Then, for each component $s$, construct the following regularization optimization problem

$$
\begin{aligned}
\min \mathcal{J} = & \sum_{s=1}^{m}\left[\frac{1}{2}\mathbf{w}_s^{\top}\mathbf{w}_s + \frac{\gamma_s}{2}  \sum_{t=2}^{\xi} e_s(t)^2\right] \\
\text{s.t.} \quad & x_s^{(0)}(t) = \mathbf{A}(s,:) \mathbf{Z}_x^{(1)}(t) + \mathbf{w}_s^{\top} \varphi(\mathbf{Z}_u^{(1)}(t)) + b_s + e_s(t)
\end{aligned}
$$

where, $\gamma_s > 0$ is the regularization parameter of the $s$th output.

### (2) Dual problem of the grey system model

Since the primal problem is a convex optimization problem with equality constraints, directly solving the original problem requires dealing with $\mathbf{w_s}$ in a high-dimensional feature space. Therefore, the Lagrange multiplier $\alpha_s(t)$ is introduced to transform it into a dual problem. Then the Lagrange function is constructed as follows:

$$
\begin{aligned}
\mathcal{L} &= \sum_{s=1}^{m}\left[\frac{1}{2}\mathbf{w}_s^{\top}\mathbf{w}_s + \frac{\gamma_s}{2}  \sum_{t=2}^{\xi} e_s(t)^2\right] \\
&\quad - \sum_{t=2}^{\xi}\sum_{s=1}^{m}\alpha_s(t)
\Big[ \mathbf{A}(s,:)\mathbf{Z}_x^{(1)}(t)
+ \mathbf{w}_s^{\top}\varphi(\mathbf{Z}_u^{(1)}(t)) + b_s + e_s(t) - x_s^{(0)}(t) \Big].
\end{aligned}
$$

Then, for the Lagrangian function $\mathcal{L}$, find the partial derivatives of each variable and set them to zero, obtaining the following KKT condition

$$
\begin{aligned}
&\frac{\partial \mathcal{L}}{\partial \mathbf{w}_s} = \mathbf{w}_s - \sum_{t=2}^{\xi} \alpha_s(t) \varphi(\boldsymbol{Z}_u^{(1)}(t)) &&\Rightarrow \quad \mathbf{w}_s = \sum_{t=2}^{\xi} \alpha_s(t) \varphi(\boldsymbol{Z}_u^{(1)}(t)), \\[6pt]
&\frac{\partial \mathcal{L}}{\partial \mathbf{A}(s,:)} = -\sum_{t=2}^{\xi} \alpha_s(t) \mathbf{Z}_x^{(1)}(t) &&\Rightarrow \quad \sum_{t=2}^{\xi} \alpha_s(t) \mathbf{Z}_x^{(1)}(t) = \mathbf{0}_{m \times 1}, \\[6pt]
&\frac{\partial \mathcal{L}}{\partial b_s} = -\sum_{t=2}^{\xi} \alpha_s(t) &&\Rightarrow \quad \sum_{t=2}^{\xi} \alpha_s(t) = 0, \\[6pt]
&\frac{\partial \mathcal{L}}{\partial e_s(t)} = \gamma_s e_s(t) - \alpha_s(t) &&\Rightarrow \quad e_s(t) = \frac{\alpha_s(t)}{\gamma_s}, \\[6pt]
&\frac{\partial \mathcal{L}}{\partial \alpha_s(t)} = 0 &&\Rightarrow \quad x_s^{(0)}(t) = \mathbf{A}(s,:) \mathbf{Z}_x^{(1)}(t) + \mathbf{w}_s^{\top} \varphi(\mathbf{Z}_u^{(1)}(t)) + b_s + e_s(t).
\end{aligned}
$$

Substituting the expressions for $\mathbf{w_s}$ and $e_s(t)$ into the residual relation gives

$$
x_s^{(0)}(t) = \mathbf{A}(s,:) \mathbf{Z}_x^{(1)}(t) + \left( \sum_{\tau=2}^{\xi}  \alpha_s(\tau) \varphi(\boldsymbol{Z}_u^{(1)}(\tau)) \right)^{\top} \varphi(\boldsymbol{Z}_u^{(1)}(t)) + b_s + \frac{\alpha_s(t)}{\gamma_s}
$$

It is noted that the specific form of the nonlinear mapping $\varphi$ is unknown here, but the equation only involves the inner product operation in the feature space $\mathcal{F}$. Therefore, this inner product can be represented by a kernel function $K(\cdot,\cdot)$ satisfying the Mercer condition:

$$
K(\mathbf{Z}_u^{(1)}(\tau), \mathbf{Z}_u^{(1)}(t)) = \boldsymbol{\varphi}(\mathbf{Z}_u^{(1)}(\tau))^{\top} \boldsymbol{\varphi}(\mathbf{Z}_u^{(1)}(t)).
$$

Thus

$$
x_s^{(0)}(t) = \mathbf{A}(s,:)\mathbf{Z}_x^{(1)}(t) + \sum_{\tau=2}^{\xi} \alpha_s(\tau)K(\mathbf{Z}_u^{(1)}(\tau), \mathbf{Z}_u^{(1)}(t)) +  b_s +\frac{\alpha_s(t)}{\gamma_s}.
$$

The parameter can be made of the following linear equations $\mathbf{L}\mathbf{\Theta}=\mathbf{R}$ to get

$$
\left[
\begin{array}{cccc}
\mathbf{L}_1 &  &  &  \\
 & \mathbf{L}_2 &  &  \\
 &  & \ddots &  \\
 &  &  & \mathbf{L}_m
\end{array}
\right]
\left[
\begin{array}{c}
 \boldsymbol{\theta}_1  \\
 \boldsymbol{\theta}_2  \\
\vdots \\
 \boldsymbol{\theta}_m 
\end{array}
\right]
=
\left[
\begin{array}{c}
 \mathbf{R}_1  \\
 \mathbf{R}_2  \\
\vdots \\
 \mathbf{R}_m 
\end{array}
\right],
$$

where

$$
\mathbf{L}_s = \begin{bmatrix}
0 & \mathbf{0}^{\top} & \mathbf{1}_M^{\top} \\
\mathbf{0} & \mathbf{0}_{m \times m} & \mathbf{Z}_x^{\top} \\
\mathbf{1}_M & \mathbf{Z}_x & \mathbf{K} + \gamma_s^{-1} \mathbf{I}_M
\end{bmatrix}, \quad
\boldsymbol{\theta}_s = \begin{bmatrix}
b_s \\ \mathbf{A}(s,:)^{\top} \\ \boldsymbol{\alpha}_s
\end{bmatrix}, \quad
\mathbf{R}_s = \begin{bmatrix}
0 \\ \mathbf{0}_{m \times 1} \\ \mathbf{X}_s
\end{bmatrix}.
$$

here $\boldsymbol{\alpha}_s = [\alpha_s(2), \alpha_s(3), \ldots, \alpha_s(\xi)]^{\top}$,
$\mathbf{X}_s = [x_s^{(0)}(2), x_s^{(0)}(3), \ldots, x_s^{(0)}(\xi)]^{\top}$
$\mathbf{Z}_x = [\mathbf{Z}_x^{(1)}(2),\ldots,
\mathbf{Z}_x^{(1)}(\xi)]^{\top}$.

$$
\mathbf{Z}_x = 
\begin{bmatrix}
(z_x^{(1)})_1(2) & (z_x^{(1)})_2(2) & \cdots & (z_x^{(1)})_m(2) \\[4pt]
(z_x^{(1)})_1(3) & (z_x^{(1)})_2(3) & \cdots & (z_x^{(1)})_m(3) \\[4pt]
\vdots & \vdots & \ddots & \vdots \\[4pt]
(z_x^{(1)})_1(\xi) & (z_x^{(1)})_2(\xi) & \cdots & (z_x^{(1)})_m(\xi)
\end{bmatrix}, \quad
\boldsymbol{\kappa}(\mathbf{Z}_u^{(1)}(t)) = 
\begin{bmatrix}
K(\mathbf{Z}_u^{(1)}(2),\mathbf{Z}_u^{(1)}(t)) \\
K(\mathbf{Z}_u^{(1)}(3), \mathbf{Z}_u^{(1)}(t)) \\
\vdots \\
K(\mathbf{Z}_u^{(1)}(\xi), \mathbf{Z}_u^{(1)}(t))
\end{bmatrix}.
$$

$$
\mathbf{K} = 
\begin{bmatrix}
K(\mathbf{Z}_u^{(1)}(2), \mathbf{Z}_u^{(1)}(2)) & K(\mathbf{Z}_u^{(1)}(2), \mathbf{Z}_u^{(1)}(3)) & \cdots & K(\mathbf{Z}_u^{(1)}(2), \mathbf{Z}_u^{(1)}(\xi)) \\
K(\mathbf{Z}_u^{(1)}(3), \mathbf{Z}_u^{(1)}(2)) & K(\mathbf{Z}_u^{(1)}(3), \mathbf{Z}_u^{(1)}(3)) & \cdots & K(\mathbf{Z}_u^{(1)}(3), \mathbf{Z}_u^{(1)}(\xi)) \\
\vdots & \vdots & \ddots & \vdots \\
K(\mathbf{Z}_u^{(1)}(\xi), \mathbf{Z}_u^{(1)}(2)) & K(\mathbf{Z}_u^{(1)}(\xi), \mathbf{Z}_u^{(1)}(3)) & \cdots & K(\mathbf{Z}_u^{(1)}(\xi), \mathbf{Z}_u^{(1)}(\xi))
\end{bmatrix}.
$$

It is noted that the matrix $L_s(s=1, 2, \ldots, m)$ is almost the same except for the regularization parameter $\gamma$. In actual situations, if there is no reason to assume that a certain output is more important than others, generally make $\gamma_1=\gamma_2=\dots=\gamma_m=\gamma$, therefore $\mathbf{L}_1 = \mathbf{L}_2 = \cdots = \mathbf {L}_m$, the coefficient matrix needs to be decomposed only once; the right-hand side terms can simply be replaced. This will reduce the number of hyperparameters that need to be adjusted.

Since all parameters of the $s$th output are obtained from $\mathbf{L}_s\boldsymbol{\theta}_s=\mathbf{R}_s$, they are uniquely determined as long as $\mathbf{L}_s$ is nonsingular. Therefore, the identifiability of the model is further discussed. Let $M=\xi-1$ and partition $\mathbf{L}_s$ as

$$
\mathbf{L}_s=\begin{bmatrix}\mathbf{0} & \mathbf{P}^{\top}\\ \mathbf{P} & \mathbf{H}_s\end{bmatrix},\qquad
\mathbf{P}=[\mathbf{1}_M\ \ \mathbf{Z}_x]\in\mathbb{R}^{M\times(m+1)},\qquad
\mathbf{H}_s=\mathbf{K}+\gamma_s^{-1}\mathbf{I}_M .
$$

Given that the RBF Gram matrix $\mathbf{K}$ is positive semidefinite, $\mathbf{v}^{\top}\mathbf{H}_s\mathbf{v}\ge\gamma_s^{-1}\|\mathbf{v}\|^2>0$ for any nonzero $\mathbf{v}\in\mathbb{R}^{M}$. Now let $\mathbf{L}_s[\boldsymbol{\beta}^{\top},\boldsymbol{\alpha}^{\top}]^{\top}=\mathbf{0}$, where $\boldsymbol{\beta}=[b_s,\mathbf{A}(s,:)]^{\top}$. Expanding the two block rows gives

$$
\mathbf{P}^{\top}\boldsymbol{\alpha}=\mathbf{0},\qquad
\mathbf{P}\boldsymbol{\beta}+\mathbf{H}_s\boldsymbol{\alpha}=\mathbf{0}.
$$

Left-multiplying the second equation by $\boldsymbol{\alpha}^{\top}$ and using the first one yields

$$
\boldsymbol{\alpha}^{\top}\mathbf{H}_s\boldsymbol{\alpha}
=-(\mathbf{P}^{\top}\boldsymbol{\alpha})^{\top}\boldsymbol{\beta}=0
\ \Longrightarrow\ \boldsymbol{\alpha}=\mathbf{0}
\ \Longrightarrow\ \mathbf{P}\boldsymbol{\beta}=\mathbf{0}.
$$

Hence, if $\mathbf{P}$ has full column rank,

$$
\operatorname{rank}[\mathbf{1}_M\ \ \mathbf{Z}_x]=m+1
\ \Longrightarrow\ \boldsymbol{\beta}=\mathbf{0}
\ \Longrightarrow\ \det(\mathbf{L}_s)\neq 0 .
$$

This condition only requires $M\ge m+1$ and that no output background sequence is a linear combination of the constant and the other outputs. Therefore, for any given $(\gamma_s,\sigma)$, the system matrix $\mathbf{A}$, the constant vector $\mathbf{B}$ and the kernel coefficients $\boldsymbol{\Lambda}$ are uniquely determined, that is, the KGHSM(1, $m$, $n$) model is identifiable.

### (3) Kernel-based representation of nonlinear function

In kernel methods, the selection of kernel functions directly affects the nonlinear expressive ability of the model. In this paper, the radial basis kernel function (RBF) is selected as the basis function of nonlinear operators. The RBF kernel can map samples to an infinite-dimensional Hilbert space, capable of capturing complex fluctuation patterns in energy systems or economic variables. Its expression is:

$$
K(\boldsymbol{u},\boldsymbol{v})
=
\exp\left(-\frac{\|\boldsymbol{u}-\boldsymbol{v}\|_2^2}{2\sigma^2}\right),
$$

Using the KKT conditions, the nonlinear function $\boldsymbol{f}(\cdot)$ can be expressed as a linear combination of kernel functions as follows

$$
\boldsymbol{f}_s(\mathbf{Z}_u^{(1)}(t)) = \sum_{\tau=2}^{\xi} \alpha_s(\tau) K(\mathbf{Z}_u^{(1)}(\tau), \mathbf{Z}_u^{(1)}(t)), \quad s = 1, 2, \ldots, m.
$$

Defining the matrix $\boldsymbol{\Lambda}$ as follows

$$
\Lambda = 
\begin{bmatrix}
\alpha_1(2) & \alpha_1(3) & \cdots & \alpha_1(\xi) \\
\alpha_2(2) & \alpha_2(3) & \cdots & \alpha_2(\xi) \\
\vdots & \vdots & \ddots & \vdots \\
\alpha_m(2) & \alpha_m(3) & \cdots & \alpha_m(\xi)
\end{bmatrix},
$$

Then for $\boldsymbol{f}(\mathbf{Z}_u^{(1)}(t))$, there is

$$
\begin{aligned}
\boldsymbol{f}(\mathbf{Z}_u^{(1)}(t)) &= \big( \boldsymbol{f}_1(\mathbf{Z}_u^{(1)}(t)), \boldsymbol{f}_2(\mathbf{Z}_u^{(1)}(t)), \dots, \boldsymbol{f}_m(\mathbf{Z}_u^{(1)}(t)) \big)^{\top} = \boldsymbol{\Lambda} \cdot \boldsymbol{\kappa}(\mathbf{Z}_u^{(1)}(t))
\end{aligned}
$$

Therefore, once the kernel function is determined, the parameters $b_s$, $\mathbf{A}(s,:)$  and  the Lagrange multipliers $\alpha_s$ can be obtained by solving the block linear system, and then the linear parameter matrix $\mathbf{A}$ and the bias term $\mathbf{B}$ of the model can be determined. At the same time, the nonlinear driving function can be represented as a combined form of the kernel function. The estimation expressions of the final parameters $\mathbf{A}, \boldsymbol{B}$ and the nonlinear driving term $\boldsymbol{f}$are as follows

$$
\left\{
\begin{aligned}
&\mathbf{A} = \big( \mathbf{A}(1,:), \mathbf{A}(2,:), \dots, \mathbf{A}(m,:) \big)^{\top} \\
&\mathbf{B} = (b_1, b_2, \dots, b_m)^{\top} \\
&\boldsymbol{f}(\mathbf{Z}_u^{(1)}(t)) = \boldsymbol{\Lambda} \cdot \boldsymbol{\kappa}(\mathbf{Z}_u^{(1)}(t))
\end{aligned}
\right.
$$

Substituting the estimated parameters and the kernel representation into the discrete response gives the final time-response function:

$$
\hat{\mathbf{X}}^{(1)}(t) = e^{\mathbf{A}(t-1)} \mathbf{X}^{(1)}(1) + \mathbf{A}^{-1} \left( e^{\mathbf{A}(t-1)} - \mathbf{I} \right) \mathbf{B} + \sum_{\tau=2}^{t} e^{\mathbf{A}(t-\tau + \frac{1}{2})} \boldsymbol{\Lambda} \cdot \boldsymbol{\kappa}(\mathbf{Z}_u^{(1)}(\tau))
$$

## 4 Forecasting the driving sequences

Forecasting with KGHSM$(1,m,n)$ requires driver series values over the full prediction horizon, which remain unobserved in real-world forecasting scenarios. Adopting ground truth driver values would leak future information. Accordingly, only information available at the prediction origin can be used for model evaluation and hyperparameter selection. Each driver series is extrapolated by GM$(1,1)$ from its own historical records at the prediction origin, and the extrapolated outputs are used to replace the unobserved drivers in the test period.

Let $u_j^{(1)}(k)=\sum_{i=1}^{k}u_j^{(0)}(i)$ and $(z_u^{(1)})_j(k)=\frac{1}{2}\big(u_j^{(1)}(k)+u_j^{(1)}(k-1)\big)$. Each driving sequence $\mathbf{U}_j^{(0)}$ $(j=2,\ldots,n)$ is described by a GM(1, 1) model

$$
u_j^{(0)}(k) + c_j\, (z_u^{(1)})_j(k) = d_j,\quad k=2,3,\ldots,\xi+v,
$$

whose parameters are estimated by least squares on the observations available at the forecast origin,

$$
[c_j,\ d_j]^{\top}=(\mathbf{G}_j^{\top}\mathbf{G}_j)^{-1}\mathbf{G}_j^{\top}\mathbf{Y}_j,\quad
\mathbf{G}_j=\begin{bmatrix}-(z_u^{(1)})_j(2) & 1\\ \vdots & \vdots\\ -(z_u^{(1)})_j(\xi+v) & 1\end{bmatrix},\quad
\mathbf{Y}_j=\begin{bmatrix}u_j^{(0)}(2)\\ \vdots\\ u_j^{(0)}(\xi+v)\end{bmatrix}.
$$

The time response and the restored forecasts are

$$
\hat{u}_j^{(1)}(k)=\Big(u_j^{(0)}(1)-\frac{d_j}{c_j}\Big)e^{-c_j(k-1)}+\frac{d_j}{c_j},\qquad \hat{u}_j^{(0)}(k)=\hat{u}_j^{(1)}(k)-\hat{u}_j^{(1)}(k-1),\quad k=\xi+v+1,\ldots,N,
$$

and, when $|c_j|$ is close to zero, the limit $\hat{u}_j^{(1)}(k)=u_j^{(0)}(1)+d_j(k-1)$ is used. The driving sequence used by KGHSM(1, $m$, $n$) is then

$$
\tilde{u}_j^{(0)}(t)=
\begin{cases}
u_j^{(0)}(t), & t=1,\ldots,\xi+v \ \ \,\\
\hat{u}_j^{(0)}(t), & t=\xi+v+1,\ldots,N \ \ \,
\end{cases}
$$

## 5 Hyperparameter optimization using particle swarm optimization

It should be noted that the construction of the KGHSM(1, $m$, $n$) model is based on parameters $\sigma$ and $\gamma$. However, choosing the optimal values of these parameters is of vital importance as they can affect the accuracy of the model. This section will provide a detailed explanation of how to use the Particle Swarm Optimization (PSO) algorithm to determine the optimal values of parameters $\sigma$ and $\gamma$.

### (1) Formulating the optimization problem

When seeking the optimal values of $\sigma$ and $\gamma$, the core objective is to minimize the error between the actual values and the predicted values of the KGHSM(1, $m$, $n$) model. The choice of error calculation criteria directly affects the performance of the optimization algorithm. For the KGHSM(1, $m$, $n$) model, commonly used error calculation methods include MSE, RMSE, MAE and MAPE. Since MAPE can visually reflect the relative prediction error and has good interpretability, this study selects MAPE as the optimization objective function. The optimization problem is as follows.

$$
\min_{\substack{10 \le \gamma \le 300 \\ 0.1 \le \sigma \le 4}} \mathcal{E}_{\mathrm{val}}(\gamma, \sigma) = \frac{100}{mv} \sum_{s=1}^{m} \sum_{t=\xi+1}^{\xi+v} \left| \frac{\hat{x}_{s,\xi}^{(0)}(t; \gamma, \sigma) - x_s^{(0)}(t)}{x_s^{(0)}(t)} \right|.
$$

where $\xi$ and $v$ are the lengths of the training and validation sets, and $\hat{x}_{s,\xi}^{(0)}(t;\gamma,\sigma)$ is the forecast of the $s$th output by a candidate model estimated only on $t=1,\ldots,\xi$.

### (2) Particle swarm optimization

Particle swarm optimization (PSO) searches the hyperparameter space through a population of interacting candidate solutions. It utilizes a set of candidate solutions, known as particles, each of which searches in the solution space and updates its motion trajectory based on individual and group experiences.

In the PSO algorithm, each particle is described by two key attributes: position and velocity. Position represents the current candidate solution, and velocity controls the direction and amplitude of the particle's movement in the solution space. In each iteration, the velocity and position of the particles are updated according to the following formula.

$$
\begin{cases}
v_i^{(t+1)} = \omega \cdot v_i^{(t)} + c_1 \cdot r_1 \cdot (p_{\text{best}, i} - x_i^{(t)}) + c_2 \cdot r_2 \cdot (g_{\text{best}} - x_i^{(t)}) \\
x_i^{(t+1)} = x_i^{(t)} + v_i^{(t+1)}

\end{cases}
$$

where, $x_i^{(t)}$ and $v_i^{(t)}$ respectively represent the position and velocity of the $i$th particle at the $t$th iteration; $\omega$ is the inertia factor; $c_1$ and $c_2$ are learning factors; The random numbers $r_1$ and $r_2$ are uniformly distributed between 0 and 1. $p_{\text{best}, i}$ represents the individual optimal position found by particle $i$, while $g_{\text{best}}$ is the global optimal position found for the entire population.

The population size is set to $S=60$, and the maximum number of iterations is $T=120$. Each particle represents a candidate pair $(\gamma,\sigma)$ and is evaluated using validation MAPE. The personal and global best positions are updated whenever a lower validation error is found. After the search, the best candidate supplies the selected hyperparameters $(\gamma^*,\sigma^*)$.

## 6 Computational details

The computation begins by normalizing the output and driving sequences, calculating their first-order accumulated sequences, and constructing the corresponding background values. The RBF Gram matrix is shared by all outputs. For each output, the associated KKT linear system is assembled and solved to obtain its coupling coefficients, constant term and kernel coefficients. Combining these solutions yields the system matrix $\mathbf{A}$, the constant vector $\mathbf{B}$ and the kernel coefficient matrix $\boldsymbol{\Lambda}$.

During hyperparameter optimization, each candidate model is fitted only on $t=1,\ldots,\xi$ and evaluated on the subsequent validation interval. The driver values required for validation forecasts are extrapolated from the information available at the training cutoff, rather than taken from future observations.

After $(\gamma^*,\sigma^*)$ have been selected, the model is refitted on the combined training and validation interval $t=1,\ldots,\xi+v$. Each driving sequence is then extrapolated from this forecast origin to the test horizon. The resulting driver background values are passed through the kernel representation and the discrete time-response function to generate the accumulated output forecasts. First-order differencing restores the original output sequences, and the normalization is reversed to obtain forecasts on the original data scale.
