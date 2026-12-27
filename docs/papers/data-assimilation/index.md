---
title: 'Data Assimilation'
hide:
  - toc
---

<div class="listing-header" markdown>

# Data Assimilation

<p class="page-meta" markdown="span">89 papers · page 1 of 3 · <a href="../../bib/data-assimilation.bib" download>:material-download: BibTeX for this topic</a></p>

</div>

<div class="grid cards" markdown>

-   #### Diffusion-based Generative Modeling for Accelerating Atmospheric Data Assimilation { #2612.38227 }

    *Melissa Adrian, Dibyajyoti Chakraborty, Laura Dailey, Himanshu Singh, Steven J. Greybush et al.* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.38227">Generative modeling approaches have shown success in emulating physical systems at high resolutions. The atmospheric sciences have particularly seen the successes of generative modeling for...</span><span class="abstract-full" id="full-2612.38227" hidden>Generative modeling approaches have shown success in emulating physical systems at high resolutions. The atmospheric sciences have particularly seen the successes of generative modeling for short-term weather predictions. With these computationally efficient generative models, large ensembles can be quickly generated, which has vast implications for accelerating ensemble-based data assimilation. In this work, we draw upon the successes of generative modeling approaches for weather prediction to build a diffusion-based generative model that constructs ensembles of 6-hourly forecasts for use in data assimilation. The present work is particularly focused on using the generated ensemble to estimate flow-dependent background error covariance required in hybrid ensemble-variational assimilation procedures. This work demonstrates that 1) our diffusion model can effectively emulate the atmospheric dynamics underlying NASA's GEOS-IT dataset at operational resolution (72 pressure levels on 0.5 $\times$ 0.625 degree resolution for one surface and five vertically-varying fields), 2) the generated ensemble is able to construct reasonable analysis increments, compared against those from NASA's GEOS-FP ensemble backgrounds, and 3) flow-dependent background covariance constructed from our diffusion-based ensembles can effectively be used in a large-scale data assimilation setting when assimilating realistic, synthetically-generated observations. This work provides preliminary evidence towards successful integration of AI-based flow-dependent covariances in operational data assimilation systems.</span> <span class="abstract-toggle" data-id="2612.38227">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.38227v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.38227v1) · [:material-content-copy: BibTeX](../../bibtex/2612.38227.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=diffusion-flow-matching" data-tag="diffusion-flow-matching">Diffusion & flow matching</a> <a class="md-tag" href="/explore/?t=uncertainty-ensembles" data-tag="uncertainty-ensembles">Uncertainty & ensembles</a> <a class="md-tag" href="/explore/?t=6-hourly" data-tag="6-hourly">6-hourly</a>
    { .paper-tags }

-   #### Sequential Data Assimilation using Rolling Diffusion Models with Editable History { #2612.37501 }

    *Weibin Chen, Taos Transue, Bohan Chen, Hong Zhang, Bao Wang, So Takao* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.37501">Data assimilation (DA) combines dynamical models with observations to estimate the hidden states of complex systems. Classical methods such as the ensemble Kalman filter struggle under highly...</span><span class="abstract-full" id="full-2612.37501" hidden>Data assimilation (DA) combines dynamical models with observations to estimate the hidden states of complex systems. Classical methods such as the ensemble Kalman filter struggle under highly non-Gaussian dynamics, while existing diffusion-based approaches are either fixed-window smoothers or bias-prone online filters. We introduce Rolling Diffusion Data Assimilation (RDA), which uses rolling diffusion models for forecasting, and assimilating data sequentially by guiding the denoising process with observations. Additionally, we propose a new rolling diffusion architecture with editable history blocks that can revise past frames as new observations arrive. For an idealized version with exact conditional denoising, our analysis identifies the limiting window posterior and bounds its discrepancy from the full filtering distribution under strong mixing. Across a range of nonlinear dynamical systems, from low-dimensional chaotic dynamics to high-dimensional geophysical settings, RDA matches or outperforms both classical and ML-based filtering methods, especially under sparse and nonlinear observations. Code is available at https://github.com/totony4real/RDA.</span> <span class="abstract-toggle" data-id="2612.37501">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.37501v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.37501v1) · [:fontawesome-brands-github: Code](https://github.com/totony4real/RDA) · [:material-content-copy: BibTeX](../../bibtex/2612.37501.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=diffusion-flow-matching" data-tag="diffusion-flow-matching">Diffusion & flow matching</a>
    { .paper-tags }

-   #### Chromatic Gibbs Sampling for Long-Range Data Assimilation { #2612.07667 }

    *Fanny Bodart, Gérôme Andry, François Rozet, Gilles Louppe* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.07667">Estimating the state of an evolving system from intermittent, noisy observations is a central scientific problem known as data assimilation (DA). For long-range DA, such as atmosphere or ocean state...</span><span class="abstract-full" id="full-2612.07667" hidden>Estimating the state of an evolving system from intermittent, noisy observations is a central scientific problem known as data assimilation (DA). For long-range DA, such as atmosphere or ocean state estimation, training generative models directly can be prohibitively expensive. The standard alternative is to compose models with short time horizons at inference. Existing composition methods, however, fail to sample from the target assimilation distribution, either due to approximations or intrinsic flaws. Drawing from the Gibbs sampling and graphical model literature, we introduce GiBBS, an iterative method for composing Markov-local generative models that provably converges to the target distribution under reasonable assumptions. We validate and ablate our method on the classical Ornstein-Uhlenbeck system, before scaling it to high-dimensional Kuramoto-Sivashinsky and turbulent Navier-Stokes systems. Across these experiments, GiBBS consistently and substantially improves upon its initial guess in few (1-16) cycles, highlighting its potential for operational assimilation.</span> <span class="abstract-toggle" data-id="2612.07667">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.07667v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.07667v1) · [:material-content-copy: BibTeX](../../bibtex/2612.07667.bib){ .bibtex-link }
    { .paper-links }

-   #### CRPS-Var: Variational data assimilation of noisy and extremely sparse observations { #2612.06593 }

    *Anastasia Georgiou, Levente Klein, Juan Nathaniel, Gabby Nyirjesy, Viatcheslav Gurev et al.* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.06593">Data assimilation (DA) combines observations and model forecasts to estimate the system state. We introduce CRPS-Var, a variational DA framework that leverages a stochastically forced forward model...</span><span class="abstract-full" id="full-2612.06593" hidden>Data assimilation (DA) combines observations and model forecasts to estimate the system state. We introduce CRPS-Var, a variational DA framework that leverages a stochastically forced forward model representing a conditional distribution over physically plausible future states. This allows DA to be reinterpreted as a search problem: identifying the forcing whose forecast best agrees with observations. Concretely, we implement our forward model as a generative model trained with the Continuous Ranked Probability Score (CRPS), a strictly proper scoring rule widely used in probabilistic state-of-the-art AI weather models. We find that CRPS-Var is particularly effective in the presence of sparse or noisy observations. That is, we obtain meaningful analysis increments from observation densities as low as 0.01%, corresponding to a handful of measurements. Beyond robustness to sparse and noisy observations, the approach naturally yields state-dependent analyses without requiring difficult, explicit background-error covariance estimation. We evaluate CRPS-Var on several nonlinear dynamical systems, including Euler, shear flow, and shallow-water equations, and compare against variational baselines and architecture-matched diffusion- and flow-based baselines. In sparse and noisy regimes, CRPS-Var achieves the lowest analysis RMSE in 10 of 15 settings, surpassed only by FlowDAS on PlanetSWE, where FlowDAS has a substantially stronger forecast prior. CRPS-Var remains competitive at higher observation densities, with stable analyses over long autoregressive rollouts.</span> <span class="abstract-toggle" data-id="2612.06593">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.06593v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.06593v1) · [:material-content-copy: BibTeX](../../bibtex/2612.06593.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=uncertainty-ensembles" data-tag="uncertainty-ensembles">Uncertainty & ensembles</a>
    { .paper-tags }

-   #### Autoencoder-based Background Error Covariance Model { #2612.06548 }

    *Liam Adams, Yannick Trémolet, François Hébert, Clémentine Hardy Gas, Thomas Auligné, Dale M. Barker* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.06548">The background error covariance matrix, $\mathbf{B}$, is central to variational data assimilation, as it determines how information from observations is spread in space and between variables, and so...</span><span class="abstract-full" id="full-2612.06548" hidden>The background error covariance matrix, $\mathbf{B}$, is central to variational data assimilation, as it determines how information from observations is spread in space and between variables, and so ensures that the analysis is physically consistent. However, $\mathbf{B}$ cannot be estimated directly, since the true state can never be observed, and even if it could, the matrix would be far too large to store or apply explicitly. Instead, $\mathbf{B}$ is often modelled using the control variable transform method through hand-crafted operators, which are calibrated on surrogate data such as forecast differences or ensembles of background forecasts. Here, we investigate a machine learning approach in which an autoencoder is used to learn a flow dependent control variable transform in 2 parts. First, the covariance of ensembles of background forecasts is estimated in the autoencoder's latent space. And then, this latent space covariance is mapped to model space using the Jacobian of the decoder. Through single observation experiments we show that the resulting $\mathbf{B}$ captures physically plausible background error structures, such as approximate geostrophic balance, and that these structures depend on the background state. However, we also show that the autoencoder has a limited ability to represent the differences between ensemble members, which is likely to restrict how accurately background error structures can be learned from ensemble data. These results show that the approach has promise, but that learning a representation suited to background error perturbations, rather than only to atmospheric states, remains a key challenge.</span> <span class="abstract-toggle" data-id="2612.06548">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.06548v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.06548v1) · [:material-content-copy: BibTeX](../../bibtex/2612.06548.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=uncertainty-ensembles" data-tag="uncertainty-ensembles">Uncertainty & ensembles</a>
    { .paper-tags }

-   #### Enabling joint chemical and meteorological data assimilation with an atmospheric foundation model { #2611.24020 }

    *Eliot J. Kim, Eric J. Mei, Peter D. Ivatt, Lee T. Murray, Alexander J. Turner* · Nov 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2611.24020">The hydroxyl radical (OH) is the main oxidant in the troposphere and accounts for 88% of the methane sink, yet its abundance and trends remain poorly constrained. Satellites observe many of the...</span><span class="abstract-full" id="full-2611.24020" hidden>The hydroxyl radical (OH) is the main oxidant in the troposphere and accounts for 88% of the methane sink, yet its abundance and trends remain poorly constrained. Satellites observe many of the chemical and meteorological drivers of OH, but assimilating both requires a model that represents chemistry and meteorology together. Existing chemistry-climate models are too expensive for joint data assimilation. Here, we present AuroraChem, a fine-tuned version of the Aurora atmospheric foundation model that jointly simulates meteorology and the GEOS-Chem chemical fields needed to constrain OH. A one-year AuroraChem rollout takes 12 minutes on one GPU. Free rollouts remain stable for one year but do not fully capture seasonal cycles. Using idealized data assimilation, we find that chemical observations can constrain the meteorological state and meteorological observations can constrain the chemical state. Inserting only the chemical fields raises the annual mean spatial correlation of 500 hPa temperature from 0.89 to 0.92 and recovers the moisture and circulation pattern of the Indian summer monsoon. Inserting only the meteorological fields raises the 500 hPa OH correlation from 0.89 to 0.93, close to the 0.94 from inserting the chemical fields themselves, and recovers the OH seasonal cycle. Inserting only NO2 columns sampled at TROPOMI pixels gives an OH correlation of 0.93. These relationships likely reflect learned covariances rather than physical coupling, and covariances are what data assimilation uses to let an observation of one variable update the others. AuroraChem therefore provides a new pathway to joint chemical and meteorological data assimilation.</span> <span class="abstract-toggle" data-id="2611.24020">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2611.24020v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2611.24020v1) · [:material-content-copy: BibTeX](../../bibtex/2611.24020.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=foundation-models" data-tag="foundation-models">Foundation models</a> <a class="md-tag" href="/explore/?t=sub-hourly" data-tag="sub-hourly">Sub-hourly</a>
    { .paper-tags }

-   #### Tracing Uncertainties of Extreme El Niño Prediction to Mesoscale Ocean Currents { #2611.17854 }

    *Bo Qin, Zeyun Yang, Qiaofei Xue, Yanan Ding, Jinyu Wang, Chaopeng Ji, Shijin Yuan, Bin Mu et al.* · Nov 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2611.17854">The predictability of the El Niño-Southern Oscillation (ENSO) has historically been linked to large-scale errors in models' initial conditions such as heat content and surface wind stress. Here we...</span><span class="abstract-full" id="full-2611.17854" hidden>The predictability of the El Niño-Southern Oscillation (ENSO) has historically been linked to large-scale errors in models' initial conditions such as heat content and surface wind stress. Here we demonstrate that these slowly evolving errors may ultimately originate from mesoscale errors in initial oceanic states that are common in current models and ocean observation systems. This hidden source of ENSO forecast uncertainty, in terms of mesoscale ocean-current errors, is convincingly exposed by the conditional nonlinear optimal perturbation (CNOP) method applied to a differentiable ocean AI model. The CNOP-identified most influential current errors are strongly event-dependent. For the 1997/98 El Niño, the initial current errors in the eastern Pacific results in the largest forecast error through locally suppressing original subsurface warming. For the 2015/16 event, the dominate error originates from the western Pacific, which reorganizes upper ocean temperature structure and affects the eastern Pacific through the equatorial waveguide. Further analysis reveals that these current errors perturb mesoscale eddy count and eddy kinetic energy triggering large-scale temperature errors that hinder El Niño development. The timing of the maximum growth rate of the obtained CNOP error is well aligned with the spring predictability barrier of ENSO, and the error structures are reflected in simulated analysis errors caused by unresolved mesoscale currents. These findings extend the potential source of ENSO predictability beyond large-scale thermal signals, reveal for the first time an uncharted route of ENSO forecast failure, and provide an important physical basis for targeted ocean observations and data assimilation in the future.</span> <span class="abstract-toggle" data-id="2611.17854">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2611.17854v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2611.17854v1) · [:material-content-copy: BibTeX](../../bibtex/2611.17854.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=subseasonal-to-seasonal" data-tag="subseasonal-to-seasonal">Subseasonal to seasonal</a>
    { .paper-tags }

-   #### Analysis increments for model bias diagnosis and correction: Theoretical foundations { #2611.11162 }

    *Eviatar Bach* · Nov 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2611.11162">A common method for diagnosing and correcting model bias in weather and climate prediction is based on analysis increments: the difference between the analysis and the forecast at each data...</span><span class="abstract-full" id="full-2611.11162" hidden>A common method for diagnosing and correcting model bias in weather and climate prediction is based on analysis increments: the difference between the analysis and the forecast at each data assimilation cycle. Their time average is used to estimate and correct the bias, and machine learning is increasingly used to map the forecast state to the increments, giving a state-dependent correction. Despite its widespread use, the method lacks theoretical foundations.   We first analyse a Kalman filter whose forecast model has a constant bias. We show what the averaged increment measures, and prove that iterating the correction removes all of the bias seen through the observations; for linear dynamics, no method can identify the rest.   We then extend the analysis to state-dependent biases. For linear dynamics, each increment records the model error over the filter's memory, as seen through the observations. We use this to determine what the increments measure when averaged over a long period, averaged over periods with similar slowly varying conditions, and used without averaging, as in machine-learned corrections.   Numerical experiments confirm the theory for a linear model and suggest that its main conclusions carry over to the nonlinear Lorenz '96 model, including for a correction learned by a neural network.</span> <span class="abstract-toggle" data-id="2611.11162">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2611.11162v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2611.11162v1) · [:material-content-copy: BibTeX](../../bibtex/2611.11162.bib){ .bibtex-link }
    { .paper-links }

-   #### Machine Learning Sensor Fusion for Water Vapor Radiometry based Tropospheric Delay Calibration { #2610.41052 }

    *T. K. Sridharan, Yoshiharu Asaki, Brian E. Svoboda* · Oct 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2610.41052">The next-generation Very Large Array (ngVLA) intends to use 22 GHz water vapor radiometry (WVR) to correct for tropospheric phase fluctuations in its high-frequency bands. However, current...</span><span class="abstract-full" id="full-2610.41052" hidden>The next-generation Very Large Array (ngVLA) intends to use 22 GHz water vapor radiometry (WVR) to correct for tropospheric phase fluctuations in its high-frequency bands. However, current delay-retrieval methods do not reach the required accuracy and reliability. As a remedy, we propose a machine-learning based retrieval concept and a preliminary architecture, framed as heterogeneous, multi-rate sensor fusion. Atmospheric reanalysis profiles and surface weather set the context in which per-antenna WVR spectra are used to estimate excess path by a Kalman filter whose parameters are learned from high-cadence calibrator phases. The method is being developed, with planned first validation on the 183 GHz WVR system of the Atacama Large Millimeter/submillimeter Array (ALMA).</span> <span class="abstract-toggle" data-id="2610.41052">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2610.41052v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2610.41052v1) · [:material-content-copy: BibTeX](../../bibtex/2610.41052.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=uncertainty-ensembles" data-tag="uncertainty-ensembles">Uncertainty & ensembles</a>
    { .paper-tags }

-   #### Covariance-Informed Ensemble Score Filtering: Embedding Localized Covariance Geometry into Score-Based Transport { #2610.32148 }

    *Siming Liang, Peter Jan van Leeuwen, Hristo G. Chipilski, Zezhong Zhang, Feng Bao, Guannan Zhang* · Oct 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2610.32148">Background-error covariance models are central to atmospheric data assimilation because they spread partial observational information across space, variables, and dynamically coupled scales. Ensemble...</span><span class="abstract-full" id="full-2610.32148" hidden>Background-error covariance models are central to atmospheric data assimilation because they spread partial observational information across space, variables, and dynamically coupled scales. Ensemble and variational methods exploit this covariance geometry efficiently, but their standard analysis formulations are largely built around Gaussian or locally quadratic approximations. Score-based ensemble filtering provides a framework for nonlinear distributional transport, but existing Ensemble Score Filter (EnSF) formulations lack an intrinsic covariance-mediated pathway for propagating likelihood information from observed to unobserved state components. We introduce a covariance-informed ensemble score filter (CI-EnSF) that embeds localized forecast-error covariance geometry directly into the forward diffusion and reverse transport. The proposed forward diffusion is covariance-shaped in standardized state space and becomes isotropic under the corresponding control-variable transformation. This covariance structure continuously propagates observational information from observed to unobserved state components throughout the reverse transport analysis trajectory. Experiments with Lorenz-96 and surface quasi-geostrophic (SQG) dynamics show a clear regime dependence. For linear observations, a well-tuned LETKF is more accurate, while CI-EnSF maintains stable cycling and effective covariance-mediated information propagation. Under strongly nonlinear observations and under climatological initialization, CI-EnSF achieves lower analysis error and greater cycling robustness than Gaussian ensemble benchmarks such as the LETKF, with improvements extending across spatial scales in the nonlinear SQG experiment. These results suggest that the principal benefit of CI-EnSF arises from combining nonlinear distributional transport with the mature covariance geometry used in conventional data assimilation.</span> <span class="abstract-toggle" data-id="2610.32148">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2610.32148v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2610.32148v1) · [:material-content-copy: BibTeX](../../bibtex/2610.32148.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=diffusion-flow-matching" data-tag="diffusion-flow-matching">Diffusion & flow matching</a> <a class="md-tag" href="/explore/?t=uncertainty-ensembles" data-tag="uncertainty-ensembles">Uncertainty & ensembles</a>
    { .paper-tags }

-   #### Accounting for model error in ensemble variational data assimilation through learned generative dynamics { #2610.17333 }

    *Marc Bocquet, Tobias S. Finn, Sibo Cheng* · Oct 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2610.17333">Many approaches have recently been proposed to combine data assimilation with machine learning for improved forecasts with geophysical models. Here, we focus on combining advanced sequential data...</span><span class="abstract-full" id="full-2610.17333" hidden>Many approaches have recently been proposed to combine data assimilation with machine learning for improved forecasts with geophysical models. Here, we focus on combining advanced sequential data assimilation schemes with a generative forecasting model which accounts for complex model errors. This generative model provides a stochastic approximation of the conditional distribution of the successor state given the current state. The proposed variational formulation is a novel one-step weak-constraint 4D-Var scheme in which a learned conditional stochastic forecast replaces the prescribed additive Gaussian model error representation. We derive and implement this formulation as an ensemble variational algorithm, the generative iterative ensemble Kalman filter (IEnKF-G), which generalises the iterative ensemble Kalman filter with additive Gaussian model error (IEnKF-Q). We extend the method to a smoother with an assimilation window spanning multiple time steps and propose a simplified variant.   The IEnKF-G is evaluated on a stochastic variant of the Lorenz 1963 model to assess its robustness. It is then tested on a multi-scale variant of the one-dimensional Lorenz 1996 model, in which the resolved variables are affected by model error originating from the hidden small-scale variables. The algorithm is then compared to an ensemble Kalman filter that adaptively mitigates model and sampling errors, and to the IEnKF-Q. The IEnKF-G is generally more accurate in the tested configurations, with substantial gains under partial observations and significant model error. This demonstrates the potential of generative data-driven models when paired with classical data assimilation methods, particularly when model error is substantial.</span> <span class="abstract-toggle" data-id="2610.17333">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2610.17333v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2610.17333v1) · [:material-content-copy: BibTeX](../../bibtex/2610.17333.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=uncertainty-ensembles" data-tag="uncertainty-ensembles">Uncertainty & ensembles</a>
    { .paper-tags }

-   #### The interface of data assimilation and machine learning { #2610.07496 }

    *Eviatar Bach* · Oct 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2610.07496">Data assimilation (DA) is the process of combining forecasts from a model with observations in order to optimally estimate the state of a system. This is critical for chaotic systems, such as the...</span><span class="abstract-full" id="full-2610.07496" hidden>Data assimilation (DA) is the process of combining forecasts from a model with observations in order to optimally estimate the state of a system. This is critical for chaotic systems, such as the atmosphere, since if observations are not continually assimilated the model will quickly lose skill. DA is routinely performed (usually every 6 hours) at operational forecasting centres around the world.   In this article we discuss the interface of machine learning (ML) and DA. This is still an emerging and quickly developing field, and this article tries to give an overview of some of the main topics and methods.</span> <span class="abstract-toggle" data-id="2610.07496">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2610.07496v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2610.07496v1) · [:material-content-copy: BibTeX](../../bibtex/2610.07496.bib){ .bibtex-link }
    { .paper-links }

-   #### LD-EnFF: Latent-Dynamics Ensemble Flow Filtering for Data Assimilation with Sparse Observations { #2610.04034 }

    *Ziyu Tian, Kaichen Shen, Wenbo Hao, Phillip Si, Peng Chen, Wei Zhu* · Oct 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2610.04034">Data assimilation combines model forecasts with noisy, incomplete observations to estimate the evolving state of a dynamical system. Existing methods face two compounding challenges: high-dimensional...</span><span class="abstract-full" id="full-2610.04034" hidden>Data assimilation combines model forecasts with noisy, incomplete observations to estimate the evolving state of a dynamical system. Existing methods face two compounding challenges: high-dimensional nonlinear dynamics make repeated forward simulation computationally expensive, while sparse observations provide limited direct information about the full state. To address these challenges, we propose the Latent-Dynamics Ensemble Flow Filter (LD-EnFF), a sequential Bayesian filtering framework that performs both forecast propagation and filtering updates in a compact latent space. LD-EnFF combines a latent dynamics surrogate for ensemble propagation with a variational autoencoder (VAE)-based observation model that evaluates a state-dependent observation likelihood in latent space. At each assimilation step, an ensemble filtering update based on flow matching uses the forecast ensemble and this likelihood to generate posterior samples, jointly updating latent states and uncertain parameters. This design avoids repeated full-state simulation during forecasting and full-field reconstruction during likelihood evaluation. LD-EnFF substantially outperforms a broad range of data assimilation algorithms on benchmarks spanning Kolmogorov flow, tsunami propagation, and atmospheric modeling, all featuring complex dynamics and sparse, noisy observations.</span> <span class="abstract-toggle" data-id="2610.04034">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2610.04034v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2610.04034v1) · [:material-content-copy: BibTeX](../../bibtex/2610.04034.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=diffusion-flow-matching" data-tag="diffusion-flow-matching">Diffusion & flow matching</a> <a class="md-tag" href="/explore/?t=uncertainty-ensembles" data-tag="uncertainty-ensembles">Uncertainty & ensembles</a>
    { .paper-tags }

-   #### A Unified Framework for Bayesian Data Assimilation with Generative Models and Observation Interpolants { #2610.03396 }

    *Nikolaj T. Mücke, Benjamin Sanderse* · Oct 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2610.03396">Bayesian data assimilation combines model forecasts with noisy observations, but sampling high-dimensional, non-Gaussian posteriors remains challenging. We introduce an observation-interpolant...</span><span class="abstract-full" id="full-2610.03396" hidden>Bayesian data assimilation combines model forecasts with noisy observations, but sampling high-dimensional, non-Gaussian posteriors remains challenging. We introduce an observation-interpolant framework that turns pretrained stochastic interpolant, flow matching, and diffusion models into posterior samplers without retraining. Conditioning the interpolant path on observations yields a shared likelihood-score correction to the drift or velocity, unifying stochastic and deterministic posterior sampling. The resulting SDEs and ODEs sample the exact posterior when the intermediate likelihood score is known. For practical computation, we approximate this score using a closed-form Gaussian surrogate with a bias-corrected mean and covariance inflated by the model's source covariance. Jacobian-free and ensemble-shared approximations make the method tractable in high dimensions. We evaluate the framework on linear-Gaussian dynamics, stochastic two-dimensional Navier-Stokes, and urban airflow with up to $O(10^4)$ degrees of freedom.</span> <span class="abstract-toggle" data-id="2610.03396">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2610.03396v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2610.03396v1) · [:material-content-copy: BibTeX](../../bibtex/2610.03396.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=diffusion-flow-matching" data-tag="diffusion-flow-matching">Diffusion & flow matching</a>
    { .paper-tags }

-   #### Benchmarking Generative Models for Weather Data Assimilation on Real Station Observations { #2610.00728 }

    *Ruizhe Huang, Qidong Yang, Jonathan Giezendanner, Sherrie Wang* · Oct 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2610.00728">Weather reanalysis products rely on computationally intensive numerical weather predictions followed by data assimilation that corrects the forecast toward observations. Deep generative models offer...</span><span class="abstract-full" id="full-2610.00728" hidden>Weather reanalysis products rely on computationally intensive numerical weather predictions followed by data assimilation that corrects the forecast toward observations. Deep generative models offer a cheaper alternative that shifts much of this cost from inference to offline training. However, existing generative approaches have been evaluated on synthetic observations or under different datasets and evaluation schemes, making it unclear which design choices actually improve real-world data assimilation. We present the first controlled benchmark of generative weather data assimilation on real weather station observations. Using 11,849 NOAA MADIS stations across the contiguous United States and four weather variables, we evaluate methods while holding the dataset, observation operator, and deep learning architecture fixed. The benchmark compares the major design choices, including diffusion versus flow matching, pixel versus latent-space formulations, and multiple inference-time conditioning strategies, against a classical 3D-Var baseline. The benchmark reveals three clear conclusions. First, learned generative priors outperform the Gaussian prior of 3D-Var (35.7% vs. 33.3% RMSE reduction over ERA5) despite using no ERA5 background field at inference. Second, full-gradient guidance consistently outperforms stop-gradient and initial-noise optimization. Third, other choices provide little measurable benefit: diffusion and flow matching perform nearly identically under matched conditions, and latent-space variable mixing does not help. We further evaluate both dense and sparse station settings and find advantages from generative AI and full-gradient guidance more pronounced under sparsity. Together, these results identify which components of generative weather data assimilation improve performance on real station observations and establish a standardized benchmark for future work.</span> <span class="abstract-toggle" data-id="2610.00728">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2610.00728v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2610.00728v1) · [:material-content-copy: BibTeX](../../bibtex/2610.00728.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=diffusion-flow-matching" data-tag="diffusion-flow-matching">Diffusion & flow matching</a> <a class="md-tag" href="/explore/?t=benchmarks-datasets" data-tag="benchmarks-datasets">Benchmarks & datasets</a> <a class="md-tag" href="/explore/?t=station-point" data-tag="station-point">Station / point</a>
    { .paper-tags }

-   #### A score-based particle flow filter for non-Gaussian data assimilation in high-dimensional chaotic systems { #2608.22454 }

    *Zheqi Shen, Youmin Tang, Yuewei Fang* · Aug 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2608.22454">Current particle flow filters rely on Gaussian prior assumptions that fail to capture the non-Gaussian attractor structure of chaotic systems. This study proposes a Score-based Particle Flow Filter...</span><span class="abstract-full" id="full-2608.22454" hidden>Current particle flow filters rely on Gaussian prior assumptions that fail to capture the non-Gaussian attractor structure of chaotic systems. This study proposes a Score-based Particle Flow Filter (Score-PFF) that replaces the parametric prior gradient with a neural network-learned score function via denoising score matching. This enables flexible characterization of multimodal, skewed, and complex prior distributions in chaotic dynamics. Pure prior adjustment experiments demonstrate correct gradient directions toward the attractor (26.9%-29.0% error reduction over Gaussian priors). Under linear observations, Score-PFF significantly outperforms both Gaussian PFF and EAKF (Cohen's d = 1.03 and 1.40), preserving non-Gaussian structure that EAKF progressively Gaussianizes. Under nonlinear observation operators, Score-PFF maintains robust performance with up to 60% RMSE reduction in strongly non-Gaussian regimes. On the 1000-dimensional Lorenz-96 system, Score-PFF achieves 49.5% RMSE reduction over PFF while reducing per-assimilation cost by replacing SVD-based covariance inversion with neural network inference. Score-PFF establishes a computationally tractable, non-Gaussian data assimilation framework suitable for high-dimensional geophysical systems.</span> <span class="abstract-toggle" data-id="2608.22454">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2608.22454v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2608.22454v1) · [:material-content-copy: BibTeX](../../bibtex/2608.22454.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=diffusion-flow-matching" data-tag="diffusion-flow-matching">Diffusion & flow matching</a>
    { .paper-tags }

-   #### Advanced Linear Algebra with Applications - Part I (Numerical linear algebra for PDEs, machine learning, and data assimilation) { #2608.21234 }

    *Victorita Dolean, Jemima Tabeart* · Aug 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2608.21234">These lecture notes form the first part of a master's-level course on advanced numerical linear algebra. Their aim is not only to present the classical algorithms, but to show why the subject has...</span><span class="abstract-full" id="full-2608.21234" hidden>These lecture notes form the first part of a master's-level course on advanced numerical linear algebra. Their aim is not only to present the classical algorithms, but to show why the subject has become considerably more central than it was a generation ago. Numerical linear algebra grew up alongside the numerical solution of partial differential equations, and for a long time that is where its large sparse systems came from. Ranking the nodes of a network, assimilating observations into a weather forecast, and fitting a model to a large noisy data set now lead to problems of the same kind: too large to factorise, structured, and accessible only through matrix-vector products. Strikingly few ideas are needed for all of them. Each chapter therefore develops a standard topic and then puts it to work outside its original setting. We treat norms, factorisations, conditioning and floating-point arithmetic; sparse matrices arising from finite differences, from graphs and from machine learning; stationary iterations and the smoothing property; the conjugate gradient and Lanczos methods, with spectral clustering and regularisation by early stopping; Arnoldi and GMRES, with PageRank and large least squares; and finally preconditioning, Schwarz domain decomposition and multigrid. We assume a first course in linear algebra. Every section closes with a summary of what should be retained and every chapter with exercises, several drawn from past examinations. Accompanying Python code reproduces the numerical illustrations.</span> <span class="abstract-toggle" data-id="2608.21234">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2608.21234v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2608.21234v1) · [:fontawesome-brands-github: Code](https://github.com/vicdolean/scicomp_examples) · [:material-content-copy: BibTeX](../../bibtex/2608.21234.bib){ .bibtex-link }
    { .paper-links }

-   #### Coupled multiscale paleoclimate reconstruction with four-dimensional variational data assimilation { #2608.19469 }

    *Zilu Meng, Gregory J. Hakim, Julien Emile-Geay, Tanaya Gondhalekar, Eric J. Steig* · Aug 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2608.19469">Paleoclimate archives extend climate knowledge beyond the instrumental era, registering different seasons, variables, time averages, and memory lengths. A longstanding problem is to integrate these...</span><span class="abstract-full" id="full-2608.19469" hidden>Paleoclimate archives extend climate knowledge beyond the instrumental era, registering different seasons, variables, time averages, and memory lengths. A longstanding problem is to integrate these heterogeneous sources of information within a unified methodology. Here we present a new data-assimilation framework, Last Millennium Reanalysis 4D-Var (LMR4D-Var), which reconstructs climate trajectories from these heterogeneous datasets while balancing errors in the model, observations, and initial conditions. We compare results using LMR4D-Var to assimilate proxies from PAGES2k, Temp12k, and borehole temperature profiles without treating them as instantaneous equivalents. Instrumental verification shows that LMR4D-Var achieves the highest skill compared with previous reconstructions. Borehole assimilation preserves skill against withheld annually resolved records, increases agreement between reconstructed 300--2000-m ocean heat content and independent estimates, and yields a cooler reconstructed Little Ice Age ocean. Results for Temp12k demonstrate assimilation of decadal-to-millennial records and the potential for Holocene and deeper-time applications with suitable emulators.</span> <span class="abstract-toggle" data-id="2608.19469">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2608.19469v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2608.19469v1) · [:material-content-copy: BibTeX](../../bibtex/2608.19469.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=benchmarks-datasets" data-tag="benchmarks-datasets">Benchmarks & datasets</a>
    { .paper-tags }

-   #### Benchmarking ConvLSTM for One-Day-Ahead IMDAA Rainfall-Field Prediction across Four Indian Cities { #2607.26581 }

    *Tanmay Ghosh, Shaurabh Anand, Rakesh Gomaji Nannewar, Nithin Nagaraj* · Jul 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2607.26581">Convolutional long short-term memory networks (ConvLSTMs) are widely used for precipitation forecasting, but most evidence for their performance comes from dense, high-frequency radar sequences. This...</span><span class="abstract-full" id="full-2607.26581" hidden>Convolutional long short-term memory networks (ConvLSTMs) are widely used for precipitation forecasting, but most evidence for their performance comes from dense, high-frequency radar sequences. This study tests whether convolutional recurrence improves one-day-ahead rainfall-field prediction on small daily reanalysis grids. Indian Monsoon Data Assimilation and Analysis (IMDAA) fields for June-September 1998-2020 were analysed for Bengaluru, Delhi, Kolkata and Mumbai. Ten naive, statistical, tree-based and neural approaches were compared using atmospheric-only and rainfall-history-plus-atmospheric inputs. Performance was assessed for complete fields, domain-mean rainfall, spatial anomalies and high-rainfall days.   ConvLSTM did not consistently outperform simpler alternatives. FC-LSTM produced the numerically lowest domain-mean rainfall error in Bengaluru, Kolkata and Mumbai, whereas persistence performed best in Delhi. ConvLSTM produced the numerically lowest spatial-anomaly error only in Mumbai, where rainfall fields showed greater short-term spatial continuity and rainfall-history inputs improved all three neural architectures. The difference between ConvLSTM and FC-LSTM was nevertheless small. Neural models underestimated rainfall magnitude and predicted too few threshold exceedances on high-rainfall days, while persistence achieved the highest detection performance in every city. Post-hoc analyses showed that the selected models were most sensitive to the latest input day, with broader recent-lag sensitivity in Mumbai. These findings show that gridded inputs alone do not justify ConvLSTM and that architecture choice should follow strong benchmarking across average, spatial and high-rainfall performance.</span> <span class="abstract-toggle" data-id="2607.26581">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2607.26581v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2607.26581v1) · [:material-content-copy: BibTeX](../../bibtex/2607.26581.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=recurrent-networks" data-tag="recurrent-networks">Recurrent networks</a> <a class="md-tag" href="/explore/?t=precipitation" data-tag="precipitation">Precipitation</a> <a class="md-tag" href="/explore/?t=daily" data-tag="daily">Daily</a>
    { .paper-tags }

-   #### Sparse Sensor Placement for Reducing Forecast Errors in Ensemble Kalman Filtering { #2606.27267 }

    *Takumi Saito, Shunji Kotsuki* · Jun 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2606.27267">Designing efficient observation networks for reducing forecast errors is a fundamental challenge in numerical weather prediction. Data-driven sparse sensor placement (SSP) and ensemble-based data...</span><span class="abstract-full" id="full-2606.27267" hidden>Designing efficient observation networks for reducing forecast errors is a fundamental challenge in numerical weather prediction. Data-driven sparse sensor placement (SSP) and ensemble-based data assimilation via the Ensemble Kalman Filter (EnKF) have each addressed this challenge independently, yet their mathematical connections have not been systematically formalized. This study presents a unified theoretical framework integrating SSP and EnKF through optimal experimental design, providing new theoretical and algorithmic results. While conventional SSP methods aim to reduce analysis errors, this study extends the SSP to target forecast error reduction by using a tangent linear model approximated by an ensemble forecast. We derive the Fisher information matrices in the ensemble and model spaces for the EnKF, and clarify the mathematical interpretations of A-, D-, and E-optimality in terms of forecast error reduction. A-optimality in the model space minimizes the mean forecast error variance; D-optimality is ill-defined in the model space due to rank deficiency and is therefore formulated in the ensemble space, where it maximizes the Shannon information content of assimilated observations; and E-optimality in the model space minimizes the worst-case forecast error variance. We further propose a fast greedy algorithm for selecting observation locations under A-optimality in the model space, avoiding matrix inversion at each greedy step and substantially reducing computational cost. Numerical experiments using the Lorenz-96 model support these theoretical findings. Among the three optimality criteria, A-optimality in the model space most consistently reduces forecast spread and root-mean-square error, and yields stable incremental improvements consistent with post-assimilation observation impact diagnostics.</span> <span class="abstract-toggle" data-id="2606.27267">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2606.27267v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2606.27267v1) · [:material-content-copy: BibTeX](../../bibtex/2606.27267.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=uncertainty-ensembles" data-tag="uncertainty-ensembles">Uncertainty & ensembles</a>
    { .paper-tags }

-   #### Uncertainty quantification via conformal prediction in data assimilation { #2606.27001 }

    *Catherine George, Alireza Javanmardi, Tijana Janjić, Eyke Hüllermeier* · Jun 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2606.27001">Quantifying the evolution of uncertainty is critical to both probabilistic forecasting and data assimilation in numerical weather prediction. In this study, we investigate the applicability of...</span><span class="abstract-full" id="full-2606.27001" hidden>Quantifying the evolution of uncertainty is critical to both probabilistic forecasting and data assimilation in numerical weather prediction. In this study, we investigate the applicability of conformal prediction (CP), a recent machine learning (ML) method, to quantify uncertainty in a controlled, idealized setting. We use the one dimensional modified shallow water model, designed to mimic the convective process. CP provides a set of possible outcomes with a chosen confidence level. Here, we compare and evaluate the average empirical coverage, the average interval length, miss low, miss high and average interval score loss (AISL) for three variants of CP, namely a) Standard CP, b) Normalized CP and c) Conformalized Quantile Regression. We further compare these CP-based uncertainty estimates with traditional ensemble-based measures such as standard deviation intervals and ensemble spread. In addition, we investigate the integration of CP-derived uncertainty within the data assimilation cycle through CP perturbations. Our results highlight the strengths and limitations of each approach, providing insight into the effectiveness of CP to complement common ensemble-based uncertainty quantification in simplified atmospheric models.</span> <span class="abstract-toggle" data-id="2606.27001">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2606.27001v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2606.27001v1) · [:material-content-copy: BibTeX](../../bibtex/2606.27001.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=uncertainty-ensembles" data-tag="uncertainty-ensembles">Uncertainty & ensembles</a>
    { .paper-tags }

-   #### Using Distributional Regression Networks to Retrieve Cloud Properties from Solar Satellite Channels for Data Assimilation { #2606.21294 }

    *Stefano Franzoni, Christopher Bülte, Leonhard Scheck, Christian Keil, George C. Craig* · Jun 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2606.21294">Satellite observations in the solar spectrum (including visible and near-infrared channels) offer high-resolution information on clouds and atmospheric properties valuable for data assimilation....</span><span class="abstract-full" id="full-2606.21294" hidden>Satellite observations in the solar spectrum (including visible and near-infrared channels) offer high-resolution information on clouds and atmospheric properties valuable for data assimilation. While forward operators for a direct assimilation of solar images have become available recently and a first visible channel is already used operationally, their assimilation remains challenging due to strong non-linearities, ambiguities and high inter-channel correlations. This study addresses two central questions: what is the potential impact of assimilating multiple solar channels jointly, and can observed reflectances be transformed into physically meaningful, uncertainty-quantified variables better suited to assimilation than the raw reflectances themselves? As a proof of concept, we assess the joint information content of six solar channels from the Flexible Combined Imager (FCI) onboard Meteosat Third Generation and introduce a novel "Backward Operator" (BO) for probabilistic retrievals of cloud-related variables. The BO is implemented in a machine learning approach as a distributional regression network that is trained on synthetic images from a NWP regional model run and produces multivariate Gaussian estimates of total optical thickness, column cloud fraction, ice fraction, and effective radii of water and ice. The BO predictions are unbiased and well-calibrated, with realistic, situation-dependent and non-trivial covariance structures. The retrieved variables can be overall usefully constrained. Despite strong inter-channel correlations, combining multiple channels yields substantial performance improvements. As the BO does not require prior information, is consistent with an existing forward operator, and yields cloud variables more linearly related to the NWP model state, assimilating these variables could be a viable alternative to direct reflectance assimilation.</span> <span class="abstract-toggle" data-id="2606.21294">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2606.21294v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2606.21294v1) · [:material-content-copy: BibTeX](../../bibtex/2606.21294.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=uncertainty-ensembles" data-tag="uncertainty-ensembles">Uncertainty & ensembles</a> <a class="md-tag" href="/explore/?t=regional" data-tag="regional">Regional</a>
    { .paper-tags }

-   #### Global kilometre-scale tropical cyclone inner-core vector winds from sparse scalar CYGNSS observations { #2605.18477 }

    *Xinhai Han, Xiaohui Li, Jingsong Yang, Zeyi Niu, Guoqi Han, Jiuke Wang, Wei Huang, Yunxia Zheng et al.* · May 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2605.18477">Tropical cyclone (TC) inner-core surface wind vectors underpin intensity forecasting and storm-surge prediction, yet direct observations remain scarce: routine aircraft reconnaissance is confined to...</span><span class="abstract-full" id="full-2605.18477" hidden>Tropical cyclone (TC) inner-core surface wind vectors underpin intensity forecasting and storm-surge prediction, yet direct observations remain scarce: routine aircraft reconnaissance is confined to the North Atlantic and Eastern Pacific and, even there, samples each storm only episodically. CYGNSS is the only satellite that penetrates heavy precipitation to measure inner-core surface winds, but delivers directionless scalar wind speeds and is assimilated by no operational analysis system. Here we show that the full 10 m vector wind field inside the TC inner core can be reconstructed globally at 1.5 km resolution from sparse CYGNSS scalar observations alone, by generalising score-based diffusion assimilation to a nonlinear observation operator and injecting three TC boundary-layer constraints; we further propose a CYGNSS-intrinsic Observation Coverage Sufficiency (OCS) criterion that flags reliable reconstructions without external references. Applied to 4,955 snapshots of 249 TCs across all six active basins (2020-2022), the reconstructions reduce systematic Vmax bias against IBTrACS best-track by ~79% and ~75% relative to ERA5 and CCMP. Independent Tail Doppler Radar validation (47 storms) yields a wind speed RMSE of 6.9 m/s on the 23 coverage-sufficient cases (7.5 m/s overall); ablation across the full sample shows that the physical constraints cut wind-direction RMSE by 60% without degrading speed accuracy. The framework further supports joint assimilation of heterogeneous observations: adding only 11 dropsonde vectors to CYGNSS for TC FIONA (2022) reduces the cross-eye profile RMSE by 42%, outlining a practical pathway for fusing CYGNSS with SFMR, SAR and scatterometer data. The result is a globally consistent, observation-anchored kilometre-scale description of TC inner-core vector winds across all six active basins, including those without routine aircraft reconnaissance.</span> <span class="abstract-toggle" data-id="2605.18477">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2605.18477v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2605.18477v1) · [:material-content-copy: BibTeX](../../bibtex/2605.18477.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=diffusion-flow-matching" data-tag="diffusion-flow-matching">Diffusion & flow matching</a> <a class="md-tag" href="/explore/?t=tropical-cyclones" data-tag="tropical-cyclones">Tropical cyclones</a> <a class="md-tag" href="/explore/?t=global" data-tag="global">Global</a> <a class="md-tag" href="/explore/?t=km-scale" data-tag="km-scale">Km-scale</a>
    { .paper-tags }

-   #### ForcingDAS: Unified and Robust Data Assimilation via Diffusion Forcing { #2605.14285 }

    *Yixuan Jia, Siyi Chen, Yida Pan, Xiao Li, Lianghe Shi, Chanyong Jung, Haijie Yuan, Ismail Alkhouri et al.* · May 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2605.14285">Data assimilation (DA) estimates the state of an evolving dynamical system from noisy, partial observations, and is widely used in scientific simulation as well as weather and climate science. In...</span><span class="abstract-full" id="full-2605.14285" hidden>Data assimilation (DA) estimates the state of an evolving dynamical system from noisy, partial observations, and is widely used in scientific simulation as well as weather and climate science. In practice, filtering methods rely on frame-to-frame transition models. However, these models are fragile when observations are non-Markovian (when they form only a partial slice of a higher-dimensional latent state as in real-world weather data): they tend to accumulate errors over long horizons. At the same time, learned DA methods typically commit to a single regime, either filtering (nowcasting, real-time forecasting) or smoothing (retrospective reanalysis), which splits what should be a shared prior across application-specific pipelines. To address both issues, we introduce ForcingDAS, a unified and robust DA framework. Built on Diffusion Forcing with an independent noise level assigned to each frame, ForcingDAS learns a joint-trajectory prior instead of frame-to-frame transitions. This allows it to capture long-horizon temporal dependencies and reduce error accumulation. In addition, the same trained model spans the full filtering to smoothing spectrum at inference time. Specifically, nowcasting, fixed-lag smoothing, and batch reanalysis are selected through the inference schedule alone, without retraining. We evaluate ForcingDAS on 2D Navier-Stokes vorticity, precipitation nowcasting, and global atmospheric state estimation. Across all settings, a single model is competitive with or outperforms both learned and classical baselines that are specialized for individual regimes, with the largest gains observed on real-world weather benchmarks.</span> <span class="abstract-toggle" data-id="2605.14285">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2605.14285v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2605.14285v1) · [:material-content-copy: BibTeX](../../bibtex/2605.14285.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=global" data-tag="global">Global</a>
    { .paper-tags }

-   #### Acceleration of horizontal numerical advection for atmospheric modeling through surrogate modeling with temporal coarse-graining { #2605.10956 }

    *Manho Park, Christopher V. Rackauckas, Christopher W. Tessum* · May 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2605.10956">Machine-learned surrogate modeling of advection may accelerate geoscientific models, but existing approaches have either achieved limited speedup or have sacrificed spatial resolution compared to the...</span><span class="abstract-full" id="full-2605.10956" hidden>Machine-learned surrogate modeling of advection may accelerate geoscientific models, but existing approaches have either achieved limited speedup or have sacrificed spatial resolution compared to the model they are trained to emulate. We developed a machine-learned solver that speeds up advection simulations without sacrificing spatial resolution through the use of temporal coarse-graining, where the model is trained to take larger integration steps than dictated by the Courant-Friedrich-Lewy (CFL) condition. Our solver framework includes a convolutional neural network that takes concentrations and CFL numbers as inputs and outputs mass flux. Our solvers emulate 10-day ground-level horizontal advection simulations with r$^2$ values against the baseline ranging from 0.60--0.98 with temporal coarsening factors of 4 to 32 times the baseline integration time step. Speed increases and accuracy decreases with increased coarsening, with $r^2 = 0.24$ in accuracy lost for every factor of 10 gained in speed, reaching a maximum 92$\times$ speedup while maintaining $r^2 = 0.60$. We deliberately trained our solvers only on January ground-level wind data to examine their ability to generalize across seasons and vertical heights. The 4$\times$-coarsened learned solver successfully reproduces simulations over 72 vertical levels. The 8$\times$--16$\times$ solvers (but not 32$\times$) emulate most vertical levels. The learned solvers also generalize well across seasons, except for instabilities in June and October. With additional fine-tuning, these learned solvers could be appropriate for operational use where trading accuracy for speed could be advantageous, such as in screening tools, in ensemble simulations, or with data assimilation.</span> <span class="abstract-toggle" data-id="2605.10956">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2605.10956v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2605.10956v1) · [:material-content-copy: BibTeX](../../bibtex/2605.10956.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=cnn-u-net" data-tag="cnn-u-net">CNN / U-Net</a>
    { .paper-tags }

-   #### Earth-o1: A Grid-free Observation-native Atmospheric World Model { #2605.06337 }

    *Junchao Gong, Kaiyi Xu, Wangxu Wei, Siwei Tu, Jingyi Xu, Zili Liu, Hang Fan, Zhiwang Zhou, Tao Han et al.* · May 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2605.06337">Despite the unprecedented volume of multimodal data provided by modern Earth observation systems, our ability to model atmospheric dynamics remains constrained. Traditional modeling frameworks force...</span><span class="abstract-full" id="full-2605.06337" hidden>Despite the unprecedented volume of multimodal data provided by modern Earth observation systems, our ability to model atmospheric dynamics remains constrained. Traditional modeling frameworks force heterogeneous measurements into predefined spatial grids, inherently limiting the full exploitation of raw sensor data and creating severe computational bottlenecks. Here we present Earth-o1, an observation-native atmospheric world model that overcomes these structural limitations. Rather than relying on conventional atmospheric dynamical modeling systems or traditional data assimilation, Earth-o1 directly learns the continuous, three-dimensional physical evolution of the Earth system from ungridded observational data. By integrating diverse sensor inputs into a unified, grid-free dynamical field, the model autonomously advances the atmospheric state in space and time. We show that this fundamentally distinct paradigm enables direct, real-time forecasting and cross-sensor inference without the overhead of explicit numerical solvers. In hindcast evaluations, Earth-o1 achieves surface forecast skill comparable to the operational Integrated Forecasting System (IFS). These results establish that continuous, observation-driven world models -- a new class of fully observation-native geophysical simulators -- can match the fidelity of established physical frameworks, providing a scalable data-driven foundation for a digital twin of the Earth.</span> <span class="abstract-toggle" data-id="2605.06337">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2605.06337v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2605.06337v1) · [:material-content-copy: BibTeX](../../bibtex/2605.06337.bib){ .bibtex-link }
    { .paper-links }

-   #### The Physical Limit of Neural Hypoxia Detection in the Black Sea from Satellite Observations { #2604.25608 }

    *Victor Mangeleer, Luc Vandenbulcke, Marilaure Grégoire, Gilles Louppe* · Apr 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2604.25608">Coastal hypoxia (O_2 < 63 [mmol / m^3]) threatens ocean health worldwide. On continental shelves, summer stratification prevents bottom oxygen consumed by respiration from being renewed, making...</span><span class="abstract-full" id="full-2604.25608" hidden>Coastal hypoxia (O_2 < 63 [mmol / m^3]) threatens ocean health worldwide. On continental shelves, summer stratification prevents bottom oxygen consumed by respiration from being renewed, making monitoring essential to protect vulnerable ecosystems and reduce biodiversity loss. Although satellite observations are increasingly available, their potential to infer subsurface oxygen remains largely unexplored. This can be framed as a Bayesian inverse problem relating surface observations to the complete Black Sea states. Here, we solve it using a deep generative neural network trained on numerical model outputs, providing a tractable and computationally efficient approximation of the true posterior distribution of sea states. We find that accurate state estimation is limited to the mixed layer, because its homogeneity makes surface conditions representative of subsurface states. During summer, we detect 38% of all hypoxic events shelf-wide with a precision of 47%. Improving results will likely require longer assimilation windows or sub-surface observations.</span> <span class="abstract-toggle" data-id="2604.25608">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2604.25608v2) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2604.25608v2) · [:material-content-copy: BibTeX](../../bibtex/2604.25608.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=global" data-tag="global">Global</a> <a class="md-tag" href="/explore/?t=regional" data-tag="regional">Regional</a>
    { .paper-tags }

-   #### Uncertainty-Aware Spatiotemporal Super-Resolution Data Assimilation with Diffusion Models { #2604.21180 }

    *Aditya Sai Pranith Ayapilla, Kazuya Miyashita, Yuki Yasuda, Ryo Onishi* · Apr 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2604.21180">Data assimilation (DA) improves prediction of chaotic systems by combining model forecasts with sparse, noisy observations. Many DA methods are inherently probabilistic, but accurate probabilistic DA...</span><span class="abstract-full" id="full-2604.21180" hidden>Data assimilation (DA) improves prediction of chaotic systems by combining model forecasts with sparse, noisy observations. Many DA methods are inherently probabilistic, but accurate probabilistic DA is often computationally expensive because it requires repeated high-resolution (HR) forecasts and large ensembles. In this study, we develop DiffSRDA, a probabilistic spatiotemporal super-resolution data assimilation framework based on denoising diffusion models, and evaluate it on an idealized barotropic ocean jet instability testbed. DiffSRDA is trained offline to generate short HR analysis windows conditioned on (i) a time series of low-resolution (LR) forecast frames and (ii) sparse HR observations. Repeated reverse diffusion sampling then produces an ensemble of HR analyses, providing both point estimates and uncertainty information. Despite relying only on low-cost LR forecasts, DiffSRDA achieves reconstruction quality close to that of an Ensemble Kalman Filter (EnKF) driven by HR forecasts, while improving over deterministic CNN-based SRDA baselines. The sampled ensemble also yields physically meaningful uncertainty patterns, with spread concentrated in dynamically active regions similarly to EnKF. A key practical result is that accurate base DiffSRDA cycling does not require long reverse chains: most of the full-chain accuracy is retained with only a few reverse steps, making diffusion-based SRDA practical for repeated cycling. Finally, by exploiting the score-based structure of diffusion sampling, we demonstrate training-free observation-consistency guidance for deployment-time sensor-layout shifts, enabling improved use of changed observation configurations without retraining. Overall, diffusion models provide a practical, uncertainty-aware, and computationally efficient approach for spatiotemporal SRDA in chaotic fluid flows.</span> <span class="abstract-toggle" data-id="2604.21180">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2604.21180v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2604.21180v1) · [:material-content-copy: BibTeX](../../bibtex/2604.21180.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=diffusion-flow-matching" data-tag="diffusion-flow-matching">Diffusion & flow matching</a> <a class="md-tag" href="/explore/?t=uncertainty-ensembles" data-tag="uncertainty-ensembles">Uncertainty & ensembles</a> <a class="md-tag" href="/explore/?t=efficiency" data-tag="efficiency">Efficiency</a>
    { .paper-tags }

-   #### Deep-Learned Observation Operators for Artificial Intelligence Weather Forecasting Models { #2604.00082 }

    *Kelsey Lieberman, Laura Slivinski, Matt Bender, Chris Miller, Josh DaRosa, Nick Krall et al.* · Apr 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2604.00082">Satellite observation operators play an essential role in atmospheric data assimilation by translating model state variables into observation space. Previous work has shown that deep-learned...</span><span class="abstract-full" id="full-2604.00082" hidden>Satellite observation operators play an essential role in atmospheric data assimilation by translating model state variables into observation space. Previous work has shown that deep-learned emulators can effectively predict the outputs of classic observation operators, like the Community Radiative Transfer Model (CRTM), with reduced inference time. This study expands previous work to show the potential for integrating observation operators into artificial intelligence (AI) weather forecasting models. Specifically, this study shows that (1) deep-learned models can effectively predict the innovations (or differences between the simulated and observed radiances) used by data assimilation models and (2) deep-learned observation models suffer only minor degradations in performance when the model state is represented with fewer vertical levels, as is commonly used by AI forecasting models. Experiments were performed using the Unified Forecast System (UFS) replay dataset, including Gridpoint Statistical Interpolation (GSI) observational data for the Advanced Technology Microwave Sounder (ATMS) sensor from 2022 and 2023. Code is available at https://github.com/mitre/deep-obs.</span> <span class="abstract-toggle" data-id="2604.00082">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2604.00082v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2604.00082v1) · [:fontawesome-brands-github: Code](https://github.com/mitre/deep-obs) · [:material-content-copy: BibTeX](../../bibtex/2604.00082.bib){ .bibtex-link }
    { .paper-links }

-   #### Self-Organizing Score-based Data Assimilation { #2603.28048 }

    *Yuma Yamaoka, Seiichi Uchida, Shoji Toyota* · Mar 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2603.28048">A state-space model is a statistical framework for inferring latent states from observed time-series data. However, inference with nonlinear and high-dimensional state-space models remains...</span><span class="abstract-full" id="full-2603.28048" hidden>A state-space model is a statistical framework for inferring latent states from observed time-series data. However, inference with nonlinear and high-dimensional state-space models remains challenging. To this end, an approach based on diffusion models-a powerful class of deep generative models-has been developed, known as Score-based Data Assimilation (SDA). However, SDA cannot be directly applied when the latent-state transition depends on unknown parameters that must be inferred jointly with the latent states. To overcome this limitation, we propose a framework that enables SDA to handle latent states with unknown parameters. A key feature of the proposed method is the incorporation of the self-organization technique, which has been used in classical state-space modeling for the joint estimation of latent states and parameters. By integrating this classical technique into modern SDA, our method enables joint inference of latent states and unknown parameters while maintaining the high training efficiency of SDA. The effectiveness of the proposed approach is validated through numerical experiments on dynamical systems arising in neuroscience and atmospheric science. In addition, its scalability is demonstrated using a high-dimensional Kolmogorov flow, with the data dimension on the order of several hundred thousand.</span> <span class="abstract-toggle" data-id="2603.28048">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2603.28048v2) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2603.28048v2) · [:material-content-copy: BibTeX](../../bibtex/2603.28048.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=diffusion-flow-matching" data-tag="diffusion-flow-matching">Diffusion & flow matching</a>
    { .paper-tags }

</div>

<nav class="pager" markdown="span">**1** [2](2.md) [3](3.md) [Older :material-arrow-right:](2.md){ .pager-step }</nav>

