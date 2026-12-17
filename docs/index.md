---
hide:
  - navigation
  - toc
title: weatherml
---

A collection of papers on AI for weather forecasting, climate modelling and atmospheric science.

<p class="page-meta" markdown="span">1753 papers · updated 2026-12-17 · <a href="feed.xml">:material-rss: RSS</a> · <a href="all_papers.bib" download>:material-download: BibTeX</a> · <a href="https://github.com/weatherml/weatherml.github.io/issues/new?template=suggest-paper.yml">:material-plus: Suggest a paper</a></p>

## Browse by Topic

<div class="grid cards topics" markdown>

-   [Global Models](papers/global-models/index.md) <span class="topic-count">424</span>
-   [Regional Models](papers/regional-models/index.md) <span class="topic-count">75</span>
-   [Nowcasting](papers/nowcasting/index.md) <span class="topic-count">117</span>
-   [Downscaling](papers/downscaling/index.md) <span class="topic-count">113</span>
-   [Post-processing](papers/post-processing/index.md) <span class="topic-count">30</span>
-   [Data Assimilation](papers/data-assimilation/index.md) <span class="topic-count">87</span>
-   [Climate Modeling](papers/climate-modeling/index.md) <span class="topic-count">332</span>
-   [Hydrology](papers/hydrology/index.md) <span class="topic-count">41</span>
-   [Ocean & Sea Ice](papers/ocean-sea-ice/index.md) <span class="topic-count">98</span>
-   [Air Quality & Composition](papers/air-quality-composition/index.md) <span class="topic-count">81</span>
-   [Remote Sensing](papers/remote-sensing/index.md) <span class="topic-count">117</span>
-   [Other](papers/other/index.md) <span class="topic-count">238</span>

</div>

## Recent Additions

<div class="grid cards" markdown data-search-exclude>

-   #### Context-conditioned reinforcement learning for greenhouse climate control: When does conditioning on physical coefficients help? { #2612.26788 }

    *Gürkan Soykan, Önder Babur, Qingzhi Liu, Bedir Tekinerdogan* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.26788">Greenhouses differ in physical coefficients that are largely constant within a season, so a controller trained for one greenhouse faces different dynamics in another. Single-glass covers, for...</span><span class="abstract-full" id="full-2612.26788" hidden>Greenhouses differ in physical coefficients that are largely constant within a season, so a controller trained for one greenhouse faces different dynamics in another. Single-glass covers, for instance, can have two to three times the heat-transfer coefficient of double-glass covers. Reinforcement learning studies that vary these coefficients treat them as parametric uncertainty and mostly resample them at every step without supplying their values to the policy. It remains unclear for which coefficients a policy gains from receiving the value as context, and whether the gain depends on how the coefficient varies. In a simulated lettuce greenhouse, we ranked its seven greenhouse coefficients with a model-based screen before training soft actor-critic policies with or without each coefficient in their observation. Conditioning gave a detectable return gain only for the two coefficients ranked highest, the cover heat-transfer coefficient and the radiative heat load. The cover coefficient was fixed within a season or resampled at every step, and evaluation used held-out weather years. With the coefficient fixed within a season, conditioning raised profit by 0.47 EUR m$^{-2}$ per season, mainly through 8% lower heating cost. With per-step resampling, conditioning made no statistically significant difference to profit. An online estimate from routine measurements kept profit statistically equivalent to that with the true value, whereas a policy receiving six hours of observations did not. For a policy that transfers between greenhouses without retraining, these simulation results suggest selecting the coefficient before training from the greenhouse model and holding it fixed within each training season.</span> <span class="abstract-toggle" data-id="2612.26788">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.26788v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.26788v1) · [:fontawesome-brands-github: Code](https://github.com/gsoykan/context-conditioned-greenhouse-rl) · [:material-content-copy: BibTeX](bibtex/2612.26788.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=reinforcement-learning" data-tag="reinforcement-learning">Reinforcement learning</a>
    { .paper-tags }

-   #### Technical overview and architecture of the FastNet Machine Learning weather prediction model, version 2.0 (global deterministic) { #2612.26768 }

    *Evangeline Corcoran, Simon Boardman, Matthew Burnand, Carlo Cafaro, James Chappell, Eric G. Daub et al.* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.26768">Machine learning weather prediction (MLWP) models can rival physics-based forecasts at a fraction of the computational cost, but they tend to smooth out small-scale structure and damp extremes, and...</span><span class="abstract-full" id="full-2612.26768" hidden>Machine learning weather prediction (MLWP) models can rival physics-based forecasts at a fraction of the computational cost, but they tend to smooth out small-scale structure and damp extremes, and efforts to address this, including in our own FastNet v1.1, have typically combined several specialised loss terms, each of which adds tuning effort and training cost. Here we present FastNet version 2.0, a global medium-range MLWP model developed jointly by the Alan Turing Institute and the Met Office. FastNet v2.0 uses a graph-transformer encode-process-decode architecture to produce deterministic 10-day forecasts at N320 ($\approx$31\,km) resolution, and now also predicts total precipitation, convective precipitation and vertical velocity. Its central change is a single scale-aware training loss based on the dual-tree complex wavelet transform. This one objective does the work of the specialised loss terms that FastNet v1.1 used to reduce high-wind-speed errors and mesh-scale artefacts: adding those terms back gives little or no improvement in headline metrics, while increasing training cost by about 45%. On 2023 forecasts not seen in training, regridded to 1.5°, FastNet v2.0 substantially outperforms v1.1, with the largest gains for geopotential height and upper-level fields, although 2-metre temperature skill is reduced. Relative to the operational Met Office Unified Model (UM) Global Model forecast, it achieves approximately 13% lower root mean square error (RMSE) on average when FastNet v2.0 is verified against ERA5 and UM Global forecast is verified against its own analyses. FastNet v2.0 is simpler, cheaper to train and more skilful than its predecessor, and is the foundation for the FastNet ensemble and regional forecasting models now in development</span> <span class="abstract-toggle" data-id="2612.26768">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.26768v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.26768v1) · [:material-content-copy: BibTeX](bibtex/2612.26768.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=transformers" data-tag="transformers">Transformers</a> <a class="md-tag" href="/explore/?t=precipitation" data-tag="precipitation">Precipitation</a> <a class="md-tag" href="/explore/?t=global" data-tag="global">Global</a>
    { .paper-tags }

-   #### Forecasting rapid intensity changes and inner-core evolution in tropical cyclones { #2612.26315 }

    *Xinhai Han, Zeyi Niu, Wei Huang, Sirong Huang, Haofei Sun, Zhaoyang Huo, Jiuke Wang, Guoqi Han et al.* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.26315">How well can forecasts capture rapid changes in tropical cyclone intensity and the accompanying evolution of the inner core? HITStorm, a data-driven nested model, advances wind and thermodynamic...</span><span class="abstract-full" id="full-2612.26315" hidden>How well can forecasts capture rapid changes in tropical cyclone intensity and the accompanying evolution of the inner core? HITStorm, a data-driven nested model, advances wind and thermodynamic fields on a 2-km storm-following grid for up to 72 h, using Hurricane Analysis and Forecast System (HAFS) analyses and guidance from a single Global Forecast System (GFS) forecast cycle. Across seven basins, verification against agency records in the International Best Track Archive for Climate Stewardship (IBTrACS) shows that HITStorm reduces mean absolute errors in maximum wind speed and radius of maximum wind by 15.5% and 20.8%, respectively, relative to same-initialisation HAFS forecasts over 6-72 h. For 44 tropical cyclone lifecycles, its critical success indices for rapid intensification and rapid weakening are 2.8 and 1.9 times those of GFS, respectively. Against HAFS analyses at the forecast valid times, mean field errors over 6-72 h are lower than those of both forecast systems for all 24 output channels. Independent satellite and airborne radar observations show reductions relative to GFS in radial wind-profile error of 45% near the surface and 47-50% at three levels between 850 and 500 hPa. These results show that a globally guided regional forecast can capture rapid intensity changes while resolving how wind speed varies with distance from the eye at multiple levels.</span> <span class="abstract-toggle" data-id="2612.26315">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.26315v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.26315v1) · [:material-content-copy: BibTeX](bibtex/2612.26315.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=tropical-cyclones" data-tag="tropical-cyclones">Tropical cyclones</a> <a class="md-tag" href="/explore/?t=evaluation" data-tag="evaluation">Evaluation</a> <a class="md-tag" href="/explore/?t=global" data-tag="global">Global</a> <a class="md-tag" href="/explore/?t=regional" data-tag="regional">Regional</a> <a class="md-tag" href="/explore/?t=km-scale" data-tag="km-scale">Km-scale</a>
    { .paper-tags }

-   #### DeepRisk: An end-to-end AI framework linking climate model output to asset-level infrastructure risk { #2612.26174 }

    *Moein Darman, Sena Mursel, Rohit Vuppala, Subhashis Hazarika, Hon Yung Wong, Sushreyo Misra et al.* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.26174">Climate risk assessments for infrastructure chain a climate model, a downscaling method, and a damage model, where each component is validated on its own. Whether this guarantees a reliable risk...</span><span class="abstract-full" id="full-2612.26174" hidden>Climate risk assessments for infrastructure chain a climate model, a downscaling method, and a damage model, where each component is validated on its own. Whether this guarantees a reliable risk estimate remains untested. Here, we introduce DeepRisk, an end-to-end framework that projects climate model outputs to about 25~km with a diffusion model and to about 3~km over the contiguous United States with a Transformer-based regression model, and to heat and pluvial-flood risk for the roads, bridges, and railways of Galveston County, Texas, where precipitation is converted to inundation depth by a physics-based hydrodynamic flood model. We apply it to the physics-based Community Earth System Model and to two artificial intelligence climate emulators, LUCIE-3D and ACE2, under control forcing and a uniform 4~K increase in sea surface temperature. Under control forcing, the downscaled temperature fields of all models agree with reanalysis and the heat-risk estimates agree with each other. Yet under ocean warming, with identical downscaling and risk models, the physics-based model warms the region, one emulator barely responds, and the other cools. The change in expected downtime differs in sign across models for both hazards, while a regional precipitation bias in one emulator grows into a sixfold difference in baseline flood risk. Differences that are small or invisible in each component are amplified along the chain. Component-level accuracy therefore does not determine the accuracy of a risk estimate, and climate risk pipelines must be evaluated end to end, on the asset-level quantity that informs the decision.</span> <span class="abstract-toggle" data-id="2612.26174">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.26174v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.26174v1) · [:material-content-copy: BibTeX](bibtex/2612.26174.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=diffusion-flow-matching" data-tag="diffusion-flow-matching">Diffusion & flow matching</a> <a class="md-tag" href="/explore/?t=transformers" data-tag="transformers">Transformers</a> <a class="md-tag" href="/explore/?t=extremes" data-tag="extremes">Extremes</a>
    { .paper-tags }

-   #### From Prediction to Discovery: Learning Climate Teleconnections with Graph-Guided State Space Models { #2612.24319 }

    *Kexuan Zhang, Feini Huang, Paolo Frazzetto, Gustau Camps-Valls, Yang Tang, Juergen Kurths* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.24319">Climate teleconnections play a fundamental role even in shaping regional climate variability, yet identifying physically meaningful interactions between geographically distant regions remains a...</span><span class="abstract-full" id="full-2612.24319" hidden>Climate teleconnections play a fundamental role even in shaping regional climate variability, yet identifying physically meaningful interactions between geographically distant regions remains a longstanding challenge. Conventional correlation-based approaches often overlook nonlinear and directional climate dependencies, whereas deep learning models provide a powerful alternative for learning complex spatiotemporal interactions from data. We propose ClimFlow, a graph-guided state-space framework that reformulates complementary physical graphs of geographic proximity and atmospheric moisture transport as topology-aware ordering policies for selective state-space models. Building upon a trained forecasting model, we further develop a directional counterfactual intervention framework to quantify directed regional influences and identify model-implied directional teleconnections. Experiments on 46 IPCC AR6 land regions demonstrate that ClimFlow consistently outperforms representative GNN- and Transformer-based forecasting baselines. Beyond forecasting, the proposed model-based counterfactual analysis recovers established teleconnection pathways linking the Amazon, Southern Africa, the Middle East, and the South Asia-Tibetan Plateau region, while revealing shared patterns of remote land-atmosphere feedback and potential cascading climate interactions. These findings highlight the potential of ClimFlow as a physically informed hypothesis-generation framework for exploring global climate interactions, bridging predictive modeling and scientific discovery.</span> <span class="abstract-toggle" data-id="2612.24319">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.24319v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.24319v1) · [:material-content-copy: BibTeX](bibtex/2612.24319.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=global" data-tag="global">Global</a> <a class="md-tag" href="/explore/?t=regional" data-tag="regional">Regional</a>
    { .paper-tags }

-   #### AlphaCast: A Diffusion-Based Probabilistic Weather Forecasting System { #2612.23267 }

    *Gyeonghoon Ko, Yegon Kim, Jeongjun Lee, Giung Nam, Sunyoung Kim, Jeong Hoon Cho, Hyesook Lee et al.* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.23267">We present AlphaCast, a diffusion-based probabilistic weather forecasting system developed from GenCast. AlphaCast-v0 implements the reference forecasting task in PyTorch with block-wise sparse...</span><span class="abstract-full" id="full-2612.23267" hidden>We present AlphaCast, a diffusion-based probabilistic weather forecasting system developed from GenCast. AlphaCast-v0 implements the reference forecasting task in PyTorch with block-wise sparse attention, while AlphaCast-v1 increases processor capacity, expands the variable set, jointly predicts 6- and 12-h states, and changes fine-tuning loss weights. We pool complete forecast trajectories from separately trained models, combining stochastic variability within models with differences between their predictive distributions. We also adapt AlphaCast-v1 to operational GDAPS-KIM analyses and introduce a joint global--regional architecture that couples separate grid--mesh transfers through a shared processor, forecasting globally at \(0.25^\circ\) and over East Asia at \(0.125^\circ\). On 24 ERA5 initialization dates from the 2019 validation year, v1 achieves mean relative reductions of 3.0% in ensemble-mean root-mean-square error and 3.7% in continuous ranked probability score against v0, averaged over 83 shared non-precipitation channels and 30 common 12-h lead times. These gains accompany greater underdispersion at short lead times. Three-model v1 pools reduce underdispersion and improve day-5 scores for four representative variables in both 2019 and 2023 with 50 members in total. KIM adaptation reduces errors associated with dataset mismatch; day-5 scores remain higher than with ERA5 training and evaluation, possibly reflecting the shorter KIM fine-tuning record. The regional branch reduces wind and temperature errors in the tested fine-scale band relative to the same forecasts reconstructed from a \(0.25^\circ\) grid.</span> <span class="abstract-toggle" data-id="2612.23267">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.23267v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.23267v1) · [:material-content-copy: BibTeX](bibtex/2612.23267.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=diffusion-flow-matching" data-tag="diffusion-flow-matching">Diffusion & flow matching</a> <a class="md-tag" href="/explore/?t=uncertainty-ensembles" data-tag="uncertainty-ensembles">Uncertainty & ensembles</a> <a class="md-tag" href="/explore/?t=global" data-tag="global">Global</a> <a class="md-tag" href="/explore/?t=regional" data-tag="regional">Regional</a> <a class="md-tag" href="/explore/?t=quarter-degree" data-tag="quarter-degree">0.25°</a>
    { .paper-tags }

-   #### AnaMorph: Efficient Analog-Initialized Latent Transport for Probabilistic Downscaling across Regional Domains { #2612.23252 }

    *Ophélia Miralles, John Bjørnar Bremnes, Aram Farhad Shafiq Salihi* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.23252">Operational global forecasts preserve synoptic evolution but do not resolve kilometer- scale regional structure. We introduce AnaMorph, an analog-initialized transport model that retrieves complete...</span><span class="abstract-full" id="full-2612.23252" hidden>Operational global forecasts preserve synoptic evolution but do not resolve kilometer- scale regional structure. We introduce AnaMorph, an analog-initialized transport model that retrieves complete historical regional residuals from similar global states and adapts them to the current conditions. Atmospheric residuals are represented on a compressed latent space, where the generative model is trained, then a shared decoder reconstructs fields on the native grid using high-resolution terrain and land-cover information, including elevation, roughness, water, vegetation and urban fractions. We train the same model over several regional analysis datasets across Europe with different geometries, resolutions and update frequencies. Individual members sampled from the analog bank recover organized frontal, orographic and convective structures while remaining consistent with the large-scale circulation. The complete training chain uses 3840 GPU-hours over approximately 30 accumulated hours of wall time, and a 20-member regional ensemble takes less than five minutes to generate on one GPU. AnaMorph provides a fast route from operational global forecasts to probabilistic, analysis-like regional fields across heterogeneous European domains.</span> <span class="abstract-toggle" data-id="2612.23252">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.23252v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.23252v1) · [:material-content-copy: BibTeX](bibtex/2612.23252.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=uncertainty-ensembles" data-tag="uncertainty-ensembles">Uncertainty & ensembles</a> <a class="md-tag" href="/explore/?t=global" data-tag="global">Global</a> <a class="md-tag" href="/explore/?t=regional" data-tag="regional">Regional</a>
    { .paper-tags }

-   #### Nowsemble: Multimodal precipitation ensemble nowcasting with autocorrelated noise { #2612.22169 }

    *Oph{é}lia Miralles, Håvard Homleid Haugen, M{á}t{é} Mile, Christoffer Artturi Elo, Ivar Seierstad et al.* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.22169">We present Nowsemble, a multimodal graph neural network that generates distinct precipitation scenarios every five minutes for two hours over the Nordic radar domain. The model uses raw radar and...</span><span class="abstract-full" id="full-2612.22169" hidden>We present Nowsemble, a multimodal graph neural network that generates distinct precipitation scenarios every five minutes for two hours over the Nordic radar domain. The model uses raw radar and station observations as separate inputs and a station-adjusted radar archive as its precip- itation target. Nowsemble blends these observations with recent lightning strike counts and the latest analysis from the MetCoOp Ensemble Prediction System (MEPS). This paper extends our earlier multimodal nowcasting study by carrying stochastic state through successive forecast calls. Each member retains a spatially shared processor perturbation, while a correlated decoder state and absolute lead information allow its precipitation field to evolve. A temporal loss matches observed changes across forecast blocks. The resulting members retain organised rain areas while develop- ing different extents and intensities through the two-hour forecast. Local cases show Nowsemble capturing wet and dry areas missed by operational radar advection. Across 91 test initialisations, individual members generally improve the spatial skill of light-to-moderate precipitation relative to advection. Ensemble spread increases with lead time, although the forecasts remain slightly underdispersed.</span> <span class="abstract-toggle" data-id="2612.22169">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.22169v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.22169v1) · [:material-content-copy: BibTeX](bibtex/2612.22169.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=graph-neural-networks" data-tag="graph-neural-networks">Graph neural networks</a> <a class="md-tag" href="/explore/?t=precipitation" data-tag="precipitation">Precipitation</a> <a class="md-tag" href="/explore/?t=uncertainty-ensembles" data-tag="uncertainty-ensembles">Uncertainty & ensembles</a>
    { .paper-tags }

-   #### Mars-ENS: a lightweight ensemble model for probabilistic weather and dust forecasts on Mars { #2612.20405 }

    *Minjong Cheon* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.20405">Weather forecasts are needed for the entry, descent, landing and surface operations of Mars missions, and airborne dust is the leading hazard. However, machine-learning emulators trained on Mars...</span><span class="abstract-full" id="full-2612.20405" hidden>Weather forecasts are needed for the entry, descent, landing and surface operations of Mars missions, and airborne dust is the leading hazard. However, machine-learning emulators trained on Mars reanalyses have so far been deterministic, and their dust forecasts have not been shown to improve on persistence. Here we develop Mars-ENS, a lightweight ensemble model with 20 million parameters, which is trained on the OpenMARS reanalysis to predict winds and temperature on 35 levels, surface pressure, surface temperature, CO2 ice and the column dust optical depth up to 10 sols ahead. In two Mars years that were not used during development (1,062 forecasts of 50 members), the ensemble mean of Mars-ENS has a lower root-mean-square error than persistence and climatology baselines in 95% of all combinations of variable and lead time; the surface pressure error is 3.1 Pa at 1 sol and 8.5 Pa at 10 sols. Against a spherical Fourier neural operator and a U-Net trained on the same data, the error is lower in 96% and 99.9% of the combinations. Its probabilistic forecasts of dust growth reach areas under the ROC curve of 0.74-0.85. Prescribed-dust and leave-one-storm-out experiments on global dust storms show that Mars-ENS reproduces the atmospheric response to the 2018 storm once the dust is given, with errors 18-33% lower in the free atmosphere, and that the growth of a global storm is forecast only for storms contained in the training years. A sparse autoencoder traces this forecast growth to ten of 2,048 internal features of the network, some of which are active only in the year of a training storm. Mars-ENS thus provides a probabilistic reference for weather prediction on Mars that can be trained in less than eight hours on one graphics processing unit (GPU).</span> <span class="abstract-toggle" data-id="2612.20405">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.20405v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.20405v1) · [:material-content-copy: BibTeX](bibtex/2612.20405.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=neural-operators" data-tag="neural-operators">Neural operators</a> <a class="md-tag" href="/explore/?t=cnn-u-net" data-tag="cnn-u-net">CNN / U-Net</a> <a class="md-tag" href="/explore/?t=uncertainty-ensembles" data-tag="uncertainty-ensembles">Uncertainty & ensembles</a> <a class="md-tag" href="/explore/?t=efficiency" data-tag="efficiency">Efficiency</a>
    { .paper-tags }

-   #### Sudden Stratospheric Warming Dynamics, Predictability, and Downward Coupling in a Global Ensemble AI Weather Model { #2612.19357 }

    *Tianyi Xiong, Haonan Chen, Jingyin Tang, Warwick Norton* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.19357">Sudden stratospheric warmings (SSWs) disrupt the wintertime polar vortex and can affect surface weather for several weeks. Although AI weather models now perform well at medium range, recent...</span><span class="abstract-full" id="full-2612.19357" hidden>Sudden stratospheric warmings (SSWs) disrupt the wintertime polar vortex and can affect surface weather for several weeks. Although AI weather models now perform well at medium range, recent evaluations show that deterministic medium-range models struggle to reproduce the wave-mean-flow interaction and downward coupling of SSWs. We evaluate CSU-StratCast, an 18-level global ensemble AI weather model spanning 1000-1 hPa and trained on 1979-2017 ERA5 reanalysis without an SSW-specific objective, on all eight post-2017 Northern Hemisphere SSWs (2018-2026) as out-of-sample tests alongside eight training-period events (2004-2013) to verify generalization. Across the eight post-2017 events, CSU-StratCast reproduces vortex reversals up to two weeks ahead, with all six non-marginal events reaching 100% reversing members at 4-day lead. Free-running forecasts reproduce synoptic 850 K potential-vorticity evolution during both wave-2 splits and wave-1 displacements, close the transformed Eulerian mean momentum balance across 5-100 hPa while matching ERA5's upper-stratospheric residual at 1-2 hPa, generate realistic spontaneous SSWs with top-down easterly descent from 1 hPa, and carry polar-cap anomalies downward into the observed negative North Atlantic Oscillation surface pattern, with no drop in skill relative to the training period. Supplementary stratospheric nudging experiments provide a causal tropospheric control test and confirm a statistically significant surface response, with a coupling efficiency of $η= 0.39$. In a member-level case study of the February 2023 major SSW initialized two weeks before onset, reversing and non-reversing members develop the same initial wave-1 buildup over the first eight forecast days, then diverge depending on whether a mid-tropospheric wave-1 dipole sustains upward wave-1 heat flux long enough to trigger top-down reversal from 1 hPa to 10 hPa.</span> <span class="abstract-toggle" data-id="2612.19357">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.19357v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.19357v1) · [:material-content-copy: BibTeX](bibtex/2612.19357.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=uncertainty-ensembles" data-tag="uncertainty-ensembles">Uncertainty & ensembles</a>
    { .paper-tags }

-   #### FourKoopNet: Learning Reusable Representations of Weather Dynamics with Koopman Evolution { #2612.17825 }

    *Liu Zai, Iraklis Klampanos* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.17825">Deep learning weather models are usually trained to forecast at one fixed lead time, while the real atmosphere changes continuously. The learned weather trend also remains in their weights, with no...</span><span class="abstract-full" id="full-2612.17825" hidden>Deep learning weather models are usually trained to forecast at one fixed lead time, while the real atmosphere changes continuously. The learned weather trend also remains in their weights, with no mechanisms to encode it in latent space, making it hard to reuse both at other lead times and for other weather-related tasks. We present FourKoopNet, a model that can forecast any moment within the next $48\,\text{hours}$. We extend an existing model, FourCastNet, with a layer based on Koopman theory, according to which a nonlinear system evolves linearly in a space of suitable features of its state. For each area, the encoder stores the local weather trend in a latent vector, the Koopman evolution layer moves this latent forward in time, and the decoder turns it into forecasts. We train the model on weather data $6\,\text{hours}$ apart, and test it at the hours in between. We then retrain only the decoder to forecast up to $44$ days ahead, and separately add knowledge of climate classes to the latent. At the hours in between, FourKoopNet loses less skill than linear interpolation for quickly changing variables, such as geopotential and wind. For unrolling into subseasonal-to-seasonal leads, it has a small advantage over FourCastNet from day $2$--$5$ to day $15$. For the other task, knowledge of climate classes can be transferred to the latent, with a change in anomaly correlation coefficient (ACC) of at most $0.001$. In exchange, at short leads its ACC is $0.3\%$ to $2.1\%$ lower than that of FourCastNet. These results suggest that a latent that holds the weather trend can be reused both at other lead times and for other tasks.</span> <span class="abstract-toggle" data-id="2612.17825">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.17825v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.17825v1) · [:material-content-copy: BibTeX](bibtex/2612.17825.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=subseasonal-to-seasonal" data-tag="subseasonal-to-seasonal">Subseasonal to seasonal</a>
    { .paper-tags }

-   #### HIAC: Historical Innovation-Aware Correction for Grid-to-Station Weather Forecasting { #2612.16952 }

    *Wuyang Zhang, Jiahui Hang, Shuaiqi Niu, Tengyuan Liu, XiaoNing Yu, Hongwei Zhao, Lei Liu, Bin Li* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.16952">Accurate station-level weather forecasting supports renewable energy power forecasting and weather-related disaster warnings. Weather foundation models provide regional gridded forecasts, but station...</span><span class="abstract-full" id="full-2612.16952" hidden>Accurate station-level weather forecasting supports renewable energy power forecasting and weather-related disaster warnings. Weather foundation models provide regional gridded forecasts, but station adaptation faces two mismatches: fixed station neighborhoods inadequately capture weather-dependent nonlocal relationships, creating dynamic spatial-relation mismatch, while finite grid resolution limits local detail, creating station-grid scale mismatch. We propose HIAC, an explicit background-correction framework integrating regional encoding with historical innovation-driven residual correction. A low-rank Fourier neural operator captures nonlocal relationships, while directional neighborhood differencing and unconstrained convolutions encode local variations. Weather context and the relative strengths and differences of these features guide their adaptive fusion into station background estimates. Historical observations reveal local variations that regional forecasts may miss; observation-estimate differences define innovations. Future background states guide their selective retrieval and aggregation into lead-time-dependent residual corrections. Across four regions, HIAC reduces wind-component MAE and RMSE by averages of 8.14% and 8.64% relative to a state-of-the-art station forecasting model. Against the same reference, three-region mean wind-speed MAE decreases by over 20% at both extreme-wind thresholds. In Jiangxi, China, HIAC meteorological inputs improve wind and solar power forecasting $R^2$ by up to 15.13% and 2.66%, respectively, compared with Pangu forecasts.</span> <span class="abstract-toggle" data-id="2612.16952">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.16952v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.16952v1) · [:material-content-copy: BibTeX](bibtex/2612.16952.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=neural-operators" data-tag="neural-operators">Neural operators</a> <a class="md-tag" href="/explore/?t=foundation-models" data-tag="foundation-models">Foundation models</a> <a class="md-tag" href="/explore/?t=energy" data-tag="energy">Energy</a> <a class="md-tag" href="/explore/?t=regional" data-tag="regional">Regional</a>
    { .paper-tags }

-   #### Observation-driven joint forecasts of urban weather and air pollution across China { #2612.16758 }

    *Zhou Yang, Ke Gui, Xutao Zhang, Hengheng Zhao, Zhaoliang Zeng, Nanxuan Shang, Weijie Li, Yu Zheng et al.* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.16758">Timely urban warnings require weather and air-quality forecasts on a common timeline, but operational guidance often comes from separate numerical systems with fixed update cycles. Here we develop an...</span><span class="abstract-full" id="full-2612.16758" hidden>Timely urban warnings require weather and air-quality forecasts on a common timeline, but operational guidance often comes from separate numerical systems with fixed update cycles. Here we develop an observation-driven residual decomposition graph neural network (RD-GNN) coupling China's meteorological and air-quality station networks to forecast 14 variables at 2,092 locations for the next 24 h. Evaluation against independent observations showed lower aggregate root-mean-square error than the best available numerical forecast for all 12 comparable variables at every lead time, with mean reductions of 24.4-53.2%. Gains persisted across most stations under extreme heat, high relative humidity, elevated ozone and fine particulate matter concentrations, and low visibility. Removing air-quality inputs and prediction targets degraded all seven shared meteorological targets, supporting joint modelling. The framework enables observation-responsive, station-resolved forecasts that complement physics-based models for coordinated urban environmental warnings.</span> <span class="abstract-toggle" data-id="2612.16758">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.16758v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.16758v1) · [:material-content-copy: BibTeX](bibtex/2612.16758.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=graph-neural-networks" data-tag="graph-neural-networks">Graph neural networks</a>
    { .paper-tags }

-   #### DeepAM: Tropical Cyclone Intensity Forecasting via Storm-Centered Angular-Momentum Field Learning { #2612.16346 }

    *Xiaoning Yu, Lei Liu, Jiahui Huang, Wuyang Zhang, Tengyuan Liu, Bin Li* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.16346">Data-driven weather models typically predict atmospheric variables on fixed grids, and data-driven tropical cyclone (TC) models regress storm attributes directly. Each formulation carries a...</span><span class="abstract-full" id="full-2612.16346" hidden>Data-driven weather models typically predict atmospheric variables on fixed grids, and data-driven tropical cyclone (TC) models regress storm attributes directly. Each formulation carries a representation limitation. The fixed grid discards the cylindrical geometry that organizes a translating vortex, so the storm's structural inductive bias cannot be exploited, and the directly regressed targets share no common physical state, so their forecasts can be mutually inconsistent. We introduce DeepAM, a physics-structured learning framework that, to our knowledge, is the first to reformulate 6-24 h TC prediction as the evolution of a storm-centered angular-momentum field. DeepAM couples structured transport with learned residual dynamics to update this field and derives all intensity and structure targets from the same evolving state, which incorporates storm asymmetry directly and guarantees consistency across the predicted targets. At the 12 h lead, DeepAM reduces the intensity MAE by 15.1% relative to the strongest competing learning method, while its four-lead mean RMW MAE and mean $R_{34}$ MAE decrease by 44.3% and 16.6%. These results show that learning in a physics-grounded state space is an effective route to mutually consistent TC intensity and structure prediction.</span> <span class="abstract-toggle" data-id="2612.16346">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.16346v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.16346v1) · [:fontawesome-brands-github: Code](https://github.com/USTC-AI4EEE/DeepAM) · [:material-content-copy: BibTeX](bibtex/2612.16346.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=tropical-cyclones" data-tag="tropical-cyclones">Tropical cyclones</a>
    { .paper-tags }

-   #### Can we intervene in a Deep Learning Weather Prediction Model? --- Opportunities and Perspectives { #2612.16160 }

    *Philine L. Bommer, Marlene Kretschmer, Anna Hedström, Emma Kasteleyn, Ana Lucic, Fiona R. Spuler et al.* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.16160">Deep learning weather prediction (DLWP) models achieve competitive global skill compared to numerical weather prediction, yet their opacity limits verification of underlying physical dynamics....</span><span class="abstract-full" id="full-2612.16160" hidden>Deep learning weather prediction (DLWP) models achieve competitive global skill compared to numerical weather prediction, yet their opacity limits verification of underlying physical dynamics. Explainable AI techniques, such as Integrated Gradients, approximate input-output sensitivities or partial gradients without revealing internal concepts or enabling internal model adaptation. In contrast, mechanistic interpretability research on large language models uses linear probes to read out internal concepts and mechanistic interventions to steer predictions directly. In DLWP, such methods could validate whether the model learned physical dynamics and enable targeted forecast corrections without retraining or post-processing, but their application remains largely unexplored. Here, we apply linear probing to the DLWP model Aurora, followed by four mechanistic interventions: vanilla steering, multi-layer steering, and MERA steering, alongside probe-initialized low-rank adaptation (Probe-LoRA). We study two cases: (A) assessing the dynamical response to interventions in the El~Niño-Southern Oscillation (ENSO) activations, and (B) correcting forecast biases in tropical cyclone (TC) maximum sustained winds. For ENSO, vanilla additive steering both intensifies and reverses predicted El~Niño and La~Niña phases across all studied events, eliciting canonical teleconnection patterns that validate Aurora's learned dynamics. For TC maximum sustained winds, Probe-LoRA reduces mean wind speed error by $24\%$ pooled and up to $35\%$ in individual basins. Statistical post-processing yields lower scalar wind errors, but unlike mechanistic interventions, it does not maintain physical consistency across forecast variables. To support broader use and further research, we release all methods in the open-source Mechanistic Interpretability and Steering Toolkit for Intelligent Climate (MISTIC).</span> <span class="abstract-toggle" data-id="2612.16160">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.16160v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.16160v1) · [:material-content-copy: BibTeX](bibtex/2612.16160.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=llms-agents" data-tag="llms-agents">LLMs & agents</a> <a class="md-tag" href="/explore/?t=tropical-cyclones" data-tag="tropical-cyclones">Tropical cyclones</a> <a class="md-tag" href="/explore/?t=subseasonal-to-seasonal" data-tag="subseasonal-to-seasonal">Subseasonal to seasonal</a> <a class="md-tag" href="/explore/?t=interpretability" data-tag="interpretability">Interpretability</a>
    { .paper-tags }

-   #### Identifying Sources of Predictability for Coastal Sea Surface Height using a High-Resolution Climate Model and Probabilistic Machine Learning { #2612.15754 }

    *Laura Thapa, Marybeth Arcodia, Mu-Ting Chien, Dillon Amaya, Elizabeth A. Barnes* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.15754">Subseasonal-to-seasonal variability of coastal sea level is forced by internal climate variability and sets the stage for extreme sea level events. We use convolutional neural networks and high...</span><span class="abstract-full" id="full-2612.15754" hidden>Subseasonal-to-seasonal variability of coastal sea level is forced by internal climate variability and sets the stage for extreme sea level events. We use convolutional neural networks and high resolution climate simulations to predict probability distributions and forecasts of opportunity (FOO) for sea level across the California Current System (CCS) at Week 3. In the north, CCS FOO are concentrated in the summer months and are up to 50% more skillful than all predictions; in the south CCS, FOO occur throughout the calendar year and are marginally more skillful. Predictability in the north is enhanced under negative PDO and El Niño respectively, which set background conditions for Week 3 predictions. Phases 8/1 and 4/5 of the Boreal Summer Intraseasonal Oscillation are identified as FOO for the north CCS. Proposed mechanisms for enhanced predictability include thermodynamic expansion of seawater, vertical gradients in ocean buoyancy, and tropical deep convection.</span> <span class="abstract-toggle" data-id="2612.15754">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.15754v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.15754v1) · [:material-content-copy: BibTeX](bibtex/2612.15754.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=cnn-u-net" data-tag="cnn-u-net">CNN / U-Net</a> <a class="md-tag" href="/explore/?t=subseasonal-to-seasonal" data-tag="subseasonal-to-seasonal">Subseasonal to seasonal</a> <a class="md-tag" href="/explore/?t=uncertainty-ensembles" data-tag="uncertainty-ensembles">Uncertainty & ensembles</a>
    { .paper-tags }

-   #### Spatial Transport Error Models for Addressing Structural Biases in Aerosol Climate Simulations { #2612.15752 }

    *Erik A. Bensen, Victor Alejandro Sanchez, Hamish Gordon, Mikael Kuusela* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.15752">Atmospheric aerosols are an important driver of global climate through their effects on radiation transfer and cloud formation. One measure of their contribution is Effective Radiative Forcing, a...</span><span class="abstract-full" id="full-2612.15752" hidden>Atmospheric aerosols are an important driver of global climate through their effects on radiation transfer and cloud formation. One measure of their contribution is Effective Radiative Forcing, a highly uncertain quantity central to climate projections. One approach to reducing this uncertainty is to constrain the physical parameters governing the radiative effect of aerosols by comparing climate simulator outputs to satellite aerosol observations. However, these simulators are systematically misspecified, which must be accounted for when inferring model parameters. Existing approaches use an additive model discrepancy term, but this does not necessarily capture how we expect many simulators to be misspecified. Misspecification in atmospheric dynamics or meteorology could lead to spatial transport errors, where the simulated structure of a feature is correct overall but displaced in space or distorted in shape. We propose a spatiotemporal framework that models these spatial transport errors as random transport maps defined as the gradient of convex Gaussian processes that preserve the total simulated aerosol content. This results in a challenging inference problem with an intractable likelihood. Nevertheless, we can fit the model by sampling transport maps using Exact Hamiltonian Monte Carlo and using Neural Simulation-based Inference with Telescoping Ratio Estimators. We apply our methodology to the atmosphere-only configuration of the UKESM1 climate model and satellite aerosol observations over Central Africa. Our results show the spatial transport error model (STEM) to be a much better fit than additive-only approaches, and we find that the aerosol parameter constraint regions change significantly depending on the model used. This highlights the importance of more principled approaches for modeling systematic misspecifications for reliable parameter inference in climate models.</span> <span class="abstract-toggle" data-id="2612.15752">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.15752v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.15752v1) · [:material-content-copy: BibTeX](bibtex/2612.15752.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=classical-ml" data-tag="classical-ml">Classical ML</a> <a class="md-tag" href="/explore/?t=global" data-tag="global">Global</a>
    { .paper-tags }

-   #### HealDA v2: Scaling AI data assimilation until it outperforms its own training target { #2612.15734 }

    *Aayush Gupta, Alberto Carpentieri, Nicholas Geneva, Negin Sobhani, Mark Veillette et al.* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.15734">AI weather forecast models now rival leading numerical weather prediction (NWP) systems in medium-range skill, yet most still depend on computationally expensive NWP data assimilation for their...</span><span class="abstract-full" id="full-2612.15734" hidden>AI weather forecast models now rival leading numerical weather prediction (NWP) systems in medium-range skill, yet most still depend on computationally expensive NWP data assimilation for their initial conditions, limiting how quickly new observations can inform their forecasts. HealDA v1 showed that analyses learned from observations alone could initialize independently trained AI forecast models, but its forecasts lost about 12--24 hours of effective lead time relative to ERA5 initialization. HealDA v2 scales this approach toward operationally useful initial conditions in three ways: (1) improving analysis and forecast skill through an expanded observation suite and a redesigned video data-assimilation architecture using $\approx$200 million observations over 48 hours; (2) broadening forecast-model compatibility by predicting 104 fields natively on a regular $0.25^\circ$ grid; and (3) training directly on NNJA BUFR archives of operationally available observations. At 06/18 UTC in 2025--2026, when HealDA v2 and ERA5 have the same observation lookahead, HealDA-initialized forecasts gain over 3 hours of lead time relative to ERA5-initialized forecasts across leading AI forecast models (FourCastNet3, Aurora 1.5, and WeatherNext 2) when verified against ERA5. Verification against in situ observations with Aurora 1.5 supports the same conclusion. To our knowledge, this represents the first time a modular AI observation-to-state method has yielded end-to-end medium-range forecast skill exceeding that of ERA5-initialization across multiple independently trained AI forecast models---a milestone toward fully AI-driven weather prediction.</span> <span class="abstract-toggle" data-id="2612.15734">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.15734v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.15734v1) · [:material-content-copy: BibTeX](bibtex/2612.15734.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=evaluation" data-tag="evaluation">Evaluation</a> <a class="md-tag" href="/explore/?t=quarter-degree" data-tag="quarter-degree">0.25°</a>
    { .paper-tags }

-   #### Towards Global 1km, 1hr Precipitation Data with Diffusion-Based Data { #2612.14729 }

    *Shivanshi Singh, Anirudh Avireddy, Manmeet Singh, Ayush Raj, Saptarishi Dhanuka et al.* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.14729">Spatially complete, kilometer-scale hourly precipitation fields are critical for flood risk assessment, yet dense gridded analyses cover only a fraction of the globe. We present a framework that (i)...</span><span class="abstract-full" id="full-2612.14729" hidden>Spatially complete, kilometer-scale hourly precipitation fields are critical for flood risk assessment, yet dense gridded analyses cover only a fraction of the globe. We present a framework that (i) learns a conditional diffusion prior for ~800-m hourly precipitation from coarse MSWEP fields and spatiotemporal covariates over CONUS, and (ii) steers this prior at inference time with sparse observations via score-based data assimilation (SDA). On 512 held-out cases, SDA reduces RMSE relative to both the learned prior and Shepard interpolation across 16-512 observations per patch. SDA's improvement over the prior grows with observation density, while its advantage over Shepard is largest under sparse coverage. Because the observation operator is applied only at inference, station configurations can change without retraining, supporting future transfer to data-sparse regions.</span> <span class="abstract-toggle" data-id="2612.14729">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.14729v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.14729v1) · [:material-content-copy: BibTeX](bibtex/2612.14729.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=diffusion-flow-matching" data-tag="diffusion-flow-matching">Diffusion & flow matching</a> <a class="md-tag" href="/explore/?t=precipitation" data-tag="precipitation">Precipitation</a> <a class="md-tag" href="/explore/?t=km-scale" data-tag="km-scale">Km-scale</a> <a class="md-tag" href="/explore/?t=hourly" data-tag="hourly">Hourly</a>
    { .paper-tags }

-   #### Attention and Saliency in AI Weather Forecasts for Multi-Regional Energy System Modeling { #2612.14689 }

    *Keunwoo Lim* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.14689">Pretrained weather models such as WeatherNext 2 can be understood as generative graph transformers that sample ensembles for thousands of locations. We use these samples in a multi-regional energy...</span><span class="abstract-full" id="full-2612.14689" hidden>Pretrained weather models such as WeatherNext 2 can be understood as generative graph transformers that sample ensembles for thousands of locations. We use these samples in a multi-regional energy system model that sets one operating reserve per region by stochastic optimization. For regionalization, we use attention rollout, a common summary of attention across layers, as a similarity graph between locations and partition it by spectral clustering. We then use decision-focused saliency, a gradient-based attribution, to show which parts of the weather model's internal state drove each region's reserve. We score regions by decision regret, which is approximately the weighted spread of each location's own optimal reserve within its region when costs are smooth. On a U.S. winter after the weather model's training period, attention-rollout regions had 8 to 9% lower regret than states and census divisions of equal number on high-stress days. At the first forecast step, nearly half of the positive saliency was outside the contiguous United States on average, while rollout fields were very similar across regions.</span> <span class="abstract-toggle" data-id="2612.14689">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.14689v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.14689v1) · [:material-content-copy: BibTeX](bibtex/2612.14689.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=interpretability" data-tag="interpretability">Interpretability</a>
    { .paper-tags }

-   #### Atmospheric graph for wind power forecasting { #2612.13395 }

    *Abdourahman Khaireh-Walieh, Seifeddine Ben Elghali* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.13395">Graph neural networks (GNNs) have emerged as a powerful approach for wind power forecasting, with state-of-the-art methods typically representing the wind farm as a graph. However, these approaches...</span><span class="abstract-full" id="full-2612.13395" hidden>Graph neural networks (GNNs) have emerged as a powerful approach for wind power forecasting, with state-of-the-art methods typically representing the wind farm as a graph. However, these approaches generally require turbine-level sensing, where each turbine is equipped with dedicated sensors to capture local atmospheric conditions. In this study, we propose an atmospheric graph constructed from weather sensors shared across the wind farm, without the need for turbine- specific instrumentation. The proposed technique is best suited for relatively small wind farms and predicts power generation at hourly resolution for horizons of up to 36 hours.</span> <span class="abstract-toggle" data-id="2612.13395">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.13395v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.13395v1) · [:material-content-copy: BibTeX](bibtex/2612.13395.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=energy" data-tag="energy">Energy</a> <a class="md-tag" href="/explore/?t=hourly" data-tag="hourly">Hourly</a>
    { .paper-tags }

-   #### A Differentiable Physics-Based Seasonal Forecast Earth System Model Built from Scratch In Less Than a Year { #2612.11637 }

    *Travis A. O'Brien, Ben Kravitz, Paul W. Staten, David A. Lilien, Chanh Kieu* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.11637">Comprehensive Earth System Models (ESMs) take person-millennia to develop and validate, limiting the variety of models available, incorporation of new science, and adaptation to advances in...</span><span class="abstract-full" id="full-2612.11637" hidden>Comprehensive Earth System Models (ESMs) take person-millennia to develop and validate, limiting the variety of models available, incorporation of new science, and adaptation to advances in computing. Deep learning neural network models for weather and climate are being developed to speed up these processes, but they have a long way to go before they are trustworthy. Here we demonstrate the creation of a full-fledged physics-based ESM in less than a year by a small team via targeted, systematic use of agentic AI. We demonstrate that this model can produce seasonal forecasts with skill and run times comparable to existing physics-based models. Agentic ESM development cannot replace large modeling teams, but rather relies on and complements their work, greatly expanding the research and education missions that Earth System Modeling can accomplish.</span> <span class="abstract-toggle" data-id="2612.11637">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.11637v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.11637v1) · [:material-content-copy: BibTeX](bibtex/2612.11637.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=physics-ml-hybrid" data-tag="physics-ml-hybrid">Physics–ML hybrid</a> <a class="md-tag" href="/explore/?t=llms-agents" data-tag="llms-agents">LLMs & agents</a> <a class="md-tag" href="/explore/?t=subseasonal-to-seasonal" data-tag="subseasonal-to-seasonal">Subseasonal to seasonal</a>
    { .paper-tags }

-   #### Physics-guided mechanistic weight editing: Resolving dynamical mismatches in AI weather models with LLMs { #2612.11187 }

    *Xiang Zheng, Ning Xu* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.11187">Pretrained AI weather models rival numerical weather prediction on medium-range forecasts, yet long autoregressive rollouts can drift seasonally, weaken ageostrophic circulations, damp small-scale...</span><span class="abstract-full" id="full-2612.11187" hidden>Pretrained AI weather models rival numerical weather prediction on medium-range forecasts, yet long autoregressive rollouts can drift seasonally, weaken ageostrophic circulations, damp small-scale kinetic energy, or blow up. Retraining with physical losses is costly, and gradient fine-tuning with practical short-horizon backpropagation struggles to suppress slow drift. We introduce Physics-Guided Mechanistic Weight Editing, realized by Weight-Space Programming (), a backpropagation-free framework in which LLM agents localize and repair dynamical mismatches inside frozen models. Using linear probes and controlled forward perturbations on interior activations, builds compact edits that are screened against ERA5 interannual variability, WeatherBench 2 short-range skill, and constant-twin shortcut checks. On held-out 2020 data, reduces the annual climate errors of SFNO and Pangu-Weather by up to 76% and their storm-track variance error by up to 85%, and extends the stable rollout of FourCastNet from 7.9 to 101.6 days, while lowering the mean day-5 RMSE of all three models. Ablations show that the agents' structure keeps gradient-trained modules stable and skilful, whereas generic adapters either diverge or trade short-range skill for stability, and that a closed-form write-back fitted to the short-range target alone is less consistent over the year. Code is available at github.com/AGI-2030/WSP-Weather.</span> <span class="abstract-toggle" data-id="2612.11187">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.11187v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.11187v1) · [:material-content-copy: BibTeX](bibtex/2612.11187.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=neural-operators" data-tag="neural-operators">Neural operators</a> <a class="md-tag" href="/explore/?t=physics-ml-hybrid" data-tag="physics-ml-hybrid">Physics–ML hybrid</a> <a class="md-tag" href="/explore/?t=llms-agents" data-tag="llms-agents">LLMs & agents</a>
    { .paper-tags }

-   #### DaYu-3DCloudRet: Retrieval of 3D Cloud Properties From Dual-Geostationary Satellite Observations Using a Conditional Diffusion Model { #2612.11057 }

    *Haixia Xiao, Feng Zhang* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.11057">3D cloud properties underpin efforts to characterize cloud-radiation interactions and understand weather systems. Active satellite sensors provide cloud vertical structure but have limited coverage,...</span><span class="abstract-full" id="full-2612.11057" hidden>3D cloud properties underpin efforts to characterize cloud-radiation interactions and understand weather systems. Active satellite sensors provide cloud vertical structure but have limited coverage, whereas passive geostationary sensors offer broader coverage but limited profiling capability. Obtaining spatiotemporally continuous 3D cloud properties therefore remains challenging. Here, we develop a conditional diffusion model (DaYu-3DCloudRet) for retrieving 3D cloud properties using dual-geostationary observations from the Advanced Geostationary Radiation Imager (AGRI) aboard Fengyun-4B (FY-4B) and the Advanced Himawari Imager (AHI) aboard Himawari-8/9, together with ERA5 reanalysis fields. Trained using the EarthCARE cloud product as a reference, the model learns the relationship between multi-angle radiances and cloud vertical structure. It retrieves cloud phase (CLP) and cloud effective radius (CER) from 0 to 16 km altitude at horizontal and vertical grid spacings of 4 km and 200 m, respectively. Evaluation against independent EarthCARE profiles shows that DaYu-3DCloudRet achieves an overall CLP classification accuracy of 87.35% and an F1-score of 0.78, with a CER mean absolute error of 23.06 $μ$m. The corresponding mean absolute errors for cloud-top and cloud-base heights are 1.12 and 1.32 km, respectively. Ablation experiments demonstrate that combining observations from both geostationary satellites improves cloud-height estimates over single-satellite configurations. Permutation feature importance reveals that shortwave-infrared channels dominate CER retrieval, with substantial contributions from visible and thermal-infrared channels, while visible, shortwave-infrared, water-vapor, and thermal-infrared channels jointly contribute to CLP classification. The resulting 3D cloud properties support studies of cloud-radiation interactions and monitoring of weather system evolution.</span> <span class="abstract-toggle" data-id="2612.11057">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.11057v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.11057v1) · [:material-content-copy: BibTeX](bibtex/2612.11057.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=diffusion-flow-matching" data-tag="diffusion-flow-matching">Diffusion & flow matching</a> <a class="md-tag" href="/explore/?t=km-scale" data-tag="km-scale">Km-scale</a>
    { .paper-tags }

</div>

