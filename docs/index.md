---
hide:
  - navigation
  - toc
title: weatherml
---

A collection of papers on AI for weather forecasting, climate modelling and atmospheric science.

<p class="page-meta" markdown="span">1742 papers · updated 2026-12-13 · <a href="feed.xml">:material-rss: RSS</a> · <a href="all_papers.bib" download>:material-download: BibTeX</a> · <a href="https://github.com/weatherml/weatherml.github.io/issues/new?template=suggest-paper.yml">:material-plus: Suggest a paper</a></p>

## Browse by Topic

<div class="grid cards topics" markdown>

-   [Global Models](papers/global-models/index.md) <span class="topic-count">420</span>
-   [Regional Models](papers/regional-models/index.md) <span class="topic-count">73</span>
-   [Nowcasting](papers/nowcasting/index.md) <span class="topic-count">116</span>
-   [Downscaling](papers/downscaling/index.md) <span class="topic-count">113</span>
-   [Post-processing](papers/post-processing/index.md) <span class="topic-count">30</span>
-   [Data Assimilation](papers/data-assimilation/index.md) <span class="topic-count">87</span>
-   [Climate Modeling](papers/climate-modeling/index.md) <span class="topic-count">330</span>
-   [Hydrology](papers/hydrology/index.md) <span class="topic-count">41</span>
-   [Ocean & Sea Ice](papers/ocean-sea-ice/index.md) <span class="topic-count">98</span>
-   [Air Quality & Composition](papers/air-quality-composition/index.md) <span class="topic-count">80</span>
-   [Remote Sensing](papers/remote-sensing/index.md) <span class="topic-count">117</span>
-   [Other](papers/other/index.md) <span class="topic-count">237</span>

</div>

## Recent Additions

<div class="grid cards" markdown data-search-exclude>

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

-   #### IMALCast: Intensity-Aware Multimodal Alignment Learning for Heavy-Rainfall Nowcasting { #2612.10714 }

    *Xue Jiang, Linxiao Yang, Jin Wang, Qiming Chen, Bingqing Peng, Wenwei Wang, Weiqi Chen et al.* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.10714">Accurate precipitation nowcasting, particularly for extreme rainfall events, plays a vital role in supporting decision-making across multiple sectors of society. However, pointwise regression...</span><span class="abstract-full" id="full-2612.10714" hidden>Accurate precipitation nowcasting, particularly for extreme rainfall events, plays a vital role in supporting decision-making across multiple sectors of society. However, pointwise regression objectives commonly used in deep learning models are not well aligned with threshold-sensitive operational verification, particularly for high-intensity precipitation regions. Geostationary satellite observations offer complementary cloud information for precipitation forecasting, but differences in spatial resolution, temporal sampling, and channel semantics complicate their integration. We propose IMALCast, an intensity-aware multimodal alignment learning framework for deterministic precipitation nowcasting. For objective alignment, IMALCast integrates weighted intensity regression with global and high-intensity structural losses motivated by threshold-based verification. For observation alignment, IMALCast uses dual-tower encoding and cross-modal fusion to preserve and integrate modality-specific radar and satellite information. Experiments on the nationwide China Radar--Satellite Dataset and the public SEVIR benchmark demonstrate strong forecasting performance. In particular, IMALCast achieves up to a 65.7% relative improvement in the regional-scale critical success index for heavy rainfall over the strongest baseline in our comparison.</span> <span class="abstract-toggle" data-id="2612.10714">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.10714v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.10714v1) · [:material-content-copy: BibTeX](bibtex/2612.10714.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=precipitation" data-tag="precipitation">Precipitation</a> <a class="md-tag" href="/explore/?t=evaluation" data-tag="evaluation">Evaluation</a>
    { .paper-tags }

-   #### NIMBUS: Benchmarking Data and Model Design for Long-Horizon Nowcasting { #2612.10303 }

    *Doyi Kim, Yeeun Seong, Minseok Seo, Changick Kim* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.10303">Precipitation nowcasting has made substantial progress with data-driven models, yet extending forecast lead times remains underexplored. Recent studies have incorporated multimodal observations,...</span><span class="abstract-full" id="full-2612.10303" hidden>Precipitation nowcasting has made substantial progress with data-driven models, yet extending forecast lead times remains underexplored. Recent studies have incorporated multimodal observations, numerical weather prediction (NWP) outputs, broader spatial context, and sophisticated refinement techniques. However, because these components are often introduced together with new architectures, it remains unclear whether reported gains arise from architectural advances or from data composition and experimental design. The lack of public multimodal datasets further limits systematic and reproducible evaluation. To address these limitations, we introduce NIMBUS, a public multimodal benchmark supporting precipitation forecasts of up to six hours. Under a unified setting, NIMBUS enables controlled analysis of modality composition, input context, fusion strategies, refinement techniques, and model architectures, allowing their individual contributions to be systematically isolated. In contrast to prior work, our experiments show that adding more input modalities does not yield monotonic improvements. Neither broader spatial context nor diffusion-based refinement consistently improves performance across all settings. By incorporating effective design choices identified through our analysis, a standard 3D U-Net achieves competitive long-horizon forecasting performance, while comparisons with generative models reveal distinct trade-offs between precipitation detection, intensity preservation, and spatial fidelity. These findings highlight the importance of evaluating data and model design choices alongside architectural advances, establishing NIMBUS as a reproducible foundation for extended precipitation nowcasting research.</span> <span class="abstract-toggle" data-id="2612.10303">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.10303v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.10303v1) · [:material-content-copy: BibTeX](bibtex/2612.10303.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=diffusion-flow-matching" data-tag="diffusion-flow-matching">Diffusion & flow matching</a> <a class="md-tag" href="/explore/?t=cnn-u-net" data-tag="cnn-u-net">CNN / U-Net</a> <a class="md-tag" href="/explore/?t=precipitation" data-tag="precipitation">Precipitation</a>
    { .paper-tags }

-   #### High ENSO Self-Predictability in CM4-Trained SamudrACE Does Not Translate into Better Forecast Skill { #2612.09865 }

    *Jia-Rui Shi, Laure Zanna, Alistair Adcroft* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.09865">Coupled climate emulators permit long integrations and large ensembles at low computational cost, but their apparent predictability depends on the variability they reproduce. We assess El...</span><span class="abstract-full" id="full-2612.09865" hidden>Coupled climate emulators permit long integrations and large ensembles at low computational cost, but their apparent predictability depends on the variability they reproduce. We assess El Niño-Southern Oscillation (ENSO) predictability in the CM4-trained SamudrACE, an atmosphere-ocean emulator trained on preindustrial GFDL CM4 output. Model-analog forecasts are evaluated against CERA-20C, across models, and within each model's dynamics. Against CERA-20C, SamudrACE- and CM4-based forecasts have similar anomaly correlations through about seven months, lower for SamudrACE at 8-12 months and beyond about 28 months. With CM4 as the target, SamudrACE analog forecasts fall below climatology beyond about nine months. Perfect-model SamudrACE forecasts have higher skill and a weaker spring predictability barrier than perfect-model CM4. This contrast is associated with weaker high-frequency Niño-3.4 variability, a narrower ENSO spectral peak, and more regular ENSO evolution. High perfect-model skill in a coupled emulator can thus accompany altered variability without improving forecasts of a shared target.</span> <span class="abstract-toggle" data-id="2612.09865">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.09865v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.09865v1) · [:material-content-copy: BibTeX](bibtex/2612.09865.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=subseasonal-to-seasonal" data-tag="subseasonal-to-seasonal">Subseasonal to seasonal</a> <a class="md-tag" href="/explore/?t=evaluation" data-tag="evaluation">Evaluation</a>
    { .paper-tags }

-   #### Test-time steering of AI models to out-of-distribution gray-swan extremes { #2612.09432 }

    *Moein Darman, Dorian S. Abbot, Ashesh Chattopadhyay* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.09432">We study gray swan regime transitions in a diffusion emulator of the Holton-Mass stratospheric model, a rough proxy for sudden stratospheric warming state transitions. If the emulator is trained...</span><span class="abstract-full" id="full-2612.09432" hidden>We study gray swan regime transitions in a diffusion emulator of the Holton-Mass stratospheric model, a rough proxy for sudden stratospheric warming state transitions. If the emulator is trained without data in the transition region, it cannot produce transitions through direct sampling (rollout) or initial condition optimization. We show that it is possible to force the emulator to produce gray swan transitions by minimizing the Onsager-Machlup action over a trajectory. In the transition region the optimized path resembles true trajectories, with some expected deviation given that it was not trained there. Our results suggest that minimizing the Onsager--Machlup action can be used to generate plausible gray swan events in a diffusion emulator, although their physical fidelity will be somewhat limited in regions with limited training data. This method should be applicable to diffusion-based operational atmospheric emulators.</span> <span class="abstract-toggle" data-id="2612.09432">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.09432v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.09432v1) · [:material-content-copy: BibTeX](bibtex/2612.09432.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=diffusion-flow-matching" data-tag="diffusion-flow-matching">Diffusion & flow matching</a>
    { .paper-tags }

-   #### ClimaSignal: A Multi-Platform Corpus and Multi-Task Framework for Climate and Extreme-Event Discourse { #2612.09233 }

    *Pouya Shaeri, Yasaman Mohammadpour, Ariane Middel* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.09233">Online discourse surrounding climate and other extreme events evolves rapidly across platforms, creating a heterogeneous data environment in which models trained on static benchmarks may not retain...</span><span class="abstract-full" id="full-2612.09233" hidden>Online discourse surrounding climate and other extreme events evolves rapidly across platforms, creating a heterogeneous data environment in which models trained on static benchmarks may not retain their apparent performance. We introduce ClimaSignal, a multi-task transformer framework that jointly models sentiment, emotion, misinformation, and stance using a shared ClimateBERT encoder with PCGrad gradient surgery. We first integrate six public benchmark sources into a unified 189,821-record corpus and obtain a mean macro-F1 of 0.783, including 0.961 for stance and 0.841 for misinformation. We then construct a contemporary multi-platform corpus containing 108,579 raw social-media posts from X/Twitter, Mastodon, and Bluesky (30,000/34,683/43,896), organized around five named 2026 extreme events and a general-discourse pool, together with an independent 8,957-document web/news retrieval corpus. After cleaning, deduplication, and temporal alignment, 62,592 contemporary posts are integrated with the static corpus, yielding a 252,413-record extended corpus. The static-only model drops to 0.214 mean macro-F1 on contemporary 2026 data and exhibits majority-class prediction collapse, including negative Cohen's kappa on two tasks. Incorporating the contemporary multi-platform data raises mean macro-F1 on the 2026 evaluation subset to 0.724 while preserving performance on the original static benchmarks (0.779 vs. 0.783). These results show that robust extreme-event discourse analysis is not only a modeling problem but also a data-centric Big Data problem involving multi-source acquisition, heterogeneous schema integration, evolving distributions, and annotation veracity.</span> <span class="abstract-toggle" data-id="2612.09233">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.09233v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.09233v1) · [:material-content-copy: BibTeX](bibtex/2612.09233.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=transformers" data-tag="transformers">Transformers</a> <a class="md-tag" href="/explore/?t=extremes" data-tag="extremes">Extremes</a>
    { .paper-tags }

-   #### A Machine Learning Approach for GHI Bias Correction: Validation of Random Forest Performance Across Sub-Saharan Africa { #2612.08729 }

    *Rogers Mukiibi, Jan Mikelson* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.08729">Sub-Saharan Africa (SSA) offers high potential for solar energy, but the scarcity of ground measurements of Global Horizontal Irradiance (GHI) results in an over-reliance on satellite-based GHI...</span><span class="abstract-full" id="full-2612.08729" hidden>Sub-Saharan Africa (SSA) offers high potential for solar energy, but the scarcity of ground measurements of Global Horizontal Irradiance (GHI) results in an over-reliance on satellite-based GHI estimates. Such estimates have been shown to contain substantial bias, which significantly compromises PV project bankability. To address this challenge, we introduce a machine learning framework for GHI bias correction. The method uses a Random Forest model trained on ground measurements from 21 African sites. By integrating multi-scale satellite GHI estimates (NASA CERES, CAMS) alongside atmospheric and topographical variables (MERRA-2) as input features, the model directly predicts local GHI, effectively overriding the systematic biases of the raw satellite data. Validated on an independent network of 53 Ugandan stations, the bias-corrected GHI substantially outperforms uncorrected products. The model achieved an RMSE of $0.582\ \mathrm{kWh\,m^{-2}\,d^{-1}}$, compared with $0.713\ \mathrm{kWh\,m^{-2}\,d^{-1}}$ (NASA CERES), representing an 18.4% error reduction. These results confirm that machine learning correction strengthens the reliability of satellite-based solar resource assessments in data-scarce regions.</span> <span class="abstract-toggle" data-id="2612.08729">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.08729v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.08729v1) · [:material-content-copy: BibTeX](bibtex/2612.08729.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=classical-ml" data-tag="classical-ml">Classical ML</a> <a class="md-tag" href="/explore/?t=energy" data-tag="energy">Energy</a>
    { .paper-tags }

-   #### A Deep Learning Weather Prediction Model That Learns Transferable Dynamics from Reanalysis: Evidence From an Out-of-Distribution Aquaplanet Test { #2612.08463 }

    *William Yik, Dale Durran, Akshay Subramaniam, Clément Bouvier* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.08463">Machine learning weather prediction (MLWP) models have revolutionized weather forecasting, matching or exceeding the skill of the best traditional, physics-based models, and there is growing interest...</span><span class="abstract-full" id="full-2612.08463" hidden>Machine learning weather prediction (MLWP) models have revolutionized weather forecasting, matching or exceeding the skill of the best traditional, physics-based models, and there is growing interest in using them for climate prediction. Unlike weather prediction, however, climate prediction requires a model to generalize beyond its training data, which requires it to have internalized fundamental atmospheric dynamics rather than simply the historical weather of Earth. Here, we show that DLESyM, a deep learning Earth system model trained solely on historical ERA5 reanalysis, has learned dynamics which transfer to an idealized aquaplanet it has never seen. We use the moist aquaplanet baroclinic wave test of Bouvier et al. (2024), with its analytically derived initial state, as a far out-of-distribution testbed. DLESyM maintains the zonally uniform aquaplanet state and propagates a small perturbation into a baroclinic wave which closely matches that of an ensemble of OpenIFS simulations. In contrast, other MLWP models revert to ERA5-like conditions with continental imprinting or become numerically unstable. DLESyM achieves this while remaining competitive with IFS HRES in medium-range forecasts and producing a plausible response to a uniform 4 K increase in sea surface temperature. We attribute its generalization to its minimal location information, with physical constraints removing a drift in global mass. Adding a positional embedding to DLESyM improves its weather skill but imprints the continents of Earth onto the aquaplanet. Our results highlight the role that idealized tests can play in probing the learned physics of MLWP models alongside real world evaluations.</span> <span class="abstract-toggle" data-id="2612.08463">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.08463v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.08463v1) · [:material-content-copy: BibTeX](bibtex/2612.08463.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=regional" data-tag="regional">Regional</a>
    { .paper-tags }

-   #### Explainable Image and Weather Fusion with a Calibrated Agentic Verifier for Field Plant Disease Diagnosis { #2612.08154 }

    *P. W. D. M. K. Thushari, M. A. Fathima Azka, M. S. Suhail Razeeth, Thilini Bhagya et al.* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.08154">Deep learning models identify plant diseases accurately on laboratory images, but their accuracy falls on field photographs and their explanations are rarely tested. This study presents an...</span><span class="abstract-full" id="full-2612.08154" hidden>Deep learning models identify plant diseases accurately on laboratory images, but their accuracy falls on field photographs and their explanations are rarely tested. This study presents an explainable framework that fuses leaf images with weather context and verifies each diagnosis. PlantVillage and PlantDoc images were paired with real NASA POWER weather records under a controlled coupling strength. A sensor-guided gated multimodal fusion network (SG-GMF) was trained, and Grad-CAM, LayerCAM and SHAP explanations were scored with quantitative faithfulness metrics. A LangGraph agent used calibrated confidence and retrieved disease knowledge to accept or abstain. Laboratory accuracy reached 99.0% to 99.5%, but field accuracy after laboratory training was 27.1% to 42.4%. SG-GMF raised ConvNeXt field accuracy from 36.4% to 41.0%. Field calibration reduced calibration error from 0.35 to 0.07. Accepted diagnoses were 93% correct against 60% for abstained cases. Saliency leaf focus did not predict correctness, so reliable field diagnosis depends on calibrated abstention.</span> <span class="abstract-toggle" data-id="2612.08154">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.08154v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.08154v1) · [:material-content-copy: BibTeX](bibtex/2612.08154.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=llms-agents" data-tag="llms-agents">LLMs & agents</a> <a class="md-tag" href="/explore/?t=uncertainty-ensembles" data-tag="uncertainty-ensembles">Uncertainty & ensembles</a> <a class="md-tag" href="/explore/?t=interpretability" data-tag="interpretability">Interpretability</a>
    { .paper-tags }

-   #### Chromatic Gibbs Sampling for Long-Range Data Assimilation { #2612.07667 }

    *Fanny Bodart, Gérôme Andry, François Rozet, Gilles Louppe* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.07667">Estimating the state of an evolving system from intermittent, noisy observations is a central scientific problem known as data assimilation (DA). For long-range DA, such as atmosphere or ocean state...</span><span class="abstract-full" id="full-2612.07667" hidden>Estimating the state of an evolving system from intermittent, noisy observations is a central scientific problem known as data assimilation (DA). For long-range DA, such as atmosphere or ocean state estimation, training generative models directly can be prohibitively expensive. The standard alternative is to compose models with short time horizons at inference. Existing composition methods, however, fail to sample from the target assimilation distribution, either due to approximations or intrinsic flaws. Drawing from the Gibbs sampling and graphical model literature, we introduce GiBBS, an iterative method for composing Markov-local generative models that provably converges to the target distribution under reasonable assumptions. We validate and ablate our method on the classical Ornstein-Uhlenbeck system, before scaling it to high-dimensional Kuramoto-Sivashinsky and turbulent Navier-Stokes systems. Across these experiments, GiBBS consistently and substantially improves upon its initial guess in few (1-16) cycles, highlighting its potential for operational assimilation.</span> <span class="abstract-toggle" data-id="2612.07667">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.07667v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.07667v1) · [:material-content-copy: BibTeX](bibtex/2612.07667.bib){ .bibtex-link }
    { .paper-links }

-   #### How Much Usable Scientific Knowledge Do Zero-Shot LLMs Bring? A Controlled Evaluation Protocol Applied to Tropical Cyclones { #2612.07644 }

    *Xiaoning Yu, Lei Liu, Wuyang Zhang, Jiahui Huang, Bin Li* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.07644">Large language model (LLM) agents now sit inside scientific workflows, where they weigh tool outputs and decide which evidence to trust, yet most evaluations use baselines too weak to show what the...</span><span class="abstract-full" id="full-2612.07644" hidden>Large language model (LLM) agents now sit inside scientific workflows, where they weigh tool outputs and decide which evidence to trust, yet most evaluations use baselines too weak to show what the language model itself contributes. We introduce a controlled evaluation protocol to measure how much usable scientific knowledge a zero-shot LLM brings beyond its tools. Every policy reads the same tool briefing, acts inside one bounded contract, and is evaluated on a frozen test set against static, regime-conditioned, and supervised baselines built from the same inputs. We apply it to tropical cyclone forecasting on 1,433 cycles from two held-out seasons. We find that safety comes from the contract, not the language model. Without it, 43-45% of freely generated positions land more than 2,000 km off track. Inside it, zero-shot LLMs from 7B to 120B, including a reasoning model, add no measurable skill over static combinations, and decisive prompting makes them worse. Fine-tuning the same model on prior seasons matches the supervised baseline, so case-specific skill comes from supervision, not from the zero-shot LLM. We release the briefings, reference baselines, test manifest, and code as a tropical cyclone testbed and a reusable protocol for scientific LLM agents.</span> <span class="abstract-toggle" data-id="2612.07644">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.07644v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.07644v1) · [:fontawesome-brands-github: Code](https://github.com/USTC-AI4EEE/StormDesk) · [:material-content-copy: BibTeX](bibtex/2612.07644.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=llms-agents" data-tag="llms-agents">LLMs & agents</a> <a class="md-tag" href="/explore/?t=tropical-cyclones" data-tag="tropical-cyclones">Tropical cyclones</a>
    { .paper-tags }

-   #### Reanalysis-trainedpost-processing of AIweatherforecasts for heavy-rainfall warning incentral Viet Nam: validity horizon and hybrid strategies { #2612.07289 }

    *Dat Huu Nguyen, Ngoan Thi Dang, Tuan Anh Bui, Phong Binh Nguyen* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.07289">Data-driven weather models provide no calibrated probability of station heavy rainfall, and a newly adopted model has a short forecast archive for training post-processing. In central Viet Nam...</span><span class="abstract-full" id="full-2612.07289" hidden>Data-driven weather models provide no calibrated probability of station heavy rainfall, and a newly adopted model has a short forecast archive for training post-processing. In central Viet Nam (10.5-20.4 deg N), where September-December rains on the windward side of the Truong Son range generate floods on short, steep rivers, we evaluated probabilistic post-processing across 44 coastal, lowland, mountain, and island synoptic stations. For daily rainfall above the station 95th percentile, we quantified how long perfect-prognosis post-processing (PP) trained on 21 seasons of ERA5 remains competitive with model output statistics (MOS) trained on N seasons of GraphCast_small forecasts, and compared four ways of combining the two on seven held-out seasons and two further forecast systems (Pangu-Weather and IFS HRES). PP matched or outperformed two-season MOS up to a validity horizon of 5.5 days (90% interval: 4.1-7.2 days), and MOS did not significantly outperform PP at leads 1-5 days even with eight training seasons. Spatially, PP was not outperformed within nine days at ten stations, seven of them on the windward slopes or at the foot of the Truong Son range, whereas MOS overtook PP within 1-2.5 days at several coastal and island stations. Among hybrid strategies, lead-dependent blending of PP and MOS was never significantly worse than either component across all three forecast systems. During the severe October-November 2020 floods, both PP and the lead-dependent blend retained greater warning value than two-season MOS at lead times of 8-9 days.</span> <span class="abstract-toggle" data-id="2612.07289">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.07289v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.07289v1) · [:material-content-copy: BibTeX](bibtex/2612.07289.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=precipitation" data-tag="precipitation">Precipitation</a> <a class="md-tag" href="/explore/?t=uncertainty-ensembles" data-tag="uncertainty-ensembles">Uncertainty & ensembles</a> <a class="md-tag" href="/explore/?t=daily" data-tag="daily">Daily</a>
    { .paper-tags }

</div>

