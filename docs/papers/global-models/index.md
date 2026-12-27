---
title: 'Global Models'
hide:
  - toc
---

<div class="listing-header" markdown>

# Global Models

<p class="page-meta" markdown="span">427 papers · page 1 of 15 · <a href="../../bib/global-models.bib" download>:material-download: BibTeX for this topic</a></p>

</div>

<div class="grid cards" markdown>

-   #### Multiscale atmospheric information improves high-resolution AI prediction of regional high-impact weather { #2612.38912 }

    *Shijin Yuan, Ao Li, Bin Mu, Bo Qin, Tianyu Shen, Yuxuan Chen, Xingzhou Wang* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.38912">Accurate prediction of high-impact weather requires capturing both large-scale atmospheric conditions and the energy cascade processes that shape fine-scale atmospheric structures. This requirement...</span><span class="abstract-full" id="full-2612.38912" hidden>Accurate prediction of high-impact weather requires capturing both large-scale atmospheric conditions and the energy cascade processes that shape fine-scale atmospheric structures. This requirement challenges existing global AI weather forecasting models and motivates the development of high-resolution regional models. Here, we constructed a 0.1° dataset through dynamical downscaling and developed Tianxing-RHRES, a regional AI model that efficiently integrates information associated with cross-scale energy transport to predict atmospheric states at 0.1° spatial resolution and 6-h intervals. Compared with ERA5, the downscaled dataset better represents extreme weather events and fine-scale atmospheric structures. Tianxing-RHRES outperforms Aurora and IFS-HRES for most variables and lead times and better reproduces the intensity and structural evolution of typhoons, heatwaves, Meiyu fronts and Northeast China cold vortices. Background feature-replacement experiments reveal that Tianxing-RHRES adaptively captures the large-scale circulation features, fine-scale local signals and energy cascade processes linking them required for accurate prediction of extreme-event intensity. These findings demonstrate that high-quality data are a prerequisite for skillful AI weather prediction, while more appropriate modeling strategies can further enhance forecast skill.</span> <span class="abstract-toggle" data-id="2612.38912">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.38912v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.38912v1) · [:material-content-copy: BibTeX](../../bibtex/2612.38912.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=6-hourly" data-tag="6-hourly">6-hourly</a>
    { .paper-tags }

-   #### Generative sea ice forecasting with data-driven weather ensembles { #2612.37961 }

    *Andrew McDonald, Jonathan Smith, J. Scott Hosking, Andrew Fleming, Richard E. Turner* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.37961">Ships in polar waters plan their routes around and among sea ice features that can shift by several kilometres overnight. Yet operational high-resolution sea ice forecasts are scarce, often...</span><span class="abstract-full" id="full-2612.37961" hidden>Ships in polar waters plan their routes around and among sea ice features that can shift by several kilometres overnight. Yet operational high-resolution sea ice forecasts are scarce, often deterministic and mostly limited to the Arctic, leaving ships outside well-travelled waters largely in the dark. Here we present Nilas, a generative flow matching model that produces 16-member, 15-day ensemble forecasts of daily sea ice concentration at 6.25 km resolution. Trained on two decades of satellite sea ice observations and atmospheric reanalysis, Nilas is driven at inference time by an AI weather ensemble and runs in minutes on a single GPU. Over two years of forecasts in the Barents and Weddell regions, Nilas reduces the continuous ranked probability score (CRPS) by 29-57% relative to operational systems when verified against the satellite retrievals on which it is trained. Verified against independent ice charts in the Barents region, its CRPS is lower than that of every physics-based system. Individual ensemble members there stay sharp, retaining 88% of the observed ice-edge length at day 10 compared with 51% for a deterministic machine learning baseline. An early version of Nilas was used aboard the RRS Sir David Attenborough in December 2025; routes planned retrospectively on Nilas forecasts for a key passage of that cruise would have saved up to 11 hours and 21 tonnes of fuel compared with routes planned on the latest satellite observations. Weather forcing in Nilas reduces forecast error by up to a third compared with a model trained only on ice, and the weather model used for forcing can be exchanged without retraining. Our findings underscore the wider potential for a modular approach to data-driven Earth system modelling, in which a small, specialised model draws on AI weather forecasts to predict another weather-driven component.</span> <span class="abstract-toggle" data-id="2612.37961">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.37961v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.37961v1) · [:material-content-copy: BibTeX](../../bibtex/2612.37961.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=diffusion-flow-matching" data-tag="diffusion-flow-matching">Diffusion & flow matching</a> <a class="md-tag" href="/explore/?t=uncertainty-ensembles" data-tag="uncertainty-ensembles">Uncertainty & ensembles</a> <a class="md-tag" href="/explore/?t=daily" data-tag="daily">Daily</a>
    { .paper-tags }

-   #### Representational Similarity Across AI Weather Models { #2612.30599 }

    *Kirsten I. Tempest, Matthias Beylich, Luis Peralt, George C. Craig* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.30599">AI weather models produce skilful forecasts competitive with traditional Numerical Weather Prediction, but it remains unclear whether these independently developed models learn similar internal...</span><span class="abstract-full" id="full-2612.30599" hidden>AI weather models produce skilful forecasts competitive with traditional Numerical Weather Prediction, but it remains unclear whether these independently developed models learn similar internal representations. We investigate representational similarity across six AI weather models, which comprise three variants of WeatherNext 1 Graph (GraphCast), AIFS-CRPS, Aurora and ArchesWeather, using five similarity metrics which include CKA and orthogonal Procrustes. Spatial and temporal variability in the atmosphere is often dominated by climatological latitude and seasonal variations that obscure the effects of synoptic weather systems. To account for this, we construct a null calibration of the metrics that preserves the large-scale structure, making the metrics more responsive to similarity in the representation of weather systems. We find non-zero calibrated similarity between all model pairs, strongest and most consistent within the GraphCast family, while rankings among the other models depend on the metric and spatial data used. In contrast, calibrated similarity between untrained versions of the models is low for nearly all pairs, indicating that the similarity is predominantly acquired through training. Global CKA relationships remain stable throughout the year, whereas regional comparisons show greater seasonal variability, particularly in the midlatitudes. We also assessed representational similarity across processor depth in individual models. GraphCast and AIFS-CRPS representations evolve relatively smoothly, whereas Aurora and ArchesWeather change more strongly due to processor-layer boundaries. Together, these results suggest partially shared representations of atmospheric states, whose organisation and construction differ across models, and demonstrate the importance of calibrated, multi-metric analysis.</span> <span class="abstract-toggle" data-id="2612.30599">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.30599v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.30599v1) · [:material-content-copy: BibTeX](../../bibtex/2612.30599.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=uncertainty-ensembles" data-tag="uncertainty-ensembles">Uncertainty & ensembles</a>
    { .paper-tags }

-   #### Technical overview and architecture of the FastNet Machine Learning weather prediction model, version 2.0 (global deterministic) { #2612.26768 }

    *Evangeline Corcoran, Simon Boardman, Matthew Burnand, Carlo Cafaro, James Chappell, Eric G. Daub et al.* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.26768">Machine learning weather prediction (MLWP) models can rival physics-based forecasts at a fraction of the computational cost, but they tend to smooth out small-scale structure and damp extremes, and...</span><span class="abstract-full" id="full-2612.26768" hidden>Machine learning weather prediction (MLWP) models can rival physics-based forecasts at a fraction of the computational cost, but they tend to smooth out small-scale structure and damp extremes, and efforts to address this, including in our own FastNet v1.1, have typically combined several specialised loss terms, each of which adds tuning effort and training cost. Here we present FastNet version 2.0, a global medium-range MLWP model developed jointly by the Alan Turing Institute and the Met Office. FastNet v2.0 uses a graph-transformer encode-process-decode architecture to produce deterministic 10-day forecasts at N320 ($\approx$31\,km) resolution, and now also predicts total precipitation, convective precipitation and vertical velocity. Its central change is a single scale-aware training loss based on the dual-tree complex wavelet transform. This one objective does the work of the specialised loss terms that FastNet v1.1 used to reduce high-wind-speed errors and mesh-scale artefacts: adding those terms back gives little or no improvement in headline metrics, while increasing training cost by about 45%. On 2023 forecasts not seen in training, regridded to 1.5°, FastNet v2.0 substantially outperforms v1.1, with the largest gains for geopotential height and upper-level fields, although 2-metre temperature skill is reduced. Relative to the operational Met Office Unified Model (UM) Global Model forecast, it achieves approximately 13% lower root mean square error (RMSE) on average when FastNet v2.0 is verified against ERA5 and UM Global forecast is verified against its own analyses. FastNet v2.0 is simpler, cheaper to train and more skilful than its predecessor, and is the foundation for the FastNet ensemble and regional forecasting models now in development</span> <span class="abstract-toggle" data-id="2612.26768">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.26768v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.26768v1) · [:material-content-copy: BibTeX](../../bibtex/2612.26768.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=transformers" data-tag="transformers">Transformers</a> <a class="md-tag" href="/explore/?t=precipitation" data-tag="precipitation">Precipitation</a> <a class="md-tag" href="/explore/?t=global" data-tag="global">Global</a>
    { .paper-tags }

-   #### AlphaCast: A Diffusion-Based Probabilistic Weather Forecasting System { #2612.23267 }

    *Gyeonghoon Ko, Yegon Kim, Jeongjun Lee, Giung Nam, Sunyoung Kim, Jeong Hoon Cho, Hyesook Lee et al.* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.23267">We present AlphaCast, a diffusion-based probabilistic weather forecasting system developed from GenCast. AlphaCast-v0 implements the reference forecasting task in PyTorch with block-wise sparse...</span><span class="abstract-full" id="full-2612.23267" hidden>We present AlphaCast, a diffusion-based probabilistic weather forecasting system developed from GenCast. AlphaCast-v0 implements the reference forecasting task in PyTorch with block-wise sparse attention, while AlphaCast-v1 increases processor capacity, expands the variable set, jointly predicts 6- and 12-h states, and changes fine-tuning loss weights. We pool complete forecast trajectories from separately trained models, combining stochastic variability within models with differences between their predictive distributions. We also adapt AlphaCast-v1 to operational GDAPS-KIM analyses and introduce a joint global--regional architecture that couples separate grid--mesh transfers through a shared processor, forecasting globally at \(0.25^\circ\) and over East Asia at \(0.125^\circ\). On 24 ERA5 initialization dates from the 2019 validation year, v1 achieves mean relative reductions of 3.0% in ensemble-mean root-mean-square error and 3.7% in continuous ranked probability score against v0, averaged over 83 shared non-precipitation channels and 30 common 12-h lead times. These gains accompany greater underdispersion at short lead times. Three-model v1 pools reduce underdispersion and improve day-5 scores for four representative variables in both 2019 and 2023 with 50 members in total. KIM adaptation reduces errors associated with dataset mismatch; day-5 scores remain higher than with ERA5 training and evaluation, possibly reflecting the shorter KIM fine-tuning record. The regional branch reduces wind and temperature errors in the tested fine-scale band relative to the same forecasts reconstructed from a \(0.25^\circ\) grid.</span> <span class="abstract-toggle" data-id="2612.23267">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.23267v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.23267v1) · [:material-content-copy: BibTeX](../../bibtex/2612.23267.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=diffusion-flow-matching" data-tag="diffusion-flow-matching">Diffusion & flow matching</a> <a class="md-tag" href="/explore/?t=uncertainty-ensembles" data-tag="uncertainty-ensembles">Uncertainty & ensembles</a> <a class="md-tag" href="/explore/?t=global" data-tag="global">Global</a> <a class="md-tag" href="/explore/?t=regional" data-tag="regional">Regional</a> <a class="md-tag" href="/explore/?t=quarter-degree" data-tag="quarter-degree">0.25°</a>
    { .paper-tags }

-   #### Sudden Stratospheric Warming Dynamics, Predictability, and Downward Coupling in a Global Ensemble AI Weather Model { #2612.19357 }

    *Tianyi Xiong, Haonan Chen, Jingyin Tang, Warwick Norton* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.19357">Sudden stratospheric warmings (SSWs) disrupt the wintertime polar vortex and can affect surface weather for several weeks. Although AI weather models now perform well at medium range, recent...</span><span class="abstract-full" id="full-2612.19357" hidden>Sudden stratospheric warmings (SSWs) disrupt the wintertime polar vortex and can affect surface weather for several weeks. Although AI weather models now perform well at medium range, recent evaluations show that deterministic medium-range models struggle to reproduce the wave-mean-flow interaction and downward coupling of SSWs. We evaluate CSU-StratCast, an 18-level global ensemble AI weather model spanning 1000-1 hPa and trained on 1979-2017 ERA5 reanalysis without an SSW-specific objective, on all eight post-2017 Northern Hemisphere SSWs (2018-2026) as out-of-sample tests alongside eight training-period events (2004-2013) to verify generalization. Across the eight post-2017 events, CSU-StratCast reproduces vortex reversals up to two weeks ahead, with all six non-marginal events reaching 100% reversing members at 4-day lead. Free-running forecasts reproduce synoptic 850 K potential-vorticity evolution during both wave-2 splits and wave-1 displacements, close the transformed Eulerian mean momentum balance across 5-100 hPa while matching ERA5's upper-stratospheric residual at 1-2 hPa, generate realistic spontaneous SSWs with top-down easterly descent from 1 hPa, and carry polar-cap anomalies downward into the observed negative North Atlantic Oscillation surface pattern, with no drop in skill relative to the training period. Supplementary stratospheric nudging experiments provide a causal tropospheric control test and confirm a statistically significant surface response, with a coupling efficiency of $η= 0.39$. In a member-level case study of the February 2023 major SSW initialized two weeks before onset, reversing and non-reversing members develop the same initial wave-1 buildup over the first eight forecast days, then diverge depending on whether a mid-tropospheric wave-1 dipole sustains upward wave-1 heat flux long enough to trigger top-down reversal from 1 hPa to 10 hPa.</span> <span class="abstract-toggle" data-id="2612.19357">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.19357v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.19357v1) · [:material-content-copy: BibTeX](../../bibtex/2612.19357.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=uncertainty-ensembles" data-tag="uncertainty-ensembles">Uncertainty & ensembles</a>
    { .paper-tags }

-   #### FourKoopNet: Learning Reusable Representations of Weather Dynamics with Koopman Evolution { #2612.17825 }

    *Liu Zai, Iraklis Klampanos* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.17825">Deep learning weather models are usually trained to forecast at one fixed lead time, while the real atmosphere changes continuously. The learned weather trend also remains in their weights, with no...</span><span class="abstract-full" id="full-2612.17825" hidden>Deep learning weather models are usually trained to forecast at one fixed lead time, while the real atmosphere changes continuously. The learned weather trend also remains in their weights, with no mechanisms to encode it in latent space, making it hard to reuse both at other lead times and for other weather-related tasks. We present FourKoopNet, a model that can forecast any moment within the next $48\,\text{hours}$. We extend an existing model, FourCastNet, with a layer based on Koopman theory, according to which a nonlinear system evolves linearly in a space of suitable features of its state. For each area, the encoder stores the local weather trend in a latent vector, the Koopman evolution layer moves this latent forward in time, and the decoder turns it into forecasts. We train the model on weather data $6\,\text{hours}$ apart, and test it at the hours in between. We then retrain only the decoder to forecast up to $44$ days ahead, and separately add knowledge of climate classes to the latent. At the hours in between, FourKoopNet loses less skill than linear interpolation for quickly changing variables, such as geopotential and wind. For unrolling into subseasonal-to-seasonal leads, it has a small advantage over FourCastNet from day $2$--$5$ to day $15$. For the other task, knowledge of climate classes can be transferred to the latent, with a change in anomaly correlation coefficient (ACC) of at most $0.001$. In exchange, at short leads its ACC is $0.3\%$ to $2.1\%$ lower than that of FourCastNet. These results suggest that a latent that holds the weather trend can be reused both at other lead times and for other tasks.</span> <span class="abstract-toggle" data-id="2612.17825">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.17825v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.17825v1) · [:material-content-copy: BibTeX](../../bibtex/2612.17825.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=subseasonal-to-seasonal" data-tag="subseasonal-to-seasonal">Subseasonal to seasonal</a>
    { .paper-tags }

-   #### DeepAM: Tropical Cyclone Intensity Forecasting via Storm-Centered Angular-Momentum Field Learning { #2612.16346 }

    *Xiaoning Yu, Lei Liu, Jiahui Huang, Wuyang Zhang, Tengyuan Liu, Bin Li* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.16346">Data-driven weather models typically predict atmospheric variables on fixed grids, and data-driven tropical cyclone (TC) models regress storm attributes directly. Each formulation carries a...</span><span class="abstract-full" id="full-2612.16346" hidden>Data-driven weather models typically predict atmospheric variables on fixed grids, and data-driven tropical cyclone (TC) models regress storm attributes directly. Each formulation carries a representation limitation. The fixed grid discards the cylindrical geometry that organizes a translating vortex, so the storm's structural inductive bias cannot be exploited, and the directly regressed targets share no common physical state, so their forecasts can be mutually inconsistent. We introduce DeepAM, a physics-structured learning framework that, to our knowledge, is the first to reformulate 6-24 h TC prediction as the evolution of a storm-centered angular-momentum field. DeepAM couples structured transport with learned residual dynamics to update this field and derives all intensity and structure targets from the same evolving state, which incorporates storm asymmetry directly and guarantees consistency across the predicted targets. At the 12 h lead, DeepAM reduces the intensity MAE by 15.1% relative to the strongest competing learning method, while its four-lead mean RMW MAE and mean $R_{34}$ MAE decrease by 44.3% and 16.6%. These results show that learning in a physics-grounded state space is an effective route to mutually consistent TC intensity and structure prediction.</span> <span class="abstract-toggle" data-id="2612.16346">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.16346v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.16346v1) · [:fontawesome-brands-github: Code](https://github.com/USTC-AI4EEE/DeepAM) · [:material-content-copy: BibTeX](../../bibtex/2612.16346.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=tropical-cyclones" data-tag="tropical-cyclones">Tropical cyclones</a>
    { .paper-tags }

-   #### HealDA v2: Scaling AI data assimilation until it outperforms its own training target { #2612.15734 }

    *Aayush Gupta, Alberto Carpentieri, Nicholas Geneva, Negin Sobhani, Mark Veillette et al.* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.15734">AI weather forecast models now rival leading numerical weather prediction (NWP) systems in medium-range skill, yet most still depend on computationally expensive NWP data assimilation for their...</span><span class="abstract-full" id="full-2612.15734" hidden>AI weather forecast models now rival leading numerical weather prediction (NWP) systems in medium-range skill, yet most still depend on computationally expensive NWP data assimilation for their initial conditions, limiting how quickly new observations can inform their forecasts. HealDA v1 showed that analyses learned from observations alone could initialize independently trained AI forecast models, but its forecasts lost about 12--24 hours of effective lead time relative to ERA5 initialization. HealDA v2 scales this approach toward operationally useful initial conditions in three ways: (1) improving analysis and forecast skill through an expanded observation suite and a redesigned video data-assimilation architecture using $\approx$200 million observations over 48 hours; (2) broadening forecast-model compatibility by predicting 104 fields natively on a regular $0.25^\circ$ grid; and (3) training directly on NNJA BUFR archives of operationally available observations. At 06/18 UTC in 2025--2026, when HealDA v2 and ERA5 have the same observation lookahead, HealDA-initialized forecasts gain over 3 hours of lead time relative to ERA5-initialized forecasts across leading AI forecast models (FourCastNet3, Aurora 1.5, and WeatherNext 2) when verified against ERA5. Verification against in situ observations with Aurora 1.5 supports the same conclusion. To our knowledge, this represents the first time a modular AI observation-to-state method has yielded end-to-end medium-range forecast skill exceeding that of ERA5-initialization across multiple independently trained AI forecast models---a milestone toward fully AI-driven weather prediction.</span> <span class="abstract-toggle" data-id="2612.15734">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.15734v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.15734v1) · [:material-content-copy: BibTeX](../../bibtex/2612.15734.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=evaluation" data-tag="evaluation">Evaluation</a> <a class="md-tag" href="/explore/?t=quarter-degree" data-tag="quarter-degree">0.25°</a>
    { .paper-tags }

-   #### Attention and Saliency in AI Weather Forecasts for Multi-Regional Energy System Modeling { #2612.14689 }

    *Keunwoo Lim* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.14689">Pretrained weather models such as WeatherNext 2 can be understood as generative graph transformers that sample ensembles for thousands of locations. We use these samples in a multi-regional energy...</span><span class="abstract-full" id="full-2612.14689" hidden>Pretrained weather models such as WeatherNext 2 can be understood as generative graph transformers that sample ensembles for thousands of locations. We use these samples in a multi-regional energy system model that sets one operating reserve per region by stochastic optimization. For regionalization, we use attention rollout, a common summary of attention across layers, as a similarity graph between locations and partition it by spectral clustering. We then use decision-focused saliency, a gradient-based attribution, to show which parts of the weather model's internal state drove each region's reserve. We score regions by decision regret, which is approximately the weighted spread of each location's own optimal reserve within its region when costs are smooth. On a U.S. winter after the weather model's training period, attention-rollout regions had 8 to 9% lower regret than states and census divisions of equal number on high-stress days. At the first forecast step, nearly half of the positive saliency was outside the contiguous United States on average, while rollout fields were very similar across regions.</span> <span class="abstract-toggle" data-id="2612.14689">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.14689v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.14689v1) · [:material-content-copy: BibTeX](../../bibtex/2612.14689.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=interpretability" data-tag="interpretability">Interpretability</a>
    { .paper-tags }

-   #### Physics-guided mechanistic weight editing: Resolving dynamical mismatches in AI weather models with LLMs { #2612.11187 }

    *Xiang Zheng, Ning Xu* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.11187">Pretrained AI weather models rival numerical weather prediction on medium-range forecasts, yet long autoregressive rollouts can drift seasonally, weaken ageostrophic circulations, damp small-scale...</span><span class="abstract-full" id="full-2612.11187" hidden>Pretrained AI weather models rival numerical weather prediction on medium-range forecasts, yet long autoregressive rollouts can drift seasonally, weaken ageostrophic circulations, damp small-scale kinetic energy, or blow up. Retraining with physical losses is costly, and gradient fine-tuning with practical short-horizon backpropagation struggles to suppress slow drift. We introduce Physics-Guided Mechanistic Weight Editing, realized by Weight-Space Programming (), a backpropagation-free framework in which LLM agents localize and repair dynamical mismatches inside frozen models. Using linear probes and controlled forward perturbations on interior activations, builds compact edits that are screened against ERA5 interannual variability, WeatherBench 2 short-range skill, and constant-twin shortcut checks. On held-out 2020 data, reduces the annual climate errors of SFNO and Pangu-Weather by up to 76% and their storm-track variance error by up to 85%, and extends the stable rollout of FourCastNet from 7.9 to 101.6 days, while lowering the mean day-5 RMSE of all three models. Ablations show that the agents' structure keeps gradient-trained modules stable and skilful, whereas generic adapters either diverge or trade short-range skill for stability, and that a closed-form write-back fitted to the short-range target alone is less consistent over the year. Code is available at github.com/AGI-2030/WSP-Weather.</span> <span class="abstract-toggle" data-id="2612.11187">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.11187v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.11187v1) · [:material-content-copy: BibTeX](../../bibtex/2612.11187.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=neural-operators" data-tag="neural-operators">Neural operators</a> <a class="md-tag" href="/explore/?t=physics-ml-hybrid" data-tag="physics-ml-hybrid">Physics–ML hybrid</a> <a class="md-tag" href="/explore/?t=llms-agents" data-tag="llms-agents">LLMs & agents</a>
    { .paper-tags }

-   #### A Deep Learning Weather Prediction Model That Learns Transferable Dynamics from Reanalysis: Evidence From an Out-of-Distribution Aquaplanet Test { #2612.08463 }

    *William Yik, Dale Durran, Akshay Subramaniam, Clément Bouvier* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.08463">Machine learning weather prediction (MLWP) models have revolutionized weather forecasting, matching or exceeding the skill of the best traditional, physics-based models, and there is growing interest...</span><span class="abstract-full" id="full-2612.08463" hidden>Machine learning weather prediction (MLWP) models have revolutionized weather forecasting, matching or exceeding the skill of the best traditional, physics-based models, and there is growing interest in using them for climate prediction. Unlike weather prediction, however, climate prediction requires a model to generalize beyond its training data, which requires it to have internalized fundamental atmospheric dynamics rather than simply the historical weather of Earth. Here, we show that DLESyM, a deep learning Earth system model trained solely on historical ERA5 reanalysis, has learned dynamics which transfer to an idealized aquaplanet it has never seen. We use the moist aquaplanet baroclinic wave test of Bouvier et al. (2024), with its analytically derived initial state, as a far out-of-distribution testbed. DLESyM maintains the zonally uniform aquaplanet state and propagates a small perturbation into a baroclinic wave which closely matches that of an ensemble of OpenIFS simulations. In contrast, other MLWP models revert to ERA5-like conditions with continental imprinting or become numerically unstable. DLESyM achieves this while remaining competitive with IFS HRES in medium-range forecasts and producing a plausible response to a uniform 4 K increase in sea surface temperature. We attribute its generalization to its minimal location information, with physical constraints removing a drift in global mass. Adding a positional embedding to DLESyM improves its weather skill but imprints the continents of Earth onto the aquaplanet. Our results highlight the role that idealized tests can play in probing the learned physics of MLWP models alongside real world evaluations.</span> <span class="abstract-toggle" data-id="2612.08463">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.08463v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.08463v1) · [:material-content-copy: BibTeX](../../bibtex/2612.08463.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=regional" data-tag="regional">Regional</a>
    { .paper-tags }

-   #### How Much Usable Scientific Knowledge Do Zero-Shot LLMs Bring? A Controlled Evaluation Protocol Applied to Tropical Cyclones { #2612.07644 }

    *Xiaoning Yu, Lei Liu, Wuyang Zhang, Jiahui Huang, Bin Li* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.07644">Large language model (LLM) agents now sit inside scientific workflows, where they weigh tool outputs and decide which evidence to trust, yet most evaluations use baselines too weak to show what the...</span><span class="abstract-full" id="full-2612.07644" hidden>Large language model (LLM) agents now sit inside scientific workflows, where they weigh tool outputs and decide which evidence to trust, yet most evaluations use baselines too weak to show what the language model itself contributes. We introduce a controlled evaluation protocol to measure how much usable scientific knowledge a zero-shot LLM brings beyond its tools. Every policy reads the same tool briefing, acts inside one bounded contract, and is evaluated on a frozen test set against static, regime-conditioned, and supervised baselines built from the same inputs. We apply it to tropical cyclone forecasting on 1,433 cycles from two held-out seasons. We find that safety comes from the contract, not the language model. Without it, 43-45% of freely generated positions land more than 2,000 km off track. Inside it, zero-shot LLMs from 7B to 120B, including a reasoning model, add no measurable skill over static combinations, and decisive prompting makes them worse. Fine-tuning the same model on prior seasons matches the supervised baseline, so case-specific skill comes from supervision, not from the zero-shot LLM. We release the briefings, reference baselines, test manifest, and code as a tropical cyclone testbed and a reusable protocol for scientific LLM agents.</span> <span class="abstract-toggle" data-id="2612.07644">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.07644v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.07644v1) · [:fontawesome-brands-github: Code](https://github.com/USTC-AI4EEE/StormDesk) · [:material-content-copy: BibTeX](../../bibtex/2612.07644.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=llms-agents" data-tag="llms-agents">LLMs & agents</a> <a class="md-tag" href="/explore/?t=tropical-cyclones" data-tag="tropical-cyclones">Tropical cyclones</a>
    { .paper-tags }

-   #### Reanalysis-trainedpost-processing of AIweatherforecasts for heavy-rainfall warning incentral Viet Nam: validity horizon and hybrid strategies { #2612.07289 }

    *Dat Huu Nguyen, Ngoan Thi Dang, Tuan Anh Bui, Phong Binh Nguyen* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.07289">Data-driven weather models provide no calibrated probability of station heavy rainfall, and a newly adopted model has a short forecast archive for training post-processing. In central Viet Nam...</span><span class="abstract-full" id="full-2612.07289" hidden>Data-driven weather models provide no calibrated probability of station heavy rainfall, and a newly adopted model has a short forecast archive for training post-processing. In central Viet Nam (10.5-20.4 deg N), where September-December rains on the windward side of the Truong Son range generate floods on short, steep rivers, we evaluated probabilistic post-processing across 44 coastal, lowland, mountain, and island synoptic stations. For daily rainfall above the station 95th percentile, we quantified how long perfect-prognosis post-processing (PP) trained on 21 seasons of ERA5 remains competitive with model output statistics (MOS) trained on N seasons of GraphCast_small forecasts, and compared four ways of combining the two on seven held-out seasons and two further forecast systems (Pangu-Weather and IFS HRES). PP matched or outperformed two-season MOS up to a validity horizon of 5.5 days (90% interval: 4.1-7.2 days), and MOS did not significantly outperform PP at leads 1-5 days even with eight training seasons. Spatially, PP was not outperformed within nine days at ten stations, seven of them on the windward slopes or at the foot of the Truong Son range, whereas MOS overtook PP within 1-2.5 days at several coastal and island stations. Among hybrid strategies, lead-dependent blending of PP and MOS was never significantly worse than either component across all three forecast systems. During the severe October-November 2020 floods, both PP and the lead-dependent blend retained greater warning value than two-season MOS at lead times of 8-9 days.</span> <span class="abstract-toggle" data-id="2612.07289">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.07289v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.07289v1) · [:material-content-copy: BibTeX](../../bibtex/2612.07289.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=precipitation" data-tag="precipitation">Precipitation</a> <a class="md-tag" href="/explore/?t=uncertainty-ensembles" data-tag="uncertainty-ensembles">Uncertainty & ensembles</a> <a class="md-tag" href="/explore/?t=daily" data-tag="daily">Daily</a>
    { .paper-tags }

-   #### The verifying reference decides which weather ensemble looks calibrated for warm extremes { #2612.07002 }

    *Mohammad G. Torghabeh, M. Reza Alizadeh* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.07002">Weather ensembles are usually verified against a gridded analysis, but it remains unclear how much this choice affects the results for extremes. We evaluate warm extremes of 2 m temperature over the...</span><span class="abstract-full" id="full-2612.07002" hidden>Weather ensembles are usually verified against a gridded analysis, but it remains unclear how much this choice affects the results for extremes. We evaluate warm extremes of 2 m temperature over the contiguous United States for GenCast and the ECMWF ensemble (IFS-ENS) in 2020, and for AIFS-ENS and IFS-ENS from July 2025 to May 2026. Each system is verified against reanalysis, the ECMWF analysis and station observations at the same locations and times. At a lead time of 1 day, the ratio of observed to predicted exceedances of the local 99th percentile changes by a factor of up to 1.7 between references for the same forecast. In 2025-26, IFS-ENS appears calibrated against its own analysis, but against stations it predicts 45% fewer exceedances than were observed. The data-driven systems predict more exceedances than IFS-ENS against every reference. However, the system that appears better calibrated depends on the reference, and each system appears better calibrated against the analysis related to it. For GenCast in 2020, the difference between the two analyses comes mainly from their thresholds and not from the observed exceedance rates. We recommend that such comparisons verify all systems against the same references, including stations, and report the source of the thresholds.</span> <span class="abstract-toggle" data-id="2612.07002">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.07002v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.07002v1) · [:material-content-copy: BibTeX](../../bibtex/2612.07002.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=uncertainty-ensembles" data-tag="uncertainty-ensembles">Uncertainty & ensembles</a> <a class="md-tag" href="/explore/?t=station-point" data-tag="station-point">Station / point</a>
    { .paper-tags }

-   #### Ocean boundary forecasts enhance hybrid dynamical-AI seasonal prediction { #2612.06156 }

    *Yanbo Nie, Agniv Sengupta, Duncan Watson-Parris, Michael J. DeFlorio, Luca Delle Monache* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.06156">Seasonal precipitation prediction is essential for climate-risk preparedness but remains challenging, motivating the exploration of the potential of hybrid dynamical-artificial intelligence (AI)...</span><span class="abstract-full" id="full-2612.06156" hidden>Seasonal precipitation prediction is essential for climate-risk preparedness but remains challenging, motivating the exploration of the potential of hybrid dynamical-artificial intelligence (AI) atmospheric models with forecast-evolving boundary conditions. We drive NeuralGCM with forecasted sea surface temperature and sea ice anomalies superimposed on climatology from reanalysis, and evaluate its hindcasts against a simplified forcing configuration with persistence and a dynamical prediction system, SEAS5, that provides the boundary conditions. Evolving forcing improves circulation and precipitation skill relative to persistence. Although performing broadly comparably in accuracy and better in uncertainty calibration, comparisons with SEAS5 vary across regions. NeuralGCM shows locally higher precipitation skill than SEAS5 over the western United States in winter and the Tibetan Plateau region in summer. Exploratory diagnostics associate these gains with jet-related variability, background-flow biases, and barotropic energy conversion. These findings highlight forecast-evolving boundaries and realistic atmospheric circulation responses as complementary key factors for hybrid seasonal prediction.</span> <span class="abstract-toggle" data-id="2612.06156">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.06156v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.06156v1) · [:material-content-copy: BibTeX](../../bibtex/2612.06156.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=physics-ml-hybrid" data-tag="physics-ml-hybrid">Physics–ML hybrid</a> <a class="md-tag" href="/explore/?t=precipitation" data-tag="precipitation">Precipitation</a> <a class="md-tag" href="/explore/?t=subseasonal-to-seasonal" data-tag="subseasonal-to-seasonal">Subseasonal to seasonal</a>
    { .paper-tags }

-   #### Performance Evaluation of Machine Learning Methods for Forecasting the Daily Energy Yield of a Solar Power Plant Based on Meteorological Parameters { #2612.03398 }

    *Mehmet Bulut* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.03398">Due to the rapid increase in intermittent and fluctuating power generation within electrical systems, it has become essential to maintain a balance between production and consumption, and to ensure...</span><span class="abstract-full" id="full-2612.03398" hidden>Due to the rapid increase in intermittent and fluctuating power generation within electrical systems, it has become essential to maintain a balance between production and consumption, and to ensure that both are predictable. This, in turn, requires that power generation be forecast with a high degree of accuracy. In this context, predicting the electricity yield from solar power plants, a form of intermittent generation is of great importance. Meteorological parameters are the primary factors influencing electricity production in a solar power plant; however, weather conditions such as cloud cover, temperature, and pressure introduce significant uncertainties into solar energy forecasting. Regarding the input parameters for a forecasting system, both local weather conditions and historical photovoltaic (PV) output data are highly valuable. The inputs utilized in these forecasting models include actual electricity consumption, temperature, other relevant meteorological factors, solar radiation (daily sunshine duration) and calendar data. This study evaluates the performance of three different multi input, single output artificial neural network models designed to predict the daily yield of a specific solar power plant in Turkiye. The dataset used for forecasting is based on the plant's historical production figures, as well as environmental and meteorological factors. While the results indicate that the Levenberg Marquardt (LM) algorithm performs better in terms of overall prediction, the Bayesian Regularization (BR) algorithm, when assessed based on test performance 'R=0.8126' demonstrates a more balanced and stable generalization capability when applied to new, unseen data.</span> <span class="abstract-toggle" data-id="2612.03398">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.03398v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.03398v1) · [:material-content-copy: BibTeX](../../bibtex/2612.03398.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=evaluation" data-tag="evaluation">Evaluation</a> <a class="md-tag" href="/explore/?t=energy" data-tag="energy">Energy</a> <a class="md-tag" href="/explore/?t=daily" data-tag="daily">Daily</a>
    { .paper-tags }

-   #### Axolotl: Generation of Area Forecast Discussions From AI Weather Models { #2612.03043 }

    *Aristeidis Panos, John Bronskill, Rupert Menneer, Cristiana Diaconu, Aliaksandra Shysheya et al.* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.03043">AI weather models produce increasingly high-dimensional forecasts spanning many variables, atmospheric levels, locations, and lead times. For downstream use, these numerical forecasts often need to...</span><span class="abstract-full" id="full-2612.03043" hidden>AI weather models produce increasingly high-dimensional forecasts spanning many variables, atmospheric levels, locations, and lead times. For downstream use, these numerical forecasts often need to be interpreted and transformed into concise, application-relevant information such as area forecast discussions (AFDs). Large language models (LLMs) provide a natural mechanism for this transformation, but require an effective means to connect to the rich forecast state produced by the weather model. We introduce Axolotl, a parameter-efficient framework that connects an AI weather model to an LLM through the weather model's internal latent state. Latent forecast embeddings for the region of interest are projected into the LLM's input embedding space and processed alongside the text prompt. Both model backbones remain frozen, with only lightweight projection and adaptation parameters learned. We compare this latent interface with alternatives based on text summaries of selected variables and the native gridded spatial fields output by weather models. We train and evaluate our system using more than 800,000 paired weather states and forecast targets derived from National Weather Service Area Forecast Discussions. The latent interface achieves the strongest aggregate performance on a multiple-choice meteorological interpretation task, outperforming a frontier model by a margin of 21.8 percentage points. It also performs strongly on open-ended forecast generation where nearly 60% of the generated forecasts receive a score of 6 or 7 on a seven-point scale from an LLM-as-a-judge, while a novel learned weather-state-text evaluator classifies 93.6% of the generations as consistent with the provided weather state.</span> <span class="abstract-toggle" data-id="2612.03043">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.03043v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.03043v1) · [:material-content-copy: BibTeX](../../bibtex/2612.03043.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=llms-agents" data-tag="llms-agents">LLMs & agents</a>
    { .paper-tags }

-   #### Observation-space verification of AI weather models in JEDI { #2612.02723 }

    *Clémentine Hardy Gas, Yannick Trémolet, François Hébert, Liam Adams, Fábio Diniz, Steven Vahl et al.* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.02723">Machine-learning weather models now forecast the atmosphere about as well as conventional physics-based models when both are compared with gridded reanalyses. Using them in data assimilation, where...</span><span class="abstract-full" id="full-2612.02723" hidden>Machine-learning weather models now forecast the atmosphere about as well as conventional physics-based models when both are compared with gridded reanalyses. Using them in data assimilation, where forecasts are combined with observations to estimate the state of the atmosphere, requires a stricter test: their forecasts must reproduce what real instruments measure when converted into the observed quantities by the same software that the assimilation system uses. We add to the Joint Effort for Data assimilation Integration (JEDI) a generic interface through which a forecast model is run while JEDI computes the simulated observations along the forecast. We use it to compare two versions of the European Centre for Medium-Range Weather Forecasts Artificial Intelligence Forecasting System (AIFS), with 13 pressure levels and 137 model levels, and the hybrid NeuralGCM model with a physics-based model, the Model for Prediction Across Scales (MPAS). Observation-minus-forecast (O-F) departures for radiosondes, aircraft, satellite winds and satellite radiances are computed over daily 30-hour forecasts in July 2026, without assimilating any observations.   For cloud-free scenes over the ocean and below the stratosphere, the machine-learning forecasts are as close to or closer to the observations than the physics-based reference for most observation types, and this is not explained by a loss of forecast variability. Elsewhere, the differences come mainly from how the model state is presented to the observation calculations: the number of vertical levels, the height of the model top, how often forecast states are provided, and quantities the models do not predict, cloud in particular. The 137-level AIFS meets our screening criteria for most observation types. The results show which observations each model can already support in data assimilation and which require further development.</span> <span class="abstract-toggle" data-id="2612.02723">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.02723v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.02723v1) · [:material-content-copy: BibTeX](../../bibtex/2612.02723.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=physics-ml-hybrid" data-tag="physics-ml-hybrid">Physics–ML hybrid</a> <a class="md-tag" href="/explore/?t=evaluation" data-tag="evaluation">Evaluation</a> <a class="md-tag" href="/explore/?t=daily" data-tag="daily">Daily</a>
    { .paper-tags }

-   #### A Multi-Agent Artificial Intelligence Platform for Integrating State-of-the-Art AI Forecasting Models in the Atmospheric Sciences { #2612.00613 }

    *Bayley Knights, Erick Giovani Sperandio Nascimento* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.00613">Data-driven emulators of NWP, such as Pangu-Weather, FuXi, the ECMWF AIFS and Google WeatherNext2, now rival operational physics-based systems at a fraction of the inference cost, and Aurora extends...</span><span class="abstract-full" id="full-2612.00613" hidden>Data-driven emulators of NWP, such as Pangu-Weather, FuXi, the ECMWF AIFS and Google WeatherNext2, now rival operational physics-based systems at a fraction of the inference cost, and Aurora extends the approach to particulate air pollution. Their outputs, however, are global gridded fields that need dedicated compute infrastructure, analysis-grade input data and domain expertise to use, so they rarely reach the people whose decisions depend on weather and air quality. Existing language-model systems in the atmospheric sciences either assist scientists working with archived data or answer from documents, observations or a single conventional forecast service. This paper presents NimbusAI, to the authors' knowledge the first multi-agent AI system for the atmospheric sciences that couples open-weight language models, from SLMs to LLMs, with several open-weight AI weather and air quality forecasting models running on infrastructure the operator controls, and delivers their forecasts to non-expert users through natural language. A declarative registry makes six forecast sources interchangeable at runtime: conventional NWP, two hosted AI emulators, and Pangu-Weather, FuXi and Aurora run on-premise as scheduled batch jobs. Each source declares, field by field, whether a value is predicted, derived, borrowed from another model with attribution, or absent, and a missing value is reported as missing instead of being filled in. All 14 control answers on the default configuration were grounded in the retrieved data, against 12 of 14 when the same pipeline ran on laptop-class SLMs, and specialist selection reached an F1 score of 0.987 with perfect recall. Six post-hoc verification mechanisms changed the result by a single answer, so they disclose defects but do not prevent them. The changes that improved grounding were made in how sources and their capabilities are described to the agents.</span> <span class="abstract-toggle" data-id="2612.00613">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.00613v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.00613v1) · [:material-content-copy: BibTeX](../../bibtex/2612.00613.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=llms-agents" data-tag="llms-agents">LLMs & agents</a> <a class="md-tag" href="/explore/?t=global" data-tag="global">Global</a>
    { .paper-tags }

-   #### Language-model agents map and edit the weights of climate emulators { #2611.41428 }

    *Dmitrii Pantiukhin, Ivan Kuznetsov, Kacper Nowak, Boris Shapkin, Nikolay Koldunov* · Nov 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2611.41428">Machine-learning weather and climate emulators run far faster than physics-based models, yet some long runs drift, develop biases or fail. Released weights are fixed, and retraining them requires...</span><span class="abstract-full" id="full-2611.41428" hidden>Machine-learning weather and climate emulators run far faster than physics-based models, yet some long runs drift, develop biases or fail. Released weights are fixed, and retraining them requires computing resources. Here we map and edit model weights directly to reduce such errors. Under human supervision, language-model agents ran tests, recorded predictions beforehand and audited each other. Across 20 model components, scaling the original weights of a typical group changed the first forecast step more than a random change of the same size in 9, about as much in 6 and less in 5. Seven ACE-family atmosphere models shared one broad sensitivity ranking. Three targeted edits reduced instability or bias. Unedited 1.4$^\circ$ stochastic NeuralGCM failed after about four months in our initial runs; edited upper-level wind weights, together with the developers' pressure correction, prevented breakdown across 5-11-year runs. DLESyM v1.0 with its default atmosphere and ocean networks had an Arctic warm bias in our runs; edited ocean weights lowered its global near-surface temperature error by 35-38% across five multi-year runs within the training period. In Pangu-Weather, editing the output-layer weights that produce near-surface temperature reduced the mean cold bias after 60 days from -2.09 to -0.78 K across 24 training-period initial conditions. These edits are targeted fixes for specific errors, not general model improvements. Yet they show that emulator weights can be measured, tested and adjusted, a step towards explaining how these models work.</span> <span class="abstract-toggle" data-id="2611.41428">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2611.41428v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2611.41428v1) · [:material-content-copy: BibTeX](../../bibtex/2611.41428.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=physics-ml-hybrid" data-tag="physics-ml-hybrid">Physics–ML hybrid</a>
    { .paper-tags }

-   #### Subseasonal Predictability and Atmospheric Dynamics of the 2025 Los Angeles Wildfires Revealed by Hybrid Machine-Learning Simulations { #2611.40166 }

    *Ziming Chen, L. Ruby Leung, Sandro W. Lubis, Jian Lu, Wenyu Zhou, Sally Wang, Ya Wang, Yun Qian* · Nov 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2611.40166">The January 2025 Los Angeles wildfires (7 to 31 January 2025) caused widespread fatalities and extensive structural damage. In the preceding weeks, a strong quasi-stationary wave (QSW), characterized...</span><span class="abstract-full" id="full-2611.40166" hidden>The January 2025 Los Angeles wildfires (7 to 31 January 2025) caused widespread fatalities and extensive structural damage. In the preceding weeks, a strong quasi-stationary wave (QSW), characterized by upper-level anticyclonic circulation, persisted over the western United States. Despite its substantial impacts, the dynamics and subseasonal predictability of this circulation pattern remain unexplored. Here, we investigate the large-scale circulations preceding the fires using a large ensemble of simulations from 1 December 2024 to 31 January 2025, generated by NeuralGCM, a hybrid model combining a dynamical core with machine-learning-based physics. By isolating a 50-member involution ensemble constrained solely to observed North American circulation during 5 to 10 December 2024, we skillfully capture the observed QSW evolution from 11 December 2024 to 7 January 2025, up to one month in advance of the wildfire event.Sensitivity experiments indicate that atmospheric initial conditions account for 52% of the QSW anomaly, with Madden-Julian Oscillation (MJO) convection over the tropical western Pacific acting as a key dynamical pathway. The combined MJO and La Niña-related sea surface temperature anomalies prolonged the QSW persistence to 11 days, compared with 6 days in climatology. These results demonstrate subseasonal predictability of persistent large-scale circulation patterns preceding extreme wildfires up to one month ahead. They also highlight the potential of combining hybrid ML models with physics-guided ensemble sampling to identify windows of opportunity for anticipating such low-likelihood high-impact extreme events on subseasonal timescales.</span> <span class="abstract-toggle" data-id="2611.40166">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2611.40166v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2611.40166v1) · [:material-content-copy: BibTeX](../../bibtex/2611.40166.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=physics-ml-hybrid" data-tag="physics-ml-hybrid">Physics–ML hybrid</a> <a class="md-tag" href="/explore/?t=extremes" data-tag="extremes">Extremes</a> <a class="md-tag" href="/explore/?t=subseasonal-to-seasonal" data-tag="subseasonal-to-seasonal">Subseasonal to seasonal</a> <a class="md-tag" href="/explore/?t=uncertainty-ensembles" data-tag="uncertainty-ensembles">Uncertainty & ensembles</a>
    { .paper-tags }

-   #### AI Climate Emulators Reproduce Their Parents' Temperature Extremes but Lose Land Memory { #2611.40084 }

    *Gan Zhang* · Nov 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2611.40084">An AI climate emulator imitates its parent, the model or reanalysis it is trained on, so a departure from observations may come from either. Using identical diagnostics of temperature extremes and...</span><span class="abstract-full" id="full-2611.40084" hidden>An AI climate emulator imitates its parent, the model or reanalysis it is trained on, so a departure from observations may come from either. Using identical diagnostics of temperature extremes and land memory, we compare three Ai2 Climate Emulators (ACE2) with their parents (SHiELD and ERA5) and with independent physical (CAM6) and hybrid AI (NeuralGCM) models. The ACE2 emulators largely reproduce their parents' temperature extremes. The SHiELD-trained emulators produce SHiELD-like regional tail-bias pattern and excess hot days, while the ERA5-trained emulator matches ERA5's hot days. In summer, the ACE2 emulators' land temperature autocorrelation falls below 0.1 within 8 days, against 12 days in SHiELD and 11 in ERA5. NeuralGCM appears to retain this memory better, but all AI models tested lose most of the precipitation memory that their parents store in soil moisture. Temperature persistence alone thus cannot guarantee the land-atmosphere coupling behind soil-moisture-driven predictability and drought-heat compounding.</span> <span class="abstract-toggle" data-id="2611.40084">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2611.40084v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2611.40084v1) · [:material-content-copy: BibTeX](../../bibtex/2611.40084.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=physics-ml-hybrid" data-tag="physics-ml-hybrid">Physics–ML hybrid</a>
    { .paper-tags }

-   #### Enhancing Medium-range Global Weather Forecasting with Spherical Harmonic Test-Time Calibration { #2611.39581 }

    *Ziyu Zhou, Jianyu Lai, Tian Zhou, Yuxuan Liang, James Kwok* · Nov 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2611.39581">Accurate medium-range global weather forecasting is critical for disaster preparedness and resource management, yet deployed data-driven forecasters still exhibit systematic errors that vary across...</span><span class="abstract-full" id="full-2611.39581" hidden>Accurate medium-range global weather forecasting is critical for disaster preparedness and resource management, yet deployed data-driven forecasters still exhibit systematic errors that vary across variables, regions, and lead times. Although the ground truth of issued forecasts becomes available continuously after deployment, existing neural calibrators either fix their parameters after offline training or rely on iterative gradient updates that trade off adaptation speed, stability, and computational cost. In this paper, we propose SphereTTC, the first gradient-free test-time calibration framework that refines the outputs of frozen global weather forecasters within a truncated spherical harmonic subspace using delayed ground truth. It couples: (1) a spherical harmonic residual correction with smooth spectral tapering, which constrains the spatial complexity of each adjustment while preserving fine-scale structure; (2) a closed-form, identity-regularized affine update estimated from a rolling history of forecast-ground-truth pairs; and (3) a chronological validation gate that sets the correction strength by evaluating corrections fitted on earlier pairs against more recent ones. Extensive experiments on ERA5 show that SphereTTC consistently reduces the overall nRMSE of all 11 forecasting backbones by 4.2% on average and outperforms existing calibration methods in error reduction.</span> <span class="abstract-toggle" data-id="2611.39581">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2611.39581v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2611.39581v1) · [:material-content-copy: BibTeX](../../bibtex/2611.39581.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=uncertainty-ensembles" data-tag="uncertainty-ensembles">Uncertainty & ensembles</a> <a class="md-tag" href="/explore/?t=global" data-tag="global">Global</a>
    { .paper-tags }

-   #### Training-free hydrostatic adjustment and limiters allow stable multi-year rollouts of AI weather models { #2611.38793 }

    *Xin Wang, Zinuo Zhang, Juntao Yang, Zhuoyuan Li, Yuxuan Yang, Chenyu Dong, Jeff Adie, Simon See et al.* · Nov 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2611.38793">Artificial intelligence (AI) weather models now match or exceed state-of-the-art numerical weather prediction at medium range. Rolling these models out over months or years would extend their use to...</span><span class="abstract-full" id="full-2611.38793" hidden>Artificial intelligence (AI) weather models now match or exceed state-of-the-art numerical weather prediction at medium range. Rolling these models out over months or years would extend their use to subseasonal-to-seasonal and climate prediction, but several become unstable during long rollouts. Here we show that in FourCastNet 3 (FCN3) hydrostatic imbalance among the model's own predicted variables, largest in the tropical lower stratosphere, precedes rollout failure. We use this information to activate HADRIAN, a training-free physical corrector that leaves the model weights and its medium-range forecasts unchanged. HADRIAN passes predictions through untouched until the hydrostatic residual exceeds a fixed threshold, then restores hydrostatic balance and applies targeted corrections to the tropical stratospheric wind and near-surface temperature before each state is fed back. All 40 corrected FCN3 members initialized in 2021 and 2023 remain stable for two years, whereas all 40 of their uncorrected controls fail before the end of the second year. Over the two years, the corrected rollouts are on average 0.14K (2021 initializations) and 0.44K (2023 initializations) colder than ERA5 in global-mean 2-m temperature and retain 93--97% of its storm-track variance. In preliminary adaptations to five other models, each tested in a single rollout with targeted corrections matched to it, HADRIAN restores polar temperature cycles in GraphCast and, for about 20 months, in GenCast, reduces the cold biases of Aurora and suppresses the late Antarctic warming of AIFS, but does not stabilize FuXi. In released AI weather models, long-rollout failures that originate in hydrostatic imbalance can thus be anticipated from the models' own predictions and contained at inference time.</span> <span class="abstract-toggle" data-id="2611.38793">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2611.38793v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2611.38793v1) · [:material-content-copy: BibTeX](../../bibtex/2611.38793.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=subseasonal-to-seasonal" data-tag="subseasonal-to-seasonal">Subseasonal to seasonal</a>
    { .paper-tags }

-   #### Benchmarking AIMIP models over the satellite era: Reproducing the training record does not imply physical consistency { #2611.38495 }

    *Ian Baxter, Katharine Rucker, Bingrui Wu, Pedram Hassanzadeh, Tiffany Shaw* · Nov 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2611.38495">AI-based weather and climate models (AIWCMs) from the AI Model Intercomparison Project (AIMIP), capable of stable decadal emulation, are evaluated against 1981-2014 temperature and circulation trends...</span><span class="abstract-full" id="full-2611.38495" hidden>AI-based weather and climate models (AIWCMs) from the AI Model Intercomparison Project (AIMIP), capable of stable decadal emulation, are evaluated against 1981-2014 temperature and circulation trends in ERA5 and physics-based simulations, and over their 2015-2024 testing period. The best AIWCMs capture land warming and the vertical structure of tropical warming comparably to physics-based models, while others produce little warming. This results in an AIWCM intermodel spread in thermodynamic trends 2-6 times that of physics-based models. AIWCMs reproduce the patterns of observed circulation trends, including the poleward shift of the austral summer jet, a European summer wave train trend, and the Matsuno-Gill response to tropical Pacific sea surface temperatures (SSTs), with comparable spread to physics-based models. Most AIWCMs shift the jet poleward consistently with their upper-level subtropical warming, as in reanalysis, though some do so without the accompanying temperature-gradient trend. However, they systematically underestimate the magnitudes of regional circulation trends, even with these trends present in their training data. Because ERA5 contains the full forced response, agreement with observed trends does not by itself imply physical consistency. Most AIWCMs cool the lower stratosphere despite lacking the forcing inputs that cause it. Only cBottle-1-3 reproduces the quasi-biennial oscillation, and only during its training period. A CO2-ablation test shows that ACE2-ERA5 reproduces the thermodynamic and jet trends shown here through CO2, whereas physics-based models primarily attribute them to SSTs. Reproducing the training record is therefore necessary but not sufficient for trusting AIWCMs outside it.</span> <span class="abstract-toggle" data-id="2611.38495">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2611.38495v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2611.38495v1) · [:material-content-copy: BibTeX](../../bibtex/2611.38495.bib){ .bibtex-link }
    { .paper-links }

-   #### Evaluation of Machine-Learning Weather Models in Reproducing Mesoscale Tornado-Favorable Convective Environments { #2611.31564 }

    *Yiding Luo, Rui Yuan, Shetian Xia, Royce Lee, Alexandra Anderson-Frey* · Nov 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2611.31564">Machine-learning (ML)-based weather prediction models have developed rapidly in recent years and are already being used in operational weather forecasting. These ML-based models' performance has...</span><span class="abstract-full" id="full-2611.31564" hidden>Machine-learning (ML)-based weather prediction models have developed rapidly in recent years and are already being used in operational weather forecasting. These ML-based models' performance has exceeded that of traditional numerical weather prediction (NWP) methods in certain implementations, with substantially lower computational cost. However, most ML-based models were trained on global data at a horizontal grid spacing of 0.25 degrees, which may be too coarse to capture tornado-favorable parameters. The ability of these ML-based models to predict the parameters relevant for tornado-favorable convection remains unclear. Here, we compare the performance of three ML-based models, Pangu-Weather, FengWu (versions 1 and 2), and FuXi Weather, in forecasting ten distinct convective events associated with strong tornadoes that occurred in Oklahoma, USA. The proposed methodology incorporates five lead times, ranging from 24 to 168 h, for each event and uses reanalysis data as both model input and ground truth. We evaluate the models by forecasting eight tornado-relevant parameters and by conducting spatial and value-consistency checks between model outputs and ground truth. Performance varies across parameters, models, and events. Pangu-Weather performs well for positive storm-relative helicity, while FuXi Weather performs well for several thermodynamic parameters, albeit with some overprediction of magnitude. Increasing lead time is associated with loss of extreme-value and spatial-structure fidelity. In the Global Forecast System (GFS) case study, ML-based models retain convective signals at longer lead times but poorly represent fine-scale structures such as cold pool-like features. These findings indicate that model-specific biases and spatial extremes should be assessed alongside domain-wide forecast scores.</span> <span class="abstract-toggle" data-id="2611.31564">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2611.31564v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2611.31564v1) · [:material-content-copy: BibTeX](../../bibtex/2611.31564.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=evaluation" data-tag="evaluation">Evaluation</a> <a class="md-tag" href="/explore/?t=quarter-degree" data-tag="quarter-degree">0.25°</a>
    { .paper-tags }

-   #### Stochastic climate emulation at reduced cost with ACE2.5-ERA5 { #2611.28315 }

    *Jeremy McGibbon, Troy Arcomano, Spencer K. Clark, James P. C. Duncan, Brian Henn, Oliver Watt-Meyer* · Nov 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2611.28315">We introduce ACE2.5-ERA5 (Ai2 Climate Emulator of ERA5, version 2.5), a stochastic autoregressive weather-climate AI model that produces calibrated weather ensembles with realistic small-scale...</span><span class="abstract-full" id="full-2611.28315" hidden>We introduce ACE2.5-ERA5 (Ai2 Climate Emulator of ERA5, version 2.5), a stochastic autoregressive weather-climate AI model that produces calibrated weather ensembles with realistic small-scale structure on timescales from days to centuries. Its deterministic predecessor, ACE2-ERA5, retains 36% of its ERA5 target's precipitation spectral power at total wavenumbers 100--179; ACE2.5-ERA5 retains 86%. In weather forecasts its ensemble spread matches its error to within 4% from day 3. Time-mean climate is on par with or better than ACE2-ERA5, the precipitation response to ENSO is improved, and the model is stable over 1000 years. Interannual variability of global mean surface temperature is shown not to be calibrated in either ACE2.5-ERA5 or its predecessor. ACE2.5-ERA5 differs from ACE2-ERA5 in three ways. Noise-conditioned layer normalization, trained with a combined CRPS and spectral energy score loss in place of mean squared error, makes it stochastic. Spectral bottlenecking with grouped convolutions cuts the Spherical Fourier Neural Operator's spectral filter parameters by more than two orders of magnitude and leaves a model a tenth the size of ACE2-ERA5. Its time step is daily rather than 6-hourly. ACE2.5-ERA5 has 3.2 times the inference throughput of ACE2-ERA5. A 6-hourly variant has weather prediction skill similar to ACE2-ERA5. A 4-degree variant reaches comparable climate skill at an order of magnitude lower training cost, enabling rapid iteration during development. We release 1-degree daily, 4-degree daily and 1-degree 6-hourly checkpoints.</span> <span class="abstract-toggle" data-id="2611.28315">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2611.28315v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2611.28315v1) · [:material-content-copy: BibTeX](../../bibtex/2611.28315.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=uncertainty-ensembles" data-tag="uncertainty-ensembles">Uncertainty & ensembles</a> <a class="md-tag" href="/explore/?t=6-hourly" data-tag="6-hourly">6-hourly</a> <a class="md-tag" href="/explore/?t=daily" data-tag="daily">Daily</a>
    { .paper-tags }

-   #### Adapting AI Weather Foundation Models to a Changing Climate { #2611.27605 }

    *Xinlei Xiong, Wenbo Hu, Shuxun Zhou, Lingxi Xie, Richang Hong, Qi Tian* · Nov 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2611.27605">AI weather foundation models learn from historical archives, while the climate distribution encountered during deployment continues to evolve. This growing model--climate mismatch motivates continual...</span><span class="abstract-full" id="full-2611.27605" hidden>AI weather foundation models learn from historical archives, while the climate distribution encountered during deployment continues to evolve. This growing model--climate mismatch motivates continual adaptation without repeated full-model retraining, but the structure of weather forecast errors determines how such adaptation should be performed. We develop an online adaptation framework that exploits two complementary error structures: geographically persistent biases and flow-dependent errors that vary with the atmospheric state. Analysis of Aurora-1.3B reveals strongly concentrated forecast-loss sensitivity in its decoder, motivating flow-dependent corrections within fixed low-dimensional sensitivity subspaces. A residual memory tracks persistent errors remaining after this correction, while a variable-wise online gate controls the contribution of the persistent component. We evaluate Aurora-1.3B using ERA5 from 1959--1968 for offline initialization and a strictly chronological 1969--2022 stream for online evaluation, with updates restricted to previously available verification targets. For 2-metre temperature, distributional departure from the historical reference, measured directly from ERA5, is associated with larger frozen-model errors and greater adaptation gains, while the adapted model maintains more stable skill across evaluation periods. Across 69 output fields and five lead times from 6 to 72 hours, our method reduces MSE and MAE by 6.90% and 6.45%, respectively, relative to $δ$-Adapter, the strongest of six online adaptation baselines.</span> <span class="abstract-toggle" data-id="2611.27605">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2611.27605v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2611.27605v1) · [:material-content-copy: BibTeX](../../bibtex/2611.27605.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=foundation-models" data-tag="foundation-models">Foundation models</a>
    { .paper-tags }

-   #### Interpretable Prototype-Conditioned Adaptation for Weather Forecasting { #2611.25848 }

    *Zhixuan Li, Hao Jiang, Chen Hui, Kai Geng, Weisi Lin* · Nov 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2611.25848">Data-driven weather forecasting requires distinguishing local states and their temporal evolution. However, learned patterns remain implicit in neural forecasters, making their influence difficult to...</span><span class="abstract-full" id="full-2611.25848" hidden>Data-driven weather forecasting requires distinguishing local states and their temporal evolution. However, learned patterns remain implicit in neural forecasters, making their influence difficult to interpret. Failing to distinguish local evolution can lead to similar forecasts for locations that develop differently, increasing prediction error. This motivates explicit references for distinguishing and interpreting local patterns. Prototypes provide explicit pattern references, but sample- or task-level conditioning leaves open how to adapt to distinct locations and variable groups. To deal with this problem, we design ProtoCast, which uses group-specific prototype banks to adapt local features while accounting for cross-variable dependencies. Specifically, (1) we combine each group's historical features and temporal change with forecast context from cross-variable attention for evolution-aware prototype matching. (2) Sparse mixtures of prototype-specific low-rank operators tailor corrections to each group and location. A gated attention block then exchanges the corrected features across groups before prediction. Each group's correction decomposes into explicit prototype contributions before this fusion. (3) We jointly train the forecasting network and operators from scratch and refit each group's prototypes before every training epoch. Slot tracking preserves prototype-operator associations, making each prototype's contribution to local corrections more interpretable. Experiments on GlobalForecast and TyphoonTracking show improved forecasting accuracy, while prototype deletion links local feature contributions to changes in prediction error. This work advances the development of more accurate and interpretable data-driven weather forecasting models. Project page: https://zhixuanli.github.io/projects/li2026protocast</span> <span class="abstract-toggle" data-id="2611.25848">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2611.25848v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2611.25848v1) · [:material-content-copy: BibTeX](../../bibtex/2611.25848.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=tropical-cyclones" data-tag="tropical-cyclones">Tropical cyclones</a> <a class="md-tag" href="/explore/?t=interpretability" data-tag="interpretability">Interpretability</a>
    { .paper-tags }

</div>

<nav class="pager" markdown="span">**1** [2](2.md) [3](3.md) [4](4.md) [5](5.md) [6](6.md) [7](7.md) [8](8.md) [9](9.md) [10](10.md) [11](11.md) [12](12.md) [13](13.md) [14](14.md) [15](15.md) [Older :material-arrow-right:](2.md){ .pager-step }</nav>

