---
hide:
  - navigation
  - toc
title: weatherml
---

A collection of papers on AI for weather forecasting, climate modelling and atmospheric science.

<p class="page-meta" markdown="span">1712 papers · updated 2026-12-06 · <a href="feed.xml">:material-rss: RSS</a> · <a href="all_papers.bib" download>:material-download: BibTeX</a> · <a href="https://github.com/weatherml/weatherml.github.io/issues/new?template=suggest-paper.yml">:material-plus: Suggest a paper</a></p>

## Browse by Topic

<div class="grid cards topics" markdown>

-   [Global Models](papers/global-models/index.md) <span class="topic-count">412</span>
-   [Regional Models](papers/regional-models/index.md) <span class="topic-count">70</span>
-   [Nowcasting](papers/nowcasting/index.md) <span class="topic-count">114</span>
-   [Downscaling](papers/downscaling/index.md) <span class="topic-count">113</span>
-   [Post-processing](papers/post-processing/index.md) <span class="topic-count">28</span>
-   [Data Assimilation](papers/data-assimilation/index.md) <span class="topic-count">84</span>
-   [Climate Modeling](papers/climate-modeling/index.md) <span class="topic-count">326</span>
-   [Hydrology](papers/hydrology/index.md) <span class="topic-count">41</span>
-   [Ocean & Sea Ice](papers/ocean-sea-ice/index.md) <span class="topic-count">97</span>
-   [Air Quality & Composition](papers/air-quality-composition/index.md) <span class="topic-count">79</span>
-   [Remote Sensing](papers/remote-sensing/index.md) <span class="topic-count">115</span>
-   [Other](papers/other/index.md) <span class="topic-count">233</span>

</div>

## Recent Additions

<div class="grid cards" markdown data-search-exclude>

-   #### Wind2Damage: Physics-Informed Dual-Task Learning for Pre-Landfall Prediction of Hurricane Wind-Induced Building Damage { #2612.06178 }

    *Bo Li, Junwei Ma, Samuel Brody, Xiangpeng Li, Ali Mostafavi* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.06178">Hurricane wind damage can affect large areas rapidly, requiring pre-landfall estimates of damage magnitude and spatial priorities. Physics-based models often require detailed building information...</span><span class="abstract-full" id="full-2612.06178" hidden>Hurricane wind damage can affect large areas rapidly, requiring pre-landfall estimates of damage magnitude and spatial priorities. Physics-based models often require detailed building information unavailable at regional scale, while data-driven models may learn event-specific patterns from limited, heterogeneous observations. Moreover, spatial priorities are typically derived from absolute damage estimates without optimizing severity ranking. We develop Wind2Damage, a lightweight physics informed dual task framework for pre landfall damage prediction. It integrates a shared wind-damage physics backbone with two task specific heads: absolute damage estimation head through residual learning and relative severity ranking head through pairwise optimization. Developed using three historical hurricanes and evaluated on Hurricane Ida, the absolute head reduced deviance by 14.1 to 27.7% relative to baseline models. The ranking head improved performance by 33.1 to 79.4% over four baseline models and identified the highest-priority 10% of cells, covering 42.7% of the severely damaged buildings. These complementary outputs can inform early damage assessment planning and targeted spatial deployment.</span> <span class="abstract-toggle" data-id="2612.06178">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.06178v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.06178v1) · [:material-content-copy: BibTeX](bibtex/2612.06178.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=physics-ml-hybrid" data-tag="physics-ml-hybrid">Physics–ML hybrid</a> <a class="md-tag" href="/explore/?t=tropical-cyclones" data-tag="tropical-cyclones">Tropical cyclones</a> <a class="md-tag" href="/explore/?t=regional" data-tag="regional">Regional</a>
    { .paper-tags }

-   #### Ocean boundary forecasts enhance hybrid dynamical-AI seasonal prediction { #2612.06156 }

    *Yanbo Nie, Agniv Sengupta, Duncan Watson-Parris, Michael J. DeFlorio, Luca Delle Monache* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.06156">Seasonal precipitation prediction is essential for climate-risk preparedness but remains challenging, motivating the exploration of the potential of hybrid dynamical-artificial intelligence (AI)...</span><span class="abstract-full" id="full-2612.06156" hidden>Seasonal precipitation prediction is essential for climate-risk preparedness but remains challenging, motivating the exploration of the potential of hybrid dynamical-artificial intelligence (AI) atmospheric models with forecast-evolving boundary conditions. We drive NeuralGCM with forecasted sea surface temperature and sea ice anomalies superimposed on climatology from reanalysis, and evaluate its hindcasts against a simplified forcing configuration with persistence and a dynamical prediction system, SEAS5, that provides the boundary conditions. Evolving forcing improves circulation and precipitation skill relative to persistence. Although performing broadly comparably in accuracy and better in uncertainty calibration, comparisons with SEAS5 vary across regions. NeuralGCM shows locally higher precipitation skill than SEAS5 over the western United States in winter and the Tibetan Plateau region in summer. Exploratory diagnostics associate these gains with jet-related variability, background-flow biases, and barotropic energy conversion. These findings highlight forecast-evolving boundaries and realistic atmospheric circulation responses as complementary key factors for hybrid seasonal prediction.</span> <span class="abstract-toggle" data-id="2612.06156">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.06156v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.06156v1) · [:material-content-copy: BibTeX](bibtex/2612.06156.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=physics-ml-hybrid" data-tag="physics-ml-hybrid">Physics–ML hybrid</a> <a class="md-tag" href="/explore/?t=precipitation" data-tag="precipitation">Precipitation</a> <a class="md-tag" href="/explore/?t=subseasonal-to-seasonal" data-tag="subseasonal-to-seasonal">Subseasonal to seasonal</a>
    { .paper-tags }

-   #### Enhancing global subseasonal forecasts with the multi-clock generative model Rescene-S2S { #2612.05767 }

    *Minjong Cheon* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.05767">Subseasonal-to-seasonal (S2S) forecasts two to six weeks ahead support agriculture, energy and disaster management; however, both operational dynamical ensembles and compact data-driven models have...</span><span class="abstract-full" id="full-2612.05767" hidden>Subseasonal-to-seasonal (S2S) forecasts two to six weeks ahead support agriculture, energy and disaster management; however, both operational dynamical ensembles and compact data-driven models have struggled to provide skillful forecasts at week 3 and beyond. Here we develop Rescene-S2S, a multi-clock generative model that combines a slow clock, which generates week means in the latent space of a geophysical autoencoder, with two fast clocks that step the full 1.5 deg atmospheric state on the grid, to predict the week-3 to week-6 mean anomalies of the global atmosphere. Rescene-S2S is significantly better than the ensemble mean of the 50-member extended-range ensemble of the European Centre for Medium-Range Weather Forecasts (ECMWF) in all 48 global comparisons of root-mean-square error and anomaly correlation for six variables on the 91 issue dates of 2022, and it raises the week-3 anomaly correlation of 2-m temperature from 0.548 to 0.687. It also has a lower root-mean-square error than the machine-learning model FuXi-S2S for every variable and lead, and its 64-member ensemble has higher decile-event Brier skill than both ensembles for every variable verified at every lead. We further perform oracle, ablation and initial-information denial experiments, which show that week-3 skill is inherited from the synoptic evolution of week 2 and that the spatial pattern of weeks 5-6 comes from the tropical atmosphere and sea surface temperature. This study highlights Rescene-S2S as an accurate and efficient tool for subseasonal prediction, trained on 40 years of reanalysis with two to three graphics processing units.</span> <span class="abstract-toggle" data-id="2612.05767">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.05767v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.05767v1) · [:material-content-copy: BibTeX](bibtex/2612.05767.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=subseasonal-to-seasonal" data-tag="subseasonal-to-seasonal">Subseasonal to seasonal</a> <a class="md-tag" href="/explore/?t=global" data-tag="global">Global</a> <a class="md-tag" href="/explore/?t=coarse" data-tag="coarse">Coarse (≥1°)</a>
    { .paper-tags }

-   #### IRRADIA: an Attention-based Neural emulation of Infrared Radiative Transfer Model for hyperspectral sensors { #2612.05495 }

    *Simone Raciti, Michele Martinazzo, Giovanni De Cillis, Alberto Ortolani, Cristina Sgattoni et al.* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.05495">Neural emulators of radiative transfer are attractive observation operators for data assimilation because they are non-linear, fast and automatically differentiable. We propose IRRADIA, a...</span><span class="abstract-full" id="full-2612.05495" hidden>Neural emulators of radiative transfer are attractive observation operators for data assimilation because they are non-linear, fast and automatically differentiable. We propose IRRADIA, a deep-learning emulator of Radiative Transfer Model (RTM) that encodes the atmospheric state into a physically consistent latent representation, built by combining an MLP and an LSTM, from which the radiance spectrum is generated. The MLP encodes the surface variables and initialises an LSTM, which then processes the vertical profiles. A cross-attention mechanism finally links this latent representation with the spectral channels. The loss function is augmented with a Spectral Angle Mapper (SAM) term that constrains spectral shape, which we show to be instrumental in high-dimensional spectral spaces. We test IRRADIA on all-sky top-of-atmosphere radiances over 100--1\,600~$\mathrm{cm^{-1}}$ (4\,167 channels) simulated by RTM $σ$-FORUM, in the context of ESA's FORUM mission. The SAM term roughly halves the error spread in every band; 90% of test errors fall within instrument noise, and a full spectrum takes $\approx 0.3$~ms. Attention proves essential for reproducing the reference Jacobians, which emerge without explicit supervision. The design transfers directly to other hyperspectral infrared sounders. fammi testo da copiare ed incollare, non codice.</span> <span class="abstract-toggle" data-id="2612.05495">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.05495v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.05495v1) · [:material-content-copy: BibTeX](bibtex/2612.05495.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=recurrent-networks" data-tag="recurrent-networks">Recurrent networks</a>
    { .paper-tags }

-   #### DistillCast: On-Policy Preference Optimization via Self-Distillation for Precipitation Nowcasting { #2612.05292 }

    *Kaiyi Xu, Junchao Gong, Wenxiao Zhao, Haobo Li, Fenghua Ling, Ben Fei* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.05292">Probabilistic precipitation nowcasting mitigates over-smoothing by modeling rainfall distributions, but still struggles to accurately predict the location and intensity of extreme precipitation,...</span><span class="abstract-full" id="full-2612.05292" hidden>Probabilistic precipitation nowcasting mitigates over-smoothing by modeling rainfall distributions, but still struggles to accurately predict the location and intensity of extreme precipitation, which motivates preference optimization to explicitly align forecasts with skill-based objectives. However, existing methods remain closed and off-policy: they cannot move beyond behaviors already present in the pretrained model, and their fixed preference data also become increasingly misaligned as the policy evolves. To overcome these limitations, we propose DistillCast, the first framework to introduce self-distillation into preference optimization for precipitation nowcasting. By deriving teacher feedback jointly from privileged future radar observations and predictions from the evolving student, DistillCast naturally constructs on-policy corrected candidates beyond the student's native candidate space. Considering the multiscale nature of precipitation, we further introduce a progressive variance adaptive diagnostic reward to evaluate these candidates. It progressively shifts the diagnostic focus from global precipitation organization to local rainfall cores throughout denoising and adaptively weights the two diagnostics based on candidate discriminability. Preference optimization then distills the best corrections validated by the diagnostic reward into the student, preserving the learned corrective capabilities at inference without privileged future observations. Experiments on three radar precipitation datasets show that DistillCast consistently improves four probabilistic models and outperforms the corresponding baselines by up to 183% in regional extreme precipitation nowcasting.</span> <span class="abstract-toggle" data-id="2612.05292">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.05292v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.05292v1) · [:material-content-copy: BibTeX](bibtex/2612.05292.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=precipitation" data-tag="precipitation">Precipitation</a>
    { .paper-tags }

-   #### ICE-T: An Integrated Ice Crystal Embeddings and Thermodynamics Dataset { #2612.04939 }

    *Joseph Ko, Hariprasath Govindarajan, Fredrik Lindsten, Vanessa Przybylo, Kara Sulia et al.* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.04939">Cloud microphysical processes remain a major source of uncertainty within atmospheric models, particularly for ice-containing clouds. Although in situ microphysical measurements have been collected...</span><span class="abstract-full" id="full-2612.04939" hidden>Cloud microphysical processes remain a major source of uncertainty within atmospheric models, particularly for ice-containing clouds. Although in situ microphysical measurements have been collected during numerous airborne field campaigns, datasets from different instruments and campaigns often remain fragmented, limiting systematic multi-campaign analyses. We present a harmonized, multi-campaign dataset that integrates ice crystal imagery from Cloud Particle Imagers (CPI) with co-located thermodynamic measurements. The dataset covers 15 airborne campaigns with thermodynamics measurements, 12 of which include Cloud Particle Imager (CPI) imagery (approximately 3.2 million images). Each image is joined with available co-located environmental and auxiliary measurements. In addition, we provide 384-dimensional and 64-dimensional embeddings of each CPI image learned using self-supervised learning. The final curated dataset contains approximately 1.8 million complete records from 11 CPI campaigns, each paired with five core thermodynamic variables: air temperature, static pressure, water vapor mixing ratio, supersaturation with respect to ice, and supersaturation with respect to liquid water. This synchronized dataset supports holistic investigations of ice microphysical processes across diverse atmospheric conditions and the development of data-driven, microphysical models.</span> <span class="abstract-toggle" data-id="2612.04939">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.04939v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.04939v1) · [:material-content-copy: BibTeX](bibtex/2612.04939.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=benchmarks-datasets" data-tag="benchmarks-datasets">Benchmarks & datasets</a>
    { .paper-tags }

-   #### Human-Agent Forensics and Recovery of an Extreme-Scale Climate Dataset { #2612.04729 }

    *Valentine G. Anantharaj, Isabella Maria Dulá Razzolini* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.04729">The Oak Ridge Leadership Computing Facility (OLCF) holds the 968 TB archive of the ECMWF IFS Experimental Nature Run at 1 km (XNR1K), of which about 135 TB are the atmospheric winds on 137 model...</span><span class="abstract-full" id="full-2612.04729" hidden>The Oak Ridge Leadership Computing Facility (OLCF) holds the 968 TB archive of the ECMWF IFS Experimental Nature Run at 1 km (XNR1K), of which about 135 TB are the atmospheric winds on 137 model levels at 1.4 km grid spacing. We found that the archived model-level winds are corrupted, most likely during post-processing, with the values multiplied by the cosine of latitude. Checks of fixity (that the stored bits are unchanged) and of metadata would have passed. A team of two scientists and an AI agent diagnosed the error from the data alone, without the source code of the model or of the post-processing software, and recovered the winds of one output time, on all 137 levels, from the archived fields of vorticity and divergence, which appear unaffected. The scientists noticed the problem and hypothesized its cause. The agent proposed the specific diagnosis and its tests, wrote all of the recovery code and interpreted the results against criteria fixed in advance; the lead author approved every criterion and ran every job at scale. Tested on ERA5, the method reproduces ECMWF's model-level winds from the ERA5 spectral fields to 16-bit rounding on all 137 levels; a pre-registered test from gridded ERA5 fields failed at one level, which we attribute to the reference data. On XNR1K, the recovered winds agree with the archived winds divided by the cosine factor to within the 16-bit rounding of the archive plus a residual of a few $10^{-5}$ of the wind. For now, the science team has decided not to regenerate the whole archive: users divide the archived winds by the cosine of latitude, which restores them except near the poles, where it amplifies the 16-bit rounding error. We report the failures as well as the successes, propose a ladder of curation autonomy, and distil nine patterns from this one case; most are common practice in agent harnesses, applied here to data curation.</span> <span class="abstract-toggle" data-id="2612.04729">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.04729v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.04729v1) · [:fontawesome-brands-github: Code](https://github.com/anantharajvg/xnr1k-vod2uv-recovery) · [:material-content-copy: BibTeX](bibtex/2612.04729.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=km-scale" data-tag="km-scale">Km-scale</a>
    { .paper-tags }

-   #### A multidecadal resolution-enhanced Arctic Sea Ice record from Generative AI { #2612.04572 }

    *Are Frode Kvanum, Malte Müller, Cyril Palerme, Matteo Crespin Jouan, Thomas Lavergne* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.04572">Passive-microwave satellite observations in the Arctic are the most important data sources for long, continuous sea-ice records, providing more than four decades of uninterrupted Arctic observations....</span><span class="abstract-full" id="full-2612.04572" hidden>Passive-microwave satellite observations in the Arctic are the most important data sources for long, continuous sea-ice records, providing more than four decades of uninterrupted Arctic observations. These records provide far-reaching support for Arctic science, including sea-ice decline, ecosystem vulnerability, climate response and human activities. Despite the length of current records, they are limited to coarse spatial resolutions, and our ability to investigate fine-scale variability from passive-microwave observations has only been possible since 2002.   Here we use conditional generative machine learning to overcome the resolution limitations of historical satellite observations by reconstructing high-resolution, AMSR-like multi-frequency brightness temperatures from historical SSM/I observations. Our model skillfully reproduces fine-scale spatial structure from modern satellite observations, and represents uncertainty through an ensemble of plausible high-resolution realizations. Our high-resolution reconstruction exhibits smaller sea-ice extent than existing records, which has implications for climate data records.   Our new satellite downscaling framework extends modern passive-microwave capabilities back to 1987, establishing a consistent high-resolution satellite record that spans more than three decades and provides spatial scales that were previously inaccessible in historical observations. Through this work, we provide a prospective path to recover previously inaccessible spatial scales from historical satellite records using modern satellite improvements with generative machine learning.</span> <span class="abstract-toggle" data-id="2612.04572">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.04572v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.04572v1) · [:material-content-copy: BibTeX](bibtex/2612.04572.bib){ .bibtex-link }
    { .paper-links }

-   #### Causal collapse in autoregressive AI emulators of the coupled Earth system { #2612.03601 }

    *Elizabeth A. Barnes, Lucas Howard, Karen A. McKinnon* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.03601">While physics-based weather and climate models are composed of coupled Earth system components, AI emulators are trained on data from the coupled record, splitting out specific fields to train...</span><span class="abstract-full" id="full-2612.03601" hidden>While physics-based weather and climate models are composed of coupled Earth system components, AI emulators are trained on data from the coupled record, splitting out specific fields to train specific components and then potentially coupling them again. Crucially, an emulator of one component (e.g., the atmosphere) is trained on data already imprinted by the others (e.g., land, ocean, ice, etc.). We explore this in the two-component Lorenz-96 system, a system that is simple enough to compute the correct causal relationships exactly, but complex enough to exhibit coupling and chaotic behaviour. We show that the emulators trained on the coupled Lorenz-96 system are unable to learn the correct causal sensitivity between the different components, and that this causal collapse is expected and well-supported by the causal inference and machine learning literature. We identify two routes to this collapse. The first operates whenever one component can be largely recovered from the emulator's other inputs, and the second when a hidden part of one component covaries with another. We show that using a training record built with a purposefully non-physical forcing sequence removes the imprinting and restores the ability of the emulator to learn the true sensitivity. While we do not believe that causal collapse explains all of the problems encountered when building AI emulators of the Earth system, we do believe it is lurking in every emulator trained on Earth system data. It remains to be seen to what extent it outweighs the many other challenges that arise during model development and use.</span> <span class="abstract-toggle" data-id="2612.03601">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.03601v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.03601v1) · [:material-content-copy: BibTeX](bibtex/2612.03601.bib){ .bibtex-link }
    { .paper-links }

-   #### Performance Evaluation of Machine Learning Methods for Forecasting the Daily Energy Yield of a Solar Power Plant Based on Meteorological Parameters { #2612.03398 }

    *Mehmet Bulut* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.03398">Due to the rapid increase in intermittent and fluctuating power generation within electrical systems, it has become essential to maintain a balance between production and consumption, and to ensure...</span><span class="abstract-full" id="full-2612.03398" hidden>Due to the rapid increase in intermittent and fluctuating power generation within electrical systems, it has become essential to maintain a balance between production and consumption, and to ensure that both are predictable. This, in turn, requires that power generation be forecast with a high degree of accuracy. In this context, predicting the electricity yield from solar power plants, a form of intermittent generation is of great importance. Meteorological parameters are the primary factors influencing electricity production in a solar power plant; however, weather conditions such as cloud cover, temperature, and pressure introduce significant uncertainties into solar energy forecasting. Regarding the input parameters for a forecasting system, both local weather conditions and historical photovoltaic (PV) output data are highly valuable. The inputs utilized in these forecasting models include actual electricity consumption, temperature, other relevant meteorological factors, solar radiation (daily sunshine duration) and calendar data. This study evaluates the performance of three different multi input, single output artificial neural network models designed to predict the daily yield of a specific solar power plant in Turkiye. The dataset used for forecasting is based on the plant's historical production figures, as well as environmental and meteorological factors. While the results indicate that the Levenberg Marquardt (LM) algorithm performs better in terms of overall prediction, the Bayesian Regularization (BR) algorithm, when assessed based on test performance 'R=0.8126' demonstrates a more balanced and stable generalization capability when applied to new, unseen data.</span> <span class="abstract-toggle" data-id="2612.03398">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.03398v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.03398v1) · [:material-content-copy: BibTeX](bibtex/2612.03398.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=evaluation" data-tag="evaluation">Evaluation</a> <a class="md-tag" href="/explore/?t=energy" data-tag="energy">Energy</a> <a class="md-tag" href="/explore/?t=daily" data-tag="daily">Daily</a>
    { .paper-tags }

-   #### Axolotl: Generation of Area Forecast Discussions From AI Weather Models { #2612.03043 }

    *Aristeidis Panos, John Bronskill, Rupert Menneer, Cristiana Diaconu, Aliaksandra Shysheya et al.* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.03043">AI weather models produce increasingly high-dimensional forecasts spanning many variables, atmospheric levels, locations, and lead times. For downstream use, these numerical forecasts often need to...</span><span class="abstract-full" id="full-2612.03043" hidden>AI weather models produce increasingly high-dimensional forecasts spanning many variables, atmospheric levels, locations, and lead times. For downstream use, these numerical forecasts often need to be interpreted and transformed into concise, application-relevant information such as area forecast discussions (AFDs). Large language models (LLMs) provide a natural mechanism for this transformation, but require an effective means to connect to the rich forecast state produced by the weather model. We introduce Axolotl, a parameter-efficient framework that connects an AI weather model to an LLM through the weather model's internal latent state. Latent forecast embeddings for the region of interest are projected into the LLM's input embedding space and processed alongside the text prompt. Both model backbones remain frozen, with only lightweight projection and adaptation parameters learned. We compare this latent interface with alternatives based on text summaries of selected variables and the native gridded spatial fields output by weather models. We train and evaluate our system using more than 800,000 paired weather states and forecast targets derived from National Weather Service Area Forecast Discussions. The latent interface achieves the strongest aggregate performance on a multiple-choice meteorological interpretation task, outperforming a frontier model by a margin of 21.8 percentage points. It also performs strongly on open-ended forecast generation where nearly 60% of the generated forecasts receive a score of 6 or 7 on a seven-point scale from an LLM-as-a-judge, while a novel learned weather-state-text evaluator classifies 93.6% of the generations as consistent with the provided weather state.</span> <span class="abstract-toggle" data-id="2612.03043">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.03043v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.03043v1) · [:material-content-copy: BibTeX](bibtex/2612.03043.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=llms-agents" data-tag="llms-agents">LLMs & agents</a>
    { .paper-tags }

-   #### ENSO Simulation in a Coupled AI Climate Emulator { #2612.02784 }

    *Gerardo A. Rivera Tello, Jake W. Casselman, Christina Karamperidou* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.02784">Coupled climate emulators based on artificial intelligence simulate centuries of climate at a fraction of the cost of their training models. Their evaluation has focused on El Niño-Southern...</span><span class="abstract-full" id="full-2612.02784" hidden>Coupled climate emulators based on artificial intelligence simulate centuries of climate at a fraction of the cost of their training models. Their evaluation has focused on El Niño-Southern Oscillation (ENSO) statistics, and whether they reproduce the processes that generate it remains largely untested. We evaluate ENSO in five 500-yr control simulations of SamudrACE against its training model GFDL-CM4, reanalyses, and 37 CMIP6 models. We examine its feedbacks, recharge oscillator dynamics, and heat budget together with its statistics and teleconnections. SamudrACE largely inherits the tropical Pacific mean state, the ENSO feedbacks, and the recharge oscillator period of GFDL-CM4. It also retains the frequency of eastern Pacific and coastal El Niño events and the relationship between ENSO amplitude and the zonal sea surface temperature gradient. Its main departure is a weaker stochastic forcing, consistent with its lower ENSO amplitude and the near absence of very strong events. This weaker ENSO is more regular, with most of its variability near 3 years and El Niño events that tend to recur at that interval, consistent with locking to a subharmonic of the annual cycle. Such a regular oscillation affects predictability, with a decrease in the autocorrelation of Niño-3.4 anomalies across boreal spring about twice as large as in its training model. With weaker warm anomalies in the eastern Pacific, the tropical rainfall response is displaced westward, while boreal winter teleconnections are otherwise retained. These results suggest that although coupled emulators can reproduce ENSO statistics, some of the processes that generate it may need improvement.</span> <span class="abstract-toggle" data-id="2612.02784">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.02784v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.02784v1) · [:material-content-copy: BibTeX](bibtex/2612.02784.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=subseasonal-to-seasonal" data-tag="subseasonal-to-seasonal">Subseasonal to seasonal</a>
    { .paper-tags }

-   #### Observation-space verification of AI weather models in JEDI { #2612.02723 }

    *Clémentine Hardy Gas, Yannick Trémolet, François Hébert, Liam Adams, Fábio Diniz, Steven Vahl et al.* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.02723">Machine-learning weather models now forecast the atmosphere about as well as conventional physics-based models when both are compared with gridded reanalyses. Using them in data assimilation, where...</span><span class="abstract-full" id="full-2612.02723" hidden>Machine-learning weather models now forecast the atmosphere about as well as conventional physics-based models when both are compared with gridded reanalyses. Using them in data assimilation, where forecasts are combined with observations to estimate the state of the atmosphere, requires a stricter test: their forecasts must reproduce what real instruments measure when converted into the observed quantities by the same software that the assimilation system uses. We add to the Joint Effort for Data assimilation Integration (JEDI) a generic interface through which a forecast model is run while JEDI computes the simulated observations along the forecast. We use it to compare two versions of the European Centre for Medium-Range Weather Forecasts Artificial Intelligence Forecasting System (AIFS), with 13 pressure levels and 137 model levels, and the hybrid NeuralGCM model with a physics-based model, the Model for Prediction Across Scales (MPAS). Observation-minus-forecast (O-F) departures for radiosondes, aircraft, satellite winds and satellite radiances are computed over daily 30-hour forecasts in July 2026, without assimilating any observations.   For cloud-free scenes over the ocean and below the stratosphere, the machine-learning forecasts are as close to or closer to the observations than the physics-based reference for most observation types, and this is not explained by a loss of forecast variability. Elsewhere, the differences come mainly from how the model state is presented to the observation calculations: the number of vertical levels, the height of the model top, how often forecast states are provided, and quantities the models do not predict, cloud in particular. The 137-level AIFS meets our screening criteria for most observation types. The results show which observations each model can already support in data assimilation and which require further development.</span> <span class="abstract-toggle" data-id="2612.02723">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.02723v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.02723v1) · [:material-content-copy: BibTeX](bibtex/2612.02723.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=physics-ml-hybrid" data-tag="physics-ml-hybrid">Physics–ML hybrid</a> <a class="md-tag" href="/explore/?t=evaluation" data-tag="evaluation">Evaluation</a> <a class="md-tag" href="/explore/?t=daily" data-tag="daily">Daily</a>
    { .paper-tags }

-   #### Integrating Surface Observations and Numerical Weather Prediction Guidance for Wind Gust Nowcasting Using a Tabular Foundation Model { #2612.02711 }

    *Chau-Lam Yu, Harish Baki, Sukanta Basu* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.02711">Nowcasting of extreme convective wind gusts remains challenging because of their rapid evolution and highly localized occurrence. Existing approaches generally rely on two complementary sources of...</span><span class="abstract-full" id="full-2612.02711" hidden>Nowcasting of extreme convective wind gusts remains challenging because of their rapid evolution and highly localized occurrence. Existing approaches generally rely on two complementary sources of predictability: recent surface observations, which capture local atmospheric boundary layer conditions, and numerical weather prediction (NWP) forecasts, which provide forward-looking guidance on the mesoscale and synoptic-scale evolution of the atmosphere. In this study, we develop a hybrid wind gust nowcasting framework based on the Tabular Prior-data Fitted Network (TabPFN), a pretrained foundation model for tabular prediction. The framework uses near-surface observations from the New York State Mesonet (NYSM) in conjunction with archived forecasts from the High-Resolution Rapid Refresh (HRRR) model. To account for spatial variability, we further augment the predictors with neighborhood-based lagged cross-correlations derived from historical NYSM observations. We evaluate the framework against four baselines: (i) persistence, (ii) raw HRRR gust potential, (iii) TabPFN-based statistical postprocessing of HRRR guidance, and (iv) TabPFN-based prediction using NYSM observations alone. Backtesting results show that the hybrid framework outperforms all four baselines over the entire six-hour forecast horizon and better captures the spatiotemporal evolution of extreme wind gust events. Feature importance analysis reveals a gradual shift in predictor importance with forecast lead time. Recent surface observations dominate the short-lead predictions, whereas HRRR-derived predictors become increasingly important beyond 2-3 hours and eventually dominate. These findings demonstrate the promise of pretrained tabular foundation models as computationally efficient tools for wind gust nowcasting, because they integrate the complementary sources of predictability from recent observations and NWP guidance.</span> <span class="abstract-toggle" data-id="2612.02711">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.02711v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.02711v1) · [:material-content-copy: BibTeX](bibtex/2612.02711.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=foundation-models" data-tag="foundation-models">Foundation models</a>
    { .paper-tags }

-   #### Generative emulation of past and near-future climate variability { #2612.02227 }

    *Violette Launeau, Mathieu Vrac, Francesco Immorlano, Léo Lemordant, Stephan Mandt, Pierre Gentine* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.02227">Recent climate extremes have exceeded many historical observational records. Yet, estimating changes in those extremes with Earth System Models is limited by their biases and the cost of those...</span><span class="abstract-full" id="full-2612.02227" hidden>Recent climate extremes have exceeded many historical observational records. Yet, estimating changes in those extremes with Earth System Models is limited by their biases and the cost of those simulations, inherently limiting the sampling of the rarest extreme events. To address this gap, we train Genevra, a flow-matching generative model on an Earth System Model large ensemble to learn the joint distribution of monthly temperature and precipitation anomalies as a function of CO2 concentration, aerosols, and month, and fine-tune on reanalysis correcting both mean and rare-event statistics. On mean state, extreme-value statistics and temperature-precipitation dependence, the fine-tuned model performs on par with established statistical bias correction methods. Whereas these methods are limited to the number of realizations the Earth System Model provides, Genevra is able to achieve unprecedented sampling of past and future climate variability at the global scale, including the simulation of rare extreme events.</span> <span class="abstract-toggle" data-id="2612.02227">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.02227v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.02227v1) · [:material-content-copy: BibTeX](bibtex/2612.02227.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=precipitation" data-tag="precipitation">Precipitation</a> <a class="md-tag" href="/explore/?t=extremes" data-tag="extremes">Extremes</a> <a class="md-tag" href="/explore/?t=global" data-tag="global">Global</a> <a class="md-tag" href="/explore/?t=monthly" data-tag="monthly">Monthly</a>
    { .paper-tags }

-   #### A stage-by-stage checklist for responsible AI in weather and climate modelling { #2612.01953 }

    *Amirpasha Mozaffari, Filippo Dainelli, Marina Castaño, Lluís Palma, Alessio Melli et al.* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.01953">As machine learning and artificial intelligence find their way into nearly every aspect of climate, weather, and Earth system modelling, it is worth analysing how our design decisions shape the...</span><span class="abstract-full" id="full-2612.01953" hidden>As machine learning and artificial intelligence find their way into nearly every aspect of climate, weather, and Earth system modelling, it is worth analysing how our design decisions shape the science, the computational resources required, and the communities affected by our models. A growing body of literature discusses the ethical, equitable, green, transparent, and trustworthy implementation of ML/AI in Earth and environmental sciences, yet translating these principles into day-to-day research practice remains a challenge. Here, we distill these discussions into a practical checklist that ML/AI and Earth science practitioners can use to assess their own applications across three dimensions of responsible AI: environmental sustainability, equity and fairness, and trustworthiness and transparency. For each question, we point to concrete examples and actionable suggestions from recent literature, in order to bridge the gap between aspirational principles and the decisions researchers face at every stage of the model development pipeline.</span> <span class="abstract-toggle" data-id="2612.01953">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.01953v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.01953v1) · [:material-content-copy: BibTeX](bibtex/2612.01953.bib){ .bibtex-link }
    { .paper-links }

-   #### Quantum-Enhanced RainNet: A Hybrid Quantum-Classical Framework for Pixel-Level Segmentation of Hourly Heavy-Rainfall Events { #2612.00839 }

    *Zhaowei Li, Yixiong Chen, Yin Tao, Tianqi Zong, Jianjian Gao, Jiaqi Chen, Xinyuan Qin, Qiankun Wang et al.* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.00839">Accurate nowcasting of heavy rainfall remains difficult because convective extremes evolve abruptly, are highly non-stationary, and occupy only a small fraction of radar pixels. Existing deep...</span><span class="abstract-full" id="full-2612.00839" hidden>Accurate nowcasting of heavy rainfall remains difficult because convective extremes evolve abruptly, are highly non-stationary, and occupy only a small fraction of radar pixels. Existing deep learning models frequently generate over-smoothed predictions and excessive false alarms, especially at high rainfall thresholds. We propose Quantum Enhanced RainNet (QERainNet), a hybrid quantum-classical framework for pixel-level segmentation of hourly heavy rainfall events from radar sequences. Built on an EfficientNet-B4 encoder and a RainNet-style decoder, the framework introduces parameterized quantum circuits as lightweight feature-modulation operators. A quantum squeeze-and-excitation (QuantumSE) module is inserted into the encoder to recalibrate channel responses and strengthen convective-core-sensitive features, while a quantum bridge (QuantumBridge) module is placed at the bottleneck to enhance the separability of rare heavy rainfall patterns in high-level semantic space. Experiments on reprocessed radar precipitation data from the German Weather Service show that the proposed framework outperforms recurrent and transformer-based baselines across all evaluated thresholds. At the most challenging 1-hour accumulation threshold of 20 mm, QERainNet improves the Critical Success Index from 0.0567 to 0.0922 and reduces the False Alarm Ratio from 0.9368 to 0.8863 relative to Earthformer, indicating a better detection--false-alarm trade-off. Ablation results show that the two quantum modules play complementary roles in suppressing background-induced false alarms and enhancing event-sensitive semantics. End-to-end inference on the Tianyan-176 superconducting quantum computer system provides preliminary evidence that the proposed modulation mechanism can be executed on noisy intermediate-scale quantum hardware with nearly the same verification performance as in simulation.</span> <span class="abstract-toggle" data-id="2612.00839">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.00839v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.00839v1) · [:material-content-copy: BibTeX](bibtex/2612.00839.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=precipitation" data-tag="precipitation">Precipitation</a> <a class="md-tag" href="/explore/?t=hourly" data-tag="hourly">Hourly</a>
    { .paper-tags }

-   #### A Multi-Agent Artificial Intelligence Platform for Integrating State-of-the-Art AI Forecasting Models in the Atmospheric Sciences { #2612.00613 }

    *Bayley Knights, Erick Giovani Sperandio Nascimento* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.00613">Data-driven emulators of NWP, such as Pangu-Weather, FuXi, the ECMWF AIFS and Google WeatherNext2, now rival operational physics-based systems at a fraction of the inference cost, and Aurora extends...</span><span class="abstract-full" id="full-2612.00613" hidden>Data-driven emulators of NWP, such as Pangu-Weather, FuXi, the ECMWF AIFS and Google WeatherNext2, now rival operational physics-based systems at a fraction of the inference cost, and Aurora extends the approach to particulate air pollution. Their outputs, however, are global gridded fields that need dedicated compute infrastructure, analysis-grade input data and domain expertise to use, so they rarely reach the people whose decisions depend on weather and air quality. Existing language-model systems in the atmospheric sciences either assist scientists working with archived data or answer from documents, observations or a single conventional forecast service. This paper presents NimbusAI, to the authors' knowledge the first multi-agent AI system for the atmospheric sciences that couples open-weight language models, from SLMs to LLMs, with several open-weight AI weather and air quality forecasting models running on infrastructure the operator controls, and delivers their forecasts to non-expert users through natural language. A declarative registry makes six forecast sources interchangeable at runtime: conventional NWP, two hosted AI emulators, and Pangu-Weather, FuXi and Aurora run on-premise as scheduled batch jobs. Each source declares, field by field, whether a value is predicted, derived, borrowed from another model with attribution, or absent, and a missing value is reported as missing instead of being filled in. All 14 control answers on the default configuration were grounded in the retrieved data, against 12 of 14 when the same pipeline ran on laptop-class SLMs, and specialist selection reached an F1 score of 0.987 with perfect recall. Six post-hoc verification mechanisms changed the result by a single answer, so they disclose defects but do not prevent them. The changes that improved grounding were made in how sources and their capabilities are described to the agents.</span> <span class="abstract-toggle" data-id="2612.00613">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.00613v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.00613v1) · [:material-content-copy: BibTeX](bibtex/2612.00613.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=llms-agents" data-tag="llms-agents">LLMs & agents</a> <a class="md-tag" href="/explore/?t=global" data-tag="global">Global</a>
    { .paper-tags }

-   #### VistaCast: Global Subseasonal-to-Seasonal Weather Forecasting with One-Step Generative Ensemble { #2611.41660 }

    *Zhewen Hou, Chuang Wang* · Nov 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2611.41660">Accurate subseasonal-to-seasonal (S2S) forecasting is critical for resource planning and disaster preparedness in a changing climate. However, it remains challenging due to the chaotic nature of the...</span><span class="abstract-full" id="full-2611.41660" hidden>Accurate subseasonal-to-seasonal (S2S) forecasting is critical for resource planning and disaster preparedness in a changing climate. However, it remains challenging due to the chaotic nature of the atmosphere. Deterministic AI models suffer from oversmoothing and error accumulation, while generative models are too costly for optimization and inference. In this paper, we present VistaCast, a global forecasting model that couples a deterministic Spherical Fourier Neural Operator with a one-step generator to produce 44-day ensemble forecasts. With flow matching, our generator maps source noise to state-dependent forecast residuals in a single network evaluation, making it computationally tractable to finetune multi-member ensembles across long autoregressive trajectories using the continuous ranked probability score (CRPS). We initialize generation from a physics-informed source distribution that encodes the cross-variable spectral covariance, spatial error variance, and temporal correlation of forecast residuals. Extensive experiments on the ERA5 reanalysis dataset demonstrate that our model matches or exceeds the forecast skill of traditional numerical methods and leading data-driven models, with only a fraction of the training and inference cost. Ablation studies show that our ensemble finetuning over long rollouts improves accuracy and that our noise source design better preserves physical consistency.</span> <span class="abstract-toggle" data-id="2611.41660">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2611.41660v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2611.41660v1) · [:material-content-copy: BibTeX](bibtex/2611.41660.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=diffusion-flow-matching" data-tag="diffusion-flow-matching">Diffusion & flow matching</a> <a class="md-tag" href="/explore/?t=neural-operators" data-tag="neural-operators">Neural operators</a> <a class="md-tag" href="/explore/?t=physics-ml-hybrid" data-tag="physics-ml-hybrid">Physics–ML hybrid</a> <a class="md-tag" href="/explore/?t=subseasonal-to-seasonal" data-tag="subseasonal-to-seasonal">Subseasonal to seasonal</a> <a class="md-tag" href="/explore/?t=uncertainty-ensembles" data-tag="uncertainty-ensembles">Uncertainty & ensembles</a> <a class="md-tag" href="/explore/?t=global" data-tag="global">Global</a>
    { .paper-tags }

-   #### Language-model agents map and edit the weights of climate emulators { #2611.41428 }

    *Dmitrii Pantiukhin, Ivan Kuznetsov, Kacper Nowak, Boris Shapkin, Nikolay Koldunov* · Nov 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2611.41428">Machine-learning weather and climate emulators run far faster than physics-based models, yet some long runs drift, develop biases or fail. Released weights are fixed, and retraining them requires...</span><span class="abstract-full" id="full-2611.41428" hidden>Machine-learning weather and climate emulators run far faster than physics-based models, yet some long runs drift, develop biases or fail. Released weights are fixed, and retraining them requires computing resources. Here we map and edit model weights directly to reduce such errors. Under human supervision, language-model agents ran tests, recorded predictions beforehand and audited each other. Across 20 model components, scaling the original weights of a typical group changed the first forecast step more than a random change of the same size in 9, about as much in 6 and less in 5. Seven ACE-family atmosphere models shared one broad sensitivity ranking. Three targeted edits reduced instability or bias. Unedited 1.4$^\circ$ stochastic NeuralGCM failed after about four months in our initial runs; edited upper-level wind weights, together with the developers' pressure correction, prevented breakdown across 5-11-year runs. DLESyM v1.0 with its default atmosphere and ocean networks had an Arctic warm bias in our runs; edited ocean weights lowered its global near-surface temperature error by 35-38% across five multi-year runs within the training period. In Pangu-Weather, editing the output-layer weights that produce near-surface temperature reduced the mean cold bias after 60 days from -2.09 to -0.78 K across 24 training-period initial conditions. These edits are targeted fixes for specific errors, not general model improvements. Yet they show that emulator weights can be measured, tested and adjusted, a step towards explaining how these models work.</span> <span class="abstract-toggle" data-id="2611.41428">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2611.41428v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2611.41428v1) · [:material-content-copy: BibTeX](bibtex/2611.41428.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=physics-ml-hybrid" data-tag="physics-ml-hybrid">Physics–ML hybrid</a>
    { .paper-tags }

-   #### Machine Learning for Climate Downscaling in CORDEX: Opportunities and Challenges { #2611.40450 }

    *Neelesh Rampal, José M. Gutiérrez, Jorge Baño-Medina, Maria Laura Bettolli, Antoine Doury et al.* · Nov 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2611.40450">The Coordinated Regional Climate Downscaling Experiment (CORDEX) has been instrumental in advancing regional climate modeling and in enabling the provision of high-resolution climate information for...</span><span class="abstract-full" id="full-2611.40450" hidden>The Coordinated Regional Climate Downscaling Experiment (CORDEX) has been instrumental in advancing regional climate modeling and in enabling the provision of high-resolution climate information for climate services worldwide. However, the high computational cost of regional climate models (RCMs) remains a significant barrier to producing large ensembles of continental-scale projections at fine spatial resolution. The computational barrier also hinders the ability of many regions (particularly across the Global South) to participate in these efforts. Over the past two decades, machine learning (ML) has emerged as a promising and computationally efficient alternative for climate downscaling, yet significant challenges remain in systematically assessing the performance, robustness and applicability of the diverse range of ML-based approaches across climatic regions. The current lack of coordination further hampers progress, and ultimately trust in the projection output, underscoring the need for improved standardization, benchmarking, and shared best practices. The CORDEX Task Force on Machine Learning was established to address these challenges by coordinating ML-based downscaling activities and ensuring alignment with other CORDEX activities. A key activity was CORDEX-ML-Bench, a lasting set of experiments, protocols, and datasets that supported an intercomparison of 40 models from over 20 institutions and yielded important findings on model comparison, extrapolation, and transferability. This paper presents the Task Force's outcomes: proposed terminology for a field with heterogeneous naming and framing, a mapping of the current landscape, and advances in benchmarking and evaluation. It also identifies open scientific challenges and future directions for a follow-up Task Team within CORDEX.</span> <span class="abstract-toggle" data-id="2611.40450">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2611.40450v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2611.40450v1) · [:material-content-copy: BibTeX](bibtex/2611.40450.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=global" data-tag="global">Global</a> <a class="md-tag" href="/explore/?t=regional" data-tag="regional">Regional</a>
    { .paper-tags }

-   #### Subseasonal Predictability and Atmospheric Dynamics of the 2025 Los Angeles Wildfires Revealed by Hybrid Machine-Learning Simulations { #2611.40166 }

    *Ziming Chen, L. Ruby Leung, Sandro W. Lubis, Jian Lu, Wenyu Zhou, Sally Wang, Ya Wang, Yun Qian* · Nov 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2611.40166">The January 2025 Los Angeles wildfires (7 to 31 January 2025) caused widespread fatalities and extensive structural damage. In the preceding weeks, a strong quasi-stationary wave (QSW), characterized...</span><span class="abstract-full" id="full-2611.40166" hidden>The January 2025 Los Angeles wildfires (7 to 31 January 2025) caused widespread fatalities and extensive structural damage. In the preceding weeks, a strong quasi-stationary wave (QSW), characterized by upper-level anticyclonic circulation, persisted over the western United States. Despite its substantial impacts, the dynamics and subseasonal predictability of this circulation pattern remain unexplored. Here, we investigate the large-scale circulations preceding the fires using a large ensemble of simulations from 1 December 2024 to 31 January 2025, generated by NeuralGCM, a hybrid model combining a dynamical core with machine-learning-based physics. By isolating a 50-member involution ensemble constrained solely to observed North American circulation during 5 to 10 December 2024, we skillfully capture the observed QSW evolution from 11 December 2024 to 7 January 2025, up to one month in advance of the wildfire event.Sensitivity experiments indicate that atmospheric initial conditions account for 52% of the QSW anomaly, with Madden-Julian Oscillation (MJO) convection over the tropical western Pacific acting as a key dynamical pathway. The combined MJO and La Niña-related sea surface temperature anomalies prolonged the QSW persistence to 11 days, compared with 6 days in climatology. These results demonstrate subseasonal predictability of persistent large-scale circulation patterns preceding extreme wildfires up to one month ahead. They also highlight the potential of combining hybrid ML models with physics-guided ensemble sampling to identify windows of opportunity for anticipating such low-likelihood high-impact extreme events on subseasonal timescales.</span> <span class="abstract-toggle" data-id="2611.40166">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2611.40166v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2611.40166v1) · [:material-content-copy: BibTeX](bibtex/2611.40166.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=physics-ml-hybrid" data-tag="physics-ml-hybrid">Physics–ML hybrid</a> <a class="md-tag" href="/explore/?t=extremes" data-tag="extremes">Extremes</a> <a class="md-tag" href="/explore/?t=subseasonal-to-seasonal" data-tag="subseasonal-to-seasonal">Subseasonal to seasonal</a> <a class="md-tag" href="/explore/?t=uncertainty-ensembles" data-tag="uncertainty-ensembles">Uncertainty & ensembles</a>
    { .paper-tags }

-   #### AI Climate Emulators Reproduce Their Parents' Temperature Extremes but Lose Land Memory { #2611.40084 }

    *Gan Zhang* · Nov 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2611.40084">An AI climate emulator imitates its parent, the model or reanalysis it is trained on, so a departure from observations may come from either. Using identical diagnostics of temperature extremes and...</span><span class="abstract-full" id="full-2611.40084" hidden>An AI climate emulator imitates its parent, the model or reanalysis it is trained on, so a departure from observations may come from either. Using identical diagnostics of temperature extremes and land memory, we compare three Ai2 Climate Emulators (ACE2) with their parents (SHiELD and ERA5) and with independent physical (CAM6) and hybrid AI (NeuralGCM) models. The ACE2 emulators largely reproduce their parents' temperature extremes. The SHiELD-trained emulators produce SHiELD-like regional tail-bias pattern and excess hot days, while the ERA5-trained emulator matches ERA5's hot days. In summer, the ACE2 emulators' land temperature autocorrelation falls below 0.1 within 8 days, against 12 days in SHiELD and 11 in ERA5. NeuralGCM appears to retain this memory better, but all AI models tested lose most of the precipitation memory that their parents store in soil moisture. Temperature persistence alone thus cannot guarantee the land-atmosphere coupling behind soil-moisture-driven predictability and drought-heat compounding.</span> <span class="abstract-toggle" data-id="2611.40084">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2611.40084v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2611.40084v1) · [:material-content-copy: BibTeX](bibtex/2611.40084.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=physics-ml-hybrid" data-tag="physics-ml-hybrid">Physics–ML hybrid</a>
    { .paper-tags }

-   #### Enhancing Medium-range Global Weather Forecasting with Spherical Harmonic Test-Time Calibration { #2611.39581 }

    *Ziyu Zhou, Jianyu Lai, Tian Zhou, Yuxuan Liang, James Kwok* · Nov 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2611.39581">Accurate medium-range global weather forecasting is critical for disaster preparedness and resource management, yet deployed data-driven forecasters still exhibit systematic errors that vary across...</span><span class="abstract-full" id="full-2611.39581" hidden>Accurate medium-range global weather forecasting is critical for disaster preparedness and resource management, yet deployed data-driven forecasters still exhibit systematic errors that vary across variables, regions, and lead times. Although the ground truth of issued forecasts becomes available continuously after deployment, existing neural calibrators either fix their parameters after offline training or rely on iterative gradient updates that trade off adaptation speed, stability, and computational cost. In this paper, we propose SphereTTC, the first gradient-free test-time calibration framework that refines the outputs of frozen global weather forecasters within a truncated spherical harmonic subspace using delayed ground truth. It couples: (1) a spherical harmonic residual correction with smooth spectral tapering, which constrains the spatial complexity of each adjustment while preserving fine-scale structure; (2) a closed-form, identity-regularized affine update estimated from a rolling history of forecast-ground-truth pairs; and (3) a chronological validation gate that sets the correction strength by evaluating corrections fitted on earlier pairs against more recent ones. Extensive experiments on ERA5 show that SphereTTC consistently reduces the overall nRMSE of all 11 forecasting backbones by 4.2% on average and outperforms existing calibration methods in error reduction.</span> <span class="abstract-toggle" data-id="2611.39581">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2611.39581v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2611.39581v1) · [:material-content-copy: BibTeX](bibtex/2611.39581.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=uncertainty-ensembles" data-tag="uncertainty-ensembles">Uncertainty & ensembles</a> <a class="md-tag" href="/explore/?t=global" data-tag="global">Global</a>
    { .paper-tags }

</div>

