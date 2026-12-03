---
hide:
  - navigation
  - toc
title: weatherml
---

A collection of papers on AI for weather forecasting, climate modelling and atmospheric science.

<p class="page-meta" markdown="span">1704 papers · updated 2026-12-03 · <a href="feed.xml">:material-rss: RSS</a> · <a href="all_papers.bib" download>:material-download: BibTeX</a> · <a href="https://github.com/weatherml/weatherml.github.io/issues/new?template=suggest-paper.yml">:material-plus: Suggest a paper</a></p>

## Browse by Topic

<div class="grid cards topics" markdown>

-   [Global Models](papers/global-models/index.md) <span class="topic-count">411</span>
-   [Regional Models](papers/regional-models/index.md) <span class="topic-count">70</span>
-   [Nowcasting](papers/nowcasting/index.md) <span class="topic-count">113</span>
-   [Downscaling](papers/downscaling/index.md) <span class="topic-count">113</span>
-   [Post-processing](papers/post-processing/index.md) <span class="topic-count">27</span>
-   [Data Assimilation](papers/data-assimilation/index.md) <span class="topic-count">84</span>
-   [Climate Modeling](papers/climate-modeling/index.md) <span class="topic-count">325</span>
-   [Hydrology](papers/hydrology/index.md) <span class="topic-count">41</span>
-   [Ocean & Sea Ice](papers/ocean-sea-ice/index.md) <span class="topic-count">96</span>
-   [Air Quality & Composition](papers/air-quality-composition/index.md) <span class="topic-count">79</span>
-   [Remote Sensing](papers/remote-sensing/index.md) <span class="topic-count">114</span>
-   [Other](papers/other/index.md) <span class="topic-count">231</span>

</div>

## Recent Additions

<div class="grid cards" markdown data-search-exclude>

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

-   #### Training-free hydrostatic adjustment and limiters allow stable multi-year rollouts of AI weather models { #2611.38793 }

    *Xin Wang, Zinuo Zhang, Juntao Yang, Zhuoyuan Li, Yuxuan Yang, Chenyu Dong, Jeff Adie, Simon See et al.* · Nov 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2611.38793">Artificial intelligence (AI) weather models now match or exceed state-of-the-art numerical weather prediction at medium range. Rolling these models out over months or years would extend their use to...</span><span class="abstract-full" id="full-2611.38793" hidden>Artificial intelligence (AI) weather models now match or exceed state-of-the-art numerical weather prediction at medium range. Rolling these models out over months or years would extend their use to subseasonal-to-seasonal and climate prediction, but several become unstable during long rollouts. Here we show that in FourCastNet 3 (FCN3) hydrostatic imbalance among the model's own predicted variables, largest in the tropical lower stratosphere, precedes rollout failure. We use this information to activate HADRIAN, a training-free physical corrector that leaves the model weights and its medium-range forecasts unchanged. HADRIAN passes predictions through untouched until the hydrostatic residual exceeds a fixed threshold, then restores hydrostatic balance and applies targeted corrections to the tropical stratospheric wind and near-surface temperature before each state is fed back. All 40 corrected FCN3 members initialized in 2021 and 2023 remain stable for two years, whereas all 40 of their uncorrected controls fail before the end of the second year. Over the two years, the corrected rollouts are on average 0.14K (2021 initializations) and 0.44K (2023 initializations) colder than ERA5 in global-mean 2-m temperature and retain 93--97% of its storm-track variance. In preliminary adaptations to five other models, each tested in a single rollout with targeted corrections matched to it, HADRIAN restores polar temperature cycles in GraphCast and, for about 20 months, in GenCast, reduces the cold biases of Aurora and suppresses the late Antarctic warming of AIFS, but does not stabilize FuXi. In released AI weather models, long-rollout failures that originate in hydrostatic imbalance can thus be anticipated from the models' own predictions and contained at inference time.</span> <span class="abstract-toggle" data-id="2611.38793">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2611.38793v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2611.38793v1) · [:material-content-copy: BibTeX](bibtex/2611.38793.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=subseasonal-to-seasonal" data-tag="subseasonal-to-seasonal">Subseasonal to seasonal</a>
    { .paper-tags }

-   #### Benchmarking AIMIP models over the satellite era: Reproducing the training record does not imply physical consistency { #2611.38495 }

    *Ian Baxter, Katharine Rucker, Bingrui Wu, Pedram Hassanzadeh, Tiffany Shaw* · Nov 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2611.38495">AI-based weather and climate models (AIWCMs) from the AI Model Intercomparison Project (AIMIP), capable of stable decadal emulation, are evaluated against 1981-2014 temperature and circulation trends...</span><span class="abstract-full" id="full-2611.38495" hidden>AI-based weather and climate models (AIWCMs) from the AI Model Intercomparison Project (AIMIP), capable of stable decadal emulation, are evaluated against 1981-2014 temperature and circulation trends in ERA5 and physics-based simulations, and over their 2015-2024 testing period. The best AIWCMs capture land warming and the vertical structure of tropical warming comparably to physics-based models, while others produce little warming. This results in an AIWCM intermodel spread in thermodynamic trends 2-6 times that of physics-based models. AIWCMs reproduce the patterns of observed circulation trends, including the poleward shift of the austral summer jet, a European summer wave train trend, and the Matsuno-Gill response to tropical Pacific sea surface temperatures (SSTs), with comparable spread to physics-based models. Most AIWCMs shift the jet poleward consistently with their upper-level subtropical warming, as in reanalysis, though some do so without the accompanying temperature-gradient trend. However, they systematically underestimate the magnitudes of regional circulation trends, even with these trends present in their training data. Because ERA5 contains the full forced response, agreement with observed trends does not by itself imply physical consistency. Most AIWCMs cool the lower stratosphere despite lacking the forcing inputs that cause it. Only cBottle-1-3 reproduces the quasi-biennial oscillation, and only during its training period. A CO2-ablation test shows that ACE2-ERA5 reproduces the thermodynamic and jet trends shown here through CO2, whereas physics-based models primarily attribute them to SSTs. Reproducing the training record is therefore necessary but not sufficient for trusting AIWCMs outside it.</span> <span class="abstract-toggle" data-id="2611.38495">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2611.38495v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2611.38495v1) · [:material-content-copy: BibTeX](bibtex/2611.38495.bib){ .bibtex-link }
    { .paper-links }

-   #### Multimodal Deep Learning for Flood Detection: Integrating Water Level Sensors, Rainfall, Cameras, and Satellite Imagery { #2611.38037 }

    *Ipshita Ahmed Moon, Jack Barbieri, Alfred Kalyanapu, Susmit Shannigrahi* · Nov 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2611.38037">Flood detection systems typically treat hydrometers, rainfall sensors, cameras, and satellite imagery as separate streams, which delays alerts and destabilizes stage transitions whenever a single...</span><span class="abstract-full" id="full-2611.38037" hidden>Flood detection systems typically treat hydrometers, rainfall sensors, cameras, and satellite imagery as separate streams, which delays alerts and destabilizes stage transitions whenever a single sensor is noisy or unavailable. This work presents a multimodal forecasting framework fusing all four modalities into one temporal model, converting camera and satellite imagery into continuous depth signals learned alongside physical sensor readings. Unlike formulations that classify the current flood stage from concurrent readings, the system forecasts the stage several steps ahead from only past observations, removing the circularity between what the model observes and what it predicts. Six architectures (LSTM, GRU, TCN, Transformer, Random Forest, XGBoost) are compared under identical conditions across three forecast horizons, with early- and late-fusion variants and five-seed statistical testing throughout. Multimodal fusion significantly outperforms the best single-sensor baseline at short and medium horizons, though this advantage does not hold at every horizon, a finding reported directly rather than hidden behind a best-case result. A lightweight, rule-based reasoning layer requiring no training data reduces stage oscillations by 25% while improving macro F1, evaluated directly against real field data from a flood-prone site, not simulation alone. That evaluation surfaces a specific limitation: tree-based architectures, despite strong aggregate accuracy, fail to detect severe flood events at longer horizons, a blind spot invisible in the aggregate score but confirmed on genuine field measurements. A robustness evaluation shows the system tolerates missing readings far better than corrupted ones. These results demonstrate a forecasting system tested under realistic, imperfect conditions, not idealized simulation alone.</span> <span class="abstract-toggle" data-id="2611.38037">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2611.38037v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2611.38037v1) · [:material-content-copy: BibTeX](bibtex/2611.38037.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=transformers" data-tag="transformers">Transformers</a> <a class="md-tag" href="/explore/?t=recurrent-networks" data-tag="recurrent-networks">Recurrent networks</a> <a class="md-tag" href="/explore/?t=classical-ml" data-tag="classical-ml">Classical ML</a> <a class="md-tag" href="/explore/?t=precipitation" data-tag="precipitation">Precipitation</a> <a class="md-tag" href="/explore/?t=extremes" data-tag="extremes">Extremes</a>
    { .paper-tags }

-   #### Spatial Transferability of Machine Learning Downscaling Under Varying Surface and Orographic Conditions { #2611.37369 }

    *Lewis Blunn, Alfie Bull Green, Tomas Wetherell, Ben Booth* · Nov 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2611.37369">High-resolution weather information is needed to understand local variations in hazards and impacts, but producing it with conventional numerical models is computationally expensive. Machine-learning...</span><span class="abstract-full" id="full-2611.37369" hidden>High-resolution weather information is needed to understand local variations in hazards and impacts, but producing it with conventional numerical models is computationally expensive. Machine-learning downscaling offers a faster alternative by learning to reconstruct fine-scale weather patterns from coarser model output. However, potential training datasets are available for only limited spatial domains, especially as we move to higher-resolution, urban-scale predictions, and it remains unclear whether the relationships they learn can be transferred reliably to locations with different land-surface and topographic characteristics. Here we show that a deep-learning model trained on only a few small areas can downscale near-surface air temperature from 2.2 km to 300 m resolution across previously unseen locations within the Paris region. Fine-scale temperature patterns associated with urban surfaces, water and terrain generalise rapidly, while overall performance stabilises after training on approximately five spatial patches and improves on the 2.2 km model by 5.6%. Successful transfer requires explicit high-resolution information about the land surface and the differences between coarse- and fine-resolution topography. The model generalises well to slopes outside its training range, but training solely on low-lying areas produces a warm bias over higher terrain, showing that representative elevation regimes remain necessary. These results identify the physical information and modest spatial diversity needed for transferable machine-learning downscaling, supporting its use to extend high-resolution weather information across regions where local training simulations are limited.</span> <span class="abstract-toggle" data-id="2611.37369">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2611.37369v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2611.37369v1) · [:material-content-copy: BibTeX](bibtex/2611.37369.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=km-scale" data-tag="km-scale">Km-scale</a>
    { .paper-tags }

-   #### Fine-tuning Earth System Emulators for Accurate Extreme Precipitation Projections { #2611.35198 }

    *Shahine Bouabid, Pedram Hassanzadeh, Raffaele Ferrari* · Nov 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2611.35198">Earth System Model (ESM) simulations underpin future climate risk assessment, but available projections are limited to a few scenarios due to their computational cost, and they display known biases,...</span><span class="abstract-full" id="full-2611.35198" hidden>Earth System Model (ESM) simulations underpin future climate risk assessment, but available projections are limited to a few scenarios due to their computational cost, and they display known biases, particularly for precipitation extremes. ESM emulators offer inexpensive surrogates for rapidly exploring extremes in future climate scenarios, but they inherit biases from their parent ESM. Here, we show that fine-tuning an ESM emulator, trained on simulations of current and future climates, using historical data, not only corrects the biases for the current climate, but also for a much warmer climate. Because no observations of a warmer climate exist, the approach is first validated in a controlled experiment using high-resolution simulations as a proxy. Results show that fine-tuning corrects extreme precipitation biases over land, and this correction extrapolates successfully to out-of-distribution future warming scenarios. This encouraging result indicates that historical fine-tuning preserves the response of extreme precipitation to warming learned from the ESM. The tropical sensitivity of extreme precipitation is corrected, but its spatial pattern remains largely inherited from the ESM, highlighting the importance of selecting a credible ESM to train the emulator. The same recipe is then applied using observation-based historical data to project changes in extreme precipitation under future warming. With this approach, projected increases in the frequency of rare extreme precipitation events lie at the upper end of, or above, current projections. These results demonstrate that combining ESM simulations and observations within an emulator offers a new pathway to fast, observation-constrained projections of impact-relevant phenomena, with the potential to narrow projection uncertainties.</span> <span class="abstract-toggle" data-id="2611.35198">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2611.35198v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2611.35198v1) · [:material-content-copy: BibTeX](bibtex/2611.35198.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=precipitation" data-tag="precipitation">Precipitation</a> <a class="md-tag" href="/explore/?t=extremes" data-tag="extremes">Extremes</a>
    { .paper-tags }

-   #### Arctic E2E: An End-to-End Framework for Forecasting Arctic Sea Ice and Upper-Ocean States from Heterogeneous Observations { #2611.35016 }

    *Mingqiang Wang, Xiubao Yi, Yanhai Gan, Feng Gao, Junyu Dong* · Nov 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2611.35016">Accurate short-term forecasts of Arctic sea ice and upper-ocean conditions are essential for polar navigation and offshore operations. Most data-driven forecasting models are initialized from gridded...</span><span class="abstract-full" id="full-2611.35016" hidden>Accurate short-term forecasts of Arctic sea ice and upper-ocean conditions are essential for polar navigation and offshore operations. Most data-driven forecasting models are initialized from gridded reanalysis or retrieval products, which constrains initialization timeliness and decouples observation processing from forecast objectives. We propose Arctic E2E, an end-to-end framework that forecasts Arctic sea-ice and upper-ocean states directly from heterogeneous observations. From seven days of gridded AMSR and SSMIS brightness temperatures and sparse in situ temperature-salinity profiles, a density-aware observation encoder reconstructs historical physical states, a Swin Transformer-based processor predicts the following seven days in a single pass, and two parallel decoders perform multiscale grid refinement and coordinate-conditioned point prediction. The model jointly forecasts sea-ice concentration (SIC), sea-ice thickness (SIT), and potential temperature and salinity at ten levels in the upper 0-40m on a 12km grid, and supports coordinate-conditioned temperature and salinity queries within the modeled upper ocean. Staged pretraining followed by joint optimization allows forecast errors to update the observation encoder. Training uses GLORYS12 reanalysis for processor pretraining, gridded supervision, and profile augmentation, whereas inference initializes forecasts solely from historical satellite brightness temperatures and available in situ profiles without a gridded reanalysis initial state. Across 961 validation initializations from 2023 to 2025, Arctic E2E achieves the lowest errors in six of eight metrics against six observation-to-forecast baselines, reducing seven-day window-pooled SIC and SIT root-mean-square error (RMSE) by 32.0% and 22.3%, respectively, relative to the best baseline for each metric.</span> <span class="abstract-toggle" data-id="2611.35016">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2611.35016v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2611.35016v1) · [:material-content-copy: BibTeX](bibtex/2611.35016.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=transformers" data-tag="transformers">Transformers</a> <a class="md-tag" href="/explore/?t=station-point" data-tag="station-point">Station / point</a>
    { .paper-tags }

-   #### Investigating the efficacy of vortex beam speckle patterns for the recognition of atmospheric turbulence and fractional topological charge with a deep learning model { #2611.34573 }

    *Ratikanta Swain, Allarakha Shikder, Naseem Babu, Niladri Sarkar, Aryan Raj, Raghavan K. Easwaran* · Nov 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2611.34573">Fractional topological charge (TC) enlarges the usable mode set of orbital angular momentum (OAM) links, but reading it reliably after atmospheric turbulence remains difficult. Interferometric and...</span><span class="abstract-full" id="full-2611.34573" hidden>Fractional topological charge (TC) enlarges the usable mode set of orbital angular momentum (OAM) links, but reading it reliably after atmospheric turbulence remains difficult. Interferometric and diffractive methods need an undistorted beam and a careful alignment, while most learned approaches treat integer or coarsely spaced charges and do not include turbulence. Here we ask whether the charge of a scalar vortex beam can be regressed directly from a single speckle image, and at which turbulence strength this stops working. We propagate vortex beams over 1500~m through 150 von Kármán phase screens, scatter them with a fixed random diffuser, and record $256\times256$, 16-bit speckle images for TC from 0 to 10 in steps of 0.01 and turbulence strengths $D/r_0$ from 0 to 50; the results reported here use a subset of 20\,000 images, and a data set of $10^{6}$ images is in preparation. A convolutional neural network estimates the TC and, through an auxiliary head, the turbulence category. On charges withheld from training, the mean absolute error is 0.031 without turbulence (with a common intensity scale) and rises to 0.78 at $D/r_0=10$ and 1.85 at $D/r_0=50$, against 2.5 for a constant prediction, and the turbulence category is identified correctly in 78% of the images. The results show that, at the present training size, the charge is read accurately only without turbulence, and that the charge and the turbulence oth act on the speckle grain size, which may limit the readout. Experimental validation and the extension to vector vortex beams are left for future work.</span> <span class="abstract-toggle" data-id="2611.34573">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2611.34573v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2611.34573v1) · [:material-content-copy: BibTeX](bibtex/2611.34573.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=cnn-u-net" data-tag="cnn-u-net">CNN / U-Net</a>
    { .paper-tags }

-   #### LatENSO v1.0: a learned latent state of the tropical Pacific for seasonal ENSO operators and forecasting { #2611.34296 }

    *Milad Panahi, Annalisa Bracco* · Nov 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2611.34296">Here we present LatENSO v1.0, a machine-learning forecast system for the El Niño-Southern Oscillation (ENSO) built around a learned, 32-dimensional state of the tropical Pacific. A Swin-transformer...</span><span class="abstract-full" id="full-2611.34296" hidden>Here we present LatENSO v1.0, a machine-learning forecast system for the El Niño-Southern Oscillation (ENSO) built around a learned, 32-dimensional state of the tropical Pacific. A Swin-transformer autoencoder compresses thirteen monthly-averaged ocean and atmosphere fields into 32 numbers, trained to reconstruct the fields, with no forecast target. The 32 numbers rebuild the fields as well as O(100) empirical orthogonal functions. Two seasonal operators use this state. The first is the extended nonlinear recharge oscillator (XRO) with two directions of the learned state among its variables; we call it XRO-lat. The second is a Floquet modal operator (FMO) of three damped oscillators, which forecasts a correction added to a least-squares base forecast made from four observed predictors. We evaluate both against the recharge oscillator, XRO and a deep echo-state network (DESN), all refitted on identical data, cross-validation folds and verification windows (1981-2024). Over lead times of 1-18 months, XRO-lat reaches an anomaly correlation coefficient (ACC) of 0.673, the highest of all tropical-Pacific-only (in-domain) systems and statistically indistinguishable from XRO and DESN with their eight remote-basin indices (0.685 and 0.667). From lead 15 to lead 24 it is the most skillful of all systems. Over leads 1-18, the FMO forecast (0.619) is statistically indistinguishable from every in-domain reference model (0.631-0.654). What the FMO adds to its base forecast, 0.054 in ACC, is carried by its Floquet propagation, whose generator consistently holds a prominent quasi-biennial oscillator. At leads 3-9 the FMO trails XRO, DESN and the in-domain XRO, a deficit partly attributable to its base. LatENSO combines competitive skill with trustworthiness: a compact state whose physical content can be inspected, and fully open access to code, weights and data.</span> <span class="abstract-toggle" data-id="2611.34296">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2611.34296v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2611.34296v1) · [:material-content-copy: BibTeX](bibtex/2611.34296.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=transformers" data-tag="transformers">Transformers</a> <a class="md-tag" href="/explore/?t=subseasonal-to-seasonal" data-tag="subseasonal-to-seasonal">Subseasonal to seasonal</a> <a class="md-tag" href="/explore/?t=monthly" data-tag="monthly">Monthly</a>
    { .paper-tags }

</div>

