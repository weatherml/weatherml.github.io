---
hide:
  - navigation
  - toc
title: weatherml
---

A collection of papers on AI for weather forecasting, climate modelling and atmospheric science.

<p class="page-meta" markdown="span">1775 papers · updated 2026-12-27 · <a href="feed.xml">:material-rss: RSS</a> · <a href="all_papers.bib" download>:material-download: BibTeX</a> · <a href="https://github.com/weatherml/weatherml.github.io/issues/new?template=suggest-paper.yml">:material-plus: Suggest a paper</a></p>

## Browse by Topic

<div class="grid cards topics" markdown>

-   [Global Models](papers/global-models/index.md) <span class="topic-count">427</span>
-   [Regional Models](papers/regional-models/index.md) <span class="topic-count">78</span>
-   [Nowcasting](papers/nowcasting/index.md) <span class="topic-count">118</span>
-   [Downscaling](papers/downscaling/index.md) <span class="topic-count">114</span>
-   [Post-processing](papers/post-processing/index.md) <span class="topic-count">31</span>
-   [Data Assimilation](papers/data-assimilation/index.md) <span class="topic-count">89</span>
-   [Climate Modeling](papers/climate-modeling/index.md) <span class="topic-count">336</span>
-   [Hydrology](papers/hydrology/index.md) <span class="topic-count">41</span>
-   [Ocean & Sea Ice](papers/ocean-sea-ice/index.md) <span class="topic-count">99</span>
-   [Air Quality & Composition](papers/air-quality-composition/index.md) <span class="topic-count">82</span>
-   [Remote Sensing](papers/remote-sensing/index.md) <span class="topic-count">117</span>
-   [Other](papers/other/index.md) <span class="topic-count">243</span>

</div>

## Recent Additions

<div class="grid cards" markdown data-search-exclude>

-   #### Product Error Networks: A Deep Learning Framework for Probabilistic Bias Correction of Radar Rainfall Errors across CONUS { #2612.40160 }

    *Levi Harris, Danish Mansoor, Auroop Ganguly* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.40160">Ground radar networks supply near-real-time precipitation observations over large areas, providing essential decision support to transportation managers, aviators, hydrologists, and meteorologists...</span><span class="abstract-full" id="full-2612.40160" hidden>Ground radar networks supply near-real-time precipitation observations over large areas, providing essential decision support to transportation managers, aviators, hydrologists, and meteorologists across the contiguous United States (CONUS). For practical reasons, raw radar observations are processed into gridded datasets that enable additional applications to hydrologic modeling, water balance studies, and forecast validation. However, these products are known to degrade substantially in regions with coverage gaps and complex mountainous terrain, including large swaths of California and the Pacific Northwest. While machine learning methods have been proposed for deterministic bias correction, prior studies have been limited to regional or local scales and focus on daily rather than hourly precipitation. In practice, stakeholders need hourly estimates of both product bias and uncertainty across the U.S. to make informed decisions and support probabilistic modeling applications. To address this gap, we propose a deep learning framework that generates probabilistic bias corrections of the Multi-Radar Multi-Sensor (MRMS) radar QPE across CONUS at hourly-to-daily timescales. Our proposed product error networks learn to correct diverse and event-specific error sources (overshooting, beam blockage, radar outages) by mapping from auxiliary variables to surface observations. Evaluated during 2025 (a full year of test data), our method enhances both deterministic and probabilistic MRMS skill in the West---reducing hourly mean absolute error by 23.2% while improving probability score by 21.4% compared to established probabilistic models. Our results demonstrate that product error networks enhance the real-world utility of gridded radar rainfall products by correcting systematic biases and generating high-resolution uncertainty estimates, information which is currently unavailable in operations.</span> <span class="abstract-toggle" data-id="2612.40160">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.40160v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.40160v1) · [:material-content-copy: BibTeX](bibtex/2612.40160.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=precipitation" data-tag="precipitation">Precipitation</a> <a class="md-tag" href="/explore/?t=uncertainty-ensembles" data-tag="uncertainty-ensembles">Uncertainty & ensembles</a> <a class="md-tag" href="/explore/?t=regional" data-tag="regional">Regional</a> <a class="md-tag" href="/explore/?t=hourly" data-tag="hourly">Hourly</a> <a class="md-tag" href="/explore/?t=daily" data-tag="daily">Daily</a>
    { .paper-tags }

-   #### OcMAE: Ocean Masked Autoencoders for Biogeochemistry Prediction { #2612.39547 }

    *Zuchuan Li, Kaishan Song, Changyou Chen, Yibin Huang, Weiyi Tang, Weilei Wang* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.39547">Learning from sparse labeled data remains a central challenge in machine learning. While large-scale pretraining has driven major advances in domains such as computer vision and natural language...</span><span class="abstract-full" id="full-2612.39547" hidden>Learning from sparse labeled data remains a central challenge in machine learning. While large-scale pretraining has driven major advances in domains such as computer vision and natural language processing, its potential for scientific data remains largely unexplored. We introduce Ocean Masked Autoencoders (OcMAE), a self-supervised framework that learns representations from large-scale satellite observations spanning 2003-2023 to improve downstream prediction tasks in ocean biogeochemistry. OcMAE incorporates two key components. First, it discretizes continuous satellite observations into bins, facilitating representation learning while naturally accommodating missing values. Second, it leverages large-scale satellite observations for self-supervised pretraining, enabling the model to learn informative representations of underlying biogeochemical processes. We establish a connection between masked reconstruction and the tracer transport equation, providing a physical interpretation of the learned representations and their relevance to ocean biogeochemical processes. We evaluate OcMAE on nine downstream tasks spanning different levels of data availability and complexity. OcMAE outperforms strong baselines, including random forests (RF), extreme gradient boosting (XGB), and tabular prior-data fitted networks (TabPFN), on three tasks. However, RF and XGB remain competitive and achieve better performance on certain downstream tasks, such as net primary production (NPP). These results demonstrate that large-scale self-supervised pretraining on satellite observations can improve predictive performance on selected ocean biogeochemistry tasks. We hope this work provides a useful baseline and stimulates further research into improving global ocean biogeochemical predictions through transferable representations learned from abundant unlabeled scientific data.</span> <span class="abstract-toggle" data-id="2612.39547">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.39547v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.39547v1) · [:material-content-copy: BibTeX](bibtex/2612.39547.bib){ .bibtex-link }
    { .paper-links }

-   #### Multiscale atmospheric information improves high-resolution AI prediction of regional high-impact weather { #2612.38912 }

    *Shijin Yuan, Ao Li, Bin Mu, Bo Qin, Tianyu Shen, Yuxuan Chen, Xingzhou Wang* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.38912">Accurate prediction of high-impact weather requires capturing both large-scale atmospheric conditions and the energy cascade processes that shape fine-scale atmospheric structures. This requirement...</span><span class="abstract-full" id="full-2612.38912" hidden>Accurate prediction of high-impact weather requires capturing both large-scale atmospheric conditions and the energy cascade processes that shape fine-scale atmospheric structures. This requirement challenges existing global AI weather forecasting models and motivates the development of high-resolution regional models. Here, we constructed a 0.1° dataset through dynamical downscaling and developed Tianxing-RHRES, a regional AI model that efficiently integrates information associated with cross-scale energy transport to predict atmospheric states at 0.1° spatial resolution and 6-h intervals. Compared with ERA5, the downscaled dataset better represents extreme weather events and fine-scale atmospheric structures. Tianxing-RHRES outperforms Aurora and IFS-HRES for most variables and lead times and better reproduces the intensity and structural evolution of typhoons, heatwaves, Meiyu fronts and Northeast China cold vortices. Background feature-replacement experiments reveal that Tianxing-RHRES adaptively captures the large-scale circulation features, fine-scale local signals and energy cascade processes linking them required for accurate prediction of extreme-event intensity. These findings demonstrate that high-quality data are a prerequisite for skillful AI weather prediction, while more appropriate modeling strategies can further enhance forecast skill.</span> <span class="abstract-toggle" data-id="2612.38912">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.38912v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.38912v1) · [:material-content-copy: BibTeX](bibtex/2612.38912.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=6-hourly" data-tag="6-hourly">6-hourly</a>
    { .paper-tags }

-   #### Diffusion-based Generative Modeling for Accelerating Atmospheric Data Assimilation { #2612.38227 }

    *Melissa Adrian, Dibyajyoti Chakraborty, Laura Dailey, Himanshu Singh, Steven J. Greybush et al.* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.38227">Generative modeling approaches have shown success in emulating physical systems at high resolutions. The atmospheric sciences have particularly seen the successes of generative modeling for...</span><span class="abstract-full" id="full-2612.38227" hidden>Generative modeling approaches have shown success in emulating physical systems at high resolutions. The atmospheric sciences have particularly seen the successes of generative modeling for short-term weather predictions. With these computationally efficient generative models, large ensembles can be quickly generated, which has vast implications for accelerating ensemble-based data assimilation. In this work, we draw upon the successes of generative modeling approaches for weather prediction to build a diffusion-based generative model that constructs ensembles of 6-hourly forecasts for use in data assimilation. The present work is particularly focused on using the generated ensemble to estimate flow-dependent background error covariance required in hybrid ensemble-variational assimilation procedures. This work demonstrates that 1) our diffusion model can effectively emulate the atmospheric dynamics underlying NASA's GEOS-IT dataset at operational resolution (72 pressure levels on 0.5 $\times$ 0.625 degree resolution for one surface and five vertically-varying fields), 2) the generated ensemble is able to construct reasonable analysis increments, compared against those from NASA's GEOS-FP ensemble backgrounds, and 3) flow-dependent background covariance constructed from our diffusion-based ensembles can effectively be used in a large-scale data assimilation setting when assimilating realistic, synthetically-generated observations. This work provides preliminary evidence towards successful integration of AI-based flow-dependent covariances in operational data assimilation systems.</span> <span class="abstract-toggle" data-id="2612.38227">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.38227v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.38227v1) · [:material-content-copy: BibTeX](bibtex/2612.38227.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=diffusion-flow-matching" data-tag="diffusion-flow-matching">Diffusion & flow matching</a> <a class="md-tag" href="/explore/?t=uncertainty-ensembles" data-tag="uncertainty-ensembles">Uncertainty & ensembles</a> <a class="md-tag" href="/explore/?t=6-hourly" data-tag="6-hourly">6-hourly</a>
    { .paper-tags }

-   #### Generative sea ice forecasting with data-driven weather ensembles { #2612.37961 }

    *Andrew McDonald, Jonathan Smith, J. Scott Hosking, Andrew Fleming, Richard E. Turner* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.37961">Ships in polar waters plan their routes around and among sea ice features that can shift by several kilometres overnight. Yet operational high-resolution sea ice forecasts are scarce, often...</span><span class="abstract-full" id="full-2612.37961" hidden>Ships in polar waters plan their routes around and among sea ice features that can shift by several kilometres overnight. Yet operational high-resolution sea ice forecasts are scarce, often deterministic and mostly limited to the Arctic, leaving ships outside well-travelled waters largely in the dark. Here we present Nilas, a generative flow matching model that produces 16-member, 15-day ensemble forecasts of daily sea ice concentration at 6.25 km resolution. Trained on two decades of satellite sea ice observations and atmospheric reanalysis, Nilas is driven at inference time by an AI weather ensemble and runs in minutes on a single GPU. Over two years of forecasts in the Barents and Weddell regions, Nilas reduces the continuous ranked probability score (CRPS) by 29-57% relative to operational systems when verified against the satellite retrievals on which it is trained. Verified against independent ice charts in the Barents region, its CRPS is lower than that of every physics-based system. Individual ensemble members there stay sharp, retaining 88% of the observed ice-edge length at day 10 compared with 51% for a deterministic machine learning baseline. An early version of Nilas was used aboard the RRS Sir David Attenborough in December 2025; routes planned retrospectively on Nilas forecasts for a key passage of that cruise would have saved up to 11 hours and 21 tonnes of fuel compared with routes planned on the latest satellite observations. Weather forcing in Nilas reduces forecast error by up to a third compared with a model trained only on ice, and the weather model used for forcing can be exchanged without retraining. Our findings underscore the wider potential for a modular approach to data-driven Earth system modelling, in which a small, specialised model draws on AI weather forecasts to predict another weather-driven component.</span> <span class="abstract-toggle" data-id="2612.37961">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.37961v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.37961v1) · [:material-content-copy: BibTeX](bibtex/2612.37961.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=diffusion-flow-matching" data-tag="diffusion-flow-matching">Diffusion & flow matching</a> <a class="md-tag" href="/explore/?t=uncertainty-ensembles" data-tag="uncertainty-ensembles">Uncertainty & ensembles</a> <a class="md-tag" href="/explore/?t=daily" data-tag="daily">Daily</a>
    { .paper-tags }

-   #### Sequential Data Assimilation using Rolling Diffusion Models with Editable History { #2612.37501 }

    *Weibin Chen, Taos Transue, Bohan Chen, Hong Zhang, Bao Wang, So Takao* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.37501">Data assimilation (DA) combines dynamical models with observations to estimate the hidden states of complex systems. Classical methods such as the ensemble Kalman filter struggle under highly...</span><span class="abstract-full" id="full-2612.37501" hidden>Data assimilation (DA) combines dynamical models with observations to estimate the hidden states of complex systems. Classical methods such as the ensemble Kalman filter struggle under highly non-Gaussian dynamics, while existing diffusion-based approaches are either fixed-window smoothers or bias-prone online filters. We introduce Rolling Diffusion Data Assimilation (RDA), which uses rolling diffusion models for forecasting, and assimilating data sequentially by guiding the denoising process with observations. Additionally, we propose a new rolling diffusion architecture with editable history blocks that can revise past frames as new observations arrive. For an idealized version with exact conditional denoising, our analysis identifies the limiting window posterior and bounds its discrepancy from the full filtering distribution under strong mixing. Across a range of nonlinear dynamical systems, from low-dimensional chaotic dynamics to high-dimensional geophysical settings, RDA matches or outperforms both classical and ML-based filtering methods, especially under sparse and nonlinear observations. Code is available at https://github.com/totony4real/RDA.</span> <span class="abstract-toggle" data-id="2612.37501">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.37501v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.37501v1) · [:fontawesome-brands-github: Code](https://github.com/totony4real/RDA) · [:material-content-copy: BibTeX](bibtex/2612.37501.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=diffusion-flow-matching" data-tag="diffusion-flow-matching">Diffusion & flow matching</a>
    { .paper-tags }

-   #### A Divergence-Based Gaussian Process Framework For Emission Quantification And Uncertainty Estimation From Synthetic Satellite Observations { #2612.37073 }

    *Anssi Koskinen, Janne Nurmela, Teemu Härkönen, Johanna Tamminen* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.37073">In this work, we present a divergence-based Gaussian process framework for quantifying emissions from point sources using satellite observations of atmospheric carbon dioxide (CO2) column...</span><span class="abstract-full" id="full-2612.37073" hidden>In this work, we present a divergence-based Gaussian process framework for quantifying emissions from point sources using satellite observations of atmospheric carbon dioxide (CO2) column concentrations. The method is based on Gauss's divergence theorem, which relates total emissions within a region to the spatially integrated divergence of the atmospheric CO2 flux. The wind and concentration fields are modeled using Gaussian processes, enabling estimation of concentration gradients and the resulting CO2 flux divergence through analytical differentiation. The resulting framework provides probabilistic estimates of CO2 emissions from individual satellite overpasses together with principled uncertainty quantification. The method is evaluated using synthetic CO2 observations from the upcoming CO2 Monitoring (CO2M) constellation. The estimated emissions are comparable in accuracy to established methods, with a small negative bias of approximately 1 Mt/yr. The estimated uncertainties yield reliable intervals: around 68 % and 95 % of the true emissions fall within one- and two-standard-deviation intervals, respectively. Natural extensions of the framework include, for example, incorporating observations of co-emitted nitrogen dioxide (NO2) into the model. Furthermore, since our approach yields spatially continuous emission fields, it could be combined with time-domain filtering to estimate emissions continuously over time. An important next step is to apply the method to real satellite observations.</span> <span class="abstract-toggle" data-id="2612.37073">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.37073v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.37073v1) · [:material-content-copy: BibTeX](bibtex/2612.37073.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=classical-ml" data-tag="classical-ml">Classical ML</a> <a class="md-tag" href="/explore/?t=uncertainty-ensembles" data-tag="uncertainty-ensembles">Uncertainty & ensembles</a>
    { .paper-tags }

-   #### GUST: Graph-Guided Continual Adaptation of Weather and Climate Foundation Models { #2612.36999 }

    *Qisheng Xu, Liyuan Wang, Kanglei Zhou, Ming Feng, Yutao Dou, Huaimin Wang, Kele Xu* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.36999">Weather and climate foundation models must accommodate evolving prediction needs, yet existing adaptation typically assumes a static lifecycle in which each task is learned independently from the...</span><span class="abstract-full" id="full-2612.36999" hidden>Weather and climate foundation models must accommodate evolving prediction needs, yet existing adaptation typically assumes a static lifecycle in which each task is learned independently from the same pretrained checkpoint. We systematically investigate continual learning (CL) under sequential access to task data across three settings: variable CL expands atmospheric targets, regional CL extends geographical coverage, and climate-projection CL introduces new response objectives. We find that forgetting is strongly scenario-dependent. Direct sequential adaptation remains effective under compatible task shifts but severely degrades earlier capabilities when prediction objectives change. Cross-task transfer is also uneven and directional. Motivated by these findings, we propose Graph-guided Update Selection and Transfer (<strong>GUST</strong>), which stores acquired knowledge in frozen low-rank adapters and selectively composes their updates through a temporally ordered task graph guided by structured relations, learned task geometry, and online transfer feedback. GUST achieves the strongest overall acquisition-retention trade-off among CL methods. In variable CL, it obtains an average relative wRMSE of 1.10 and reduces relative forgetting from 39.55% to 9.67%. In regional CL, it achieves a relative wRMSE of 1.04 and a mean 6.03% relative wRMSE increase across the five previously acquired regions. In climate-projection CL, it achieves the lowest oracle-normalized error among continual-learning methods on all four metrics. These results identify when dedicated CL is necessary and provide an effective avenue for long-term evolution of weather and climate foundation models.</span> <span class="abstract-toggle" data-id="2612.36999">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.36999v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.36999v1) · [:material-content-copy: BibTeX](bibtex/2612.36999.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=foundation-models" data-tag="foundation-models">Foundation models</a>
    { .paper-tags }

-   #### Radiative Forcing and Adjustments in the Observed Increase in Earth's Energy Imbalance { #2612.36256 }

    *Senne Van Loon, Maria Rugenstein, Norman G. Loeb* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.36256">During 2001-2025, instantaneous radiative forcing increased mainly in the longwave, yet Earth's energy imbalance grew because the planet absorbed more sunlight. We use a neural network trained on...</span><span class="abstract-full" id="full-2612.36256" hidden>During 2001-2025, instantaneous radiative forcing increased mainly in the longwave, yet Earth's energy imbalance grew because the planet absorbed more sunlight. We use a neural network trained on climate model simulations to estimate the radiative response to observed surface temperature patterns. We subtract this response from satellite fluxes to estimate effective radiative forcing, then subtract instantaneous forcing to infer forcing adjustments. Shortwave adjustments account for $0.70\,[0.27,1.12]\,\mathrm{W\,m^{-2}}$ of the observed $0.88\,[0.56,1.19]\,\mathrm{W\,m^{-2}}$ per decade increase in absorbed sunlight (90% intervals). In the longwave, our central estimates indicate that adjustments nearly offset the increase in instantaneous forcing. Effective radiative forcing thus increased almost entirely in the shortwave. Over 2001-2019, radiative response trends in coupled and atmosphere-only models span our global estimate, but models generally underestimate the shortwave forcing trend, particularly in the Southern Hemisphere. Understanding what sets the magnitude of forcing adjustments would help assess how long Earth's growing energy imbalance will persist.</span> <span class="abstract-toggle" data-id="2612.36256">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.36256v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.36256v1) · [:material-content-copy: BibTeX](bibtex/2612.36256.bib){ .bibtex-link }
    { .paper-links }

-   #### Can LLM Agents Add Forecast Skill by Editing Network Weights? Lessons from a Thunderstorm-Nowcasting Experiment { #2612.35333 }

    *Christoph Metzl, Kianusch Vahid Yousefnia, Tobias Bölle* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.35333">Large language model agents can read and edit the weights of a trained neural network directly, without any training. This concept, called weight-space programming, has drawn rapid attention and...</span><span class="abstract-full" id="full-2612.35333" hidden>Large language model agents can read and edit the weights of a trained neural network directly, without any training. This concept, called weight-space programming, has drawn rapid attention and broad claims across multiple scientific fields. We therefore propose to investigate whether such edits can improve thunderstorm nowcasting. This study gives agents from three vendors a published convolutional network that nowcasts lightning 3~h ahead, under a protocol fixed in advance that excludes numerical optimization. One edit is selected and evaluated on an independent season. All three agents build their solution on the common practice that lightning events are overrepresented during the training of the nowcasting model. Two of them infer that the network forecasts too much lightning specifically most strongly away from existing storms, and wire a correction into the network. The selected edit clearly improves on the unchanged network. On the independent season, however, it does not perform better than a simple two-parameter recalibration, although it beats that recalibration on held-out days of the development season. We draw three lessons. First, the agents recognize a known bias and combine established corrections against it, which is not a new source of skill but the specific approach is new to nowcasting. Second, gains over an unchanged network can overstate the added value of weight editing, so edits should be compared against routine post-processing. Third, an improvement on held-out days may not persist across seasons, so edits should be evaluated on several independent seasons.</span> <span class="abstract-toggle" data-id="2612.35333">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.35333v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.35333v1) · [:material-content-copy: BibTeX](bibtex/2612.35333.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=cnn-u-net" data-tag="cnn-u-net">CNN / U-Net</a> <a class="md-tag" href="/explore/?t=llms-agents" data-tag="llms-agents">LLMs & agents</a> <a class="md-tag" href="/explore/?t=evaluation" data-tag="evaluation">Evaluation</a>
    { .paper-tags }

-   #### Abstention-Aware Veracity Annotation of Multimodal Climate Posts { #2612.34175 }

    *Matteo Pourcine, Hamed Ghodrati, Rana Farah, Nicolas Rutherford* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.34175">LLM-based veracity labelling often assigns a label to every item, whether or not the item can be judged. We annotate CliME, 2 579 multimodal climate-related posts released without veracity labels,...</span><span class="abstract-full" id="full-2612.34175" hidden>LLM-based veracity labelling often assigns a label to every item, whether or not the item can be judged. We annotate CliME, 2 579 multimodal climate-related posts released without veracity labels, with a jury of five vision-language models from four pretraining lineages. Annotators state the proposition they evaluate and may abstain; a post is labelled when at least two decide and a majority agrees. Under the released guideline, 985 posts (38.2 %) are labelled, abstention is strongly shared across annotators, and pairwise verdict k ranges from 0.50 to 0.86. Removing any single annotator changes coverage but reverses no label. Against GPT-4o labels from prior work, the jury agrees on 91.4 % of 257 shared posts; every disagreement that can be located in GPT-4o's own four-class scheme falls on a post it labels misleading or unverifiable. A domain expert with access to external sources, blind to the jury, adjudicated a stratified sample of 79 posts: the expert agrees with the jury label on 32 of the 44 labelled posts decided (k = 0.48) and on 14 of 15 posts decided unanimously by all five annotators, every disagreement is a post the jury labels accurate and the expert misleading, and on the posts where the jury and GPT-4o disagree the expert sides with each about equally often. On the preliminary question of whether a post is checkable, agreement is near chance under the original guideline (k = 0.041 for the most divergent pair), but a one-dimensional Rasch model with one threshold per annotator fits the response patterns better than latent-class alternatives: annotators share a criterion and differ in where they set it. Requiring the annotator to name the settling record halves the threshold dispersion at a large cost in coverage.</span> <span class="abstract-toggle" data-id="2612.34175">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.34175v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.34175v1) · [:material-content-copy: BibTeX](bibtex/2612.34175.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=llms-agents" data-tag="llms-agents">LLMs & agents</a>
    { .paper-tags }

-   #### Grey Swan Tropical Cyclone Risk in an AI Climate Emulator { #2612.31813 }

    *Jing-Yi Zhuo, Gabriel A. Vecchi, Wenchang Yang* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.31813">The risk of catastrophic tropical cyclones (TCs) is difficult to estimate from just a few decades of observations. Here we use an AI climate emulator (ACE2) to generate 300 alternative histories of...</span><span class="abstract-full" id="full-2612.31813" hidden>The risk of catastrophic tropical cyclones (TCs) is difficult to estimate from just a few decades of observations. Here we use an AI climate emulator (ACE2) to generate 300 alternative histories of the past four decades, yielding 12,000 simulation years. Although ACE2 was not designed for TCs, it reproduces observed TC activity as well as or better than two widely used TC hazard models, and its estimates of global population exposure and wind loss are close to those derived from observed tracks. We find that storm intensity alone does not reliably identify the most damaging storms, whose impacts depend strongly on where damaging winds encounter people and assets. Small shifts in track, driven by atmospheric variability, can therefore lead to vastly different impacts from storms in nearly identical states. Revisiting historical catastrophes through simulated storm analogs reveals plausible "grey swan" scenarios in which damaging winds reach cities the original storms missed. The Katrina analog can bring hurricane-force winds to Houston and produces 19 times the loss estimated from Katrina's historical track. Large AI ensembles can thus identify disasters that coastal communities have not yet experienced and estimate their likelihood.</span> <span class="abstract-toggle" data-id="2612.31813">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.31813v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.31813v1) · [:material-content-copy: BibTeX](bibtex/2612.31813.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=tropical-cyclones" data-tag="tropical-cyclones">Tropical cyclones</a>
    { .paper-tags }

-   #### DENFIS-Informed Reanalysis-Based Wind Speed Forecasting for MPPT Control { #2612.31739 }

    *Floyd L. Mabiala, Atanda Raji, Mohamed T. E. Kahn, Clement N. Nyirenda* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.31739">Maximum Power Point Tracking (MPPT) in variable-speed Wind Energy Conversion Systems (WECSs) remains challenging under stochastic wind conditions due to nonlinear system dynamics and the reactive...</span><span class="abstract-full" id="full-2612.31739" hidden>Maximum Power Point Tracking (MPPT) in variable-speed Wind Energy Conversion Systems (WECSs) remains challenging under stochastic wind conditions due to nonlinear system dynamics and the reactive nature of conventional controllers. This paper presents a historical wind data-informed and forecast-augmented Dynamic Evolving Neuro-Fuzzy Inference System based MPPT controller for a Permanent Magnet Synchronous Generator (PMSG)-based WECS. Historical wind-speed data from Cape Town are used to develop the DENFIS controller, while a Focused Time-Delay Neural Network (FTDNN) predicts wind-speed variations to support anticipatory control. The proposed approach is evaluated in MATLAB/Simulink under Regions II and III operating conditions. Results show that the controller maintains the optimal tip-speed ratio and power coefficient while ensuring stable power regulation under high wind speeds. Compared with the baseline DENFIS model using measured wind-speed inputs, the forecast-assisted controllers maintain comparable tracking performance and energy-conversion efficiency, while reducing peak, rise, and delay times by more than 98%. These results demonstrate that integrating wind-speed forecasting with DENFIS enhances transient response and reduces control lag, making the proposed framework a promising solution for intelligent MPPT control in PMSG-based WECSs.</span> <span class="abstract-toggle" data-id="2612.31739">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.31739v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.31739v1) · [:material-content-copy: BibTeX](bibtex/2612.31739.bib){ .bibtex-link }
    { .paper-links }

-   #### JCM-NN: Online Training of a Neural Network Convection Emulator Through the Dynamics and Physics of a Differentiable General Circulation Model { #2612.31711 }

    *Yilun Han, LaKeta Kemp, Guang J. Zhang, Duncan Watson-Parris* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.31711">Neural network parameterizations of moist physics are usually trained offline, and their errors appear only after coupling. Online training through a differentiable model could reduce such biases,...</span><span class="abstract-full" id="full-2612.31711" hidden>Neural network parameterizations of moist physics are usually trained offline, and their errors appear only after coupling. Online training through a differentiable model could reduce such biases, but unstable gradients have hindered it. We couple ResCu, a convection emulator trained on superparameterized simulations, to the differentiable JAX Circulation Model with ECHAM physics and fine-tune it online against ERA5 with the adjoint through its dynamics and physics. To our knowledge, this is the first such fine-tuning of an offline-trained convection emulator. Lengthening the window from 1 to 4 days, clipping gradients and small learning rates mitigated the gradient explosion and made the training work here. With prescribed ERA5 surface fluxes, online training improves precipitation in 60-day hindcasts and stable five-year integrations. These fluxes preclude a like-for-like comparison with coupled forecast systems. Temperature and moisture biases remain in the free troposphere, although longer windows reduce them.</span> <span class="abstract-toggle" data-id="2612.31711">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.31711v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.31711v1) · [:material-content-copy: BibTeX](bibtex/2612.31711.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=physics-ml-hybrid" data-tag="physics-ml-hybrid">Physics–ML hybrid</a>
    { .paper-tags }

-   #### ALP-FINEv1.0: Investigating kilometre-scale super-resolution for bias-corrected climate projections over Switzerland { #2612.31163 }

    *Shivanshi Asthana, Erwan Koch, Sven Kotlarski, Tom Beucler* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.31163">Regional climate models (RCMs) remain too coarse for local impact assessments, while km-scale dynamical ensembles remain expensive to run routinely. Machine-learning super-resolution (SR) could...</span><span class="abstract-full" id="full-2612.31163" hidden>Regional climate models (RCMs) remain too coarse for local impact assessments, while km-scale dynamical ensembles remain expensive to run routinely. Machine-learning super-resolution (SR) could bridge this gap, but SR is mostly evaluated in idealised 'paired' settings, with coarse inputs derived from fine-scale observations. However, climate projections often require applying SR to bias-corrected (BC) runs with no daily correspondence to observations ('unpaired' setup). It is unclear what BC, SR and their interaction each contribute, and how the result compares with gridwise BC methods. Our ALP-FINEv1.0 framework separates the two: BC of RCM projections at their native ~12 km resolution, followed by SR trained on 1 km MeteoSwiss Spatial Analysis. For daily temperature and precipitation over Switzerland, we demonstrate our approach using three BC methods in combination with a deterministic U-Net and two generative SR models (residual diffusion and full-field conditional flow matching). We apply this BC+SR approach to three CMIP6 EUROCORDEX RCM simulations (SSP3-7.0), and undertake evaluation in both setups using a nine-year independent test set (2015--2023). While in the 'paired' setting, SR models outperform interpolation, the relative performance depends on the BC method in the 'unpaired' setup, with univariate BC providing the most robust inputs to SR models. 'Paired' benchmarks are thus an incomplete test of SR for climate projections, for which testing robustness to bias-corrected inputs, not only to warming, should become the standard. On trend preservation, all BC-SR chains stay within ~ 0.1 deg. of warming simulated by the RCM, whereas precipitation changes are largely affected by the BC method. Overall, combining univariate BC with SR offers an affordable route to km-scale projections where well-tuned km-scale dynamical ensembles remain unavailable.</span> <span class="abstract-toggle" data-id="2612.31163">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.31163v2) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.31163v2) · [:material-content-copy: BibTeX](bibtex/2612.31163.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=diffusion-flow-matching" data-tag="diffusion-flow-matching">Diffusion & flow matching</a> <a class="md-tag" href="/explore/?t=cnn-u-net" data-tag="cnn-u-net">CNN / U-Net</a> <a class="md-tag" href="/explore/?t=precipitation" data-tag="precipitation">Precipitation</a> <a class="md-tag" href="/explore/?t=uncertainty-ensembles" data-tag="uncertainty-ensembles">Uncertainty & ensembles</a> <a class="md-tag" href="/explore/?t=regional" data-tag="regional">Regional</a> <a class="md-tag" href="/explore/?t=km-scale" data-tag="km-scale">Km-scale</a> <a class="md-tag" href="/explore/?t=daily" data-tag="daily">Daily</a>
    { .paper-tags }

-   #### An Evaluation of Hot and Dry Compound Extremes in AI Climate Models { #2612.31133 }

    *Ashley E. Dwyer, Elizabeth A. Barnes* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.31133">Hot and dry extremes that occur at the same time, in the same place, have long garnered attention due to their potential to significantly impact the environment, agriculture, and human health. Here,...</span><span class="abstract-full" id="full-2612.31133" hidden>Hot and dry extremes that occur at the same time, in the same place, have long garnered attention due to their potential to significantly impact the environment, agriculture, and human health. Here, we provide a first look at their simulation in five AI climate models, as part of the first AI Model Intercomparison Project (AIMIP). We evaluate the simulated monthly frequencies in their raw form compared to observational products over the last 45 years, as well as after applying a simple bias correction. When analyzing raw frequencies, the AIMIP models better agree with observed frequencies compared to a subset of dynamical models from the Atmospheric Model Intercomparison Project due to reduced mean biases in the AI models. When bias corrected, both sets of models largely agree with observational frequencies. The AI models demonstrate realistic covariances between temperature and precipitation, despite never being directly trained to optimize cross-variable relationships. Overall, these results present a somewhat promising view of current AI climate models' ability to simulate monthly-mean hot and dry compound extremes even though the models struggle with seasonality in some regions. Further improvement of extremes in AI climate models could prove the models' applicability as an alternative or complement to dynamical models to reproduce compound events.</span> <span class="abstract-toggle" data-id="2612.31133">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.31133v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.31133v1) · [:material-content-copy: BibTeX](bibtex/2612.31133.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=monthly" data-tag="monthly">Monthly</a>
    { .paper-tags }

-   #### Machine-learning-based thunderstorm guidance from NWP: Quantification of the benefit of convection-permitting simulations { #2612.31047 }

    *Kianusch Vahid Yousefnia, Guido Schröder, Manuel Baumgartner, Cristina Primo Ramos, Tobias Bölle* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.31047">Convection-permitting ensembles are expected to provide better thunderstorm guidance than convection-parameterizing ensembles, but their computational cost limits domain and ensemble sizes. We...</span><span class="abstract-full" id="full-2612.31047" hidden>Convection-permitting ensembles are expected to provide better thunderstorm guidance than convection-parameterizing ensembles, but their computational cost limits domain and ensemble sizes. We investigate whether machine-learning (ML) postprocessing changes the relative value of the two model types for hourly lightning forecasts up to 48 h. We compare forecasts over Central Europe from the convection-permitting ICON-D2-EPS (2 km, 20 members) and the convection-parameterizing ICON-EU-EPS (13 km, 40 members) of the German Meteorological Service, initialized daily in summer 2025. Each ensemble is postprocessed with a neural network that infers the probability of lightning from vertical profiles of NWP state variables, and with a neighborhood method based on the Lightning Potential Index (LPI). For ICON-D2-EPS, we use an existing ML model; for ICON-EU-EPS, we train SALAMA-EU on ICON-DREAM reanalysis. All systems predict lightning within 15 km and 1 h observed by the ground-based LINET network. When its member-wise output is averaged over the ensemble, SALAMA-EU retains its reanalysis skill in terms of resolution, and a saliency analysis indicates physically plausible patterns. With LPI-based guidance, the convection-permitting ensemble is more skillful at nearly all forecast hours. With ML-based guidance, its advantage is limited to the first 18 forecast hours, after which both are equally skillful. This shift mainly results from SALAMA-EU clearly outperforming LPI-based ICON-EU-EPS guidance; from forecast hour 3 on, it is competitive with the LPI-based guidance from the convection-permitting ensemble. ML-based postprocessing can thus substantially change the relative value of convection-permitting and convection-parameterizing ensembles for thunderstorm guidance.</span> <span class="abstract-toggle" data-id="2612.31047">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.31047v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.31047v1) · [:material-content-copy: BibTeX](bibtex/2612.31047.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=uncertainty-ensembles" data-tag="uncertainty-ensembles">Uncertainty & ensembles</a> <a class="md-tag" href="/explore/?t=km-scale" data-tag="km-scale">Km-scale</a> <a class="md-tag" href="/explore/?t=hourly" data-tag="hourly">Hourly</a> <a class="md-tag" href="/explore/?t=daily" data-tag="daily">Daily</a>
    { .paper-tags }

-   #### Representational Similarity Across AI Weather Models { #2612.30599 }

    *Kirsten I. Tempest, Matthias Beylich, Luis Peralt, George C. Craig* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.30599">AI weather models produce skilful forecasts competitive with traditional Numerical Weather Prediction, but it remains unclear whether these independently developed models learn similar internal...</span><span class="abstract-full" id="full-2612.30599" hidden>AI weather models produce skilful forecasts competitive with traditional Numerical Weather Prediction, but it remains unclear whether these independently developed models learn similar internal representations. We investigate representational similarity across six AI weather models, which comprise three variants of WeatherNext 1 Graph (GraphCast), AIFS-CRPS, Aurora and ArchesWeather, using five similarity metrics which include CKA and orthogonal Procrustes. Spatial and temporal variability in the atmosphere is often dominated by climatological latitude and seasonal variations that obscure the effects of synoptic weather systems. To account for this, we construct a null calibration of the metrics that preserves the large-scale structure, making the metrics more responsive to similarity in the representation of weather systems. We find non-zero calibrated similarity between all model pairs, strongest and most consistent within the GraphCast family, while rankings among the other models depend on the metric and spatial data used. In contrast, calibrated similarity between untrained versions of the models is low for nearly all pairs, indicating that the similarity is predominantly acquired through training. Global CKA relationships remain stable throughout the year, whereas regional comparisons show greater seasonal variability, particularly in the midlatitudes. We also assessed representational similarity across processor depth in individual models. GraphCast and AIFS-CRPS representations evolve relatively smoothly, whereas Aurora and ArchesWeather change more strongly due to processor-layer boundaries. Together, these results suggest partially shared representations of atmospheric states, whose organisation and construction differ across models, and demonstrate the importance of calibrated, multi-metric analysis.</span> <span class="abstract-toggle" data-id="2612.30599">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.30599v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.30599v1) · [:material-content-copy: BibTeX](bibtex/2612.30599.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=uncertainty-ensembles" data-tag="uncertainty-ensembles">Uncertainty & ensembles</a>
    { .paper-tags }

-   #### ARGO: A Regional-Global Joint Method for Region-Flexible Weather Forecasting { #2612.28822 }

    *Yifei Ding, Jindong Tian, Ronghui Xu, Chenjuan Guo, Bin Yang* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.28822">Regional weather forecasting is crucial for many domains such as transportation, energy and disaster prevention. Existing data-driven methods typically perform global forecasting directly or build...</span><span class="abstract-full" id="full-2612.28822" hidden>Regional weather forecasting is crucial for many domains such as transportation, energy and disaster prevention. Existing data-driven methods typically perform global forecasting directly or build weather forecasting systems tailored to specific regions. However these paradigms present two key limitations: (1) generalization across regions with different geographical locations and spatial extents, and (2) filtering relevant global information to guide regional prediction. To address these challenges, we propose ARGO, a regional--global joint method for region-flexible weather forecasting. To support regions with varying locations and spatial extents, ARGO combines Geo-aware Position Encoding (GaPE), random regional sampling, and an auxiliary alignment loss to learn transferable forecasting patterns and compatible geographical representations. To filter global information, a Global Token Router (GTR) selects relevant nearby and remote tokens while retaining broad global context, followed by latent-space cross-attention for regional--global fusion. Experiments at 0.25° resolution show that ARGO outperforms state-of-the-art baselines in regional forecasting and generalizes across different regions without retraining from scratch.</span> <span class="abstract-toggle" data-id="2612.28822">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.28822v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.28822v1) · [:material-content-copy: BibTeX](bibtex/2612.28822.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=regional" data-tag="regional">Regional</a> <a class="md-tag" href="/explore/?t=quarter-degree" data-tag="quarter-degree">0.25°</a>
    { .paper-tags }

-   #### Improved resilience estimates show diverging trends in tropical forest properties { #2612.28638 }

    *Hoong Chen Teo, Lana L. Blaschke, Zhen Qian, Sebastian Bathiany, Niklas Boers* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.28638">Tropical forests are major carbon sinks and biodiversity hotspots. Emerging evidence indicates that climate and environmental change reduces their resilience, measured as the post-disturbance...</span><span class="abstract-full" id="full-2612.28638" hidden>Tropical forests are major carbon sinks and biodiversity hotspots. Emerging evidence indicates that climate and environmental change reduces their resilience, measured as the post-disturbance recovery rate. Resilience changes are commonly inferred from critical slowing down (CSD) indicators computed from natural vegetation fluctuations, but these indicators correlate only moderately with observed recovery rates and can be biased in multi-instrument satellite products. Here we show that directly predicting resilience from environmental variables with machine learning provides more reliable estimates of tropical forest resilience. Random forest models using climate and environmental variables predict vegetation state (Pearson's r = 0.65-0.87) and empirical recovery rates (r = 0.29-0.61) of three optical and three microwave-derived vegetation products, outperforming the best CSD indicator for every product (r = 0.02-0.33). Over 1989-2023, predicted resilience trends under warming and atmospheric drying diverge between vegetation variables, with increasing resilience across 60-83% of grid cells in canopy greenness and photosynthesis products, but decreasing resilience across 60-85% in vegetation water content and aboveground biomass products. This divergence holds across most Amazon and African forests, with the models linking the decreases more to temperature than precipitation trends. Resilience assessments therefore need to consider different responses of tropical forest properties to environmental change.</span> <span class="abstract-toggle" data-id="2612.28638">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.28638v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.28638v1) · [:material-content-copy: BibTeX](bibtex/2612.28638.bib){ .bibtex-link }
    { .paper-links }

-   #### What Does Topography Tell a Flood Map Downscaling Model? An Empirical Study of Topographic Guidance { #2612.27768 }

    *Zihao Luo, Zhonghou Xu, Conrad Zorn, Emily M. Lane, Jingfeng Zhang* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.27768">Simulating accurate, high-resolution flood maps with hydrodynamic models on fine grids is computationally expensive and time-consuming for large catchments. A cheaper and faster alternative is to...</span><span class="abstract-full" id="full-2612.27768" hidden>Simulating accurate, high-resolution flood maps with hydrodynamic models on fine grids is computationally expensive and time-consuming for large catchments. A cheaper and faster alternative is to simulate the flood on a coarse grid and then apply flood map downscaling, which refines the resulting flood maps onto a fine grid. To address the ill-posedness of the refinement, flood map downscaling should be formulated as a guided super-resolution problem, with the fine-grid topography as the guidance. However, most of the recent studies simply incorporate the fine-grid topography and fuse it with the coarse-grid flood map at a single scale. What the topography tells a flood map downscaling model remains poorly understood. Therefore, we conduct an empirical study of topographic guidance on a public benchmark. We first compare, to our knowledge, all open-source flood map downscaling models. With the strongest of them, the Topography-Guided Progressive Focused Transformer (TG-PFT), we remove and perturb the topographic features, vary the fusion strategy of the fine-grid topography, and evaluate the model under rainfall outside the training distribution and in an unseen catchment. Results show that topographic guidance improves the prediction of the flood extent and the water depths, with most of this improvement provided by the digital elevation model (DEM). Fusing the fine-grid topography at every scale from the coarse to the fine grid outperforms fusing it at a single scale or omitting it altogether. The advantage of this multi-scale topographic guidance over single-scale fusion increases with the downscaling factor. Furthermore, topographic guidance improves out-of-distribution generalization and cross-catchment transferability. Our code will be made publicly available.</span> <span class="abstract-toggle" data-id="2612.27768">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.27768v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.27768v1) · [:material-content-copy: BibTeX](bibtex/2612.27768.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=transformers" data-tag="transformers">Transformers</a> <a class="md-tag" href="/explore/?t=extremes" data-tag="extremes">Extremes</a>
    { .paper-tags }

-   #### Toward CMIP-ready Global Coupled Climate Model Emulation with SamudrACE2 { #2612.27511 }

    *James P. C. Duncan, Troy Arcomano, Spencer K. Clark, Elynn Wu, Brian Henn, Anna Kwa et al.* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.27511">Autoregressive machine learning global climate model emulators can run large ensemble simulations on consumer grade hardware at a small fraction of the time and energy required by traditional models....</span><span class="abstract-full" id="full-2612.27511" hidden>Autoregressive machine learning global climate model emulators can run large ensemble simulations on consumer grade hardware at a small fraction of the time and energy required by traditional models. We present SamudrACE2, a second generation coupled global climate model emulator trained on simulation outputs from NOAA Geophysical Fluid Dynamics Laboratory's CM4.0. SamudrACE2 can produce realistic trajectories under both pre-industrial control and 1%-increasing CO2 forcing scenarios and generalizes to periods of low and high CO2 concentrations that were held-out from its training set. In fully coupled abrupt 4xCO2 simulations we show that SamudrACE2 approximately matches CM4.0's atmosphere and ocean response in 90-day rollouts. This is enabled by three key updates in SamudrACE2: 1) Combined training on pre-industrial control and 1%-increasing CO2 simulation outputs as well as training SamudrACE2's atmosphere component following Clark et al. (2026) to disentangle the effects of sea surface temperature and CO2. 2) Modifying SamudrACE2's ocean component to use residual prediction of the 3D potential temperature, resulting in a more accurate ocean thermodynamic evolution. 3) Enforcing global energy conservation via temperature corrections in both the atmosphere and the ocean, where the correction balances the energy flux at the ocean surface. Together these developments represent a new milestone in coupled global climate model emulation on the path toward CMIP DECK-readiness. However, deviations emerge in a 150-year abrupt 4xCO2 run, particularly in the vertical distribution of ocean heat uptake. During the first 20 years, SamudrACE2 warms the upper 300 m of the ocean too slowly and places excess heat between 300 m and 2000 m, suggesting that additional innovation may be necessary in training data, model architecture, and/or physical constraints for best generalizability.</span> <span class="abstract-toggle" data-id="2612.27511">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.27511v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.27511v1) · [:material-content-copy: BibTeX](bibtex/2612.27511.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=global" data-tag="global">Global</a>
    { .paper-tags }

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

</div>

