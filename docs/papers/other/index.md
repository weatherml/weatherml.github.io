---
title: 'Other'
hide:
  - toc
---

<div class="listing-header" markdown>

# Other

<p class="page-meta" markdown="span">242 papers · page 1 of 9 · <a href="../../bib/other.bib" download>:material-download: BibTeX for this topic</a></p>

</div>

<div class="grid cards" markdown>

-   #### GUST: Graph-Guided Continual Adaptation of Weather and Climate Foundation Models { #2612.36999 }

    *Qisheng Xu, Liyuan Wang, Kanglei Zhou, Ming Feng, Yutao Dou, Huaimin Wang, Kele Xu* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.36999">Weather and climate foundation models must accommodate evolving prediction needs, yet existing adaptation typically assumes a static lifecycle in which each task is learned independently from the...</span><span class="abstract-full" id="full-2612.36999" hidden>Weather and climate foundation models must accommodate evolving prediction needs, yet existing adaptation typically assumes a static lifecycle in which each task is learned independently from the same pretrained checkpoint. We systematically investigate continual learning (CL) under sequential access to task data across three settings: variable CL expands atmospheric targets, regional CL extends geographical coverage, and climate-projection CL introduces new response objectives. We find that forgetting is strongly scenario-dependent. Direct sequential adaptation remains effective under compatible task shifts but severely degrades earlier capabilities when prediction objectives change. Cross-task transfer is also uneven and directional. Motivated by these findings, we propose Graph-guided Update Selection and Transfer (<strong>GUST</strong>), which stores acquired knowledge in frozen low-rank adapters and selectively composes their updates through a temporally ordered task graph guided by structured relations, learned task geometry, and online transfer feedback. GUST achieves the strongest overall acquisition-retention trade-off among CL methods. In variable CL, it obtains an average relative wRMSE of 1.10 and reduces relative forgetting from 39.55% to 9.67%. In regional CL, it achieves a relative wRMSE of 1.04 and a mean 6.03% relative wRMSE increase across the five previously acquired regions. In climate-projection CL, it achieves the lowest oracle-normalized error among continual-learning methods on all four metrics. These results identify when dedicated CL is necessary and provide an effective avenue for long-term evolution of weather and climate foundation models.</span> <span class="abstract-toggle" data-id="2612.36999">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.36999v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.36999v1) · [:material-content-copy: BibTeX](../../bibtex/2612.36999.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=foundation-models" data-tag="foundation-models">Foundation models</a>
    { .paper-tags }

-   #### Abstention-Aware Veracity Annotation of Multimodal Climate Posts { #2612.34175 }

    *Matteo Pourcine, Hamed Ghodrati, Rana Farah, Nicolas Rutherford* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.34175">LLM-based veracity labelling often assigns a label to every item, whether or not the item can be judged. We annotate CliME, 2 579 multimodal climate-related posts released without veracity labels,...</span><span class="abstract-full" id="full-2612.34175" hidden>LLM-based veracity labelling often assigns a label to every item, whether or not the item can be judged. We annotate CliME, 2 579 multimodal climate-related posts released without veracity labels, with a jury of five vision-language models from four pretraining lineages. Annotators state the proposition they evaluate and may abstain; a post is labelled when at least two decide and a majority agrees. Under the released guideline, 985 posts (38.2 %) are labelled, abstention is strongly shared across annotators, and pairwise verdict k ranges from 0.50 to 0.86. Removing any single annotator changes coverage but reverses no label. Against GPT-4o labels from prior work, the jury agrees on 91.4 % of 257 shared posts; every disagreement that can be located in GPT-4o's own four-class scheme falls on a post it labels misleading or unverifiable. A domain expert with access to external sources, blind to the jury, adjudicated a stratified sample of 79 posts: the expert agrees with the jury label on 32 of the 44 labelled posts decided (k = 0.48) and on 14 of 15 posts decided unanimously by all five annotators, every disagreement is a post the jury labels accurate and the expert misleading, and on the posts where the jury and GPT-4o disagree the expert sides with each about equally often. On the preliminary question of whether a post is checkable, agreement is near chance under the original guideline (k = 0.041 for the most divergent pair), but a one-dimensional Rasch model with one threshold per annotator fits the response patterns better than latent-class alternatives: annotators share a criterion and differ in where they set it. Requiring the annotator to name the settling record halves the threshold dispersion at a large cost in coverage.</span> <span class="abstract-toggle" data-id="2612.34175">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.34175v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.34175v1) · [:material-content-copy: BibTeX](../../bibtex/2612.34175.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=llms-agents" data-tag="llms-agents">LLMs & agents</a>
    { .paper-tags }

-   #### DENFIS-Informed Reanalysis-Based Wind Speed Forecasting for MPPT Control { #2612.31739 }

    *Floyd L. Mabiala, Atanda Raji, Mohamed T. E. Kahn, Clement N. Nyirenda* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.31739">Maximum Power Point Tracking (MPPT) in variable-speed Wind Energy Conversion Systems (WECSs) remains challenging under stochastic wind conditions due to nonlinear system dynamics and the reactive...</span><span class="abstract-full" id="full-2612.31739" hidden>Maximum Power Point Tracking (MPPT) in variable-speed Wind Energy Conversion Systems (WECSs) remains challenging under stochastic wind conditions due to nonlinear system dynamics and the reactive nature of conventional controllers. This paper presents a historical wind data-informed and forecast-augmented Dynamic Evolving Neuro-Fuzzy Inference System based MPPT controller for a Permanent Magnet Synchronous Generator (PMSG)-based WECS. Historical wind-speed data from Cape Town are used to develop the DENFIS controller, while a Focused Time-Delay Neural Network (FTDNN) predicts wind-speed variations to support anticipatory control. The proposed approach is evaluated in MATLAB/Simulink under Regions II and III operating conditions. Results show that the controller maintains the optimal tip-speed ratio and power coefficient while ensuring stable power regulation under high wind speeds. Compared with the baseline DENFIS model using measured wind-speed inputs, the forecast-assisted controllers maintain comparable tracking performance and energy-conversion efficiency, while reducing peak, rise, and delay times by more than 98%. These results demonstrate that integrating wind-speed forecasting with DENFIS enhances transient response and reduces control lag, making the proposed framework a promising solution for intelligent MPPT control in PMSG-based WECSs.</span> <span class="abstract-toggle" data-id="2612.31739">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.31739v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.31739v1) · [:material-content-copy: BibTeX](../../bibtex/2612.31739.bib){ .bibtex-link }
    { .paper-links }

-   #### Improved resilience estimates show diverging trends in tropical forest properties { #2612.28638 }

    *Hoong Chen Teo, Lana L. Blaschke, Zhen Qian, Sebastian Bathiany, Niklas Boers* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.28638">Tropical forests are major carbon sinks and biodiversity hotspots. Emerging evidence indicates that climate and environmental change reduces their resilience, measured as the post-disturbance...</span><span class="abstract-full" id="full-2612.28638" hidden>Tropical forests are major carbon sinks and biodiversity hotspots. Emerging evidence indicates that climate and environmental change reduces their resilience, measured as the post-disturbance recovery rate. Resilience changes are commonly inferred from critical slowing down (CSD) indicators computed from natural vegetation fluctuations, but these indicators correlate only moderately with observed recovery rates and can be biased in multi-instrument satellite products. Here we show that directly predicting resilience from environmental variables with machine learning provides more reliable estimates of tropical forest resilience. Random forest models using climate and environmental variables predict vegetation state (Pearson's r = 0.65-0.87) and empirical recovery rates (r = 0.29-0.61) of three optical and three microwave-derived vegetation products, outperforming the best CSD indicator for every product (r = 0.02-0.33). Over 1989-2023, predicted resilience trends under warming and atmospheric drying diverge between vegetation variables, with increasing resilience across 60-83% of grid cells in canopy greenness and photosynthesis products, but decreasing resilience across 60-85% in vegetation water content and aboveground biomass products. This divergence holds across most Amazon and African forests, with the models linking the decreases more to temperature than precipitation trends. Resilience assessments therefore need to consider different responses of tropical forest properties to environmental change.</span> <span class="abstract-toggle" data-id="2612.28638">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.28638v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.28638v1) · [:material-content-copy: BibTeX](../../bibtex/2612.28638.bib){ .bibtex-link }
    { .paper-links }

-   #### Context-conditioned reinforcement learning for greenhouse climate control: When does conditioning on physical coefficients help? { #2612.26788 }

    *Gürkan Soykan, Önder Babur, Qingzhi Liu, Bedir Tekinerdogan* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.26788">Greenhouses differ in physical coefficients that are largely constant within a season, so a controller trained for one greenhouse faces different dynamics in another. Single-glass covers, for...</span><span class="abstract-full" id="full-2612.26788" hidden>Greenhouses differ in physical coefficients that are largely constant within a season, so a controller trained for one greenhouse faces different dynamics in another. Single-glass covers, for instance, can have two to three times the heat-transfer coefficient of double-glass covers. Reinforcement learning studies that vary these coefficients treat them as parametric uncertainty and mostly resample them at every step without supplying their values to the policy. It remains unclear for which coefficients a policy gains from receiving the value as context, and whether the gain depends on how the coefficient varies. In a simulated lettuce greenhouse, we ranked its seven greenhouse coefficients with a model-based screen before training soft actor-critic policies with or without each coefficient in their observation. Conditioning gave a detectable return gain only for the two coefficients ranked highest, the cover heat-transfer coefficient and the radiative heat load. The cover coefficient was fixed within a season or resampled at every step, and evaluation used held-out weather years. With the coefficient fixed within a season, conditioning raised profit by 0.47 EUR m$^{-2}$ per season, mainly through 8% lower heating cost. With per-step resampling, conditioning made no statistically significant difference to profit. An online estimate from routine measurements kept profit statistically equivalent to that with the true value, whereas a policy receiving six hours of observations did not. For a policy that transfers between greenhouses without retraining, these simulation results suggest selecting the coefficient before training from the greenhouse model and holding it fixed within each training season.</span> <span class="abstract-toggle" data-id="2612.26788">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.26788v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.26788v1) · [:fontawesome-brands-github: Code](https://github.com/gsoykan/context-conditioned-greenhouse-rl) · [:material-content-copy: BibTeX](../../bibtex/2612.26788.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=reinforcement-learning" data-tag="reinforcement-learning">Reinforcement learning</a>
    { .paper-tags }

-   #### Atmospheric graph for wind power forecasting { #2612.13395 }

    *Abdourahman Khaireh-Walieh, Seifeddine Ben Elghali* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.13395">Graph neural networks (GNNs) have emerged as a powerful approach for wind power forecasting, with state-of-the-art methods typically representing the wind farm as a graph. However, these approaches...</span><span class="abstract-full" id="full-2612.13395" hidden>Graph neural networks (GNNs) have emerged as a powerful approach for wind power forecasting, with state-of-the-art methods typically representing the wind farm as a graph. However, these approaches generally require turbine-level sensing, where each turbine is equipped with dedicated sensors to capture local atmospheric conditions. In this study, we propose an atmospheric graph constructed from weather sensors shared across the wind farm, without the need for turbine- specific instrumentation. The proposed technique is best suited for relatively small wind farms and predicts power generation at hourly resolution for horizons of up to 36 hours.</span> <span class="abstract-toggle" data-id="2612.13395">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.13395v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.13395v1) · [:material-content-copy: BibTeX](../../bibtex/2612.13395.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=energy" data-tag="energy">Energy</a> <a class="md-tag" href="/explore/?t=hourly" data-tag="hourly">Hourly</a>
    { .paper-tags }

-   #### Test-time steering of AI models to out-of-distribution gray-swan extremes { #2612.09432 }

    *Moein Darman, Dorian S. Abbot, Ashesh Chattopadhyay* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.09432">We study gray swan regime transitions in a diffusion emulator of the Holton-Mass stratospheric model, a rough proxy for sudden stratospheric warming state transitions. If the emulator is trained...</span><span class="abstract-full" id="full-2612.09432" hidden>We study gray swan regime transitions in a diffusion emulator of the Holton-Mass stratospheric model, a rough proxy for sudden stratospheric warming state transitions. If the emulator is trained without data in the transition region, it cannot produce transitions through direct sampling (rollout) or initial condition optimization. We show that it is possible to force the emulator to produce gray swan transitions by minimizing the Onsager-Machlup action over a trajectory. In the transition region the optimized path resembles true trajectories, with some expected deviation given that it was not trained there. Our results suggest that minimizing the Onsager--Machlup action can be used to generate plausible gray swan events in a diffusion emulator, although their physical fidelity will be somewhat limited in regions with limited training data. This method should be applicable to diffusion-based operational atmospheric emulators.</span> <span class="abstract-toggle" data-id="2612.09432">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.09432v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.09432v1) · [:material-content-copy: BibTeX](../../bibtex/2612.09432.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=diffusion-flow-matching" data-tag="diffusion-flow-matching">Diffusion & flow matching</a>
    { .paper-tags }

-   #### Explainable Image and Weather Fusion with a Calibrated Agentic Verifier for Field Plant Disease Diagnosis { #2612.08154 }

    *P. W. D. M. K. Thushari, M. A. Fathima Azka, M. S. Suhail Razeeth, Thilini Bhagya et al.* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.08154">Deep learning models identify plant diseases accurately on laboratory images, but their accuracy falls on field photographs and their explanations are rarely tested. This study presents an...</span><span class="abstract-full" id="full-2612.08154" hidden>Deep learning models identify plant diseases accurately on laboratory images, but their accuracy falls on field photographs and their explanations are rarely tested. This study presents an explainable framework that fuses leaf images with weather context and verifies each diagnosis. PlantVillage and PlantDoc images were paired with real NASA POWER weather records under a controlled coupling strength. A sensor-guided gated multimodal fusion network (SG-GMF) was trained, and Grad-CAM, LayerCAM and SHAP explanations were scored with quantitative faithfulness metrics. A LangGraph agent used calibrated confidence and retrieved disease knowledge to accept or abstain. Laboratory accuracy reached 99.0% to 99.5%, but field accuracy after laboratory training was 27.1% to 42.4%. SG-GMF raised ConvNeXt field accuracy from 36.4% to 41.0%. Field calibration reduced calibration error from 0.35 to 0.07. Accepted diagnoses were 93% correct against 60% for abstained cases. Saliency leaf focus did not predict correctness, so reliable field diagnosis depends on calibrated abstention.</span> <span class="abstract-toggle" data-id="2612.08154">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.08154v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.08154v1) · [:material-content-copy: BibTeX](../../bibtex/2612.08154.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=llms-agents" data-tag="llms-agents">LLMs & agents</a> <a class="md-tag" href="/explore/?t=uncertainty-ensembles" data-tag="uncertainty-ensembles">Uncertainty & ensembles</a> <a class="md-tag" href="/explore/?t=interpretability" data-tag="interpretability">Interpretability</a>
    { .paper-tags }

-   #### Reinforcement Learning Can Prevent Regime Transitions in Idealized Atmospheric Models Without Forecasts During Control { #2612.06740 }

    *Pumeng Lyu, Nicholas Chin, James Franke, Dorian S. Abbot* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.06740">Practical control of weather has long been a technological dream. Transitions between distinct dynamical regimes, common in atmospheric systems and often deadly importance to human society, represent...</span><span class="abstract-full" id="full-2612.06740" hidden>Practical control of weather has long been a technological dream. Transitions between distinct dynamical regimes, common in atmospheric systems and often deadly importance to human society, represent an ideal target for prediction and control. Most current control methods are based on model predictive control (MPC). These methods optimize perturbations added to the system using forecast models at every control step. The computing time thus grows with control length and model complexity. An alternative is to apply reinforcement learning (RL) to instead learn, from the system directly or a model of it, a policy that maps input states to control actions. Once trained, the policy applies a control action directly without repeated optimization. Here we apply both control methods to the Lorenz-63 model and the stochastic Holton-Mass model of stratospheric dynamics. In the Lorenz-63 model we prevent transitions between lobes of the strange attractor and in the Holton-Mass model we prevent transitions between metastable states that crudely represents sudden stratospheric warming. With enough training, RL learns a policy that prevents all regime transitions with small perturbation actions at the scale of forecast uncertainty. MPC also prevents all transitions if its forecast horizon is long enough. During control, RL is about 80 times faster than MPC in Lorenz-63 and 760 times faster in Holton--Mass. Our results suggest that reinforcement learning can be a practical alternative to model predictive control when the simulation model is expensive to run and control is needed for a long time.</span> <span class="abstract-toggle" data-id="2612.06740">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.06740v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.06740v1) · [:material-content-copy: BibTeX](../../bibtex/2612.06740.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=reinforcement-learning" data-tag="reinforcement-learning">Reinforcement learning</a>
    { .paper-tags }

-   #### Wind2Damage: Physics-Informed Dual-Task Learning for Pre-Landfall Prediction of Hurricane Wind-Induced Building Damage { #2612.06178 }

    *Bo Li, Junwei Ma, Samuel Brody, Xiangpeng Li, Ali Mostafavi* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.06178">Hurricane wind damage can affect large areas rapidly, requiring pre-landfall estimates of damage magnitude and spatial priorities. Physics-based models often require detailed building information...</span><span class="abstract-full" id="full-2612.06178" hidden>Hurricane wind damage can affect large areas rapidly, requiring pre-landfall estimates of damage magnitude and spatial priorities. Physics-based models often require detailed building information unavailable at regional scale, while data-driven models may learn event-specific patterns from limited, heterogeneous observations. Moreover, spatial priorities are typically derived from absolute damage estimates without optimizing severity ranking. We develop Wind2Damage, a lightweight physics informed dual task framework for pre landfall damage prediction. It integrates a shared wind-damage physics backbone with two task specific heads: absolute damage estimation head through residual learning and relative severity ranking head through pairwise optimization. Developed using three historical hurricanes and evaluated on Hurricane Ida, the absolute head reduced deviance by 14.1 to 27.7% relative to baseline models. The ranking head improved performance by 33.1 to 79.4% over four baseline models and identified the highest-priority 10% of cells, covering 42.7% of the severely damaged buildings. These complementary outputs can inform early damage assessment planning and targeted spatial deployment.</span> <span class="abstract-toggle" data-id="2612.06178">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.06178v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.06178v1) · [:material-content-copy: BibTeX](../../bibtex/2612.06178.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=physics-ml-hybrid" data-tag="physics-ml-hybrid">Physics–ML hybrid</a> <a class="md-tag" href="/explore/?t=tropical-cyclones" data-tag="tropical-cyclones">Tropical cyclones</a> <a class="md-tag" href="/explore/?t=regional" data-tag="regional">Regional</a>
    { .paper-tags }

-   #### ICE-T: An Integrated Ice Crystal Embeddings and Thermodynamics Dataset { #2612.04939 }

    *Joseph Ko, Hariprasath Govindarajan, Fredrik Lindsten, Vanessa Przybylo, Kara Sulia et al.* · Dec 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2612.04939">Cloud microphysical processes remain a major source of uncertainty within atmospheric models, particularly for ice-containing clouds. Although in situ microphysical measurements have been collected...</span><span class="abstract-full" id="full-2612.04939" hidden>Cloud microphysical processes remain a major source of uncertainty within atmospheric models, particularly for ice-containing clouds. Although in situ microphysical measurements have been collected during numerous airborne field campaigns, datasets from different instruments and campaigns often remain fragmented, limiting systematic multi-campaign analyses. We present a harmonized, multi-campaign dataset that integrates ice crystal imagery from Cloud Particle Imagers (CPI) with co-located thermodynamic measurements. The dataset covers 15 airborne campaigns with thermodynamics measurements, 12 of which include Cloud Particle Imager (CPI) imagery (approximately 3.2 million images). Each image is joined with available co-located environmental and auxiliary measurements. In addition, we provide 384-dimensional and 64-dimensional embeddings of each CPI image learned using self-supervised learning. The final curated dataset contains approximately 1.8 million complete records from 11 CPI campaigns, each paired with five core thermodynamic variables: air temperature, static pressure, water vapor mixing ratio, supersaturation with respect to ice, and supersaturation with respect to liquid water. This synchronized dataset supports holistic investigations of ice microphysical processes across diverse atmospheric conditions and the development of data-driven, microphysical models.</span> <span class="abstract-toggle" data-id="2612.04939">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2612.04939v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2612.04939v1) · [:material-content-copy: BibTeX](../../bibtex/2612.04939.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=benchmarks-datasets" data-tag="benchmarks-datasets">Benchmarks & datasets</a>
    { .paper-tags }

-   #### Investigating the efficacy of vortex beam speckle patterns for the recognition of atmospheric turbulence and fractional topological charge with a deep learning model { #2611.34573 }

    *Ratikanta Swain, Allarakha Shikder, Naseem Babu, Niladri Sarkar, Aryan Raj, Raghavan K. Easwaran* · Nov 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2611.34573">Fractional topological charge (TC) enlarges the usable mode set of orbital angular momentum (OAM) links, but reading it reliably after atmospheric turbulence remains difficult. Interferometric and...</span><span class="abstract-full" id="full-2611.34573" hidden>Fractional topological charge (TC) enlarges the usable mode set of orbital angular momentum (OAM) links, but reading it reliably after atmospheric turbulence remains difficult. Interferometric and diffractive methods need an undistorted beam and a careful alignment, while most learned approaches treat integer or coarsely spaced charges and do not include turbulence. Here we ask whether the charge of a scalar vortex beam can be regressed directly from a single speckle image, and at which turbulence strength this stops working. We propagate vortex beams over 1500~m through 150 von Kármán phase screens, scatter them with a fixed random diffuser, and record $256\times256$, 16-bit speckle images for TC from 0 to 10 in steps of 0.01 and turbulence strengths $D/r_0$ from 0 to 50; the results reported here use a subset of 20\,000 images, and a data set of $10^{6}$ images is in preparation. A convolutional neural network estimates the TC and, through an auxiliary head, the turbulence category. On charges withheld from training, the mean absolute error is 0.031 without turbulence (with a common intensity scale) and rises to 0.78 at $D/r_0=10$ and 1.85 at $D/r_0=50$, against 2.5 for a constant prediction, and the turbulence category is identified correctly in 78% of the images. The results show that, at the present training size, the charge is read accurately only without turbulence, and that the charge and the turbulence oth act on the speckle grain size, which may limit the readout. Experimental validation and the extension to vector vortex beams are left for future work.</span> <span class="abstract-toggle" data-id="2611.34573">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2611.34573v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2611.34573v1) · [:material-content-copy: BibTeX](../../bibtex/2611.34573.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=cnn-u-net" data-tag="cnn-u-net">CNN / U-Net</a>
    { .paper-tags }

-   #### LatENSO v1.0: a learned latent state of the tropical Pacific for seasonal ENSO operators and forecasting { #2611.34296 }

    *Milad Panahi, Annalisa Bracco* · Nov 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2611.34296">Here we present LatENSO v1.0, a machine-learning forecast system for the El Niño-Southern Oscillation (ENSO) built around a learned, 32-dimensional state of the tropical Pacific. A Swin-transformer...</span><span class="abstract-full" id="full-2611.34296" hidden>Here we present LatENSO v1.0, a machine-learning forecast system for the El Niño-Southern Oscillation (ENSO) built around a learned, 32-dimensional state of the tropical Pacific. A Swin-transformer autoencoder compresses thirteen monthly-averaged ocean and atmosphere fields into 32 numbers, trained to reconstruct the fields, with no forecast target. The 32 numbers rebuild the fields as well as O(100) empirical orthogonal functions. Two seasonal operators use this state. The first is the extended nonlinear recharge oscillator (XRO) with two directions of the learned state among its variables; we call it XRO-lat. The second is a Floquet modal operator (FMO) of three damped oscillators, which forecasts a correction added to a least-squares base forecast made from four observed predictors. We evaluate both against the recharge oscillator, XRO and a deep echo-state network (DESN), all refitted on identical data, cross-validation folds and verification windows (1981-2024). Over lead times of 1-18 months, XRO-lat reaches an anomaly correlation coefficient (ACC) of 0.673, the highest of all tropical-Pacific-only (in-domain) systems and statistically indistinguishable from XRO and DESN with their eight remote-basin indices (0.685 and 0.667). From lead 15 to lead 24 it is the most skillful of all systems. Over leads 1-18, the FMO forecast (0.619) is statistically indistinguishable from every in-domain reference model (0.631-0.654). What the FMO adds to its base forecast, 0.054 in ACC, is carried by its Floquet propagation, whose generator consistently holds a prominent quasi-biennial oscillator. At leads 3-9 the FMO trails XRO, DESN and the in-domain XRO, a deficit partly attributable to its base. LatENSO combines competitive skill with trustworthiness: a compact state whose physical content can be inspected, and fully open access to code, weights and data.</span> <span class="abstract-toggle" data-id="2611.34296">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2611.34296v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2611.34296v1) · [:material-content-copy: BibTeX](../../bibtex/2611.34296.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=transformers" data-tag="transformers">Transformers</a> <a class="md-tag" href="/explore/?t=subseasonal-to-seasonal" data-tag="subseasonal-to-seasonal">Subseasonal to seasonal</a> <a class="md-tag" href="/explore/?t=monthly" data-tag="monthly">Monthly</a>
    { .paper-tags }

-   #### Geospatial foundation models and deep learning for climate resilience: a review of transfer, uncertainty and decision readiness { #2611.30198 }

    *Parastoo Farajpoor, Mohammadreza Narimani* · Nov 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2611.30198">Geospatial foundation models can reuse information learned from large Earth-observation archives, but their value for climate resilience depends on whether that information transfers to unfamiliar...</span><span class="abstract-full" id="full-2611.30198" hidden>Geospatial foundation models can reuse information learned from large Earth-observation archives, but their value for climate resilience depends on whether that information transfers to unfamiliar events, regions and observing conditions. This review connects advances in deep learning with the evidence needed for hazard monitoring and early warning. A descriptive audit of 137 full-text hazard-application studies is interpreted alongside a separate corpus of 37 model and benchmark records. Ninety-eight application studies reported an out-of-distribution experiment, whereas headline evaluations included held-out events in 31 studies, regions in 25 and sensors in only two. None of the ten studies coded for geospatial foundation-model fine-tuning used sensor holdout as a headline test. Uncertainty-related methods were recorded in 16 studies, including two with explicitly calibrated probabilistic output. These overlapping counts describe evaluation practice within the coded corpus, not a ranking of model families. We distinguish Earth-observation representation learning from atmospheric forecasting and examine how labels, observability, forecast lead time and decision requirements constrain their contribution across flood, wildfire, drought, heat, cryosphere and cascading-hazard applications. We then develop a decision-backward evaluation framework: define the action and information available when it must be taken, reproduce the relevant shift, retain a matched task-specific baseline, and report misses, false alarms, reliability and end-to-end latency. The framework turns transferability from a broad model claim into a testable requirement for climate adaptation and risk management.</span> <span class="abstract-toggle" data-id="2611.30198">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2611.30198v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2611.30198v1) · [:material-content-copy: BibTeX](../../bibtex/2611.30198.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=foundation-models" data-tag="foundation-models">Foundation models</a> <a class="md-tag" href="/explore/?t=extremes" data-tag="extremes">Extremes</a> <a class="md-tag" href="/explore/?t=uncertainty-ensembles" data-tag="uncertainty-ensembles">Uncertainty & ensembles</a>
    { .paper-tags }

-   #### Learning Calibrated and Samplable Predictive Distributions of Surface-Ocean $Δp$CO$_2$ Using Tabular Diffusion Models { #2611.21769 }

    *Gabriele Accarino, Mohammad M. Amirian, Thea H. Heimdal, Amanda R. Fay, Galen A. McKinley et al.* · Nov 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2611.21769">The ocean absorbs almost 30% of anthropogenic CO$_2$ emissions, but quantifying this sink requires estimating surface-ocean CO$_2$ from observations that are sparse in space and time. Most existing...</span><span class="abstract-full" id="full-2611.21769" hidden>The ocean absorbs almost 30% of anthropogenic CO$_2$ emissions, but quantifying this sink requires estimating surface-ocean CO$_2$ from observations that are sparse in space and time. Most existing machine-learning estimates of this field are deterministic, giving a single value per grid point, with uncertainty approximated post hoc via residuals, ensembles, or prescribed distributions. We instead learn a conditional predictive distribution for each observation: using Treeffuser, a conditional diffusion model with gradient-boosted-tree score functions, we estimate the full predictive distribution of $Δp$CO$_2$ (the sea-air $p$CO$_2$ difference) from 13 environmental, spatial, and temporal predictors. On a held-out SOCAT test set, Treeffuser attains the lowest continuous ranked probability score among the uncertainty-quantification methods evaluated (8.229 $μ$atm) and the coverage closest to the nominal 68% / 95% levels (0.686 / 0.930), while retaining point-prediction skill comparable to a deterministic XGBoost baseline (RMSE 18.4 vs. 17.7 $μ$atm; $R^2$ 0.77 vs. 0.79). These results show that conditional diffusion can provide well-calibrated, observation-level uncertainties while largely preserving point-prediction skill. Because Treeffuser is generative, its samples can support probabilistic analyses of $Δp$CO$_2$; extending this to spatially coherent field reconstruction will require modeling dependence across grid cells and evaluation on spatially held-out data.</span> <span class="abstract-toggle" data-id="2611.21769">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2611.21769v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2611.21769v1) · [:material-content-copy: BibTeX](../../bibtex/2611.21769.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=diffusion-flow-matching" data-tag="diffusion-flow-matching">Diffusion & flow matching</a> <a class="md-tag" href="/explore/?t=classical-ml" data-tag="classical-ml">Classical ML</a> <a class="md-tag" href="/explore/?t=uncertainty-ensembles" data-tag="uncertainty-ensembles">Uncertainty & ensembles</a>
    { .paper-tags }

-   #### Physics-Spawned Neural Integration of Rotating Shallow-Water Dynamics { #2611.20054 }

    *Kaushal Gianchandani, Luka Todorovic, Sai Ravela* · Nov 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2611.20054">Equation-derived neural integration can execute prescribed dynamics without training, while informative ensemble learning can estimate uncertain parameters and identify governing interactions without...</span><span class="abstract-full" id="full-2611.20054" hidden>Equation-derived neural integration can execute prescribed dynamics without training, while informative ensemble learning can estimate uncertain parameters and identify governing interactions without requiring differentiability. Together, these approaches motivate Physics-Spawned Informative Networks ($Φ$SpIN), a framework for prescribed and adaptive hybrid dynamical systems. As a first step toward flood modeling applications, we present $Φ$SpIN-SW, its prescribed-physics realization for the rotating shallow-water equations. Compatible C-grid operators on spherical Voronoi meshes define a computational graph that retains non-polynomial operations and advances the state through recurrent neural integration compiled with JAX. Analytical benchmarks characterize numerical errors, and global and coastal experiments closely reproduce reference solutions generated using the Model Prediction Across Scales (MPAS) model. At approximately 14~km global resolution, A100, H200 and B200 GPUs attain 9-, 19- and 34-fold higher timestep throughput than a 96-core MPAS-SW CPU reference under matched workloads. These results extend training-free neural integration beyond polynomial dynamics to complex geophysical simulation, establishing a computational foundation for subsequent adjoint-free ensemble estimation of physical and neural parameters and informative adaptation of operator structure.</span> <span class="abstract-toggle" data-id="2611.20054">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2611.20054v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2611.20054v1) · [:material-content-copy: BibTeX](../../bibtex/2611.20054.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=recurrent-networks" data-tag="recurrent-networks">Recurrent networks</a> <a class="md-tag" href="/explore/?t=uncertainty-ensembles" data-tag="uncertainty-ensembles">Uncertainty & ensembles</a>
    { .paper-tags }

-   #### Spatiotemporal Reconstruction of Auroral Precipitations with Neural Fields { #2611.19757 }

    *Nazar Misyats, Mizuki Fukizawa, Yoshimasa Tanaka, Satoshi Ikehata* · Nov 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2611.19757">Auroras provide remote optical observations of energetic electrons precipitating into the upper atmosphere, and whose energy distribution encodes key information about large scale magnetospheric...</span><span class="abstract-full" id="full-2611.19757" hidden>Auroras provide remote optical observations of energetic electrons precipitating into the upper atmosphere, and whose energy distribution encodes key information about large scale magnetospheric processes. Recovering the underlying electron precipitation field from ground-based camera images of auroras remains a challenging inverse problem. Existing auroral tomography techniques are often limited to simplified static settings, discrete spatial and energy grids, or strong assumptions on the electron energy spectrum. We propose to model the dynamic auroral electron precipitation field via a temporally conditioned neural network. The state of the precipitation field at each frame is represented by a per-frame latent code driven by learned discrete dynamics. A shared decoder maps horizontal positions and latent states to electron energy spectra. The predicted flux is converted to multi-wavelength volume emission rates and rendered into camera images accounting for delayed emissions. We evaluate the method on synthetic dynamic auroral sequences and real multi-view auroral videos, showing that the proposed representation produces temporally coherent precipitation reconstructions and image projections consistent with the observations.</span> <span class="abstract-toggle" data-id="2611.19757">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2611.19757v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2611.19757v1) · [:material-content-copy: BibTeX](../../bibtex/2611.19757.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=precipitation" data-tag="precipitation">Precipitation</a>
    { .paper-tags }

-   #### TyphoonWorld: A Residual Token World Model for Probabilistic Forecasting of Typhoon Imagery { #2611.18740 }

    *Xiaoyu Chen, Tianyi Li, Xuanyi Zhang* · Nov 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2611.18740">A satellite forecast of a typhoon should give a low-error picture of the next two days, together with an ensemble whose members are coherent fields and whose spread responds to the storm at hand. A...</span><span class="abstract-full" id="full-2611.18740" hidden>A satellite forecast of a typhoon should give a low-error picture of the next two days, together with an ensemble whose members are coherent fields and whose spread responds to the storm at hand. A small direct regression network already gives the lowest squared error on held-out storms, so a generative model has to earn its cost through the part of the future that the regression smooths away. We present TyphoonWorld, a discrete-token world model that generates only that part. Conditioned on tokens of the regression forecast, the latest frames and the best-track state at forecast time, it samples residual fields lead by lead, and members add these residuals to the regression center. We compare it under one protocol with per-pixel Gaussian networks, a diffusion model of the same residuals, residuals from other storms and an unconditional token world model, on 276 forecast windows from 46 held-out storms of Digital Typhoon. TyphoonWorld matches the squared error of the regression, lowers the CRPS of the area colder than 220 K, a direct measure of deep convection, by 14 to 39% against every other ensemble, and ties its spread to forecast error as closely as the Gaussian network, with a correlation of 0.78 across windows. It uses 56% of the parameters of the unconditional world model.</span> <span class="abstract-toggle" data-id="2611.18740">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2611.18740v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2611.18740v1) · [:material-content-copy: BibTeX](../../bibtex/2611.18740.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=diffusion-flow-matching" data-tag="diffusion-flow-matching">Diffusion & flow matching</a> <a class="md-tag" href="/explore/?t=tropical-cyclones" data-tag="tropical-cyclones">Tropical cyclones</a> <a class="md-tag" href="/explore/?t=uncertainty-ensembles" data-tag="uncertainty-ensembles">Uncertainty & ensembles</a>
    { .paper-tags }

-   #### Activation Steering the Nan-Shan in Typhoon { #2611.17768 }

    *Megan Wei, Damon Pham, John Cayley, Ellie Pavlick* · Nov 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2611.17768">Typhoon is an audiovisual installation based on Joseph Conrad's novella, in which Captain MacWhirr steers the steamer Nan-Shan directly into and through a catastrophic storm. The novella is a study...</span><span class="abstract-full" id="full-2611.17768" hidden>Typhoon is an audiovisual installation based on Joseph Conrad's novella, in which Captain MacWhirr steers the steamer Nan-Shan directly into and through a catastrophic storm. The novella is a study of what happens when the scale of a phenomenon exceeds the practical and conceptual frameworks available to comprehend it and of the paralysis that sometimes follows a demand for action in such overwhelming circumstances. We chose the text of Typhoon to reflect on human culture's current AI moment. We prompt a large language model, seeded with Conrad's original language, to feed endlessly on its own output, and explore when and how the text becomes increasingly alien and unwieldy as time progresses, including deviations from the narrative, digressions into the model's own instructions and thinking, and long periods of incoherent rumination. We employ methods from activation steering, including a novel adaptive steering method we introduce, to control the rhythm of the narrative and the model's digressions over long stretches of generation. The simultaneous efficacy and unpredictability of this steering showcases the tension between the perceived interpretability of AI, and the reality of a system that remains outside our comprehension and control.</span> <span class="abstract-toggle" data-id="2611.17768">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2611.17768v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2611.17768v1) · [:material-content-copy: BibTeX](../../bibtex/2611.17768.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=llms-agents" data-tag="llms-agents">LLMs & agents</a> <a class="md-tag" href="/explore/?t=tropical-cyclones" data-tag="tropical-cyclones">Tropical cyclones</a>
    { .paper-tags }

-   #### Climate Temporal Temperature Prediction via an Adaptive Stacked Bidirectional Residual Mamba Network { #2611.16322 }

    *Yongxiang Lei* · Nov 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2611.16322">Accurate temperatures forecasting relies on traditional meteorological parameters that are essential for monitoring weather informatics and guiding forecasting efforts. This study presents Deep...</span><span class="abstract-full" id="full-2611.16322" hidden>Accurate temperatures forecasting relies on traditional meteorological parameters that are essential for monitoring weather informatics and guiding forecasting efforts. This study presents Deep DualMamba, a novel deep learning framework for temporal temperature prediction, built upon an enhanced variant of the recently proposed Mamba network. Unlike conventional Transformer-based architectures, which dominate foundation models but suffer from computational inefficiencies on long sequences, Deep DualMamba leverages selective structured state space models (SSMs) to achieve both scalability and performance. We identify a core limitation of prior subquadratic-time models-namely, their inability to perform long-term and robust forecasting and introduce two key innovations. First, we propose an adaptive bidirectional Mamba as encoders to learn complex and efficient features. Second, we develop a hardware-aware, parallel recurrent algorithm to compensate for the loss of convolutional efficiency, ensuring practical viability at scale. Last, the Deep DualMamba's approximation ability and convergence is theoretical analyzed. These design choices culminate in a simplified, attention- and MLP-free neural architecture that exhibits linear complexity with sequence length and significantly improved inference throughput. To demonstrate its applicability in climate informatics, we implement a full forecasting pipeline using historical meteorological data from UK monitoring stations.</span> <span class="abstract-toggle" data-id="2611.16322">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2611.16322v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2611.16322v1) · [:material-content-copy: BibTeX](../../bibtex/2611.16322.bib){ .bibtex-link }
    { .paper-links }

-   #### Six-hourly Probabilistic Precipitation Forecasts Created From Hourly Probabilities { #2611.03326 }

    *Thomas M Hamill* · Nov 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2611.03326">A lightweight neural network is described that produces six-hourly, spatially detailed probabilistic quantitative precipitation forecasts (PQPF) from a sequence of hourly spatially detailed...</span><span class="abstract-full" id="full-2611.03326" hidden>A lightweight neural network is described that produces six-hourly, spatially detailed probabilistic quantitative precipitation forecasts (PQPF) from a sequence of hourly spatially detailed probabilistic forecasts, for lead times from 6 to 72\,h. The hourly forecasts were generated by a “zero-inflated” Attention Residual U-Net that outputs the parameters of a probability distribution including a probability of no precipitation and a weighted mixture of two Gamma distributions at each grid point for each hourly forecast lead time. The six-hourly network passes the six consecutive hourly parameter sets, together with summary statistics of the spatial texture of the raw deterministic forecast, through a small recurrent (GRU) layer and a multi-layer perceptron, and maps them to a corresponding zero-inflated mixture of three Gamma distributions describing the six-hourly accumulated precipitation. Training uses sets of hourly probabilistic forecasts, drawn preferentially from wet and heavy-precipitation cases (importance sampling), and matched Multi-Radar Multi-Sensor (MRMS) six-hourly precipitation accumulations, subject to a quality threshold. The resulting six-hourly probabilistic forecasts are well calibrated and skillful, as demonstrated by reliability diagrams, performance diagrams and Brier Skill Scores evaluated over an out-of-sample period spanning day 12 through the end of every month of 2025. The Brier Skill Scores are consistently and significantly higher than those of a baseline that sums independent draws from the hourly distributions. Forecasts show realistic modulation of precipitation related to terrain variations</span> <span class="abstract-toggle" data-id="2611.03326">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2611.03326v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2611.03326v1) · [:material-content-copy: BibTeX](../../bibtex/2611.03326.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=cnn-u-net" data-tag="cnn-u-net">CNN / U-Net</a> <a class="md-tag" href="/explore/?t=recurrent-networks" data-tag="recurrent-networks">Recurrent networks</a> <a class="md-tag" href="/explore/?t=precipitation" data-tag="precipitation">Precipitation</a> <a class="md-tag" href="/explore/?t=uncertainty-ensembles" data-tag="uncertainty-ensembles">Uncertainty & ensembles</a> <a class="md-tag" href="/explore/?t=hourly" data-tag="hourly">Hourly</a> <a class="md-tag" href="/explore/?t=6-hourly" data-tag="6-hourly">6-hourly</a>
    { .paper-tags }

-   #### Forecasting Visitor Demand from Open AI-Camera Counts and Weather: Lessons from Japan for Saudi Heritage Sites { #2611.01033 }

    *Amil Khanzada, Mohammed Sohail, Jana Wasfi, Ahmad Showail* · Nov 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2611.01033">Small heritage and nature sites need a few days' notice of busy days to plan staff, overflow parking and shuttles, but most have neither sensors nor forecasting expertise. We test what one artificial...</span><span class="abstract-full" id="full-2611.01033" hidden>Small heritage and nature sites need a few days' notice of busy days to plan staff, overflow parking and shuttles, but most have neither sensors nor forecasting expertise. We test what one artificial intelligence (AI) camera counter per site, a public holiday calendar and a free weather forecast can predict. Using 22 months of open AI-camera counts from three contrasting sites in Fukui, Japan (a train station, a coastal cliff and a mountain summit park), we measure how weather changes visits, forecast daily counts up to a week ahead with only the weather forecast available at the time, test busy-day warnings tied to a staffing decision, and ask how much history a new counter needs. The more exposed the site, the more weather matters: 10 mm of rain comes with 3% fewer detections at the station, 9% fewer at the cliff and 37% fewer at the summit park. With the forecasts actually issued, three-day-ahead weighted absolute percentage error (WAPE) at the summit park falls from 38.5% to 31.9% (Diebold-Mariano p<0.001), and the gain holds to five days; the sheltered station gains nothing. Three-day busy-day warnings with forecast weather reach, on past data and under the primary definitions, an area under the receiver operating characteristic curve (AUC) of 0.87-0.93, and weather lifts the overflow car park warning's precision from 0.60 to 0.82. For a new counter, blending a learned model with last week's same-hour counts cuts hourly error after only three days of training, pending a real installation. All inputs are off the shelf, and we outline how the approach could apply to heritage sites in Saudi Arabia.</span> <span class="abstract-toggle" data-id="2611.01033">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2611.01033v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2611.01033v1) · [:fontawesome-brands-github: Code](https://github.com/amilkh/paper-icaisc-supplement) · [:material-content-copy: BibTeX](../../bibtex/2611.01033.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=hourly" data-tag="hourly">Hourly</a> <a class="md-tag" href="/explore/?t=daily" data-tag="daily">Daily</a>
    { .paper-tags }

-   #### From extreme weather to agricultural consequences with agentic AI { #2610.40641 }

    *Minghan Yu, Mengyu Dai, Yixin Wen, Haizhao Yang* · Oct 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2610.40641">Extreme weather is forecast days ahead, yet its consequences for agriculture remain hard to predict: a forecast says where a storm will strike, not which crops will suffer or how much is at risk, and...</span><span class="abstract-full" id="full-2610.40641" hidden>Extreme weather is forecast days ahead, yet its consequences for agriculture remain hard to predict: a forecast says where a storm will strike, not which crops will suffer or how much is at risk, and the records that could tell span many sources. We present WxCrop, the first agent that judges agricultural hazards from physically interpretable weather indices examined by causal analysis, and the first that combines weather and agricultural information to predict crop loss reliably for past and forecast dates. We demonstrate it in Florida on hurricanes, freezes and dry heat, with a loss model calibrated on insurance records for each, and the same procedure extends to other hazards and areas. Three checks show reliability: the hurricane index detects recorded cyclone days with an AUC of 0.98, recorded losses in held-out years are reproduced to within 2%, and independent production records confirm the county rankings (rank correlation 0.63). Users ask the agent for each crop group's loss as a fraction of expected season value, every number sourced, so that governments, growers and scientists respond to agricultural disasters quickly.</span> <span class="abstract-toggle" data-id="2610.40641">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2610.40641v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2610.40641v1) · [:material-content-copy: BibTeX](../../bibtex/2610.40641.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=llms-agents" data-tag="llms-agents">LLMs & agents</a> <a class="md-tag" href="/explore/?t=tropical-cyclones" data-tag="tropical-cyclones">Tropical cyclones</a> <a class="md-tag" href="/explore/?t=extremes" data-tag="extremes">Extremes</a>
    { .paper-tags }

-   #### Skillful and realistic precipitation forecasting with reinforced diffusion { #2610.38775 }

    *Ozan Sener, Anand Avati, David Hafner, Jierui Lin, Laura Manduchi, Xiaoying Pang, Langwen Huang et al.* · Oct 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2610.38775">Accurate precipitation forecasting remains elusive as physics-based models struggle to resolve mesoscale convection and machine learning often yields physically inconsistent, blurred results that...</span><span class="abstract-full" id="full-2610.38775" hidden>Accurate precipitation forecasting remains elusive as physics-based models struggle to resolve mesoscale convection and machine learning often yields physically inconsistent, blurred results that consistently underestimate extreme events. We present FitzRoy, the first system that simultaneously achieves state-of-the-art predictive skill and physical realism over the continental United States. Through a reinforced diffusion framework, where a conditional discrete diffusion model is refined via reinforcement learning, FitzRoy effectively resolves the long-standing trade-off between pointwise accuracy and structural fidelity. Across lead times up to 24 hours, FitzRoy consistently matches or exceeds state-of-the-art models while preserving structural realism and capturing extreme events. Its low-latency inference further enables deployment in real-time operational settings. In case studies such as the 2025 Texas Hill Country floods and the 2026 Missouri floods, FitzRoy signals record-breaking accumulations that existing models largely missed. By bridging the gap between realism and skill, FitzRoy establishes a new frontier for high-fidelity precipitation forecasting.</span> <span class="abstract-toggle" data-id="2610.38775">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2610.38775v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2610.38775v1) · [:material-content-copy: BibTeX](../../bibtex/2610.38775.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=diffusion-flow-matching" data-tag="diffusion-flow-matching">Diffusion & flow matching</a> <a class="md-tag" href="/explore/?t=reinforcement-learning" data-tag="reinforcement-learning">Reinforcement learning</a> <a class="md-tag" href="/explore/?t=precipitation" data-tag="precipitation">Precipitation</a>
    { .paper-tags }

-   #### Curriculum-Based Deep Reinforcement Learning for Robust Autonomous Rocket Landing under Atmospheric Uncertainty { #2610.38636 }

    *Atin Chowdhury, Piyush Joshi* · Oct 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2610.38636">Autonomous far-range rocket landing is a challenging control problem because navigation, descent-rate regulation, attitude management, and fuel use must be coordinated in the presence of uncertain...</span><span class="abstract-full" id="full-2610.38636" hidden>Autonomous far-range rocket landing is a challenging control problem because navigation, descent-rate regulation, attitude management, and fuel use must be coordinated in the presence of uncertain atmospheric and vehicle dynamics. This paper presents a curriculum-driven proximal policy optimization (PPO) framework for three-dimensional rocket landing in a stochastic environment incorporating altitude-dependent aerodynamic drag, wind shear, temporally correlated turbulence, discrete gusts, uncertain propulsion and aerodynamic parameters, thrust-vector misalignment, engine lag, actuator-gain variation, noisy observations, and command latency. Learning is organised into far-range approach, soft descent, and integrated landing stages. Policy transfer, critic warm-up after reward changes, rehearsal of earlier tasks, and progressive expansion of weather severity are used to support learning across these coupled phases. Across 100,000 evaluation episodes, the policy achieves 96,656 successful landings, corresponding to a success rate of 96.656% and a 95% Wilson confidence interval of 96.543--96.766%. Success decreases from 98.84% under zero-disturbance conditions to 88.07% in the highest weather-severity band. Successful touchdowns exhibit small miss distances and low residual horizontal and vertical velocities. An exploratory logistic-regression analysis identifies mean wind speed as the strongest measured correlate of success, with initial distance, initial altitude, initial vertical velocity, and wind-shear exponent also associated with outcomes. The results quantify both the effectiveness of the learned policy over the evaluated disturbance distribution and the degradation that occurs under severe compound atmospheric conditions.</span> <span class="abstract-toggle" data-id="2610.38636">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2610.38636v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2610.38636v1) · [:material-content-copy: BibTeX](../../bibtex/2610.38636.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=reinforcement-learning" data-tag="reinforcement-learning">Reinforcement learning</a>
    { .paper-tags }

-   #### RainCheck: Harnessing Historical Weather Data with Machine Learning for Rainfall Forecasting in Bangladesh { #2610.38211 }

    *Shahran Rahman Alve, Muhammad Zawad Mahmud, Samiha Islam, Al Jubayer Pial* · Oct 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2610.38211">Machine-learning rainfall forecasts are often evaluated by shuffling station records into random training and test sets. For rainfall, this lets a model see what happened at neighbouring stations on...</span><span class="abstract-full" id="full-2610.38211" hidden>Machine-learning rainfall forecasts are often evaluated by shuffling station records into random training and test sets. For rainfall, this lets a model see what happened at neighbouring stations on the very day it is asked to forecast, and it hides the fact that a seasonal lookup table already explains most of the variance. We quantify both effects on 618,650 station-days from 35 Bangladesh Meteorological Department stations (1948-2014). We compare random, temporal (train <=1999, test 2005-2014) and spatio-temporal (unseen stations and unseen years) evaluation, calendar-only versus antecedent-rainfall features, and six learners against climatology, persistence and SARIMA. Three findings stand out. First, a station-month climatology alone classifies high-rainfall months with 88.4% accuracy (AUC 0.950), and no learner improved on it by more than 0.8 points under temporal evaluation. Second, a calendar-only random forest reached a next-day wet-day AUC of 0.889 under a random split, higher than any model with real predictors under temporal evaluation, yet fell to 0.835, below climatology (0.859), on future years. Third, models with lagged rainfall add genuine but modest skill for next-day forecasts: a Brier skill score of 0.074 (95% CI 0.064-0.088) over climatology, rising to 0.091 when station and year inputs are removed and to 0.131 when other stations' same-day observations are added. A GRU sequence model matches but does not exceed gradient boosting, and skill disappears beyond a two-day lead. For monthly totals, no learner beat climatology significantly. We release a leakage-aware protocol and code so that future station-based studies report skill against climatology on held-out years.</span> <span class="abstract-toggle" data-id="2610.38211">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2610.38211v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2610.38211v1) · [:material-content-copy: BibTeX](../../bibtex/2610.38211.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=recurrent-networks" data-tag="recurrent-networks">Recurrent networks</a> <a class="md-tag" href="/explore/?t=classical-ml" data-tag="classical-ml">Classical ML</a> <a class="md-tag" href="/explore/?t=precipitation" data-tag="precipitation">Precipitation</a> <a class="md-tag" href="/explore/?t=station-point" data-tag="station-point">Station / point</a> <a class="md-tag" href="/explore/?t=monthly" data-tag="monthly">Monthly</a>
    { .paper-tags }

-   #### An Input Skip Can Reparameterize a VAE Without Improving the Generator { #2610.37456 }

    *Kevin Lee* · Oct 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2610.37456">An input skip can reduce reconstruction error while leaving a model's distribution of new samples unchanged. For a Gaussian variational autoencoder (VAE) with constant input skip $0\leqα<1$, a model...</span><span class="abstract-full" id="full-2610.37456" hidden>An input skip can reduce reconstruction error while leaving a model's distribution of new samples unchanged. For a Gaussian variational autoencoder (VAE) with constant input skip $0\leqα<1$, a model without a skip can be written in skip form by multiplying its decoder output by $b=1-α$ and its noise variance by $b^2$. The distribution of observations and latent variables and its exact generative scores stay the same, while reconstruction mean squared error (MSE) is multiplied by $b^2$. Separate training can produce different generators because optimization depends on the parameter coordinates. In a Gaussian experiment with known density, changing skip and observation variance together reduces MSE but worsens energy score and the estimate of negative log density from importance sampling. On seven annual Deep-ocean Assessment and Reporting of Tsunamis (DART) records, energy score differences at the same observation variance have both signs on four original records and favor the skip on three records from 2018. Probabilistic principal component analysis (PPCA) has lower mean energy scores than every neural DART fit. With the encoder and decoder kept the same, estimating observation variance from training reconstruction error can also worsen energy score. Assessing generation requires more than reconstruction error.</span> <span class="abstract-toggle" data-id="2610.37456">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2610.37456v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2610.37456v1) · [:fontawesome-brands-github: Code](https://github.com/magnaprog/vae-skip-reparam) · [:material-content-copy: BibTeX](../../bibtex/2610.37456.bib){ .bibtex-link }
    { .paper-links }

-   #### Machine Learning Applications in the Solar Interior and Atmosphere { #2610.34687 }

    *Vishal Upendran, Carlos J. Díaz Baso* · Oct 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2610.34687">The solar interior and atmosphere constitute a strongly coupled, multiscale dynamical system defined by continuous temporal evolution. Predicting the state of this system requires modeling physical...</span><span class="abstract-full" id="full-2610.34687" hidden>The solar interior and atmosphere constitute a strongly coupled, multiscale dynamical system defined by continuous temporal evolution. Predicting the state of this system requires modeling physical interactions that span disparate spatial and temporal scales, constrained by heterogeneous and sparse data. This chapter formalizes the Sun within the mathematical framework of dynamical systems theory, defining a global state vector ($\vec{S}$) governed by thermodynamical, kinetic, and magnetic properties. Because solar observations represent projected, multi-modal, and partially observable measurements ($\vec{O}[\vec{S}]$) of this hidden state, pure physics-based deduction is fundamentally constrained. We present a unifying thesis: the primary role of machine learning in heliophysics is to act as a structured family of mathematical operators---specifically Inference ($\mathcal{I}$), Emulation ($\mathcal{E}$), Propagation ($\mathcal{P}$), and Control ($\mathcal{C}$)---that reconstruct, simulate, and couple this global state vector across disparate physical layers. By framing the vast, multi-disciplinary literature within this unified state-space taxonomy, we demonstrate how data-driven techniques bridge observational gaps to resolve hidden multiscale couplings and dramatically accelerate the simulation of non-linear processes, establishing a rigorous pathway to predict the global evolution of the Sun.</span> <span class="abstract-toggle" data-id="2610.34687">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2610.34687v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2610.34687v1) · [:material-content-copy: BibTeX](../../bibtex/2610.34687.bib){ .bibtex-link }
    { .paper-links }

-   #### Probabilistic Machine Learning for Short-Term Atmospheric Seeing Forecasting { #2610.29654 }

    *Mary-Joe Medlej, Rahul Srinivasan, Simon Prunet, Aziz Ziad, Christophe Giordano* · Oct 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2610.29654">Accurate short-term forecasting of atmospheric seeing is of significant interest for astronomical observations and free-space optical communication systems, where rapid variations in optical...</span><span class="abstract-full" id="full-2610.29654" hidden>Accurate short-term forecasting of atmospheric seeing is of significant interest for astronomical observations and free-space optical communication systems, where rapid variations in optical turbulence can affect system performance and operational planning. In this work, we benchmark machine learning models for predicting atmospheric seeing up to two hours in advance, with a particular focus on probabilistic forecasting and uncertainty quantification. We compare two probabilistic approaches, Gaussian Processes (GPs) and a normalizing-flow- based model (FloTS), against deterministic recurrent neural network (RNN) and long short-term memory (LSTM) baselines. All models are trained and evaluated on seeing measurements from the Maunakea summit. We assess the models using both deterministic metrics, including the root mean square error and the Pearson correlation coefficient, and probabilistic metrics that evaluate the quality and calibration of predictive uncertainty estimates. The results show that deep learning approaches outperform standard recurrent networks for short-term forecasting, with LSTM and FloTS achieving the best overall predictive accuracy. While Gaussian Processes provide a useful probabilistic baseline, their predictive distributions are limited by the Gaussian assumption. FloTS combines competitive forecasting accuracy with flexible uncertainty quantification and produces the most informative probabilistic forecasts.</span> <span class="abstract-toggle" data-id="2610.29654">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2610.29654v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2610.29654v1) · [:material-content-copy: BibTeX](../../bibtex/2610.29654.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=uncertainty-ensembles" data-tag="uncertainty-ensembles">Uncertainty & ensembles</a>
    { .paper-tags }

-   #### Urban climate regressions require representative monitoring networks { #2610.29423 }

    *Martí Bosch, Aldo Brandi, Christoph Bachofen, Perrine Hamel, Roy P. Remme, Emma E. Ramsay et al.* · Oct 2026
    { .paper-meta }

    <span class="abstract-snippet" id="snip-2610.29423">Land use regression models relate intra-urban air temperature to spatial predictors such as building volume, tree canopy cover and topography, and are increasingly used to produce fine-scale...</span><span class="abstract-full" id="full-2610.29423" hidden>Land use regression models relate intra-urban air temperature to spatial predictors such as building volume, tree canopy cover and topography, and are increasingly used to produce fine-scale temperature maps. However, the accuracy of these estimates can be compromised by unrepresentative monitoring networks. Here we show that reference weather station networks, designed for regional rather than intra-urban monitoring, sample only a narrow portion of a city's spatial heterogeneity, missing both the densely built core and the cool, vegetated periphery that set the two ends of the urban temperature range. As a result, city-wide predictions underestimate temperature differences, in ways that cross-validation against the station measurements does not detect. Using Zurich, Switzerland, as a case study, we compare multiple linear regression, generalized additive models and random forests as up to 117 low-cost temperature sensors are added to the four reference weather stations. When trained on reference stations alone, all three models achieve comparable cross-validated performance. As low-cost sensors broaden the sampled spatial heterogeneity, multiple linear regression scores lower on both metrics, whereas the non-linear models remain at their reference-only level. Although a third of the low-cost sensors already recovers nearly the full predicted temperature range, which predictors are identified, and with which sign, is determined by the station sample rather than the model class. At full coverage, only multiple linear regression leaves significant residual spatial autocorrelation, suggesting a linear form unable to capture non-linear responses of air temperature to urban form. Drawing on landscape ecology research on focal site study design, we provide a transferable framework for diagnosing station network representativeness and improving the reliability of city-wide environmental maps.</span> <span class="abstract-toggle" data-id="2610.29423">more</span>

    [:material-file-document-outline: arXiv](https://arxiv.org/abs/2610.29423v1) · [:material-file-pdf-box: PDF](https://arxiv.org/pdf/2610.29423v1) · [:material-content-copy: BibTeX](../../bibtex/2610.29423.bib){ .bibtex-link }
    { .paper-links }

    <a class="md-tag" href="/explore/?t=classical-ml" data-tag="classical-ml">Classical ML</a> <a class="md-tag" href="/explore/?t=station-point" data-tag="station-point">Station / point</a>
    { .paper-tags }

</div>

<nav class="pager" markdown="span">**1** [2](2.md) [3](3.md) [4](4.md) [5](5.md) [6](6.md) [7](7.md) [8](8.md) [9](9.md) [Older :material-arrow-right:](2.md){ .pager-step }</nav>

