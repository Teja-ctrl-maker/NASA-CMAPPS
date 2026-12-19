# NASA C-MAPSS model research and selection

**Selection. Use a blend of gradient-boosted trees and a compact sequence model as the lead candidate.** Start with trees plus a temporal convolutional network (TCN) for FD001 and FD003, and trees plus a long short-term memory network (LSTM) for FD002 and FD004. Keep boosted trees as the baseline and fallback. FD003 and FD004 need a stronger follow-up before their selections are locked.

## What the local pilot found

The pilot used 709 NASA training engines and 2,836 validation landmarks. Each engine contributed one randomly chosen, reproducible endpoint in each of four true-RUL bands. Three engine-disjoint folds ensured every endpoint was predicted by a model that had never seen that engine. No official test trajectories or labels were read by the pilot. All targets were uncapped. Each method was evaluated on identical landmarks.

The tree model used the current readings, trailing statistics, differences from early readings, and engine age. Sequence models used the last 30 cycles, a mask for shorter prefixes, and engine age. Sensors were scaled within each operating regime using training-fold statistics. Each neural architecture used one small configuration and 12 epochs per fold. Blends averaged their two predictions equally.

| Subset | Age-only RMSE | Trees RMSE | LSTM RMSE | TCN RMSE | Trees + LSTM RMSE | Trees + TCN RMSE | Selected blend |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| FD001 | 35.63 | 21.18 | 25.23 | 19.99 | 20.25 | **18.11** | Trees + TCN |
| FD002 | 35.94 | 20.17 | 21.64 | 21.70 | **18.35** | 18.40 | Trees + LSTM |
| FD003 | 58.42 | 22.39 | 30.64 | 25.72 | 23.11 | **21.35** | Trees + TCN, provisional |
| FD004 | 54.50 | 25.37 | 27.82 | 28.06 | **24.03** | 24.06 | Trees + LSTM, provisional |

All errors above are in cycles. FD001 provides the clearest support for blending. The paired engine-bootstrap RMSE change against its best single model, TCN, was −1.88 cycles with a descriptive 95% interval of −3.21 to −0.66. On FD002, the two blends were within 0.05 cycles. Trees + LSTM had a smaller mean asymmetric penalty than trees + TCN (13.19 vs. 34.45). FD004's two blends were also close by RMSE, and trees + LSTM had the lower mean penalty of the two. However, FD004 trees alone had lower MAE near failure. On FD003 and FD004, descriptive paired intervals against trees alone included zero. The intervals resample engines from fixed out-of-fold predictions and do not capture model retraining uncertainty.

| Subset | MAE at 0–30 | MAE at 31–60 | MAE at 61–100 | MAE at 101–150 | Overestimates by more than 10 cycles at 0–30 |
| --- | ---: | ---: | ---: | ---: | ---: |
| FD001 | 3.11 | 9.49 | 17.10 | 20.68 | 3/100 |
| FD002 | 3.24 | 9.61 | 17.15 | 21.45 | 6/260 |
| FD003 | 3.60 | 8.73 | 16.22 | 25.34 | 4/100 |
| FD004 | 5.47 | 11.76 | 21.65 | 26.73 | 38/249 |

These are the selected blends' pilot results. FD003 produced an especially large overestimate of about 155 cycles at one long-horizon landmark, and its selected blend had a higher mean asymmetric penalty than the sequence models alone. FD004 had the largest rate of overestimation by more than 10 cycles near failure. These cases show why the final model must be assessed on both overall error and late-error tails.

The landmark bands intentionally give equal coverage to different life stages. They have a different distribution from NASA's official endpoints and omit RUL above 150 and prefixes shorter than 15 cycles. The fixed pilot is a model-selection aid. Official endpoint accuracy and uncertainty interval coverage are still unmeasured locally.

Reproduce with `python CMAPSS_model_research/pilot.py` from AIML. See `pilot_metrics.csv` for model-level diagnostics and `pilot_predictions.csv` for every held-out prediction.

## What the published evidence says

This is a targeted review of primary papers on the same FD001–FD004 benchmark, with extra weight given to all-subset studies that explain their evaluation. The numbers are author-reported RMSE in operating cycles. They give reference points for experiments under their respective protocols.

| Primary study | Approach | FD001 | FD002 | FD003 | FD004 | What to take from it |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Wang et al. (2024) | Self-attention plus temporal convolution | 11.50 | 16.45 | 11.62 | 15.47 | A compact temporal model is a credible challenger. The paper uses its own sensor selection and window configuration. [Paper](https://www.mdpi.com/2076-3417/14/17/7723) |
| Mitici et al. (2023) | Probabilistic CNN with dropout | 12.42 | 13.72 | 12.16 | 15.95 | Strong multi-condition results and an explicit predictive distribution. [Paper](https://pure.tudelft.nl/ws/portalfiles/portal/149078568/1_s2.0_S095183202300114X_main.pdf) |
| Robinson (2026) | Gradient boosting with engineered features and conformal intervals | 13.26 | 15.37 | 13.73 | 16.85 | Trees are competitive. Section 3 caps labels at 125 cycles, and the test plots show capped truth. [Paper](https://www.papers.phmsociety.org/index.php/ijphm/article/download/4724/2824) |
| Multi-scale dilated fusion attention (2025) | Multiscale convolutions and attention | 11.78 | 16.38 | 11.89 | 19.23 | An architecture winning within one study can trail another study on one subset. [Paper](https://www.mdpi.com/2076-3417/15/17/9813) |

Two controlled comparisons help explain those differences.

- Ruvaifa et al. compared multiple neural architectures under a common framework. A standard LSTM performed best overall after operating-condition normalization, sensor screening, and balancing the number of training windows per engine. This makes LSTM a priority baseline for this particular dataset. [Study](https://doi.org/10.1016/j.array.2026.100919)
- A November 2026 preprint compared several ways to handle the six regimes in FD002 and FD004. Results depended on which causal history features the raw comparator received. Normalization sometimes lowered RMSE while worsening the asymmetric score. The authors describe the official-test analysis as retrospective. This supports testing raw and condition-adjusted histories under a matched protocol. [Preprint](https://arxiv.org/abs/2611.28759)

Check whether a result is on the official last observed cycle of each engine or on many overlapping windows, and whether labels were capped for training, evaluation, or both. Also check that engines were split before generating windows, and that feature selection and scaling were learned from training engines. Tiny differences have limited meaning without paired uncertainty. Cross-paper scores are useful as context because protocols differ across papers. The primary goal here is to improve the uncapped endpoint result under one reproducible protocol.

## What the dataset can predict

The target is the number of cycles until the simulated engine reaches the end-of-life criterion. At cycle t, an engine's current and earlier sensor measurements and settings can be used to estimate RUL and update it as new cycles arrive. Training trajectories run to failure. Each NASA test trajectory has one supplied endpoint label. The training runs can also be artificially truncated to measure error across the lifecycle. [NASA dataset](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data) · [NASA damage model](https://ntrs.nasa.gov/api/citations/20090029214/downloads/20090029214.pdf?attachment=true)

For long horizons, an estimate can be dominated by the typical engine lifetime before there is strong sensor evidence of wear. Report uncertainty and score 0–30, 31–60, 61–100, 101–125, and above 125 cycles separately in the full evaluation. The official endpoint labels reach 195 cycles in FD004. A prediction capped at 125 is structurally limited on such cases. For maintenance demonstrations, measure 30- and 60-cycle warning recall, false alerts, and warning lead time over simulated trajectories. The four subsets do not supply observed maintenance decisions or fleet failure histories. NASA's N-CMAPSS offers a separate simulation benchmark driven by recorded flight conditions for later transfer testing. Fleet deployment accuracy requires validation on actual fleet data. [N-CMAPSS dataset paper](https://www.mdpi.com/2306-5729/6/1/5)

## Full benchmark design

1. Split by engine within each subset before training or creating any windows. Fit regime assignment, normalization, sensor screening, model tuning, and blend weights using training engines only. Use the same inner folds and validation endpoints for each candidate. Treat the official NASA files as the locked final benchmark.
2. Use gradient-boosted trees on causal features such as current readings, trailing means, variability, and changes from early-life readings. Fit a compact LSTM and temporal convolution model on ordered trailing sequences. Compare the same input-age feature with and without sensor features and compare window lengths within training folds. On FD002 and FD004, test raw settings with same-regime histories and training-fitted six-regime scaling as matched alternatives.
3. Train the primary point model for uncapped RUL. An optional capped training variant is a sensitivity comparison and is scored against the same raw targets. Include a constant and the age-only prior, then evaluate each single model and a simple validation-weighted blend. Retain an ensemble only if it consistently improves the best individual model on held-out engines without degrading late-error behavior close to failure.
4. Score one prediction at the last observed cycle of each NASA test engine. Report RMSE, MAE, and the PHM08 score. The latter penalizes predictions that overestimate RUL more sharply. Report results per subset and use paired engine bootstrap intervals when comparing models. State any near-ties as such. [NASA scoring definition](https://ntrs.nasa.gov/api/citations/20205001125/downloads/Run_to_Failure_Simulation_Under_Real_Flight_Conditions_Dataset.pdf)
5. Calibrate prediction intervals on separate engines using endpoints or a calibration design aligned to the target evaluation. Report both coverage and interval width overall and near failure. An interval that covers on average may still fail on a new operating or fault regime. [Risk-aware CQR study](https://papers.phmsociety.org/index.php/ijphm/article/view/4724) · [C-MAPSS coverage under shift](https://journal.hmjournals.com/index.php/JAIMLNN/article/download/6673/5191?inline=1)
