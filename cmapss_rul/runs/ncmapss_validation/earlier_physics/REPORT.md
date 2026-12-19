# Earlier gas-path warning and DS03 transfer

The revised trigger improved flight-weighted RMSE and reduced large late estimates on both evaluated cohorts. Engine 11's 30-flight warning moved five flights earlier. The DS03 transfer used a lower-fidelity telemetry copy, so its numerical results describe that representation.

## Change and selection

The previous physics model measured recent log-damage growth over 14 flights and ramped in slowly as estimated damage rose. Engine 11's original exponential forecast remained above the exposure forecast well into the 21–30 flight window, so the existing downward adjustment rarely engaged there.

The revised forecast estimates a short log-damage rate from the last six flights and the preceding six. The rate puts 75% weight on the recent window, with bounded exponential extrapolation to the existing failure proxy. Its downward adjustment requires a measurable cumulative damage increase and a positive log-growth rate. The selected gate begins at normalized damage 0.06 and ramps to full weight over 0.10. All estimates at any flight use only data observed by that flight.

Candidate selection used leave-one-engine-out predictions from six DS02 development engines. Eligible candidates had to avoid increases in overall RMSE, near-failure MAE, and severe late counts, while limiting increases in early errors and warnings. The selected rule lowered development RMSE from 7.55 to 7.46 flights and 21–30 flight MAE from 6.38 to 5.36. Development severe early counts stayed at 17, and earlier-than-threshold warning counts rose from 26 to 28. No DS03 engine was used to fit or tune the model.

## Held-out scoring

| Cohort | Independent engines | Flights | Overall RMSE old → new | MAE at RUL ≤30 old → new | >10 late at RUL ≤30 old → new | >10 late at RUL 21–30 old → new |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| NASA DS02 holdout | 3 | 202 | 7.22 → 6.57 | 4.19 → 2.59 | 10/93 → 2/93 | 10/30 → 2/30 |
| Decimated DS03 transfer | 15 | 1,101 | 9.78 → 9.63 | 5.22 → 4.52 | 14/465 → 8/465 | 10/150 → 8/150 |

Late estimates give the engine more flights than it has remaining. Severe early estimates are more than ten flights pessimistic in the true RUL ≤30 band. Alert counts below refer to a 30-flight point estimate threshold. Flights within each engine are correlated.

- **Engine 11.** The first prediction at or below 30 flights occurred at true RUL 25, up from 20. The two remaining severe late estimates occurred with 30 and 29 flights left. Its overall RMSE fell from 11.45 to 10.20. All three DS02 engines improved.
- **DS03.** Ten engines improved, three worsened, and two were unchanged. The largest per-engine RMSE increase was 0.12 flights. The paired 95% engine-bootstrap interval for aggregate RMSE change was −0.35 to −0.04 flights. Missed 30-flight warnings fell from 45 to 25, while earlier-than-threshold warnings rose from 74 to 76. Severe early estimates stayed at 70. The remaining severe late forecasts were concentrated on one engine.

DS02 has been used for several earlier retrospective comparisons. DS03 contains entirely unseen engines for this experiment. It was tested using a revision-pinned derivative that retains every 100th telemetry sample per engine at half precision. Recorded flight duration was approximated by retained sample count multiplied by 100. Each DS03 flight and RUL label was checked for continuity and alignment. The official full-rate DS03 file was not used. These simulated cohorts establish a scoped benchmark result.

## Reproduction

Run these commands from AIML with a fresh output directory. The second command uses the pinned compact DS03 source recorded in the provenance file.

```powershell
python -m cmapss_rul.ncmapss_earlier --output cmapss_rul/runs/ncmapss_validation/earlier_physics_replay
python -m cmapss_rul.ncmapss_earlier --output cmapss_rul/runs/ncmapss_validation/earlier_physics_replay --external
```

[Original N-CMAPSS dataset paper](https://www.mdpi.com/2306-5729/6/1/5) · [Revision-pinned decimation and layout](https://github.com/alovberg/tiny-N-CMAPSS/tree/b915997ff8d571f4e9d091954d6556835f212ded)
