# Project structure

| Path | Role |
| --- | --- |
| prepare_cmapss.py | Converts NASA text files to the validated CSV schema. |
| cmapss_rul/final.py | Main prediction entry point. Selects and verifies one fitted model per subset and writes the resulting CSV. |
| cmapss_rul/data.py and models.py | Validate sensor histories and implement preprocessing and model candidates. |
| cmapss_rul/training.py and evaluation.py | Train candidates and evaluate saved runs using engine-level splits and official test labels. |
| cmapss_rul/improvement*.py | Compare multiscale trend models and gated specialists. |
| cmapss_rul/ncmapss*.py | N-CMAPSS preparation, forecasting and benchmark experiments. |
| cmapss_rul/fetch*.py and resume_ds02.py | Retrieve and verify external N-CMAPSS inputs. |
| cmapss_rul/runs | Saved model bundles, routing, benchmark evidence and local run outputs. |
| CMAPSS_model_research/pilot.py | Earlier model research entry point. |
| cmapss_rul/test_pipeline.py | Automated pipeline checks. |
| examples/sensor_histories.csv | Small mixed-subset inference input. |
| requirements.txt | Exact versions of Python packages other than CPU PyTorch. |

Start with the prediction command in the root README. Local training reads CMAPSS_clean and writes a separate run directory. The final predictor reads the committed routing manifest and selected per-subset bundles and writes a predictions CSV to the requested path.
