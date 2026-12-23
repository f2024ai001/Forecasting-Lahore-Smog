# Smog in Lahore: 24-hour PM2.5 forecast and hazard alert

AI335 Deep Learning Theory, Complex Computing Problem (BSAI Fall 2024, NASTP Institute of Information Technology)

## Overview

The model reads the past 72 hours of PM2.5, weather and time data, predicts PM2.5 for each of the next 24 hours, and raises an alert for hours expected to be hazardous (225.5 µg/m³ or more, US EPA level).

Four networks are compared: ANN, 1D-CNN, LSTM and GRU. The **GRU** was chosen.

## Requirements

- Python 3.10 (version used for the reported results)
- TensorFlow 2.21 and Keras 3.12
- NumPy, pandas, Matplotlib
- Jupyter
- Internet connection for the first run

```bash
pip install tensorflow pandas numpy matplotlib jupyter
```

No GPU is needed.

## How to run

1. Open `F2024AI038_DL_Code.ipynb` in Jupyter.
2. Choose **Run All**.

The notebook downloads the data if the `data` folder does not have it, then trains every model. It makes 21 training runs, so expect it to take several minutes.

## Data

| Data | Source | Location |
|---|---|---|
| Hourly PM2.5 | OpenAQ, US diplomatic posts | Lahore (8664), Islamabad (8634) |
| Hourly weather | Open-Meteo archive | Same cities |

| Split | Period | Use |
|---|---|---|
| Train | May 2019 to Jun 2023 | Learn the weights |
| Validation | Jul 2023 to Jun 2024 | Choose the model and alert cut-off |
| Test | Jul 2024 to Mar 2025 | Final evaluation |

## Pipeline

1. **Data:** download PM2.5 and weather.
2. **Preprocessing:** remove invalid readings, fill gaps of up to 3 hours, build features.
3. **Windows:** 72 input hours (13 features each) and 24 output hours, scaled using training data only.
4. **Scoring:** choose the alert cut-off with the best precision among those with at least 80% recall on validation.
5. **Models:** ANN, CNN, LSTM, GRU in Keras Sequential.
6. **Experiment 1:** four models, three seeds each.
7. **Model selection:** fewest parameters among models within one standard deviation of the lowest validation MAE.
8. **Experiment 2:** no weather, 24 hours of history, 3x weight on hazardous hours.
9. **Test:** evaluate against two simple baselines.
10. **Closer look:** November 2024, errors by pollution level and by month.
11. **Significance:** resample whole weeks 1,000 times.
12. **Experiment 3:** test on Islamabad without retraining.
13. **Size and speed:** save the models and time one forecast.

## Training settings

| Setting | Value |
|---|---|
| Optimizer | Adam, learning rate 0.001 |
| Loss | Mean absolute error |
| Batch size | 128 |
| Dropout | 0.3 |
| Epochs | Up to 40, early stopping with patience 5 |
| Seeds | 1, 2, 3 |

## Results (test period, mean of three seeds)

| Model | Parameters | MAE (µg/m³) | Recall | Precision |
|---|---|---|---|---|
| Same hour yesterday | 0 | 64.8 | 0.71 | 0.71 |
| ANN | 129,752 | 55.1 | 0.77 | 0.70 |
| 1D-CNN | 87,768 | 62.9 | 0.78 | 0.64 |
| LSTM | 21,528 | 53.7 | 0.78 | 0.70 |
| **GRU** | **16,728** | **52.7** | **0.82** | **0.70** |

The GRU and LSTM are too close to call one more accurate. The GRU was chosen because it is smaller.

## Outputs

| Folder | Contents |
|---|---|
| `data/` | Downloaded PM2.5 and weather files |
| `results/` | `results.json` and `table.csv` |
| `figures/` | Plots |
| `models/` | Saved Keras models, including `final_GRU.keras` |

## Limitations

- Predictions are far too low when PM2.5 is above 400 µg/m³.
- The model does not transfer to Islamabad without retraining.
- Lahore data comes from a single monitor and ends in March 2025.
- Only past weather is used, not weather forecasts.
- This is a course project, not an official warning system.

## Team

- Syeda Areesha Abbas (group leader)
- Aaiza Mir
- Baneen Abbas
- Javeria Muzammil

Resource person: Lec. M. Haseeb

## Credits

- PM2.5 data: [OpenAQ](https://openaq.org)
- Weather data: [Open-Meteo](https://open-meteo.com)
- With the resource person's permission, an AI assistant (Claude, by Anthropic) was used for the code, running the experiments and drafting the report.
