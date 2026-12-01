# NN-LBFGS: Neural Network Trained by L-BFGS

NN-LBFGS is a feed-forward neural network (scikit-learn `MLPClassifier`) trained with the L-BFGS optimizer. It classifies network traffic as **Normal/BENIGN (0)** or **Attack (1)**. This repository contains a Streamlit app that loads a dataset, preprocesses it, trains the model, and reports evaluation metrics and plots. It is built as a Streamlit Application.

## Publication
NN-LBFGS is published in:
> George Thamer Francis, Abdulrahman Gashut, Mohanad Alayedi, and Malek Malkawi, "[Paper title]," *[Venue]*, 2026. [IEEE Xplore](https://ieeexplore.ieee.org/abstract/document/11456054)

## Please Cite If you reuse this code, the NN-LBFGS configuration, any part of this pipeline in your research, teaching, or applications, **please cite both the paper and this repository**.

## NN-LBFGS Parameters (Table 11 of the paper)

| Parameter | Value | scikit-learn argument | Notes |
|---|---|---|---|
| Hidden layer sizes | 100 | `hidden_layer_sizes=(100,)` | One hidden layer with 100 neurons |
| Activation function | ReLU | `activation='relu'` | |
| Solver | L-BFGS | `solver='lbfgs'` | Quasi-Newton full-batch optimizer |
| Epochs | 500 | `max_iter=500` | With `lbfgs` this is the maximum number of optimizer iterations, not passes over mini-batches |
| Momentum | 0.20 | `momentum=0.2` | **Not used by `lbfgs`** (see below) |
| Early stopping | Enabled | `early_stopping=True` | **Not used by `lbfgs`** (see below) |

Other settings: `random_state=42`, and scikit-learn defaults for everything else (for example `alpha=0.0001` and `tol=1e-4`).

## Installation and Usage
### Installation
```bash
pip install streamlit pandas numpy matplotlib seaborn scikit-learn
```
### Run the app
```bash
streamlit run NN-LBFGS.py
```

### Usage
1. Open the local URL that Streamlit prints in the terminal.
2. Upload your CSV file.
3. Select the preprocessing option that matches your data.
4. Adjust the sidebar hyperparameters if needed (defaults for L-BFGS are in the table above).
5. Click **Train MLPClassifier**.
6. Review the metrics, confusion matrices, classification report, and ROC and precision-recall curves.

## Dataset Requirements
The app expects a single CSV file with the following properties:
- **One row per sample** (for example, one network flow).
- **A binary label column**: `0` = Normal/BENIGN, `1` = Attack.
- **Numeric features only**, after the columns listed below are dropped.
- **No `NaN` or `±inf` values** in the features.

The label column and the columns to drop are currently selected by hard-coded positions inside the script. Edit them for your own data:
```python
y = data.iloc[:, LABEL_IDX].copy()
y = y.map(lambda x: 1 if x == 1 else 0)               # only valid if the label is already 0/1
data.drop(data.columns[[LABEL_IDX, DROP_IDX]], axis=1, inplace=True)
X = data.copy()
```
- `LABEL_IDX` is the 0-indexed position of the label column.
- `DROP_IDX` lists identifier, leakage, or non-numeric columns (IDs, IPs, timestamps, `source_file`, and so on).
- Dropping by column name is safer than by position, for example `data.drop(columns=["Label", "source_file"])`.

## Using NN-LBFGS Safely on Other Applications

### Data and labels

| Risk | What to do |
|---|---|
| Label mapping `x == 1 -> 1, else 0` silently collapses multi-class or string labels | Check `data.iloc[:, LABEL_IDX].value_counts()` first. Build the binary label explicitly, e.g. `y = (label != "BENIGN").astype(int)` |
| Hard-coded column indices | Update them for your schema, or drop columns by name |
| `NaN` and `±inf` values (common in flow-based data) crash `StandardScaler` | Remove or impute them before scaling |
| Non-numeric columns | Encode or drop categorical, IP, timestamp and ID columns |
| Identifiers or label-leaking columns (flow IDs, source file names) | Remove them. They can inflate results |

### Splitting and scaling

| Risk | What to do |
|---|---|
| Scaler fit on the full dataset leaks feature statistics (small effect, but reviewers may flag it) | Fit the scaler on the training split only, then transform validation and test |
| Class imbalance gives unrepresentative splits | Use `stratify=y` in both splits |
| Near-duplicate flows in both train and test | For temporal or flow-based data, use a time-based or group-based split |

## Reproducibility Checklist

- [ ] Dataset and version recorded
- [ ] Label column verified as binary
- [ ] `NaN`/`inf` handled
- [ ] Scaler fit on training data only
- [ ] Stratified splits and seed recorded
- [ ] Effective hyperparameters reported (ignored ones noted)
- [ ] Paper **and** repository cited

## Citation
If you use this work, please cite **both** the paper and this repository.

### Paper

```bibtex
@ARTICLE{11456054,
  author={Francis, George Thamer and Gashut, Abdulrahman and Alayedi, Mohanad and Malkawi, Malek},
  journal={IEEE Open Journal of the Communications Society}, 
  title={Scalable and Generalizable Cross-Domain Invariant Network Analysis and Intrusion Detection System Using Deep Learning}, 
  year={2026},
  volume={7},
  number={},
  pages={3913-3938},
  keywords={Feature extraction;Accuracy;Intrusion detection;Training;Real-time systems;Convolutional neural networks;Computational modeling;Anomaly detection;Telemetry;Network analyzers;Cross-domain network analysis;intrusion detection system;deep learning;generalizability;scalability;invariant feature analysis},
  doi={10.1109/OJCOMS.2026.3677692}}
```

### Repository
```bibtex
@misc{francis2026nnlbfgs_code,
  author       = {Francis, George Thamer and Gashut, Abdulrahman and Alayedi, Mohanad and Malkawi, Malek},
  title        = {NN-LBFGS: Source Code},
  year         = {2026},
  howpublished = {\url{[https://github.com/George010101/NN-LBFGS/tree/main]}},
  note         = {Accompanying code for the NN-LBFGS paper}
}
```
This project is licensed under the Apache 2.0 License. See the [LICENSE](LICENSE) file for details.
