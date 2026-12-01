# Dataset Merger: Combining Intrusion-Detection Files for NN-LBFGS
A small Google Colab script that uploads several data files (for example, the daily CSV files of the CICIDS2017 dataset), merges them into one table, and saves the result as a single CSV. The merged file is the input for the NN-LBFGS classifier.

## Publication
This tool is part of the experimental pipeline of the NN-LBFGS paper:

> George Thamer Francis, Abdulrahman Gashut, Mohanad Alayedi, and Malek Malkawi, "[Paper title]," *[Venue]*, 2026. [IEEE Xplore](https://ieeexplore.ieee.org/abstract/document/11456054)

## Please Cite Us
If you reuse this code or any part of this pipeline in your research, teaching, or applications, **please cite both the paper and this repository**. See the [Citation](#citation) section for ready-to-use BibTeX.

## What the Script Does

| Step | Description |
|---|---|
| 1 | Imports the required libraries |
| 2 | Opens the Colab upload dialog so that you can select your data files |
| 3 | Reads each file according to its extension |
| 4 | Adds a `source_file` column holding the name of the file each row came from |
| 5 | Stacks all files into one table with `pd.concat` and a fresh index |
| 6 | Saves the result as `CICIDS2017_ALL_Combined_With_Normal_Data.csv` |

### Supported file types
| Extension | Reader |
|---|---|
| `.csv` | `pd.read_csv` |
| `.xlsx`, `.xls` | `pd.read_excel` |
| `.json` | `pd.read_json` |
| Anything else | Skipped, with a message |

A file that fails to load is reported and skipped, and the remaining files are still merged. If no file loads, nothing is saved.

## Requirements
- A Google account and [Google Colab](https://colab.research.google.com/). The script uses `google.colab.files`, so it **only runs in Colab**.
- Python libraries: `pandas` and `numpy` (preinstalled in Colab). `openpyxl` and `xlrd` are needed only for Excel files.
- `os`, `matplotlib` and `seaborn` are imported but not used by the merger.
- Despite the comment at the top of the script, it does **not** install PyCaret. Add `!pip install pycaret` in a separate cell if your later steps need it.

## Usage
1. Open a new Colab notebook.
2. Paste the merger script into the first cell and run it.
3. Click **Choose files** when prompted and select all files to merge (for example, all CICIDS2017 daily CSVs).
4. Wait for the per-file messages (`Added <file>, shape: (rows, columns)`) and the combined shape.
5. Download `CICIDS2017_ALL_Combined_With_Normal_Data.csv` from the Colab file panel on the left.
6. Upload that CSV to the NN-LBFGS Streamlit app.

## Output
| Item | Description |
|---|---|
| File name | `CICIDS2017_ALL_Combined_With_Normal_Data.csv` (change it in the script for other data) |
| Rows | The sum of the rows of all loaded files |
| Columns | The union of all input columns, plus `source_file` as the last column |
| Index | Not saved (`index=False`) |

## Connection to the NN-LBFGS Classifier
The classifier selects columns by **position**, so the merged file's layout matters:

- The label column must come right before `source_file`. The merger appends `source_file` as the last column, which is why the classifier drops it.
- The merger does **not** change labels. The classifier needs a binary label (`0` = benign, `1` = attack). If your files contain text labels such as `BENIGN` or `DDoS`, convert them to 0/1 before running the classifier.
- Check that the column positions in the classifier script match your merged file.

## Using the Merger Safely on Other Applications

### Column consistency
| Risk | What to do |
|---|---|
| Files with different column names (including stray spaces or different capitalisation) are not aligned. Pandas creates extra columns filled with `NaN` | Print `df.columns` for each file and compare them before merging. Strip whitespace with `df.columns = df.columns.str.strip()` |
| Files with different column orders or missing columns | Check the combined shape. The number of columns should equal the number in a single file, plus one |
| The `source_file` column already exists in an input file | It will be overwritten. Rename the existing column first |

### Data quality
| Risk | What to do |
|---|---|
| `NaN` and `±inf` values (common in flow-based data) | Clean them before scaling or training |
| Duplicate rows across files | Check with `combined_dataset.duplicated().sum()` and decide whether to remove them |
| Wrong rows or a lost header when merging unrelated files | Check each file's printed shape against what you expect |
| Encoding errors on CSVs | Try `pd.read_csv(filename, encoding="latin-1")` |

### Labels and leakage

- Check the label values with `combined_dataset["Label"].value_counts()` (use your own label column name).
- `source_file` identifies the capture day or attack type in datasets such as CICIDS2017. **Never use it as a training feature**, because it can leak the label. The classifier drops it for this reason.
- For time-based or flow-based data, a random split can put near-duplicate flows in both train and test. Consider a time-based or group-based split.

### Size and privacy
- Colab uploads are kept in memory and in the session's temporary storage. Large files such as the full CICIDS2017 (several GB) may exhaust Colab's RAM. Upload fewer files or read them in chunks.
- Uploaded files disappear when the Colab session ends. Download the merged CSV before closing it.
- Intrusion datasets can contain IP addresses or other sensitive fields. Follow the dataset's license and your institution's data policy, and don't upload data you aren't permitted to share.

## Reproducibility Checklist

- [ ] Dataset name, version and download source recorded
- [ ] List of merged files recorded (kept in the `source_file` column)
- [ ] Column names checked for consistency across files
- [ ] Combined row count equals the sum of the input row counts
- [ ] `NaN`/`inf` and duplicates handled
- [ ] Label column verified and converted to binary for NN-LBFGS
- [ ] Paper **and** repository cited

## Citation

If you use this work, please cite **both** the paper and this repository.

### Paper

```bibtex
@article{francis2026nnlbfgs,
  author  = {Francis, George Thamer and Gashut, Abdulrahman and Alayedi, Mohanad and Malkawi, Malek},
  title   = {[Paper title]},
  journal = {[Venue]},
  year    = {2026},
  url     = {https://ieeexplore.ieee.org/abstract/document/11456054}
}
```

### Repository

```bibtex
@misc{francis2026nnlbfgs_merger,
  author       = {Francis, George Thamer and Gashut, Abdulrahman and Alayedi, Mohanad and Malkawi, Malek},
  title        = {Dataset Merger for NN-LBFGS: Source Code},
  year         = {2026},
  howpublished = {\url{[Repository URL]}},
  note         = {Accompanying code for the NN-LBFGS paper}
}
```

## License

This project is licensed under the [LICENSE NAME] License. See the [LICENSE](LICENSE) file for details. The datasets you merge have their own licenses, which this license does not cover.
