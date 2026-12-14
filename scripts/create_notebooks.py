import os
import json

# Project root = folder that contains scripts/ (no machine-specific paths)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def create_notebook(filename, cells):
    nb = {
        "cells": cells,
        "metadata": {
            "language_info": {
                "name": "python",
                "version": "3.10"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 2
    }
    nb_path = os.path.join(ROOT, "notebooks", filename)
    with open(nb_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2)
    print(f"Created notebook: {nb_path}")

def make_code_cell(source):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source.splitlines(True)
    }

def make_md_cell(source):
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": source.splitlines(True)
    }

def generate_all_notebooks():
    # 01_raw_data_audit.ipynb
    cells_1 = [
        make_md_cell("# Notebook 01: Raw Dataset Audit\n**Project**: ML-Based Anomaly Detection for AWS Data\n**Data**: Open-Meteo modelled hourly weather for the Mahabaleshwar coordinates, with sensor faults injected by code (not the HACPL station's own record; see README.md)"),
        make_code_cell("import os\nimport pandas as pd\nimport numpy as np\n\nraw_path = '../data/original/hacpl_mahabaleshwar_aws_raw.csv'\ndf_raw = pd.read_csv(raw_path)\nprint('Shape:', df_raw.shape)\ndf_raw.head()"),
        make_code_cell("print('Missing Values:\\n', df_raw.isnull().sum())\nprint('\\nDuplicates:', df_raw.duplicated().sum())"),
        make_code_cell("df_raw.describe().T")
    ]
    create_notebook("01_raw_data_audit.ipynb", cells_1)

    # 02_data_cleaning_and_feature_engineering.ipynb
    cells_2 = [
        make_md_cell("# Notebook 02: Data Cleaning & Feature Engineering\n**Project**: ML-Based Anomaly Detection for AWS Data"),
        make_code_cell("import sys\nsys.path.append('../scripts')\nimport preprocess_aws_data\n\npreprocess_aws_data.preprocess_aws_data()"),
        make_code_cell("import pandas as pd\ndf_clean = pd.read_csv('../data/cleaned/final_cleaned_dataset.csv')\nprint('Cleaned Shape:', df_clean.shape)\ndf_clean.head()")
    ]
    create_notebook("02_data_cleaning_and_feature_engineering.ipynb", cells_2)

    # 03_exploratory_data_analysis.ipynb
    cells_3 = [
        make_md_cell("# Notebook 03: Exploratory Data Analysis & Visualization\n**Project**: ML-Based Anomaly Detection for AWS Data"),
        make_code_cell("import sys\nsys.path.append('../scripts')\nimport eda_and_visualization\n\neda_and_visualization.generate_visualizations()"),
        make_code_cell("from IPython.display import Image\nImage(filename='../outputs/figures/presentation/12_correlation_matrix.png')")
    ]
    create_notebook("03_exploratory_data_analysis.ipynb", cells_3)

    # 04_modeling_results.ipynb - reads saved results, does not retrain
    cells_4 = [
        make_md_cell("# Notebook 04: Anomaly Detection & Fault Diagnosis Results\n"
                     "Reads the saved results of `scripts/run_modeling.py` (run that first if `outputs/tables/model_*.csv` are missing).\n\n"
                     "Train 2012-06..2017-12 (clean) | thresholds chosen on 2018 | results on 2019-01..2020-06 (test), all with injected, labelled faults."),
        make_code_cell("import pandas as pd\nfrom IPython.display import Image, display\n"
                       "det = pd.read_csv('../outputs/tables/model_detection_metrics.csv')\n"
                       "det[det.split == 'test'].drop(columns='split').round(3)"),
        make_md_cell("## Test F1 of every detector"),
        make_code_cell("det[det.split == 'test'].pivot(index='model', columns='sensor', values='f1').round(3)"),
        make_md_cell("## Final detector per sensor (chosen on 5 pooled fault draws of 2018)"),
        make_code_cell("display(pd.read_csv('../outputs/tables/model_final_detector_choice.csv'))\n"
                       "pd.read_csv('../outputs/tables/model_hybrid_selection_val.csv', index_col=0)"),
        make_md_cell("## Deep-learning models and neighbour-station check"),
        make_code_cell("display(pd.read_csv('../outputs/tables/model_deep_training.csv'))\n"
                       "pd.read_csv('../outputs/tables/model_spatial_check.csv')"),
        make_md_cell("## Which fault types are caught (test, share of faulty hours)"),
        make_code_cell("typ = pd.read_csv('../outputs/tables/model_recall_by_fault_type.csv')\n"
                       "typ.pivot_table(index=['sensor', 'model'], columns='fault_type', values='row_recall').round(2)"),
        make_code_cell("display(Image(filename='../outputs/figures/models/m02_recall_by_fault_type.png'))\n"
                       "display(Image(filename='../outputs/figures/models/m03_detection_timeline_example.png'))"),
        make_md_cell("## Probable fault diagnosis"),
        make_code_cell("pd.read_csv('../outputs/tables/model_diagnosis_metrics.csv').set_index('sensor').T"),
        make_code_cell("display(Image(filename='../outputs/figures/models/m04_diagnosis_confusion.png'))"),
        make_md_cell("## Sensor Health Index (daily 0-100) vs true health, test days"),
        make_code_cell("pd.read_csv('../outputs/tables/model_health_index_eval.csv').set_index('sensor').T"),
        make_code_cell("display(Image(filename='../outputs/figures/models/m05_sensor_health_index.png'))"),
        make_md_cell("## Robustness: two new fault seeds"),
        make_code_cell("rob = pd.read_csv('../outputs/tables/model_robustness_fault_seeds.csv')\n"
                       "rob[rob.model == 'hybrid'].pivot(index='seed', columns='sensor', values='f1')"),
        make_md_cell("Live version: `streamlit run scripts/app.py`. Offline summary: `outputs/dashboard/aws_dashboard.html`."),
        make_md_cell("## Example: flagged test hours with predicted fault type and confidence"),
        make_code_cell("pred = pd.read_csv('../data/benchmark/diagnosis_predictions_test.csv')\n"
                       "pred[pred.true_label != 'normal'].groupby('predicted_fault').head(2)"),
    ]
    create_notebook("04_modeling_results.ipynb", cells_4)

if __name__ == "__main__":
    generate_all_notebooks()
