# IBM Workforce Attrition Analysis

Academic team project using K-Means workforce segmentation and an interactive Dash dashboard for group-level retention planning.

**Skills:** Python · Dash · Plotly · scikit-learn · K-Means · PCA

## Results
The report describes 1,470 employee records and two career-stage clusters. Observed attrition was 18.9% in the earlier-career segment and 9.5% in the established-senior segment. The selected silhouette score was 0.284, indicating overlap. These are descriptive associations, not individual risk predictions or causal findings. Not for hiring, promotion or discipline.

## Run
Install `pip install -r requirements.txt`, place an authorized copy of `IBM_Dataset.csv` next to `app.py`, and run `python app.py`. The dataset is not included pending redistribution permission. The supplied dataset lacks overtime.

[Reported Plotly Cloud deployment](https://commendably-sapphire-tortoise-d0b99c1d.plotly.app/) (availability not verified).

## Contribution
Academic team challenge; all members contributed. See the [report](report.pdf) and [development prompt](development-prompt.md).
