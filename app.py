"""IBM workforce segmentation. Run with python app.py."""
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

NOMINAL = {
    "Department": ["Human Resources", "Research & Development", "Sales"],
    "Gender": ["Female", "Male"],
    "OverTime": ["No", "Yes"],
}
ORDINAL = {
    "Education": ["Below College", "College", "Bachelor", "Master", "Doctor"],
    "JobLevel": ["Entry", "Junior", "Mid", "Senior", "Executive"],
    "JobSatisfaction": ["Low", "Medium", "High", "Very High"],
    "WorkLifeBalance": ["Bad", "Good", "Better", "Best"],
}
BOUNDS = {
    "Age": (18, 60), "MonthlyIncome": (1009, 19999), "TotalWorkingYears": (0, 40),
    "YearsAtCompany": (0, 40), "YearsInCurrentRole": (0, 18), "YearsWithCurrManager": (0, 17),
}
BOUNDS.update({f: (1, len(labels)) for f, labels in ORDINAL.items()})
LABELS = dict(zip(
    ["Age", "Department", "Education", "Gender", "JobLevel", "JobSatisfaction",
     "MonthlyIncome", "OverTime", "TotalWorkingYears", "WorkLifeBalance",
     "YearsAtCompany", "YearsInCurrentRole", "YearsWithCurrManager"],
    ["Age", "Department", "Education", "Gender", "Job level", "Job satisfaction",
     "Monthly income", "Overtime", "Total working years", "Work-life balance",
     "Years at IBM", "Years in current role", "Years with current manager"],
))
PATH = Path(__file__).with_name("IBM_Dataset.csv")


def scaled_indicators(values):
    return values / np.sqrt(2)


def fit_analysis(path=PATH):
    data = pd.read_csv(path)
    required = (set(LABELS) - {"OverTime"}) | {"Attrition"}
    if missing := required - set(data):
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if not data.Attrition.isin(["Yes", "No"]).all():
        raise ValueError("Attrition must be Yes or No for every row.")
    fields = [field for field in LABELS if field in data]
    numbers = [field for field in fields if field in BOUNDS]
    categories = [field for field in fields if field in NOMINAL]
    for field in fields:
        valid = data[field].dropna()
        if valid.empty:
            raise ValueError(f"{field} has no observed values.")
        if field in NOMINAL:
            if not valid.isin(NOMINAL[field]).all():
                raise ValueError(f"{field} contains an unsupported category.")
        else:
            values = pd.to_numeric(valid)
            if not (values.between(*BOUNDS[field]) & (values % 1 == 0)).all():
                raise ValueError(f"{field} contains out-of-range or non-integer values.")
    audit = (int(data[fields].isna().sum().sum()), int(data.duplicated().sum()))
    preprocess = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numbers),
        ("nominal", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                  OneHotEncoder(categories=[NOMINAL[f] for f in categories],
                                                sparse_output=False, handle_unknown="error"),
                                  FunctionTransformer(scaled_indicators)), categories),
    ])
    matrix = preprocess.fit_transform(data[fields])
    with threadpool_limits(limits=1):
        models = {}
        scores = []
        for k in range(2, 11):
            model = KMeans(n_clusters=k, n_init=30, random_state=42).fit(matrix)
            models[k] = model
            scores.append((k, model.inertia_, silhouette_score(matrix, model.labels_)))
        metrics = pd.DataFrame(scores, columns=["k", "Inertia", "Silhouette"])
        choice = int(metrics.loc[metrics.Silhouette.idxmax(), "k"])
        model = models[choice]
        ari = [adjusted_rand_score(model.labels_,
                                   KMeans(n_clusters=choice, n_init=30, random_state=seed)
                                   .fit_predict(matrix)) for seed in range(43, 48)]
        pca = PCA(n_components=2).fit(matrix)
    data["Left"] = data.Attrition.eq("Yes")
    cluster_order = data.groupby(model.labels_).JobLevel.mean().sort_values().index
    names = (["Earlier-career employees", "Established senior employees"] if choice == 2
             else [f"Career profile {i + 1}" for i in range(choice)])
    segment_map = {raw: f"S{i + 1} · {names[i]}" for i, raw in enumerate(cluster_order)}
    data["Segment"] = [segment_map[i] for i in model.labels_]
    summary = data.groupby("Segment", sort=False).Left.agg(Employees="size", Departures="sum", Rate="mean").sort_index()
    defaults = {f: str(data[f].mode().iloc[0]) if f in NOMINAL else int(round(data[f].median()))
                for f in fields}
    groups = {f: slice(i, i+1) for i, f in enumerate(numbers)}
    offset = len(numbers)
    for field in categories:
        width = len(NOMINAL[field])
        groups[field] = slice(offset, offset + width)
        offset += width
    return (data, fields, preprocess, model, metrics, ari, pca, matrix,
            segment_map, summary, defaults, groups, audit)


def profile(data, fields):
    return {LABELS[f]: (
        " / ".join(f"{category} {data[f].eq(category).mean():.0%}" for category in NOMINAL[f])
        if f in NOMINAL else f"{data[f].mean():,.2f}"
    ) for f in fields}


def comparisons(data, fields):
    results = {}
    for field in fields:
        if field in NOMINAL or field in ORDINAL:
            grouped = data.groupby(field).Left.agg(["mean", "size"])
            results[field] = ", ".join(
                f"{ORDINAL[field][int(value)-1] if field in ORDINAL else value}: "
                f"{row['mean']:.1%} (n={int(row['size'])})" for value, row in grouped.iterrows())
        else:
            means = data.groupby("Attrition")[field].mean()
            results[field] = f"{means['Yes']:,.2f} for departures vs {means['No']:,.2f} for employees who remained"
    return results


def assignment(values, fitted):
    data, fields, prep, model, _, _, _, _, segment_map, summary, _, groups, _ = fitted
    for f in fields:
        value = values[f]
        if f in BOUNDS and (value is None or not BOUNDS[f][0] <= value <= BOUNDS[f][1] or value % 1):
            raise ValueError(f"Enter a valid whole number for {LABELS[f]}.")
        if f in NOMINAL and value not in NOMINAL[f]:
            raise ValueError(f"Select a valid value for {LABELS[f]}.")
    if (max(values["YearsInCurrentRole"], values["YearsWithCurrManager"]) > values["YearsAtCompany"]
            or values["YearsAtCompany"] > values["TotalWorkingYears"]):
        raise ValueError("Role and manager tenure cannot exceed IBM tenure, which cannot exceed total experience.")
    point = prep.transform(pd.DataFrame([values], columns=fields))[0]
    squared = (point - model.cluster_centers_) ** 2
    distances = np.sqrt(squared.sum(axis=1))
    order = np.argsort(distances, kind="stable")
    winner, runner = order[:2]
    gap = squared[runner] - squared[winner]
    contributions = {LABELS[f]: float(gap[indices].sum()) for f, indices in groups.items()}
    return segment_map[winner], {segment_map[i]: distances[i] for i in order}, contributions


def create_dash(fitted):
    from dash import Dash, Input, Output, State, dcc, html
    import plotly.express as px
    import plotly.graph_objects as go

    data, fields, prep, model, metrics, ari, pca, matrix, segment_map, summary, defaults, _, audit = fitted
    chart_colors = ["#1e5aa8", "#00887f", "#b44f22", "#764da2", "#b98209"]
    base = data.Left.mean()
    k = model.n_clusters
    contrasts = comparisons(data, fields)
    missing_overtime = "OverTime is absent from the supplied CSV. Overtime cannot be evaluated." if "OverTime" not in fields else ""
    limitation = "Attrition combines voluntary and involuntary departures. Segment rates describe this sample. Use for retention planning only. Do not use for hiring, promotion, or discipline."
    method = (f"{len(fields)} source features. Numeric and ordinal fields use median imputation and z-scores. "
              "Ordinal codes assume equal steps. Nominal fields use mode imputation and one-hot encoding, "
              "with indicators divided by √2. A full category mismatch between two records adds one unit "
              "of squared distance. Attrition is attached after fitting.")
    best = metrics.loc[metrics.k.eq(k)].iloc[0]
    selected = (f"k={k} maximizes silhouette ({best.Silhouette:.3f}). Silhouette measures cohesion and separation "
                "on a −1 to 1 scale. The reference sample shows overlap even at the best k. The elbow plot shows the "
                "incremental reduction in within-cluster squared distance. Inertia always falls as k increases. "
                f"Repeated fits at the chosen k have adjusted Rand index {min(ari):.3f}–{max(ari):.3f} "
                "against the reference fit. Stability across starts cannot establish separation or external validity.")
    app = Dash(__name__, title="IBM | Workforce Segments")
    app.index_string = """<!doctype html><html><head>{%metas%}<title>{%title%}</title>{%favicon%}{%css%}
    <style>
    *{box-sizing:border-box}body{margin:0;background:#eef3f9;color:#112743;font:16px system-ui,sans-serif}
    header{background:#102747;color:white;padding:36px max(5vw,22px)} h1{font-size:clamp(2rem,5vw,3.5rem);margin:8px 0} header p{max-width:64ch;color:#d3e0f2}
    main{max-width:1290px;margin:auto;padding:24px} h2{margin:3px 0 12px} p{line-height:1.55}
    .panel,.kpi{background:white;border:1px solid #dce5ef;padding:20px;border-radius:12px}
    .panel{margin:16px 0}.grid,.form{display:grid;grid-template-columns:repeat(auto-fit,minmax(205px,1fr));gap:14px;margin:16px 0}
    .kpi strong{display:block;font-size:2rem;color:#174d91}.note{color:#4b5d74}
    button{background:#1e5aa8;color:white;border:0;border-radius:7px;padding:11px 18px;font:inherit;cursor:pointer}
    label{display:block;font-size:.9rem;font-weight:650;margin-bottom:5px}
    input[type=number]{width:100%;padding:9px;border:1px solid #9eafc5;border-radius:5px}
    table{width:100%;border-collapse:collapse;font-size:.92rem}td,th{text-align:left;padding:9px;border-bottom:1px solid #e3eaf4}
    textarea{width:100%;padding:10px;font:inherit} .tab-content{padding-top:6px}
    </style></head><body>{%app_entry%}<footer>{%config%}{%scripts%}{%renderer%}</footer></body></html>"""

    def panel(*children):
        return html.Section(list(children), className="panel")

    def table(records, headers):
        return html.Div(html.Table([html.Thead(html.Tr([html.Th(h) for h in headers])),
                                    html.Tbody([html.Tr([html.Td(v) for v in row]) for row in records])]),
                        style={"overflowX": "auto"})

    def graph(fig):
        fig.update_layout(template="plotly_white", margin=dict(l=55, r=25, t=58, b=60),
                          font=dict(family="system-ui", color="#112743"))
        return dcc.Graph(figure=fig, config={"displaylogo": False})

    def options(values):
        return [{"label": label, "value": value} for value, label in values]

    attr = summary.reset_index()
    rates = px.bar(attr, x="Segment", y="Rate", color="Segment", custom_data=["Departures", "Employees"],
                   title="Observed attrition by segment", color_discrete_sequence=chart_colors)
    rates.update_traces(hovertemplate="%{x}<br>%{y:.1%}<br>%{customdata[0]} of %{customdata[1]}<extra></extra>")
    rates.update_layout(showlegend=False, yaxis_tickformat=".0%")
    rates.add_hline(y=base, line_dash="dot", annotation_text=f"Sample {base:.1%}")
    projected = pd.DataFrame(pca.transform(matrix), columns=["PC1", "PC2"])
    projected["Segment"] = data.Segment
    projected["PC1"] = projected.PC1.round()
    projected["PC2"] = projected.PC2.round()
    bins = projected.groupby(["Segment", "PC1", "PC2"]).size().reset_index(name="Records")
    projection = px.scatter(bins, x="PC1", y="PC2", size="Records", color="Segment",
                            color_discrete_sequence=chart_colors, title="Employee segments in PCA space")
    projection.update_layout(xaxis_title=f"PC1 ({pca.explained_variance_ratio_[0]:.1%})",
                             yaxis_title=f"PC2 ({pca.explained_variance_ratio_[1]:.1%})",
                             legend=dict(orientation="h", y=1.06, x=0))
    profiles = {name: profile(data[data.Segment.eq(name)], fields) for name in summary.index}
    rows = [(name, int(r.Employees), int(r.Departures), f"{r.Rate:.1%}") for name, r in summary.iterrows()]
    kp = [(f"{len(data):,}", "Employee records"), (f"{base:.1%}", "Observed sample attrition"),
          (str(k), "Employee segments"), (f"{100*(summary.Rate.max()-summary.Rate.min()):.1f} pp", "Highest-to-lowest rate gap")]
    overview = html.Div([
        html.Div([html.Div([html.Strong(value), label], className="kpi") for value, label in kp], className="grid"),
        panel(graph(rates), table(rows, ["Segment", "Employees", "Departures", "Observed attrition"])),
        panel(graph(projection), html.P("Each bubble aggregates employees in a rounded PCA bin. The model uses all transformed features.")),
    ])
    profile_view = panel(html.H2("Compare workforce profiles"),
                         dcc.Dropdown(id="feature", options=options((f, LABELS[f]) for f in fields),
                                      value="JobLevel", clearable=False),
                         html.Div(id="profile-chart"),
                         table([(label, *[profiles[n][label] for n in summary.index]) for label in LABELS.values()
                                if label in next(iter(profiles.values()))],
                               ["Feature (mean or category share)", *summary.index]))
    elbow = px.line(metrics, x="k", y="Inertia", markers=True, title="Elbow method")
    silhouette = px.line(metrics, x="k", y="Silhouette", markers=True, title="Mean silhouette score")
    for fig in (elbow, silhouette):
        fig.add_vline(x=k, line_dash="dot", line_color="#00887f")
        fig.update_xaxes(dtick=1)
    interpret = panel(
        html.H2("How the model forms segments"),
        html.P("K-Means++ initializes centroids. K-Means assigns each employee to the nearest centroid, "
               "recomputes each centroid as the mean of its members, and repeats until convergence. "
               "For each k the best inertia across 30 starts is retained."),
        html.P(method), html.P(f"Audit: {audit[0]} missing input cells, {audit[1]} exact duplicate rows. "
                                "Employee records are retained even if all recorded fields match."),
        html.P(missing_overtime), graph(elbow), graph(silhouette), html.P(selected),
        table([(int(r.k), f"{r.Inertia:,.2f}", f"{r.Silhouette:.4f}") for r in metrics.itertuples()],
              ["k", "Inertia", "Silhouette"]),
    )
    controls = []
    for field in fields:
        identifier = f"scenario-{field}"
        if field in NOMINAL:
            control = dcc.Dropdown(id=identifier, options=NOMINAL[field], value=defaults[field], clearable=False)
        elif field in ORDINAL:
            control = dcc.Dropdown(id=identifier, options=options(enumerate(ORDINAL[field], 1)),
                                   value=defaults[field], clearable=False)
        else:
            control = dcc.Input(id=identifier, type="number", value=defaults[field],
                                min=BOUNDS[field][0], max=BOUNDS[field][1], step=1)
        controls.append(html.Div([html.Label(LABELS[field], htmlFor=identifier), control]))
    scenario = panel(html.H2("Assign an employee scenario"),
                     html.P("Start with sample medians and most frequent categories. Use hypothetical values."),
                     html.P(missing_overtime), html.Div(controls, className="form"),
                     html.Button("Assign to segment", id="assign", n_clicks=0), html.Div(id="assignment"))
    knowledge = [
        ("attrition leave stayed departures highest lowest baseline sample", f"The sample recorded {data.Left.sum()} departures "
         f"out of {len(data)} employees ({base:.1%}). " + " ".join(f"{n} recorded {d} departures across {s} employees ({r})."
                                                                     for n, s, d, r in rows)),
        ("model k-means k elbow inertia silhouette reliability stability quality", selected),
        ("preprocessing imputation encoding scale features ordinal nominal data", method),
        ("simulator nearest centroid distance assignment scenario explainability contribution",
         "Every case is transformed with the fitted preprocessing. The nearest centroid wins. "
         "Positive contributions favor the winner over the runner-up and sum with negative contributions to the squared-distance gap."),
        ("overtime overtime missing workload extra hours", missing_overtime or contrasts.get("OverTime", "")),
        ("predict future voluntary involuntary causal individual probability hiring promotion discipline", limitation),
    ]
    for name, segment_profile in profiles.items():
        row = summary.loc[name]
        knowledge.append((f"{name} cluster segment profile {name.split()[0][-1]}",
                          f"{name} recorded {row.Departures} departures out of {row.Employees} "
                          f"({row.Rate:.1%}). " + "; ".join(f"{f}: {v}" for f, v in segment_profile.items())))
    for feature, values in contrasts.items():
        knowledge.append((f"{LABELS[feature]} {feature} attrition comparison", f"{LABELS[feature]}: {values}."))
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
    index = vectorizer.fit_transform([topic for topic, _ in knowledge])
    chat = panel(html.H2("Ask about the analysis"),
                 html.P("The assistant retrieves answers from the fitted model and aggregate data."),
                 html.P("Try “Which segment has the most attrition?”, “How were clusters selected?” or “Job satisfaction”."),
                 dcc.Textarea(id="question", maxLength=500, placeholder="Ask about the workforce segments"),
                 html.Button("Ask", id="ask", n_clicks=0), html.Div(id="reply", role="status"))
    app.layout = html.Div([
        html.Header([html.Div("IBM  /  HR ANALYTICS"), html.H1("Workforce Segments"),
                     html.P("Explore employee profiles, observed attrition and retention scenarios.")]),
        html.Main([dcc.Tabs([
            dcc.Tab(overview, label="Overview"), dcc.Tab(profile_view, label="Profiles"),
            dcc.Tab(interpret, label="Interpretability"), dcc.Tab(scenario, label="Explainability"),
            dcc.Tab(chat, label="AI assistant"),
        ]), html.P(limitation, className="note"), html.P(missing_overtime, className="note")]),
    ])

    @app.callback(Output("profile-chart", "children"), Input("feature", "value"))
    def show_feature(field):
        cols = data[["Segment", "Attrition", field]].copy()
        if field in NOMINAL or field in ORDINAL:
            if field in ORDINAL:
                cols[field] = cols[field].map(dict(enumerate(ORDINAL[field], 1)))
            counts = cols.groupby(["Segment", field]).size().reset_index(name="Count")
            counts["Share"] = counts.Count / counts.groupby("Segment").Count.transform("sum")
            fig = px.bar(counts, x="Segment", y="Share", color=field, title=f"{LABELS[field]} within segments")
            fig.update_yaxes(tickformat=".0%")
            cols["Left"] = cols.Attrition.eq("Yes")
            group_rates = cols.groupby(["Segment", field]).Left.agg(Rate="mean", N="size").reset_index()
            rates_by_group = px.bar(group_rates, x=field, y="Rate", color="Segment", barmode="group",
                                    hover_data=["N"], title=f"Observed attrition by {LABELS[field].lower()} and segment")
            rates_by_group.update_yaxes(tickformat=".0%")
            return [graph(fig), graph(rates_by_group), html.P(contrasts[field])]
        else:
            agg = cols.groupby(["Segment", "Attrition"])[field].mean().reset_index()
            fig = px.bar(agg, x="Segment", y=field, color="Attrition", barmode="group",
                         title=f"Average {LABELS[field].lower()} by segment and attrition status")
        return [graph(fig), html.P(contrasts[field])]

    @app.callback(Output("assignment", "children"), Input("assign", "n_clicks"),
                  *[State(f"scenario-{f}", "value") for f in fields])
    def simulate(_, *values):
        try:
            name, distances, drivers = assignment(dict(zip(fields, values)), fitted)
        except ValueError as error:
            return html.P(str(error), role="alert")
        row = summary.loc[name]
        fig = go.Figure(go.Bar(x=list(drivers.values()), y=list(drivers), orientation="h",
                                 marker_color=["#00887f" if x >= 0 else "#b44f22" for x in drivers.values()]))
        fig.update_layout(title="Contributions to the squared-distance gap", height=455,
                          yaxis=dict(automargin=True, categoryorder="total ascending"),
                          xaxis_title="Positive values favor the assigned segment")
        return [html.H3(name), html.P(f"Observed attrition {row.Rate:.1%} ({row.Departures} of {row.Employees})."),
                table([(n, f"{d:.4f}") for n, d in distances.items()], ["Segment", "Euclidean distance"]),
                html.P(f"Closest alternative: {list(distances)[1]}. Contributions add up to the difference in squared distances."),
                graph(fig), table(profiles[name].items(), ["Segment characteristic", "Mean or share"])]

    @app.callback(Output("reply", "children"), Input("ask", "n_clicks"),
                  State("question", "value"), prevent_initial_call=True)
    def answer(_, question):
        scores = (index @ vectorizer.transform([(question or "")[:500]]).T).toarray().ravel()
        ordered = np.argsort(-scores)
        if scores[ordered[0]] < 0.12:
            return html.P("I couldn't match that question. Try a segment ID, a dataset field, or “silhouette”.")
        return [html.P(knowledge[i][1]) for i in ordered[:2]
                if scores[i] >= max(0.12, 0.70 * scores[ordered[0]])]

    return app


app = create_dash(fit_analysis())
server = app.server

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", "8050")))
