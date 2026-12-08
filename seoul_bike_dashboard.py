# /// script
# dependencies = [
#     "altair==6.3.0",
#     "marimo>=0.26.1",
#     "numpy==2.5.5",
#     "pandas==3.1.2",
#     "pingouin==0.7.0",
#     "statsmodels==0.15.0",
# ]
# ///

import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import pandas as pd
    import altair as alt
    import numpy as np
    import pingouin as pg
    import statsmodels.api as sm
    import statsmodels.formula.api as smf

    return alt, mo, np, pd, sm


@app.cell
def _(pd):

    # Loading the original data directly from UCI
    df = pd.read_csv(
        "https://archive.ics.uci.edu/ml/machine-learning-databases/00560/SeoulBikeData.csv",
        encoding="ISO-8859-1"
    )
    return (df,)


@app.cell
def _(df):
    df.head()
    df.info()
    df.shape
    return


@app.cell
def _(df):
    # functioning and non-functioning days

    df["Functioning Day"].value_counts()
    return


@app.cell
def _(df):
    # remove non-functioning hours
    df1 = df[df["Functioning Day"] == "Yes"].copy()
    return (df1,)


@app.cell
def _(df1):
    df1.shape
    df1["Functioning Day"].value_counts()
    return


@app.cell
def _(df, df1, np, pd):
    df1["Date"] = pd.to_datetime(df["Date"], format="%d/%m/%Y")

    df1["Date"] = pd.to_datetime(df1["Date"], dayfirst=True)

    # weekday or weekend

    df1["Day Type"] = np.where(
        df1["Date"].dt.dayofweek >= 5,
        "Weekend",
        "Weekday"
    )
    return


@app.cell
def _(df1):
    df1["Seasons"].value_counts()
    return


@app.cell
def _(df1):
    df1["Holiday"].value_counts()
    return


@app.cell
def _(df1, pd):
    # prepare the model dataset

    predictors = ["Hour",
        "Temperature(°C)",
        "Humidity(%)",
        "Wind speed (m/s)",
        "Visibility (10m)",
        "Solar Radiation (MJ/m2)",
        "Rainfall(mm)",
        "Snowfall (cm)",
        "Seasons",
        "Holiday",
        "Day Type"]

    df_model = df1[predictors + ["Rented Bike Count"]].copy()

    # treated Hour as a categorical variable rather than a continuous number because demand at 8 am and 6 pm may be very different from demand at midnight

    df_model = pd.get_dummies(
        df1[predictors + ["Rented Bike Count"]],
        columns=["Hour", "Seasons", "Holiday", "Day Type"],
        drop_first=True,
        dtype=int)
    return (df_model,)


@app.cell
def _(df_model):
    df_model.head()
    return


@app.cell
def _(df_model):
    df_model["Rented Bike Count"].describe()
    return


@app.cell
def _(df_model):
    # check mean and variance

    mean_count = df_model["Rented Bike Count"].mean()
    var_count = df_model["Rented Bike Count"].var()

    print("Mean:", mean_count)
    print("Variance:", var_count)
    return


@app.cell
def _():
    # variance is much larger than the mean, indicating strong overdispersion
    return


@app.cell
def _(alt, df_model):
    # histogram

    chart = alt.Chart(df_model).mark_bar().encode(
        alt.X("Rented Bike Count:Q", bin=alt.Bin(maxbins=40)),
        y="count()").properties(
        title="Distribution of Hourly Bike Rentals",
        width=600,
        height=350)

    chart
    return


@app.cell
def _():
    # the distribution is strongly right-skewed
    # most hourly observations have relatively low rental counts
    # a smaller number of hours have very high rental counts
    return


@app.cell
def _(df_model):
    df_model.dtypes
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Poisson Regression Model**

    We first fit a Poisson Generalized Linear Model (GLM) to examine the relationship between hourly bike rentals and weather, time, and calendar-related predictors.

    The analysis uses 8,465 observations from functioning days and 35 predictors. Hour, season, holiday status, and day type are treated as categorical variables using dummy encoding.

    The Poisson model serves as our baseline for comparison with the Negative Binomial model.
    """)
    return


@app.cell
def _(df_model, sm):
    # fit the poisson GLM

    poisson_y = df_model["Rented Bike Count"]

    poisson_X = df_model.drop(columns=["Rented Bike Count"])

    poisson_X = sm.add_constant(poisson_X)

    poisson_model = sm.GLM(poisson_y, poisson_X, family=sm.families.Poisson())

    poisson_results = poisson_model.fit()

    print(poisson_results.summary())
    return poisson_results, poisson_y


@app.cell
def _(np, pd, poisson_results):
    # calculate percentage effects

    effects = pd.DataFrame({
        "Coefficient": poisson_results.params,
        "Percentage Change": (
            np.exp(poisson_results.params) - 1
        ) * 100
    })

    effects.round(2)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Interpretation of Model Coefficients**

    Since the Poisson GLM uses a log link, coefficients are exponentiated to obtain percentage changes in expected bike rentals.

    Some key findings:
    - Higher temperatures are associated with increased bike rentals.
    - Higher humidity and wind speed are associated with decreased rentals.
    - Solar radiation has a positive association with rentals.
    - Rainfall has a strong negative estimated effect.
    - Rental activity varies considerably across hours and seasons.

    These are associations, not necessarily causal effects. Categorical effects are interpreted relative to their reference categories.
    """)
    return


@app.cell
def _(poisson_results, poisson_y):
    # investigating the large pearson chi-square

    print("Pearson dispersion:",
          poisson_results.pearson_chi2 / poisson_results.df_resid)

    print("Predicted count range:",
          poisson_results.fittedvalues.min(),
          poisson_results.fittedvalues.max())

    print("Actual count range:",
          poisson_y.min(),
          poisson_y.max())
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Overdispersion Diagnostic**

    The mean rental count is approximately 729, while the variance is approximately 412,615. The Pearson dispersion ratio of the fitted Poisson model is approximately 1,638,681.

    This indicates substantial overdispersion and suggests that the Poisson model does not adequately capture the variability in bike rentals. Therefore, a Negative Binomial model is also fitted for comparison.
    """)
    return


@app.cell
def _(df_model, poisson_results):
    # predictions and residuals

    df_diagnostics = df_model.copy()

    df_diagnostics["Predicted"] = poisson_results.fittedvalues

    df_diagnostics["Pearson Residual"] = poisson_results.resid_pearson
    return (df_diagnostics,)


@app.cell
def _(df_diagnostics):
    # find largest residuals

    df_diagnostics.reindex(
        df_diagnostics["Pearson Residual"].abs()
        .sort_values(ascending=False).index
    ).head(10)
    return


@app.cell
def _(df1):
    df1["Rainfall(mm)"].describe()
    return


@app.cell
def _(df1):
    df1["Rainfall(mm)"].value_counts().sort_index().tail(15)
    return


@app.cell
def _(df1, pd):
    df1["Rain Category"] = pd.cut(
        df1["Rainfall(mm)"],
        bins=[-0.01, 0, 1, 5, 10, 100],
        labels=["No rain", "0-1 mm", "1-5 mm",
                "5-10 mm", "Above 10 mm"]
    )

    df1.groupby("Rain Category", observed=True)["Rented Bike Count"].agg(
        ["count", "mean", "median"]
    )
    return


@app.cell
def _(df1):
    df1.nlargest(10, "Rainfall(mm)")[
        ["Date", "Hour", "Rainfall(mm)",
         "Temperature(°C)", "Rented Bike Count"]
    ]
    return


@app.cell
def _(alt, df_diagnostics):
    rain_sample = df_diagnostics.sample(1500, random_state=42)

    rain_chart = alt.Chart(rain_sample).mark_circle(
        opacity=0.5,
        size=30
    ).encode(
        x="Rainfall(mm):Q",
        y="Rented Bike Count:Q",
        tooltip=[
            "Rainfall(mm)",
            "Rented Bike Count",
            "Predicted"
        ]
    ).properties(
        title="Actual Bike Rentals vs Rainfall"
    )

    rain_chart
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Residual Analysis and Model Limitations**

    The residual analysis identifies several observations where the model substantially underpredicts actual rentals. Many of the largest residuals occur during hours with heavy rainfall.

    The rainfall distribution is highly skewed, with most observations recording zero rainfall. Although rentals generally decrease during rainy hours, some exceptions are observed.

    This suggests that the continuous linear rainfall specification may not fully capture the relationship between rainfall and bike rentals. The extreme residuals and possible model misspecification should be considered when interpreting the Poisson results.
    """)
    return


@app.cell
def _(df_model, np, sm):
    ## AI Assisted
    # Calculating α
    nb_y = df_model["Rented Bike Count"]
    nb_X = sm.add_constant(df_model.drop(columns=["Rented Bike Count"]))  

    _cont = ["Temperature(°C)", "Humidity(%)", "Wind speed (m/s)",
             "Visibility (10m)", "Solar Radiation (MJ/m2)",
             "Rainfall(mm)", "Snowfall (cm)"]

    _X_scaled = nb_X.copy()
    _X_scaled[_cont] = (nb_X[_cont] - nb_X[_cont].mean()) / nb_X[_cont].std()

    _start_coefs = sm.GLM(nb_y, _X_scaled, family=sm.families.Poisson()).fit().params.values
    _start = np.append(_start_coefs, 0.5)       

    nb_alpha_fit = sm.NegativeBinomial(nb_y, _X_scaled).fit(
        start_params=_start, method="bfgs", maxiter=500
    )
    nb_alpha = nb_alpha_fit.params["alpha"]

    print("Converged:", nb_alpha_fit.mle_retvals["converged"])
    print("Estimated alpha:", round(nb_alpha, 4))
    return nb_X, nb_alpha, nb_alpha_fit, nb_y


@app.cell
def _(nb_X, nb_alpha, nb_alpha_fit, nb_y, sm):
    ## AI Assisted
    # Fit NB GLM with estimated alpha 
    _cont = ["Temperature(°C)", "Humidity(%)", "Wind speed (m/s)",
             "Visibility (10m)", "Solar Radiation (MJ/m2)",
             "Rainfall(mm)", "Snowfall (cm)"]

    nb_X_scaled = nb_X.copy()
    nb_X_scaled[_cont] = (nb_X[_cont] - nb_X[_cont].mean()) / nb_X[_cont].std()

    nb_model = sm.GLM(nb_y, nb_X_scaled, family=sm.families.NegativeBinomial(alpha=nb_alpha))
    nb_results = nb_model.fit(
        start_params=nb_alpha_fit.params.drop("alpha").values, method="newton", maxiter=100,
    )

    print("Converged:", nb_results.mle_retvals.get("converged"),
          "| Log-likelihood:", round(nb_results.llf, 1))
    print(nb_results.summary())
    return (nb_results,)


@app.cell
def _(nb_results, np, pd):
    #Percentage changes in rentals for NB Model
    nb_ci = nb_results.conf_int()
    nb_effects = pd.DataFrame({
        "Coefficient": nb_results.params,
        "Multiplier": np.exp(nb_results.params),
        "Change (%)": (np.exp(nb_results.params) - 1) * 100,
        "CI low (%)": (np.exp(nb_ci[0]) - 1) * 100,
        "CI high (%)": (np.exp(nb_ci[1]) - 1) * 100,
        "p-value": nb_results.pvalues,
    }).drop(index="const")

    nb_effects.round(3)
    return (nb_effects,)


@app.cell
def _(alt, nb_effects):
    _cont = ["Temperature(°C)", "Humidity(%)", "Wind speed (m/s)",
             "Visibility (10m)", "Solar Radiation (MJ/m2)",
             "Rainfall(mm)", "Snowfall (cm)"]

    nb_sd_effects = nb_effects.loc[_cont, ["Change (%)", "CI low (%)", "CI high (%)"]].rename(
        columns={"Change (%)": "pct", "CI low (%)": "lo", "CI high (%)": "hi"}
    ).rename_axis("Predictor").reset_index()

    _tip = [
        alt.Tooltip("Predictor:N", title="Predictor"),
        alt.Tooltip("pct:Q", title="Change (%)", format=".1f"),
        alt.Tooltip("lo:Q", title="CI low (%)", format=".1f"),
        alt.Tooltip("hi:Q", title="CI high (%)", format=".1f"),
    ]

    _base = alt.Chart(nb_sd_effects).encode(
        y=alt.Y("Predictor:N", sort=alt.EncodingSortField("pct", order="descending"))
    )
    _bars = _base.mark_bar().encode(
        x=alt.X("pct:Q", title="Change in expected rentals (%) for +1 standard deviation"),
        tooltip=_tip,
    )
    _err = _base.mark_rule(color="black").encode(x="lo:Q", x2="hi:Q", tooltip=_tip)

    (_bars + _err).properties(
        title="Negative Binomial: weather effects (95% CI)", width=500, height=250
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Weather conditions are measured in very different units so their effects per single unit can't be compared fairly for eg one extra millimetre of rain is a much bigger change than one extra degree.Thas is why we use 1 SD increase in factor for a fair comparison.
    """)
    return


@app.cell
def _(df1, nb_results, nb_y, pd):
    #Residual Dataset
    nb_diag = pd.DataFrame({
        "Date": df1["Date"],
        "Hour": df1["Hour"],
        "Season": df1["Seasons"],
        "Day Type": df1["Day Type"],
        "Rain Category": pd.cut(
            df1["Rainfall(mm)"], bins=[-0.01, 0, 1, 5, 10, 100],
            labels=["No rain", "0-1 mm", "1-5 mm", "5-10 mm", "Above 10 mm"]),
        "Temp Band": pd.cut(
            df1["Temperature(°C)"], bins=[-30, 0, 10, 20, 30, 50],
            labels=["Below 0", "0-10", "10-20", "20-30", "Above 30"]),
        "Rainfall": df1["Rainfall(mm)"],
        "Actual": nb_y,
        "Predicted": nb_results.fittedvalues,
        "Pearson Residual": nb_results.resid_pearson,
    })
    return (nb_diag,)


@app.cell
def _(nb_diag, np, pd):
    #Check for typical miss for top factors
    _frames = []
    for _col in ["Hour", "Season", "Day Type", "Rain Category", "Temp Band"]:
        _t = nb_diag.groupby(_col, observed=True).agg(
            Hours=("Actual", "size"),
            Mean_actual=("Actual", "mean"),
            Mean_predicted=("Predicted", "mean"),
            Typical_miss=("Pearson Residual", lambda s: np.sqrt((s ** 2).mean())),
            Bias=("Pearson Residual", "mean"),
        ).reset_index().rename(columns={_col: "Level"})
        _t["Level"] = _t["Level"].astype(str)
        _t.insert(0, "Factor", _col)
        _frames.append(_t)

    nb_miss = pd.concat(_frames, ignore_index=True)

    nb_miss.sort_values("Typical_miss", ascending=False).head(10).round(2)
    return (nb_miss,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    To check where the model gets bike rentals most wrong. It splits the hours into groups and for each group compares what the model predicted with what actually happened. It then gives each group a typical miss score where a value near 1 means the model's expectations fit well and a higher value means the real numbers swing more than the model allows for
    """)
    return


@app.cell
def _(alt, nb_miss, pd):
    # Residuals by hour
    _hh = nb_miss[nb_miss["Factor"] == "Hour"].copy()
    _hh["Hour"] = _hh["Level"].astype(int)

    _hbars = alt.Chart(_hh).mark_bar().encode(
        x=alt.X("Hour:O", title="Hour of day"),
        y=alt.Y("Typical_miss:Q", title="Typical miss (RMS Pearson residual)"),
        tooltip=["Hour", "Hours", "Mean_actual", "Mean_predicted", "Typical_miss", "Bias"],
    )
    _hrule = alt.Chart(pd.DataFrame({"y": [1]})).mark_rule(color="red", strokeDash=[4, 4]).encode(y="y:Q")

    (_hbars + _hrule).properties(
        title="Where the NB model misses most",
        width=600, height=300,
    )
    return


@app.cell
def _(nb_effects):
    nb_effects.loc[
        ["Seasons_Spring", "Seasons_Summer", "Seasons_Winter",
         "Day Type_Weekend", "Holiday_No Holiday", "Hour_8", "Hour_18", "Hour_4"],
        ["Change (%)", "CI low (%)", "CI high (%)"]
    ].round(1)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Effects with per unit
    """)
    return


@app.cell
def _(nb_X, nb_results, np, pd):
    # NB effects per unit  and per-unit coefficients for predictions
    _cont = ["Temperature(°C)", "Humidity(%)", "Wind speed (m/s)",
             "Visibility (10m)", "Solar Radiation (MJ/m2)",
             "Rainfall(mm)", "Snowfall (cm)"]

    _mu = nb_X[_cont].mean()
    _sd = nb_X[_cont].std()
    _ci = nb_results.conf_int()

    nb_params_unit = nb_results.params.copy()
    nb_params_unit[_cont] = nb_results.params[_cont] / _sd
    nb_params_unit["const"] = nb_results.params["const"] - (nb_results.params[_cont] * _mu / _sd).sum()

    _lo = _ci[0].copy()
    _hi = _ci[1].copy()
    _lo[_cont] = _lo[_cont] / _sd
    _hi[_cont] = _hi[_cont] / _sd

    nb_effects_unit = pd.DataFrame({
        "Coefficient": nb_params_unit,
        "Change (%)": (np.exp(nb_params_unit) - 1) * 100,
        "CI low (%)": (np.exp(_lo) - 1) * 100,
        "CI high (%)": (np.exp(_hi) - 1) * 100,
    }).drop(index="const")

    nb_effects_unit.round(3)
    return


@app.cell
def _(mo):
    mo.md(r"""
    **Negative Binomial Model**

    We fit the same predictors with a Negative Binomial GLM. The dispersion parameter is estimated as α = 0.2718, so the spread of rentals grows with the expected count (variance = λ + α·λ²). This allows for the extra spread that the Poisson model could not handle.

    **Weather** (change in expected rentals for +1 standard deviation of each condition):
    - Temperature: +57.5%
    - Humidity: -19.3%
    - Rainfall: -12.9%
    - Wind speed: -3.6%
    - Snowfall: -4.1%
    - Solar radiation: +2.7%

    **Time and calendar** (compared with the reference category):
    - Season vs Autumn: Spring -23.5%, Summer -21.1%, Winter -54.8%
    - Weekend vs Weekday: -10.0%
    - Holiday vs normal day: -22.1%
    - Hour vs midnight: morning peak at 8:00 (+108%), evening peak at 18:00 (+108%), lowest at 4:00 (-72%)

    **Hardest to predict:** rainy hours (especially above 10 mm of rain, where the model is most uncertain) and 13:00 (a few extreme hours). In light and moderate rain the model overestimates rentals.

    Effects are associations, not causes.
    """)
    return


@app.cell
def _(nb_X, nb_results, np, pd, poisson_results):

    # Comparing both models using the same measurement units

    comparison_weather = [
        "Temperature(°C)", "Humidity(%)", "Wind speed (m/s)",
        "Visibility (10m)", "Solar Radiation (MJ/m2)",
        "Rainfall(mm)", "Snowfall (cm)"
    ]

    # Converting NB weather coefficients back to original units
    comparison_nb_coef = nb_results.params.drop("const").copy()
    comparison_nb_coef.loc[comparison_weather] = (
        comparison_nb_coef.loc[comparison_weather]
        / nb_X[comparison_weather].std()
    )

    # Showing percentage changes in expected rentals
    model_comparison = pd.DataFrame({
        "Poisson change (%)": (
            np.exp(poisson_results.params.drop("const")) - 1
        ) * 100,
        "NB change (%)": (
            np.exp(comparison_nb_coef) - 1
        ) * 100
    })

    model_comparison.loc[comparison_weather].round(2)
    return comparison_weather, model_comparison


@app.cell
def _(
    comparison_weather,
    df1,
    nb_X,
    nb_alpha,
    nb_results,
    np,
    pd,
    poisson_results,
):

    # Defining the same example hour for both models
    scenario_hours = df1[
        (df1["Hour"] == 8)
        & (df1["Seasons"] == "Spring")
        & (df1["Day Type"] == "Weekday")
        & (df1["Holiday"] == "No Holiday")
    ]

    scenario_X = pd.DataFrame(0.0, index=[0], columns=nb_X.columns)
    scenario_X["const"] = 1.0
    scenario_X["Hour_8"] = 1.0
    scenario_X["Seasons_Spring"] = 1.0
    scenario_X["Holiday_No Holiday"] = 1.0

    for _weather in comparison_weather:
        scenario_X[_weather] = scenario_hours[_weather].median()

    scenario_X["Rainfall(mm)"] = 0.0
    scenario_X["Snowfall (cm)"] = 0.0

    # Applying the weather scaling used by the NB model
    scenario_nb_X = scenario_X.copy()
    scenario_nb_X[comparison_weather] = (
        scenario_X[comparison_weather]
        - nb_X[comparison_weather].mean()
    ) / nb_X[comparison_weather].std()

    scenario_poisson_mean = float(
        poisson_results.predict(scenario_X).iloc[0]
    )
    scenario_nb_mean = float(
        nb_results.predict(scenario_nb_X).iloc[0]
    )

    # Simulating possible rental counts for this hour
    scenario_rng = np.random.default_rng(1)
    scenario_poisson_draws = scenario_rng.poisson(
        scenario_poisson_mean, size=10_000
    )
    scenario_nb_draws = scenario_rng.negative_binomial(
        n=1 / nb_alpha,
        p=1 / (1 + nb_alpha * scenario_nb_mean),
        size=10_000
    )

    scenario_comparison = pd.DataFrame({
        "Model": ["Poisson", "Negative binomial"],
        "Expected rentals": [scenario_poisson_mean, scenario_nb_mean],
        "90% lower": [
            np.percentile(scenario_poisson_draws, 5),
            np.percentile(scenario_nb_draws, 5)
        ],
        "90% upper": [
            np.percentile(scenario_poisson_draws, 95),
            np.percentile(scenario_nb_draws, 95)
        ]
    })

    scenario_comparison.round(0)
    return (scenario_comparison,)


@app.cell(hide_code=True)
def _(mo):

    planning_verdict = mo.md("""
    ## Planning verdict

    For a non-holiday spring weekday at 08:00, with no rain or snow
    and typical weather, Poisson predicts **1,127 rentals**, with a
    middle 90% count range of **1,072–1,184**. Negative binomial
    predicts **1,053 rentals**, with a wider range of **337–2,039**.

    We would use **negative binomial as the starting point for
    spare-bike planning** because it allows extra variation observed
    in rentals. Poisson's narrow range could underestimate the
    reserve needed.

    Busy hours have greater uncertainty in absolute rental numbers.
    Rainy hours and 13:00 also require particular caution,
    according to the NB residual analysis.

    These ranges exclude uncertainty in estimated parameters.
    Wider ranges alone do not prove accuracy; their coverage
    has not been checked on held-out hours.

    **Limits:** rentals count completed trips, so demand may be
    higher when bikes are unavailable. One year of city-wide data
    cannot identify station shortages or establish whether
    patterns repeat in other years.
    """)
    return (planning_verdict,)


@app.cell
def _(
    alt,
    calendar_comparison,
    comparison_weather,
    mo,
    model_comparison,
    nb_alpha,
    nb_miss,
    planning_verdict,
    scenario_comparison,
):
    ## Written partly by AI
    # Dashboard using our existing model results

    _colours = alt.Scale(
        domain=["Poisson", "Negative binomial"],
        range=["#2563EB", "#9333EA"]
    )


    # WEATHER AND CALENDAR CHARTS
    def _comparison_chart(table, title):
        _data = (
            table.rename_axis("Condition")
            .reset_index()
            .melt(
                id_vars="Condition",
                var_name="Model",
                value_name="Change"
            )
        )

        _data["Model"] = _data["Model"].replace({
            "Poisson change (%)": "Poisson",
            "NB change (%)": "Negative binomial"
        })

        return alt.Chart(_data).mark_bar().encode(
            y=alt.Y(
                "Condition:N",
                title=None,
                sort=table.index.tolist(),
                axis=alt.Axis(labelLimit=300)
            ),
            yOffset="Model:N",
            x=alt.X(
                "Change:Q",
                title="Estimated change in rentals (%)"
            ),
            color=alt.Color(
                "Model:N",
                scale=_colours,
                legend=alt.Legend(title="Model", orient="top")
            ),
            tooltip=[
                "Condition:N",
                "Model:N",
                alt.Tooltip(
                    "Change:Q",
                    title="Change in rentals (%)",
                    format=".1f"
                )
            ]
        ).properties(
            title=title,
            width=500,
            height=300
        )


    _weather = model_comparison.loc[
        comparison_weather
    ].rename(index={
        "Temperature(°C)": "1°C warmer",
        "Humidity(%)": "Humidity: 1 percentage point higher",
        "Wind speed (m/s)": "Wind: 1 m/s stronger",
        "Visibility (10m)": "Visibility: 10 metres further",
        "Solar Radiation (MJ/m2)": "Solar radiation: 1 MJ/m² higher",
        "Rainfall(mm)": "Rain: 1 mm more",
        "Snowfall (cm)": "Snow: 1 cm more"
    })

    _weather_chart = _comparison_chart(
        _weather,
        "How weather is associated with bike rentals"
    )

    _calendar_chart = _comparison_chart(
        calendar_comparison,
        "How rentals differ by time and calendar"
    )


    # PREDICTION MISSES BY HOUR
    _hours = nb_miss.loc[
        nb_miss["Factor"] == "Hour"
    ].copy()

    _hours["Hour"] = _hours["Level"].astype(int)

    _hour_chart = alt.Chart(_hours).mark_bar(
        color="#9333EA"
    ).encode(
        x=alt.X(
            "Hour:O",
            title="Hour of the day",
            sort=list(range(24)),
            axis=alt.Axis(labelAngle=0)
        ),
        y=alt.Y(
            "Typical_miss:Q",
            title="Size of surprises (higher = larger)"
        ),
        tooltip=[
            alt.Tooltip("Hour:O", title="Hour"),
            alt.Tooltip("Hours:Q", title="Hours observed"),
            alt.Tooltip(
                "Typical_miss:Q",
                title="Relative prediction miss",
                format=".2f"
            )
        ]
    ).properties(
        title="At which times does the NB model struggle?",
        width=500,
        height=230
    )


    # PREDICTION MISSES BY RAINFALL
    _rain = nb_miss.loc[
        nb_miss["Factor"] == "Rain Category"
    ].copy()

    _rain_chart = alt.Chart(_rain).mark_bar(
        color="#9333EA"
    ).encode(
        x=alt.X(
            "Level:N",
            title="Rainfall during the hour",
            sort=[
                "No rain",
                "0-1 mm",
                "1-5 mm",
                "5-10 mm",
                "Above 10 mm"
            ],
            axis=alt.Axis(labelAngle=0)
        ),
        y=alt.Y(
            "Typical_miss:Q",
            title="Size of surprises (higher = larger)"
        ),
        tooltip=[
            alt.Tooltip("Level:N", title="Rainfall"),
            alt.Tooltip("Hours:Q", title="Hours observed"),
            alt.Tooltip(
                "Typical_miss:Q",
                title="Relative prediction miss",
                format=".2f"
            )
        ]
    ).properties(
        title="Rainy hours bring larger prediction surprises",
        width=500,
        height=230
    )


    # INTERVAL PLOT: AVERAGES AND MIDDLE 90% RANGES
    _interval_data = scenario_comparison.copy()

    _interval_data["Average label"] = (
        _interval_data["Expected rentals"]
        .map(lambda value: f"Average: {value:,.0f}")
    )

    _base = alt.Chart(_interval_data).encode(
        y=alt.Y(
            "Model:N",
            title=None,
            sort=["Poisson", "Negative binomial"]
        )
    )

    _range_lines = _base.mark_rule(
        strokeWidth=8
    ).encode(
        x=alt.X(
            "90% lower:Q",
            title="Rentals in one hour",
            scale=alt.Scale(zero=True)
        ),
        x2="90% upper:Q",
        color=alt.Color(
            "Model:N",
            scale=_colours,
            legend=None
        ),
        tooltip=[
            "Model:N",
            alt.Tooltip("Expected rentals:Q", format=",.0f"),
            alt.Tooltip("90% lower:Q", format=",.0f"),
            alt.Tooltip("90% upper:Q", format=",.0f")
        ]
    )

    _average_dots = _base.mark_point(
        filled=True,
        color="#172033",
        size=150
    ).encode(
        x="Expected rentals:Q"
    )

    _lower_labels = _base.mark_text(
        align="right",
        dx=-6,
        dy=-18,
        fontSize=14,
        fontWeight="bold"
    ).encode(
        x="90% lower:Q",
        text=alt.Text("90% lower:Q", format=",.0f")
    )

    _upper_labels = _base.mark_text(
        align="left",
        dx=6,
        dy=-18,
        fontSize=14,
        fontWeight="bold"
    ).encode(
        x="90% upper:Q",
        text=alt.Text("90% upper:Q", format=",.0f")
    )

    _average_labels = _base.mark_text(
        dy=25,
        fontSize=13,
        color="#172033"
    ).encode(
        x="Expected rentals:Q",
        text="Average label:N"
    )

    _prediction_interval = (
        _range_lines
        + _average_dots
        + _lower_labels
        + _upper_labels
        + _average_labels
    ).properties(
        title="Similar averages, very different ranges",
        width=600,
        height=220
    )


    # SUMMARY CARDS
    _nb = scenario_comparison.loc[
        scenario_comparison["Model"] == "Negative binomial"
    ].iloc[0]

    _card_style = {
        "border-left": "4px solid #9333EA",
        "background": "#FAF5FF",
        "padding": "12px 20px",
        "border-radius": "8px",
        "flex": "1"
    }


    # DASHBOARD LAYOUT
    mo.vstack([
        mo.md("""
        # Group 5 · Planning Seoul's shared bikes
        **Gauri Chitnis · Manavjot Singh · Rosemary Marion Ndyemanya**

        When are more bikes rented, and how much room
        should planners leave for unexpected changes?
        """),

        mo.hstack([
            mo.md("""
            **Hours analysed**

            ### 8,465
            """).style(_card_style),

            mo.md(f"""
            **Estimated rentals in our example hour**

            ### {_nb["Expected rentals"]:,.0f}
            """).style(_card_style),

            mo.md(f"""
            **Estimated 90% range for that hour**

            ### {_nb["90% lower"]:,.0f}–{_nb["90% upper"]:,.0f}
            """).style(_card_style)
        ], wrap=True),

        mo.md("""
        *Example: a spring weekday at 08:00, not a holiday,
        with no rain or snow and typical weather.
        The estimate and range above use the negative binomial model.*

        **For planners:** use negative binomial as a starting point
        for planning, and allow extra flexibility during rainy hours.
        """),

        mo.ui.tabs({
            "How does weather matter?": mo.vstack([
                mo.md("""
                ### Warmer weather, more rentals. Rain, fewer rentals.

                Under the negative binomial model, an extra 1°C
                is associated with about **4% more rentals**.
                An extra millimetre of rain is associated with about
                **12% fewer rentals**, compared with **43% fewer**
                under Poisson.

                **Read the chart:** bars to the right mean more rentals;
                bars to the left mean fewer. Each row states the change
                in weather being compared. Other conditions stay the same.

                Because weather measurements use different units,
                bar lengths do not rank their overall importance.
                """),

                _weather_chart
            ]),

            "When are more bikes rented?": mo.vstack([
                mo.md("""
                ### Morning and evening hours need attention.

                Under the negative binomial model, expected rentals
                at **08:00 and 18:00 are about twice those at midnight**,
                when other conditions are the same.

                Expected rentals in winter are about **55% lower
                than in autumn**, after accounting for the other
                conditions in the model.

                Each row names the two situations being compared.
                These comparisons describe patterns, not proof of cause.
                """),

                _calendar_chart
            ]),

            "How much could rentals vary?": mo.vstack([
                mo.md("""
                ### An average alone is not enough for planning.

                Both models predict roughly **1,100 rentals** for our
                example morning, but disagree about how much rentals
                could vary.

                **Read the chart:**
                - The dark dot shows the predicted average.
                - The coloured line shows the model's middle 90% range.
                - Numbers at the ends show the lower and upper limits.

                **Blue = Poisson · Purple = negative binomial.**
                """),

                _prediction_interval,

                mo.md("""
                **For planners:** the short blue line means Poisson
                expects rentals to stay close to its average.
                The longer purple line means negative binomial allows
                much quieter and much busier hours.

                Each range covers roughly 9 out of 10 comparable hours
                if that model's assumptions are correct. These are not
                guaranteed limits. They exclude parameter uncertainty
                and have not been tested on unseen hours.
                """)
            ]),

            "When should we be extra careful?": mo.vstack([
                mo.md("""
                ### Rainy hours and 13:00 bring larger surprises.

                We compared the NB model's estimates with actual rentals.

                **Read the charts:** higher bars mean the model was more
                surprised by the results, relative to the amount of
                variation it expected. Bar heights are scores,
                not numbers of bikes.
                """),

                _hour_chart,
                _rain_chart,

                mo.md("""
                **Be careful with heavy rain:** only 21 hours recorded
                more than 10 mm of rain. A few unusual hours can
                strongly affect that result.

                Busy hours also have more uncertainty in the number
                of rentals, even when their relative miss scores
                are not the highest.
                """)
            ])
        }),

        mo.md("""
        **What this cannot tell us:** rentals count completed trips.
        People who found no available bike are not counted.
        City-wide totals cannot tell us which stations need bikes,
        and one year cannot establish whether patterns repeat.
        """),

        mo.accordion({
            "Full recommendation and limitations": planning_verdict,

            "How we calculated this": mo.md(f"""
            Both models use the same 8,465 hours when the system
            was functioning, with the same 35 predictors and an intercept.
            Temperature is included; dew point is excluded.

            Poisson assumes its variance equals its expected count.
            Negative binomial allows extra variation, with estimated
            dispersion α = {nb_alpha:.3f}.

            Weather effects are converted back to original units.
            Percentage changes are calculated as
            (exp(coefficient) − 1) × 100.
            Comparisons hold other predictors fixed.

            Count ranges come from 10,000 simulated hours per model.
            The 5th and 95th percentiles mark the middle 90%.
            These ranges exclude uncertainty in estimated parameters.

            Prediction-miss scores are root mean square Pearson
            residuals, calculated on the data used to fit the model.
            They are not an independent forecast test.

            Source: [UCI Seoul Bike Sharing Demand](https://archive.ics.uci.edu/dataset/560/seoul+bike+sharing+demand).
            """)
        })
    ])
    return


@app.cell
def _(model_comparison):
    # Compare time and calendar effects from the existing models
    calendar_comparison = model_comparison.loc[
        [
            "Hour_8",
            "Hour_18",
            "Seasons_Spring",
            "Seasons_Summer",
            "Seasons_Winter",
            "Day Type_Weekend",
            "Holiday_No Holiday",
        ]
    ].rename(index={
        "Hour_8": "08:00 versus midnight",
        "Hour_18": "18:00 versus midnight",
        "Seasons_Spring": "Spring versus autumn",
        "Seasons_Summer": "Summer versus autumn",
        "Seasons_Winter": "Winter versus autumn",
        "Day Type_Weekend": "Weekend versus weekday",
        "Holiday_No Holiday": "Non-holiday versus holiday",
    })

    calendar_comparison.round(1)
    return (calendar_comparison,)


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
