import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.linear_model import Ridge, LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.compose import TransformedTargetRegressor
from sklearn.model_selection import (
    LeaveOneOut, LeaveOneGroupOut, cross_val_predict
)
from sklearn.metrics import (
    r2_score, mean_absolute_error, mean_squared_error
)
from sklearn.dummy import DummyRegressor

st.set_page_config(
    page_title="WeldCor AI",
    page_icon="⚙️",
    layout="wide"
)

# Website styling
st.markdown("""
<style>
.stApp {
    background-color: #0e1525;
    color: #f1f5f9;
}
[data-testid="stSidebar"] {
    background-color: #111e32;
}
[data-testid="stMetric"] {
    background-color: #19283d;
    padding: 22px;
    border-radius: 12px;
    border: 1px solid #334155;
}
[data-testid="stMetricValue"] {
    color: #38bdf8;
}
.stButton > button {
    background-color: #0369a1;
    color: white;
    border-radius: 8px;
    padding: 10px 24px;
}
h1, h2, h3 {
    color: #e2e8f0;
}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_models():

    folder = Path(__file__).parent

    general = pd.read_csv(
        folder / "corrosion_data.csv"
    )

    weld_all = pd.read_csv(
        folder / "weld_corrosion_data.csv"
    )

    weld = weld_all[
        weld_all["Quality_Flag"] == "Reported"
    ].copy()

    gf = [
        "CO2_Partial_Pressure_MPa",
        "Total_Pressure_MPa",
        "Flow_Velocity_m_s",
        "Temperature_C",
        "Chloride_mg_L",
        "pH"
    ]

    wf = [
        "Caustic_ppm",
        "KS1_ppm",
        "Immersion_h"
    ]

    wt = weld.pivot_table(
        index=wf,
        columns="Weld_Region",
        values="Corrosion_Rate_mm_y"
    ).reset_index()

    wt["HAZ_Factor"] = wt["HAZ"] / wt["BM"]
    wt["WM_Factor"] = wt["WM"] / wt["BM"]

    gm = make_pipeline(
        StandardScaler(),
        Ridge(alpha=1.0)
    )

    wm = TransformedTargetRegressor(
        regressor=make_pipeline(
            StandardScaler(),
            Ridge(alpha=1.0)
        ),
        func=np.log,
        inverse_func=np.exp
    )

    gm.fit(
        general[gf],
        general["Uniform_Corrosion_mm_y"]
    )

    wm.fit(
        wt[wf],
        wt[["HAZ_Factor", "WM_Factor"]]
    )

    return general, weld_all, wt, gf, wf, gm, wm


general, weld, wt, gf, wf, gm, wm = load_models()

# Sidebar
st.sidebar.title("⚙️ WeldCor AI")
st.sidebar.caption("Corrosion Intelligence Platform")

page = st.sidebar.radio(
    "Navigation",
    [
        "Corrosion Predictor",
        "Model Performance",
        "Experimental Data",
        "Methodology"
    ]
)

st.sidebar.divider()
st.sidebar.markdown("**KFUPM**")
st.sidebar.caption("ME 472 – Corrosion Engineering")
st.sidebar.caption("By Naif Almethen and Abdullah Alsaeed")


# PAGE 1: PREDICTOR
if page == "Corrosion Predictor":

    st.title("WeldCor AI")

    st.subheader(
        "Preferential Weld Corrosion Prediction"
    )

    st.caption(
        "AI-assisted analysis of welded carbon steel pipelines"
    )

    
    st.divider()
    st.header("Operating Conditions")

    a, b, c = st.columns(3)

    with a:
        temperature = st.slider(
            "Temperature (°C)", 20, 40, 30
        )

        ph = st.slider(
            "pH", 5.0, 7.0, 6.0
        )

        co2 = st.slider(
            "CO₂ Partial Pressure (MPa)",
            0.05, 0.20, 0.10
        )

    with b:
        pressure = st.slider(
            "Total Pressure (MPa)",
            1.0, 4.0, 2.0
        )

        chloride = st.slider(
            "Chloride Concentration (mg/L)",
            7000, 17000, 12000
        )

        flow = st.slider(
            "Flow Velocity (m/s)",
            0.5, 2.0, 1.0
        )

    with c:
        scenarios = {
            "No additives": (0, 0),
            "500 ppm Caustic": (500, 0),
            "250 ppm Caustic + 250 ppm KS-1":
                (250, 250),
            "500 ppm Caustic + 250 ppm KS-1":
                (500, 250)
        }

        chemistry = st.selectbox(
            "Chemical Environment",
            list(scenarios.keys())
        )

        caustic, ks1 = scenarios[chemistry]

        time = st.slider(
            "Immersion Time (hours)", 1, 12, 6
        )

    st.divider()

    if st.button(
        "Predict Weld Corrosion",
        type="primary"
    ):

        general_input = pd.DataFrame(
            [[co2, pressure, flow,
              temperature, chloride, ph]],
            columns=gf
        )

        weld_input = pd.DataFrame(
            [[caustic, ks1, time]],
            columns=wf
        )

        base = float(
            gm.predict(general_input)[0]
        )

        factors = wm.predict(weld_input)[0]

        if base <= 0:
            st.error(
                "The model produced a non-positive "
                "corrosion rate. Prediction unavailable."
            )
        else:

            haz = base * factors[0]
            weld_rate = base * factors[1]

            rates = {
                "Base Metal": base,
                "Heat-Affected Zone": haz,
                "Weld Metal": weld_rate
            }

            st.header("Estimated Corrosion Rates")

            x, y, z = st.columns(3)

            x.metric(
                "Base Metal (BM)",
                f"{base:.4f} mm/year"
            )

            y.metric(
                "Heat-Affected Zone",
                f"{haz:.4f} mm/year"
            )

            z.metric(
                "Weld Metal (WM)",
                f"{weld_rate:.4f} mm/year"
            )

            st.subheader("Weld Region Comparison")

            chart = pd.DataFrame({
                "Region": list(rates.keys()),
                "Corrosion Rate (mm/year)":
                    list(rates.values())
            })

            st.bar_chart(
                chart.set_index("Region")
            )

            highest = max(rates.values())

            critical = [
                name for name, rate in rates.items()
                if np.isclose(rate, highest)
            ]

            st.warning(
                "Highest estimated corrosion rate: "
                + ", ".join(critical)
            )

            st.subheader("Relative Corrosion Factors")

            a, b = st.columns(2)

            a.metric(
                "HAZ / BM",
                f"{factors[0]:.2f}x"
            )

            b.metric(
                "WM / BM",
                f"{factors[1]:.2f}x"
            )

            st.info(
                "These estimates combine two separate "
                "datasets using an unvalidated "
                "transfer assumption."
            )


# PAGE 2: MODEL PERFORMANCE
elif page == "Model Performance":

    st.title("Model Performance")

    st.write(
        "Cross-validation and comparison "
        "of regression algorithms."
    )

    if st.button("Evaluate and Compare Models"):

        algorithms = {
            "Baseline (Mean)": DummyRegressor(),
            "Linear Regression": make_pipeline(
                StandardScaler(),
                LinearRegression()
            ),
            "Ridge Regression": make_pipeline(
                StandardScaler(),
                Ridge(alpha=1.0)
            ),
            "Random Forest": RandomForestRegressor(
                n_estimators=200,
                random_state=42
            )
        }

        groups = (
            wt["Caustic_ppm"].astype(str)
            + "_"
            + wt["KS1_ppm"].astype(str)
        )

        def evaluate(X, y, title, cv,
                     groups=None, log=False):

            st.subheader(title)

            results = []
            ridge_prediction = None

            for name, algorithm in algorithms.items():

                model = algorithm

                if log and name != "Baseline (Mean)":
                    model = TransformedTargetRegressor(
                        regressor=algorithm,
                        func=np.log,
                        inverse_func=np.exp
                    )

                pred = cross_val_predict(
                    model, X, y,
                    cv=cv,
                    groups=groups
                )

                results.append({
                    "Algorithm": name,
                    "R²": r2_score(y, pred),
                    "MAE": mean_absolute_error(y, pred),
                    "RMSE":
                        mean_squared_error(y, pred)**0.5
                })

                if name == "Ridge Regression":
                    ridge_prediction = pred

            table = pd.DataFrame(results)

            st.dataframe(
                table.sort_values("RMSE").round(4),
                hide_index=True
            )

            st.bar_chart(
                table.set_index("Algorithm")["R²"]
            )

            st.caption(
                "Ridge Regression: Actual vs. Predicted"
            )

            st.scatter_chart(
                pd.DataFrame({
                    "Actual": y.to_numpy(),
                    "Predicted": ridge_prediction
                }),
                x="Actual",
                y="Predicted"
            )

        with st.spinner("Evaluating models..."):

            evaluate(
                general[gf],
                general["Uniform_Corrosion_mm_y"],
                "General Corrosion",
                LeaveOneOut()
            )

            evaluate(
                wt[wf],
                wt["HAZ_Factor"],
                "HAZ Corrosion Factor",
                LeaveOneGroupOut(),
                groups=groups,
                log=True
            )

            evaluate(
                wt[wf],
                wt["WM_Factor"],
                "Weld Metal Corrosion Factor",
                LeaveOneGroupOut(),
                groups=groups,
                log=True
            )

        st.warning(
            "Model selection is exploratory. "
            "The combined hybrid model has not "
            "been independently validated."
        )


# PAGE 3: EXPERIMENTAL DATA
elif page == "Experimental Data":

    st.title("Experimental Database")

    a, b, c = st.columns(3)

    a.metric(
        "General Corrosion Samples",
        len(general)
    )

    b.metric(
        "Weld Measurements",
        len(weld)
    )

    c.metric(
        "Weld Training Conditions",
        len(wt)
    )

    st.subheader("General Corrosion Dataset")
    st.dataframe(general)

    st.subheader("Weld Corrosion Dataset")
    st.dataframe(weld)

    st.subheader("Derived Weld Factors")
    st.dataframe(wt)

    st.info(
        "Questionable measurements from Table 4.2 "
        "are excluded from model training."
    )

    st.subheader("References")

    st.markdown("""
    **General corrosion dataset**

    Prediction of Internal Corrosion in Gas Gathering
    Pipelines Using an Integrated Machine Learning
    Approach (2026), Table 5.

    https://doi.org/10.1016/j.ijoes.2026.101446

    **Weld corrosion dataset**

    Kan Sze Wei (2012). The Effect of Preferential
    Weld Corrosion Study in CO2 Capture Plant at PFK.
    Universiti Teknologi PETRONAS, Tables 4.1–4.5.

    https://utpedia.utp.edu.my/5512/
    """)


# PAGE 4: METHODOLOGY
elif page == "Methodology":

    st.title("Model Methodology")

    st.header("Hybrid Machine Learning Framework")

    st.markdown("""
    The tool combines two Ridge Regression models:

    - Model 1 estimates general uniform corrosion.
    - Model 2 estimates relative weld corrosion factors.
    - General corrosion is used as a proxy for BM.
    """)

    st.latex(
        r"CR_{HAZ}=CR_{BM}\times F_{HAZ}"
    )

    st.latex(
        r"CR_{WM}=CR_{BM}\times F_{WM}"
    )

    st.header("Model Selection")

    st.write("""
    Ridge Regression was selected based on
    exploratory cross-validation comparisons
    against Linear Regression and Random Forest.

    Log transformation was applied to weld
    corrosion factors to reduce sensitivity
    to large ratios.
    """)

    st.header("Scientific Limitations")

    st.markdown("""
    - Small experimental datasets.
    - Limited predictive performance.
    - Negative cross-validated R² for weld factors.
    - Weld experiments were conducted at 50°C,
      3% NaCl, 1 bar CO₂ and stagnant conditions.
    - Transfer of weld factors to different
      operating conditions remains unvalidated.
    - No independent validation of the hybrid model.
    - Not suitable for industrial design or
      pipeline integrity decisions.
    """)

    st.header("Future Improvements")

    st.markdown("""
    - Collect additional weld-specific data.
    - Include different steel grades.
    - Include microstructure and filler chemistry.
    - Validate against independent experiments.
    """)

st.divider()
st.caption(
    "WeldCor AI | KFUPM | ME 472 "
    "| Academic Research Prototype"
)
