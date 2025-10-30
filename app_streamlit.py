# app_streamlit.py
# Run: streamlit run app_streamlit.py

import os
import streamlit as st
import pandas as pd
import plotly.express as px
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, split, to_date, trim, lit
from pyspark.ml import PipelineModel
from pyspark.ml.feature import FeatureHasher

# -------------------------
# Helpers: cached Spark + model loaders
# -------------------------
@st.cache_resource
def get_spark():
    # Keep configuration minimal for local use
    spark = SparkSession.builder \
        .appName("GunViolenceStreamlitApp") \
        .config("spark.sql.shuffle.partitions", "8") \
        .getOrCreate()
    return spark

@st.cache_resource
def load_pipeline(path: str):
    if not os.path.exists(path):
        return None
    return PipelineModel.load(path)

# -------------------------
# Paths (adjust if necessary)
# -------------------------
BASE = os.getcwd()  # run from /home/sushiii/bigdata
MODEL_KILLED_PATH = os.path.join(BASE, "models", "model_victims_killed_spark")
MODEL_INJURED_PATH = os.path.join(BASE, "models", "model_victims_injured_spark")
TRENDS_CSV = os.path.join(BASE, "data", "gun_deaths.csv")
RAW_CSV = os.path.join(BASE, "data", "mass_shootings.csv")  # optional, for extra consistency

# -------------------------
# Init
# -------------------------
spark = get_spark()
model_killed = load_pipeline(MODEL_KILLED_PATH)
model_injured = load_pipeline(MODEL_INJURED_PATH)

st.set_page_config(page_title="Gun Violence Explorer", layout="wide")
st.title("Gun Violence Explorer — Predictions & Visualizations")

# Sidebar: mode toggle
mode = st.sidebar.radio("Mode", ["Prediction", "Visualisation"])

# --- PREDICTION MODE ---
if mode == "Prediction":
    st.header("Prediction mode — enter case data to get predictions")
    st.info("Fill the form and click Predict. The saved Spark pipelines will be used to transform inputs and produce predictions.")

    # Build form for user input
    with st.form("predict_form"):
        c1, c2 = st.columns(2)
        with c1:
            state = st.selectbox("State", options=[
    "Alabama", "Alaska", "Arizona", "Arkansas", "California", "Colorado", "Connecticut",
    "Delaware", "Florida", "Georgia", "Hawaii", "Idaho", "Illinois", "Indiana",
    "Iowa", "Kansas", "Kentucky", "Louisiana", "Maine", "Maryland", "Massachusetts",
    "Michigan", "Minnesota", "Mississippi", "Missouri", "Montana", "Nebraska",
    "Nevada", "New Hampshire", "New Jersey", "New Mexico", "New York",
    "North Carolina", "North Dakota", "Ohio", "Oklahoma", "Oregon", "Pennsylvania",
    "Rhode Island", "South Carolina", "South Dakota", "Tennessee", "Texas", "Utah",
    "Vermont", "Virginia", "Washington", "West Virginia", "Wisconsin", "Wyoming",
    "District of Columbia"
] )  # small list; you can type any value
            city = st.text_input("City / County", value="Unknown City")
            lat = st.text_input("Latitude", value="0.0")
            lon = st.text_input("Longitude", value="0.0")
        with c2:
            incident_characteristics = st.text_input(
                "Incident characteristics (comma-separated)",
                value="Shot - Wounded/Injured"
            )
            extra_note = st.text_area("Optional note (not used by model)", value="", placeholder="Optional metadata")
        submitted = st.form_submit_button("Predict")


    if submitted:
        try:
            lat_f = float(lat)
            lon_f = float(lon)
        except Exception:
            st.error("Latitude/Longitude must be numeric.")
            st.stop()

        # Create one-row Spark DataFrame from user input
        row = pd.DataFrame([{
            "state": state,
            "city_or_county": city,
            "incident_characteristics": incident_characteristics,
            "latitude": lat_f,
            "longitude": lon_f
        }])
        sdf = spark.createDataFrame(row)

        # ✅ Recreate preprocessing steps from training
        # 1️⃣ Tokenize incident_characteristics into array
        sdf = sdf.withColumn(
            "incident_characteristics_array",
            split(trim(col("incident_characteristics")), ",\\s*")
        )


        results = {}

    
        # Run killed model
        
        if model_killed is None:
            st.warning("Victims_killed model not found at: " + MODEL_KILLED_PATH)
        else:
            try:
                pred_df = model_killed.transform(sdf)
                # prediction column name should be 'prediction'
                val = pred_df.select("prediction").collect()[0][0]
                results["victims_killed_pred"] = float(val) if val is not None else None
            except Exception as e:
                st.error(f"Error running victims_killed model: {e}")
                results["victims_killed_pred"] = None
            
        # Run injured model
        if model_injured is None:
            st.warning("Victims_injured model not found at: " + MODEL_INJURED_PATH)
        else:
            try:
                pred_df = model_injured.transform(sdf)
                val = pred_df.select("prediction").collect()[0][0]
                results["victims_injured_pred"] = float(val) if val is not None else None
            except Exception as e:
                st.error(f"Error running victims_injured model: {e}")
                results["victims_injured_pred"] = None

    # Display results
        st.subheader("Predicted outcomes (one-row input)")
        st.write("Input:")
        st.json(row.to_dict(orient="records")[0])

        st.write("---")
        st.write("Predictions:")

        # Round values safely
        killed_pred_raw = results.get("victims_killed_pred", None)
        injured_pred_raw = results.get("victims_injured_pred", None)

        killed_pred_rounded = round(killed_pred_raw) if killed_pred_raw is not None else None
        injured_pred_rounded = round(injured_pred_raw) if injured_pred_raw is not None else None

        col1, col2 = st.columns(2)
        with col1:
            st.metric(
                "Predicted victims killed (raw)", 
                f"{killed_pred_raw if killed_pred_raw is not None else 'n/a'}"
            )
            st.metric(
                "Final (rounded) prediction", 
                f"{killed_pred_rounded if killed_pred_rounded is not None else 'n/a'}"
            )

        with col2:
            st.metric(
                "Predicted victims injured (raw)", 
                f"{injured_pred_raw if injured_pred_raw is not None else 'n/a'}"
            )
            st.metric(
                "Final (rounded) prediction", 
                f"{injured_pred_rounded if injured_pred_rounded is not None else 'n/a'}"
            )

        st.info("Predictions are rounded using standard mathematical rules.")
# --- VISUALISATION MODE ---
else:
    st.header("Visualisation mode — interactive plots from the weekly trends dataset")

    if not os.path.exists(TRENDS_CSV):
        st.error(f"Trends CSV not found at {TRENDS_CSV}. Place the dataset there and reload.")
        st.stop()

    # Load trends CSV with Spark (we only collect small aggregated pieces)
    df_trend = spark.read.csv(TRENDS_CSV, header=True, inferSchema=True)

    # Ensure column types: parse week_date -> date if possible
    if "week_date" in df_trend.columns:
        # week_date format example: 11/21/2016 -> parse
        df_trend = df_trend.withColumn("week_date_parsed", to_date(col("week_date"), "M/d/yyyy"))
    else:
        st.error("Expected column 'week_date' in trends CSV")
        st.stop()

    # Sidebar controls for visualization
    st.sidebar.subheader("Visualization controls")
    cities = [r[0] for r in df_trend.select("city_or_county").distinct().limit(10000).toPandas().values]
    selected_city = st.sidebar.selectbox("Choose city for time series", options=sorted(cities), index=0)
    top_n = st.sidebar.slider("Top N cities to show (by avg victims)", 5, 50, 10)
    year_min = st.sidebar.number_input("Year min for filtering (e.g. 2014)", value=2014, step=1)
    year_max = st.sidebar.number_input("Year max for filtering (e.g. 2025)", value=2025, step=1)

    # 1) City-level time series (actual and trend)
    city_df = df_trend.filter(col("city_or_county") == selected_city) \
        .select("week_date_parsed", "k_plus_i", "k_plus_i_trend", "victims_killed", "victims_killed_trend") \
        .orderBy("week_date_parsed")
    city_pd = city_df.toPandas()
    if not city_pd.empty:
        fig = px.line(city_pd, x="week_date_parsed", y="k_plus_i", title=f"Weekly victims — {selected_city}", labels={"week_date_parsed":"week_date"})
        if "k_plus_i_trend" in city_pd.columns:
            fig.add_scatter(x=city_pd["week_date_parsed"], y=city_pd["k_plus_i_trend"], mode="lines", name="Trend", line=dict(color="orange", width=2))
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("No rows for selected city.")

    # 2) Top-N cities by average victims_killed over chosen years (bar chart)
    df_year_filtered = df_trend.withColumn("year", col("week_date_parsed").substr(1,4).cast("int")) \
        .filter((col("year") >= year_min) & (col("year") <= year_max))

    city_avg = df_year_filtered.groupBy("city_or_county") \
        .agg({"k_plus_i": "avg", "victims_killed": "avg"}) \
        .withColumnRenamed("avg(k_plus_i)", "avg_k_plus_i") \
        .withColumnRenamed("avg(victims_killed)", "avg_victims_killed") \
        .orderBy(col("avg_k_plus_i").desc())

    top_cities_pd = city_avg.limit(top_n).toPandas()
    if not top_cities_pd.empty:
        fig2 = px.bar(top_cities_pd, x="city_or_county", y="avg_k_plus_i", title=f"Top {top_n} cities by avg weekly victims [{year_min}-{year_max}]")
        fig2.update_layout(xaxis_tickangle=-45)
        st.plotly_chart(fig2, use_container_width=True)

    # 3) Scatter Actual vs Trend (all cities) for k_plus_i
    scatter_df = df_trend.select("k_plus_i", "k_plus_i_trend").dropna()
    scatter_pd = scatter_df.toPandas()
    if not scatter_pd.empty:
        fig3 = px.scatter(scatter_pd, x="k_plus_i_trend", y="k_plus_i", trendline="ols",
                          title="Actual k+i vs Trend (all records)")
        fig3.data[1].line.color = "red"  # trendline is usually trace 1 (trace 0 = scatter points)
        fig3.data[1].line.width = 2      # optional: make it thicker for visibility
        st.plotly_chart(fig3, use_container_width=True)

    # 4) Heatmap: city vs year average (top 30 cities)
    heat_pd = city_avg.limit(30).select("city_or_county", "avg_k_plus_i").toPandas()
    if not heat_pd.empty:
        st.subheader("Top 30 cities (by average victims)")
        st.dataframe(heat_pd)

    st.markdown("---")
    st.caption("Plots generated with Spark aggregations and Plotly visualization.")

# -------------------------
# Stop (Streamlit will handle process lifecycle)
# -------------------------
