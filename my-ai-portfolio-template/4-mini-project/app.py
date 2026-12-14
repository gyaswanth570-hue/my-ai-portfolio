import json
import os
import re
from datetime import date

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

st.set_page_config(
    page_title="AI Weather Advisory",
    page_icon="🌦️",
    layout="wide",
)

REQUIRED_COLUMNS = [
    "date",
    "location",
    "temp_max_c",
    "temp_min_c",
    "rain_mm",
    "humidity_pct",
    "wind_kmph",
]
NUMERIC_COLUMNS = [
    "temp_max_c",
    "temp_min_c",
    "rain_mm",
    "humidity_pct",
    "wind_kmph",
]
HEAVY_RAIN_MM = 64.5
HIGH_TEMP_C = 40.0

st.title("🌦️ AI Weather Summary & Advisory")
st.caption(
    "Upload daily weather data to view weekly summaries, identify extreme "
    "weather days, and generate AI-powered advisories."
)


def get_groq_client():
    """Read the API key from the environment or Streamlit secrets."""
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        try:
            api_key = st.secrets.get("GROQ_API_KEY", "").strip()
        except Exception:
            api_key = ""
    return Groq(api_key=api_key) if api_key else None


def validate_and_prepare(uploaded_file):
    """Load, validate, and prepare the uploaded CSV."""
    try:
        data = pd.read_csv(uploaded_file)
    except pd.errors.EmptyDataError:
        raise ValueError("The uploaded CSV is empty.")
    except Exception as exc:
        raise ValueError(f"Could not read this CSV file: {exc}")

    if data.empty:
        raise ValueError("The uploaded CSV has no data rows.")

    # Ignore accidental spaces in column names.
    data.columns = [str(column).strip() for column in data.columns]
    missing = [column for column in REQUIRED_COLUMNS if column not in data.columns]
    if missing:
        raise ValueError(
            "Missing required column(s): "
            + ", ".join(missing)
            + ". Please use the required weather CSV format."
        )

    data = data[REQUIRED_COLUMNS].copy()
    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    if data["date"].isna().any():
        bad_rows = (data.index[data["date"].isna()] + 2).tolist()[:8]
        raise ValueError(
            "Some date values are invalid. Check CSV row(s): "
            + ", ".join(map(str, bad_rows))
        )

    data["location"] = data["location"].astype("string").str.strip()
    if data["location"].isna().any() or (data["location"] == "").any():
        raise ValueError("The location column contains blank values.")

    for column in NUMERIC_COLUMNS:
        data[column] = pd.to_numeric(data[column], errors="coerce")
        if data[column].isna().any():
            raise ValueError(
                f"Column '{column}' contains blank or non-numeric values."
            )

    if (data["rain_mm"] < 0).any():
        raise ValueError("Rainfall (rain_mm) cannot be negative.")
    if ((data["humidity_pct"] < 0) | (data["humidity_pct"] > 100)).any():
        raise ValueError("Humidity (humidity_pct) must be between 0 and 100.")
    if (data["temp_min_c"] > data["temp_max_c"]).any():
        raise ValueError("Found rows where minimum temperature exceeds maximum temperature.")

    data["heavy_rain"] = data["rain_mm"] > HEAVY_RAIN_MM
    data["high_heat"] = data["temp_max_c"] > HIGH_TEMP_C
    data["week_start"] = data["date"].dt.to_period("W-SUN").dt.start_time
    data["week_label"] = data["week_start"].dt.strftime("%d %b %Y")
    return data.sort_values(["location", "date"]).reset_index(drop=True)


def weekly_summary(data):
    return (
        data.groupby(["location", "week_start"], as_index=False)
        .agg(
            days=("date", "count"),
            avg_max_temp_c=("temp_max_c", "mean"),
            avg_min_temp_c=("temp_min_c", "mean"),
            total_rain_mm=("rain_mm", "sum"),
            avg_humidity_pct=("humidity_pct", "mean"),
            avg_wind_kmph=("wind_kmph", "mean"),
            heavy_rain_days=("heavy_rain", "sum"),
            high_heat_days=("high_heat", "sum"),
        )
        .sort_values(["location", "week_start"])
    )


def make_fallback_advisories(data):
    """Rule-based advisories used if the Groq API is unavailable."""
    rows = []
    for _, row in data.iterrows():
        rain = row["rain_mm"]
        hot = row["temp_max_c"] > HIGH_TEMP_C
        heavy = rain > HEAVY_RAIN_MM

        if heavy:
            irrigation = "Avoid irrigation; the soil may already be saturated. Check drainage."
        elif rain >= 5:
            irrigation = "Check soil moisture before irrigating; rainfall may be sufficient."
        else:
            irrigation = "Check soil moisture and irrigate if the crop needs water."

        if heavy or hot:
            spraying = "Postpone spraying; wait for safer weather and follow the product label."
        elif row["wind_kmph"] >= 15:
            spraying = "Avoid spraying in strong wind to reduce spray drift."
        else:
            spraying = "Spraying may be considered in calm, dry conditions; follow the product label."

        if hot:
            outdoor = "Avoid strenuous outdoor work during the hottest hours; take shade and water breaks."
        elif heavy:
            outdoor = "Limit outdoor work during heavy rain; watch for waterlogging and slippery areas."
        else:
            outdoor = "Outdoor work can proceed with normal weather precautions."

        rows.append(
            {
                "date": row["date"].strftime("%Y-%m-%d"),
                "irrigation": irrigation,
                "spraying": spraying,
                "outdoor_work": outdoor,
            }
        )
    return rows


def extract_json(text):
    """Extract JSON from a model response, including fenced responses."""
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.I)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.S)
        if match:
            return json.loads(match.group(0))
        raise ValueError("The AI response was not valid JSON.")


def generate_ai_advice(client, data, language, model):
    records = []
    for _, row in data.iterrows():
        records.append(
            {
                "date": row["date"].strftime("%Y-%m-%d"),
                "temp_max_c": round(float(row["temp_max_c"]), 1),
                "temp_min_c": round(float(row["temp_min_c"]), 1),
                "rain_mm": round(float(row["rain_mm"]), 1),
                "humidity_pct": round(float(row["humidity_pct"]), 1),
                "wind_kmph": round(float(row["wind_kmph"]), 1),
                "heavy_rain_flag": bool(row["heavy_rain"]),
                "high_heat_flag": bool(row["high_heat"]),
            }
        )

    prompt = f"""
You are a careful agricultural weather advisory assistant.
Analyze the daily weather records for location: {data['location'].iloc[0]}.

Return ONLY valid JSON with this exact structure:
{{
  "weekly_summary": "A concise, useful summary of the week's weather for this location.",
  "advisories": [
    {{
      "date": "YYYY-MM-DD",
      "irrigation": "Practical irrigation advisory",
      "spraying": "Practical crop spraying advisory",
      "outdoor_work": "Practical outdoor work advisory",
      "regional_translation": "Translate all three advisories into {language}. Clearly label irrigation, spraying, and outdoor work."
    }}
  ]
}}

Rules:
- Include exactly one advisory for every input date, in the same order.
- Use the supplied heavy_rain_flag (>64.5 mm) and high_heat_flag (>40 °C).
- Explain relevant risks without exaggerating or claiming certainty.
- Consider rainfall, heat, humidity, and wind when giving advice.
- For spraying, mention checking the pesticide label and local conditions.
- Do not invent crop type, soil type, or forecast information.
- Write the weekly_summary in English.
- regional_translation must be in {language}; do not leave it in English.
- Return JSON only, with no Markdown fences.

Weather records:
{json.dumps(records, ensure_ascii=False)}
"""

    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": "You produce cautious, practical weather summaries and advisories. Output valid JSON only.",
            },
            {"role": "user", "content": prompt},
        ],
        temperature=0.3,
        max_tokens=3500,
        response_format={"type": "json_object"},
    )
    return extract_json(response.choices[0].message.content)


def draw_temperature_chart(data):
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=data["date"],
            y=data["temp_max_c"],
            mode="lines+markers",
            name="Maximum temperature",
            line=dict(width=2),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=data["date"],
            y=data["temp_min_c"],
            mode="lines+markers",
            name="Minimum temperature",
            line=dict(width=2, dash="dot"),
        )
    )
    hot_days = data[data["high_heat"]]
    if not hot_days.empty:
        fig.add_trace(
            go.Scatter(
                x=hot_days["date"],
                y=hot_days["temp_max_c"],
                mode="markers",
                name="High heat (>40 °C)",
                marker=dict(symbol="x", size=13, color="red"),
            )
        )
    fig.add_hline(
        y=HIGH_TEMP_C,
        line_dash="dash",
        annotation_text="40 °C heat threshold",
    )
    fig.update_layout(
        title="Daily temperature",
        xaxis_title="Date",
        yaxis_title="Temperature (°C)",
        hovermode="x unified",
        legend_title="Series",
    )
    return fig


def draw_rainfall_chart(data):
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=data["date"],
            y=data["rain_mm"],
            name="Rainfall",
            marker_color="#4C9BE8",
        )
    )
    heavy_days = data[data["heavy_rain"]]
    if not heavy_days.empty:
        fig.add_trace(
            go.Scatter(
                x=heavy_days["date"],
                y=heavy_days["rain_mm"],
                mode="markers",
                name="Heavy rain (>64.5 mm)",
                marker=dict(symbol="diamond", size=13, color="red"),
            )
        )
    fig.add_hline(
        y=HEAVY_RAIN_MM,
        line_dash="dash",
        annotation_text="64.5 mm heavy-rain threshold",
    )
    fig.update_layout(
        title="Daily rainfall",
        xaxis_title="Date",
        yaxis_title="Rainfall (mm)",
        hovermode="x unified",
    )
    return fig


with st.sidebar:
    st.header("⚙️ Settings")
    language = st.selectbox(
        "Regional language for advisories",
        [
            "Telugu",
            "Tamil",
            "Hindi",
            "Kannada",
            "Malayalam",
            "Marathi",
            "Bengali",
            "Gujarati",
            "Punjabi",
            "Odia",
        ],
        index=0,
    )
    model_name = st.text_input(
        "Groq model",
        value=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
        help="You can change this to another model available in your Groq account.",
    )

uploaded_file = st.file_uploader("Upload your weather CSV file", type=["csv"])

if uploaded_file is None:
    st.info(
        "Upload a CSV containing: "
        + ", ".join(REQUIRED_COLUMNS)
        + "."
    )
    st.stop()

try:
    weather = validate_and_prepare(uploaded_file)
except ValueError as error:
    st.error(str(error))
    st.stop()

st.subheader("1. Uploaded data preview")
st.dataframe(weather, use_container_width=True, hide_index=True)

locations = sorted(weather["location"].dropna().unique().tolist())
selected_location = st.selectbox("Choose location", locations)
location_data = weather[weather["location"] == selected_location].copy()

week_options = (
    location_data[["week_start", "week_label"]]
    .drop_duplicates()
    .sort_values("week_start")
)
week_labels = week_options["week_label"].tolist()
selected_week_label = st.selectbox("Choose week (Monday–Sunday)", week_labels)
selected_week_start = week_options.loc[
    week_options["week_label"] == selected_week_label, "week_start"
].iloc[0]
week_data = location_data[location_data["week_start"] == selected_week_start].copy()

st.subheader("2. Weekly weather summary")
weekly = weekly_summary(week_data)
summary_row = weekly.iloc[0]

metric_cols = st.columns(4)
metric_cols[0].metric("Average max temperature", f"{summary_row['avg_max_temp_c']:.1f} °C")
metric_cols[1].metric("Total rainfall", f"{summary_row['total_rain_mm']:.1f} mm")
metric_cols[2].metric("Heavy-rain days", int(summary_row["heavy_rain_days"]))
metric_cols[3].metric("High-heat days", int(summary_row["high_heat_days"]))

with st.expander("View weekly statistics", expanded=True):
    display_weekly = weekly.rename(
        columns={
            "location": "Location",
            "week_start": "Week starts",
            "days": "Days recorded",
            "avg_max_temp_c": "Avg max temp (°C)",
            "avg_min_temp_c": "Avg min temp (°C)",
            "total_rain_mm": "Total rain (mm)",
            "avg_humidity_pct": "Avg humidity (%)",
            "avg_wind_kmph": "Avg wind (km/h)",
            "heavy_rain_days": "Heavy-rain days",
            "high_heat_days": "High-heat days",
        }
    )
    st.dataframe(display_weekly, use_container_width=True, hide_index=True)

st.subheader("3. Weather charts")
chart_left, chart_right = st.columns(2)
with chart_left:
    st.plotly_chart(draw_temperature_chart(week_data), use_container_width=True)
with chart_right:
    st.plotly_chart(draw_rainfall_chart(week_data), use_container_width=True)

st.subheader("4. AI weekly summary and day-wise advisories")
client = get_groq_client()
if client is None:
    st.warning(
        "Groq API key not found. Add GROQ_API_KEY to your .env file and restart "
        "Streamlit. Rule-based English advisories are shown below in the meantime."
    )
    ai_result = {
        "weekly_summary": (
            f"For {selected_location}, the selected week recorded "
            f"{summary_row['total_rain_mm']:.1f} mm total rainfall, an average "
            f"maximum temperature of {summary_row['avg_max_temp_c']:.1f} °C, "
            f"{int(summary_row['heavy_rain_days'])} heavy-rain day(s), and "
            f"{int(summary_row['high_heat_days'])} high-heat day(s)."
        ),
        "advisories": make_fallback_advisories(week_data),
    }
else:
    if st.button("✨ Generate AI summary and advisories", type="primary"):
        with st.spinner("Groq is analyzing this week's weather..."):
            try:
                ai_result = generate_ai_advice(
                    client, week_data, language, model_name.strip()
                )
                st.session_state["weather_ai_result"] = ai_result
                st.session_state["weather_ai_key"] = (
                    selected_location,
                    str(selected_week_start.date()),
                    language,
                    model_name.strip(),
                )
                st.success("AI weather analysis generated.")
            except Exception as exc:
                st.error(f"Could not generate the AI response: {exc}")
                st.info("Showing rule-based English advisories as a fallback.")
                st.session_state["weather_ai_result"] = {
                    "weekly_summary": (
                        f"AI generation failed. The week recorded "
                        f"{summary_row['total_rain_mm']:.1f} mm rainfall and an "
                        f"average maximum temperature of "
                        f"{summary_row['avg_max_temp_c']:.1f} °C."
                    ),
                    "advisories": make_fallback_advisories(week_data),
                }
                st.session_state["weather_ai_key"] = (
                    selected_location,
                    str(selected_week_start.date()),
                    language,
                    model_name.strip(),
                )

    expected_key = (
        selected_location,
        str(selected_week_start.date()),
        language,
        model_name.strip(),
    )
    if st.session_state.get("weather_ai_key") != expected_key:
        st.info("Click **Generate AI summary and advisories** to run Groq for this week.")
        ai_result = None
    else:
        ai_result = st.session_state.get("weather_ai_result")

if ai_result:
    st.markdown("**Weekly summary**")
    st.write(ai_result.get("weekly_summary", "No weekly summary was returned."))

    advisory_rows = ai_result.get("advisories", [])
    advisory_df = pd.DataFrame(advisory_rows)
    if not advisory_df.empty:
        if "date" in advisory_df.columns:
            advisory_df["date"] = pd.to_datetime(
                advisory_df["date"], errors="coerce"
            ).dt.strftime("%Y-%m-%d")
        st.markdown(f"**Day-wise advisories and {language} translation**")
        st.dataframe(advisory_df, use_container_width=True, hide_index=True)
        st.download_button(
            "⬇️ Download advisories as CSV",
            data=advisory_df.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"{selected_location.replace(' ', '_')}_advisories.csv",
            mime="text/csv",
        )
    else:
        st.warning("The AI response did not contain any day-wise advisories.")

st.subheader("5. Flagged weather days")
flagged = week_data[week_data["heavy_rain"] | week_data["high_heat"]].copy()
if flagged.empty:
    st.success("No heavy-rain or high-heat days were found in this week.")
else:
    flagged["weather_flag"] = flagged.apply(
        lambda row: ", ".join(
            flag
            for flag, active in [
                ("Heavy rain (>64.5 mm)", row["heavy_rain"]),
                ("High heat (>40 °C)", row["high_heat"]),
            ]
            if active
        ),
        axis=1,
    )
    st.dataframe(
        flagged[
            [
                "date",
                "temp_max_c",
                "temp_min_c",
                "rain_mm",
                "humidity_pct",
                "wind_kmph",
                "weather_flag",
            ]
        ],
        use_container_width=True,
        hide_index=True,
    )

st.caption(
    "Thresholds: heavy rain is rainfall greater than 64.5 mm/day; high heat is "
    "maximum temperature greater than 40 °C. Advisories are general guidance, "
    "not a substitute for local agricultural or weather-authority advice."
)
