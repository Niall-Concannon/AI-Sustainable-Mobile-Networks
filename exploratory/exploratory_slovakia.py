"""
Mobile network energy dashboard.

Main dataset: Dataset_01 (one CSV per radio band, LTE 2100 and NR 1800, with one row per
base station, sector and 15-minute reading).
Data comes from the sidebar upload (one or both CSV files), then from any CSV files found
in a "data" folder next to this file (or one level up).

The app works at base-station (site) level. Each reading is one site at one timestamp, built
from all of its sectors and both bands:
  Energy  = radio unit energy (summed over sectors) + baseband energy (once per site)
  load    = share of radio resources in use (RB utilization), averaged over sectors and bands, 0 to 1
  Traffic = downlink + uplink data volume, summed over sectors and bands
  Users   = RRC users (connected users), summed over sectors and bands
"""
from functools import reduce
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

st.set_page_config(page_title="Mobile Network Energy Dashboard", layout="wide")

# Folders searched for the dataset when nothing is uploaded.
DATA_DIRS = [Path(__file__).parent / "data", Path(__file__).parent.parent / "data"]
# Columns the app works with after the two band files have been combined.
REQUIRED = ["Time", "BS", "Energy", "load", "Traffic", "Users"]

# Column names used in the raw Dataset_01 files. Each band file has the same columns with
# a "4G " or "5G " prefix on the radio measurements.
KEYS = ["Base station", "Sector", "Timestamp"]
RADIO, BASEBAND = "Radio unit energy consumption", "Baseband energy consumption"
BANDS = ["4G", "5G"]
TIME_FORMAT = "%Y-%m-%d %H:%M:%S"
# A gap longer than this between two readings breaks the line in time charts, so the
# chart does not draw a misleading straight line across missing days.
GAP = pd.Timedelta("3h")
# Used to label the heatmap (pandas numbers Monday as 0).
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
# Labels for the five equal-sized groups used in the band charts.
LOAD_LEVELS = ["Very quiet", "Quiet", "Medium", "Busy", "Very busy"]
TRAFFIC_LEVELS = ["Lowest", "Low", "Medium", "High", "Highest"]
# Hours compared to guess urban or rural (the end hour is not included).
DAY_HOURS = list(range(9, 17))
EVENING_HOURS = list(range(18, 23))
PERIOD_NAMES = {"Daytime load": f"Daytime ({DAY_HOURS[0]:02d}:00 to {DAY_HOURS[-1] + 1:02d}:00)",
                "Evening load": f"Evening ({EVENING_HOURS[0]:02d}:00 to {EVENING_HOURS[-1] + 1:02d}:00)"}
LOCATION_TYPES = ["Urban-like", "Rural-like", "Unclear"]
LOCATION_COLORS = {"Urban-like": "#1f77b4", "Rural-like": "#2ca02c", "Unclear": "#9e9e9e"}


# Data
def band_of(raw, name):
    """Work out which band a file holds from its column names (4G or 5G)."""
    for band in BANDS:
        if f"{band} RB utilization" in raw.columns:
            return band
    raise ValueError(f"{name}: no 4G or 5G radio columns found")


def tidy_band(raw, band):
    """Keep the columns the app needs from one band file and give them common names."""
    out = raw[KEYS + [RADIO, BASEBAND]].copy()
    out["Timestamp"] = pd.to_datetime(out["Timestamp"], format=TIME_FORMAT, errors="coerce")
    for col in [RADIO, BASEBAND]:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    rb = pd.to_numeric(raw[f"{band} RB utilization"], errors="coerce")
    traffic = (pd.to_numeric(raw[f"{band} data volume DL"], errors="coerce")
               + pd.to_numeric(raw[f"{band} data volume UL"], errors="coerce"))
    # In the raw data RB utilization is blank exactly when there was no traffic at all,
    # so a blank means an idle cell (0), not an unknown value.
    out[f"rb_{band}"] = rb.mask(rb.isna() & (traffic == 0), 0)
    out[f"traffic_{band}"] = traffic
    out[f"users_{band}"] = pd.to_numeric(raw[f"{band} RRC users"], errors="coerce")
    return out


def combine(frames):
    """Join the band files and turn sector rows into one row per base station and timestamp."""
    # The energy columns are identical in both band files (the radio unit and baseband are
    # shared by the bands), so take them once. Adding the bands would double count energy.
    energy = (pd.concat([f[KEYS + [RADIO, BASEBAND]] for f in frames])
              .groupby(KEYS, as_index=False).first())
    bands = [f.drop(columns=[RADIO, BASEBAND]) for f in frames]
    sectors = reduce(lambda a, b: a.merge(b, on=KEYS, how="outer"), bands)
    sectors = energy.merge(sectors, on=KEYS, how="left")

    # Per sector: load is the average of the bands, traffic and users are added up.
    rb_cols = [c for c in sectors if c.startswith("rb_")]
    sectors["load"] = sectors[rb_cols].mean(axis=1) / 100
    sectors["Traffic"] = sectors[[c for c in sectors if c.startswith("traffic_")]].sum(axis=1, min_count=1)
    sectors["Users"] = sectors[[c for c in sectors if c.startswith("users_")]].sum(axis=1, min_count=1)
    # A few readings have no energy values at all, so they cannot be used.
    sectors = sectors.dropna(subset=[RADIO, BASEBAND])

    # Per site: radio energy is added up over sectors, but the baseband is shared by the
    # whole site and is repeated on every sector row, so it is only counted once.
    site = (sectors.groupby(["Base station", "Timestamp"])
            .agg(Radio=(RADIO, "sum"), Baseband=(BASEBAND, "mean"), load=("load", "mean"),
                 Traffic=("Traffic", "sum"), Users=("Users", "sum"), n_sectors=("Sector", "nunique"))
            .reset_index().rename(columns={"Base station": "BS", "Timestamp": "Time"}))
    # Drop readings where a sector is missing, because the site total would look too low.
    site = site[site["n_sectors"] == site.groupby("BS")["n_sectors"].transform("max")]
    site["Energy"] = site["Radio"] + site["Baseband"]
    return site.drop(columns="n_sectors")


def clean(raw):
    """Convert types, drop incomplete rows and add time features."""
    df = raw.copy()
    df["Time"] = pd.to_datetime(df["Time"], errors="coerce")
    for col in ["Energy", "Radio", "Baseband", "load", "Traffic", "Users"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    # Drop rows with missing or invalid values and sort by time so the charts line up.
    df = df.dropna(subset=REQUIRED).sort_values("Time").reset_index(drop=True)
    df["hour"] = df["Time"].dt.hour
    df["dow"] = df["Time"].dt.dayofweek
    # Readings are every 15 minutes, so use the time of day in hours with a fraction.
    df["tod"] = df["hour"] + df["Time"].dt.minute / 60
    # Time of day and day of week repeat in a cycle (23:45 is right next to 00:00). Sine and
    # cosine encoding lets the model see that, which plain numbers would not.
    for name, period in [("tod", 24), ("dow", 7)]:
        df[f"{name}_sin"] = np.sin(2 * np.pi * df[name] / period)
        df[f"{name}_cos"] = np.cos(2 * np.pi * df[name] / period)
    return df


def default_files():
    """Find the dataset files in the data folder."""
    for folder in DATA_DIRS:
        found = sorted(folder.rglob("*.csv")) if folder.exists() else []
        if found:
            return [(p.name, p.read_bytes()) for p in found]
    return []


@st.cache_data(show_spinner="Loading data...")
def load_data(uploaded):
    # Priority: uploaded files, then the data folder. The bytes are passed in (not file
    # objects) so Streamlit can cache the result.
    files, source = (uploaded, "Uploaded files") if uploaded else (default_files(), "data folder")
    frames = []
    for name, content in files:
        raw = pd.read_csv(BytesIO(content))
        frames.append(tidy_band(raw, band_of(raw, name)))
    if not frames:
        raise ValueError("No dataset found. Upload the Dataset_01 CSV files in the sidebar, "
                         "or put them in a 'data' folder next to app.py.")
    bands = sorted(c[3:] for c in pd.concat(frames).filter(like="rb_").columns)
    return clean(combine(frames)), f"{source} ({', '.join(bands)})"


# Helpers
def sorted_stations(series):
    # Sort by name length first so B_2 comes before B_10 (alphabetical order would put B_10 first).
    return sorted(series.unique(), key=lambda s: (len(s), s))


def kpis(items):
    """Show a row of metrics from a {label: value} dict."""
    for col, (label, value) in zip(st.columns(len(items)), items.items()):
        col.metric(label, value)


def show(fig, where=st):
    where.plotly_chart(fig, width="stretch")


def break_gaps(data):
    """Insert an empty point after every long gap so line charts do not join across missing days."""
    data = data.sort_values("Time")
    jump = data["Time"].diff() > GAP
    if not jump.any():
        return data
    breaks = data.loc[jump, ["Time"]].assign(Time=lambda d: d["Time"] - pd.Timedelta("1min"))
    return pd.concat([data, breaks]).sort_values("Time")


def time_chart(data, column, title, ylabel):
    """A simple line chart of one value over time."""
    fig = px.line(break_gaps(data), x="Time", y=column, title=title, labels={column: ylabel, "Time": ""})
    fig.update_layout(height=320)
    return fig


def band_chart(df, column, labels, title, xlabel):
    """Group readings into equal-sized bands (for example Very quiet to Very busy)
    and show the average energy used in each band."""
    # Rank first so repeated values (many readings share the same load) cannot make
    # the bands uneven or break the bin edges.
    bands = pd.qcut(df[column].rank(method="first"), len(labels), labels=labels)
    avg = df.groupby(bands, observed=True)["Energy"].mean()
    fig = px.bar(x=avg.index.astype(str), y=avg.values, title=title,
                 labels={"x": xlabel, "y": "Average energy used"})
    return fig


# Model
# Model inputs. BS_avg_energy is added in train_model and stands in for which station
# a reading came from.
FEATURES = ["load", "Traffic", "Users", "BS_avg_energy", "tod_sin", "tod_cos", "dow_sin", "dow_cos"]


def score(actual, predicted):
    # RMSE punishes large mistakes more than MAE. R2 is how much of the variation in
    # energy the model explains.
    return {"MAE": mean_absolute_error(actual, predicted),
            "RMSE": float(np.sqrt(mean_squared_error(actual, predicted))),
            "R2": r2_score(actual, predicted)}


@st.cache_data(show_spinner="Training prediction model...")
def train_model(df):
    """Train on the first 80% of the time range and test on the rest.

    Each base station is encoded as its average energy in the training data, which works
    for any number of stations.
    """
    # Split by time, not randomly. A random split would let the model train on readings
    # from the same hours it is tested on and look better than it really is. The cut-off comes
    # from the unique timestamps so every station is split at the same moment.
    split_time = np.sort(df["Time"].unique())[int(df["Time"].nunique() * 0.8)]
    train, test = df[df["Time"] < split_time], df[df["Time"] >= split_time]

    # Station averages come from the training data only. Using the test data here would
    # leak the answers into the model.
    station_mean = train.groupby("BS")["Energy"].mean()
    def encode(part):
        return part.assign(BS_avg_energy=part["BS"].map(station_mean).fillna(train["Energy"].mean()))
    train, test = encode(train), encode(test)

    model = HistGradientBoostingRegressor(max_iter=100, learning_rate=0.1, max_leaf_nodes=31, random_state=42)
    model.fit(train[FEATURES], train["Energy"])
    test = test.assign(Predicted=model.predict(test[FEATURES]))
    # Baseline that always predicts the training average, to show the model adds something.
    baseline = DummyRegressor(strategy="mean").fit(train[FEATURES], train["Energy"])

    return {"test": test, "split_time": split_time, "n_train": len(train),
            "model": score(test["Energy"], test["Predicted"]),
            "baseline": score(test["Energy"], baseline.predict(test[FEATURES]))}


def actual_vs_predicted(data, title):
    data = break_gaps(data.rename(columns={"Energy": "Actual"}))
    fig = px.line(data, x="Time", y=["Actual", "Predicted"], title=title,
                  labels={"value": "Energy used", "Time": ""})
    fig.update_traces(line_dash="dash", selector=dict(name="Predicted"))
    fig.update_layout(height=380, legend=dict(orientation="h", y=-0.2, title=""))
    return fig


# Urban or rural guess
def hourly_load(df):
    """Average busyness of every base station at every hour of the day."""
    # reindex makes sure all 24 hours exist as columns, even if the data has gaps
    return df.pivot_table(index="BS", columns="hour", values="load").reindex(columns=range(24))


def reason(level_vote, timing_vote, timing_missing):
    """Short reason for a station's label, shown in the table."""
    parts = []
    if level_vote:
        parts.append("busy overall" if level_vote > 0 else "quiet overall")
    if timing_vote:
        parts.append("busier by day" if timing_vote > 0 else "busier in the evening")
    if not parts:
        text = "No clear difference from a typical station"
    else:
        text = (" and " if level_vote * timing_vote >= 0 else " but ").join(parts).capitalize()
        if level_vote + timing_vote == 0:
            text += " (signs disagree)"
    return text + (" (no daytime or evening data)" if timing_missing else "")


def classify_stations(hourly, margin):
    """Guess whether each base station is urban-like or rural-like.

    The dataset has no location, so this is an inference from two signs. Urban stations tend
    to be busy overall and busiest in working hours. Rural stations tend to be quieter overall,
    quiet in working hours (people travel to work) and a little busier in the evening.
    """
    result = pd.DataFrame({"Overall load": hourly.mean(axis=1),
                           "Daytime load": hourly[DAY_HOURS].mean(axis=1),
                           "Evening load": hourly[EVENING_HOURS].mean(axis=1)})
    # Sign 1: how busy the station is overall compared with the typical (median) station in
    # this dataset, so the comparison adapts to whatever data is loaded.
    level = result["Overall load"] / result["Overall load"].median()
    # Sign 2: above 1 means busier by day than in the evening. A zero evening load is treated
    # as missing to avoid dividing by zero.
    timing = result["Daytime load"] / result["Evening load"].replace(0, np.nan)
    result["Overall vs typical"] = level
    result["Daytime vs evening"] = timing

    # Each sign votes +1 for urban-like, -1 for rural-like, or 0 if it is not clear enough.
    # Missing values give no vote because comparisons with NaN are always False.
    level_vote = np.select([level >= 1 + margin, level <= 1 - margin], [1, -1], default=0)
    timing_vote = np.select([timing >= 1 + margin, timing <= 1 - margin], [1, -1], default=0)
    # A label needs a lead of at least one vote. A tie, including two signs that disagree, is Unclear.
    score = level_vote + timing_vote
    result["Type"] = np.select([score > 0, score < 0], ["Urban-like", "Rural-like"], default="Unclear")
    result["Level vote"], result["Timing vote"] = level_vote, timing_vote
    result["Why"] = [reason(lv, tv, missing) for lv, tv, missing in zip(level_vote, timing_vote, timing.isna())]
    return result


def location_message(station, row):
    """Explain in plain English why one station got its label."""
    facts = []
    if row["Level vote"] > 0:
        facts.append(f"it is busier overall than most stations (average busyness {row['Overall load']:.2f})")
    elif row["Level vote"] < 0:
        facts.append(f"it is quieter overall than most stations (average busyness {row['Overall load']:.2f})")
    day, evening = row["Daytime load"], row["Evening load"]
    if row["Timing vote"] > 0:
        facts.append(f"it is busier during working hours ({day:.2f}) than in the evening ({evening:.2f})")
    elif row["Timing vote"] < 0:
        facts.append(f"it is quieter during working hours ({day:.2f}) than in the evening ({evening:.2f})")

    if row["Type"] == "Urban-like":
        text = (f"{station} looks urban-like because {' and '.join(facts)}. Town and city stations serve many "
                f"people all day, with the most use during working hours.")
    elif row["Type"] == "Rural-like":
        text = (f"{station} looks rural-like because {' and '.join(facts)}. Rural stations serve fewer people, and "
                f"many residents are away at work during the day, so use is low then and rises a little in the evening.")
    elif facts:
        text = f"It is not possible to tell for {station} because the signs disagree: {' but '.join(facts)}."
    else:
        text = (f"It is not possible to tell for {station}. Its overall busyness and its daytime and evening "
                f"pattern are all close to those of a typical station.")
    if pd.isna(row["Daytime vs evening"]):
        text += " There is not enough data for the daytime or evening hours to check its daily pattern."
    return text


def typical_day_chart(hourly, types, title):
    """Average busyness through the day for each type of station."""
    lines = {kind: hourly.loc[types.index[types["Type"] == kind]].mean()
             for kind in LOCATION_TYPES if (types["Type"] == kind).any()}
    fig = px.line(pd.DataFrame(lines).rename_axis("hour"), title=title, color_discrete_map=LOCATION_COLORS,
                  labels={"hour": "Hour of the day (0 = midnight)", "value": "Average busyness", "variable": ""})
    fig.update_traces(line_width=3)
    # Shade the two periods that the urban or rural guess compares
    fig.add_vrect(x0=DAY_HOURS[0], x1=DAY_HOURS[-1] + 1, fillcolor="grey", opacity=0.12, line_width=0,
                  annotation_text="Daytime", annotation_position="top left")
    fig.add_vrect(x0=EVENING_HOURS[0], x1=EVENING_HOURS[-1] + 1, fillcolor="orange", opacity=0.12,
                  line_width=0, annotation_text="Evening", annotation_position="top left")
    fig.update_layout(height=380, legend=dict(orientation="h", y=-0.25))
    return fig


def day_evening_bars(rows, title):
    """Grouped bars of daytime and evening busyness. Each row of `rows` is one group of bars."""
    data = rows.rename_axis("Group").reset_index().melt(id_vars="Group", var_name="Period", value_name="Busyness")
    data["Period"] = data["Period"].map(PERIOD_NAMES)
    fig = px.bar(data, x="Group", y="Busyness", color="Period", barmode="group", text_auto=".2f",
                 title=title, labels={"Group": ""})
    fig.update_layout(height=380, legend=dict(orientation="h", y=-0.2, title=""))
    return fig


# Pages
def overview_page(df):
    st.title("Mobile Network Energy Overview")
    st.write("This dashboard looks at how much electricity the base stations in a mobile network use, "
             "when they use it, and where energy could be saved without affecting customers.")

    with st.expander("What do the terms mean?"):
        st.markdown(
            "- **Base station (site)**: a mobile mast with several sectors (antennas facing different directions). "
            "Each site sends 4G (LTE 2100) and 5G (NR 1800).\n"
            "- **Reading**: one measurement of one site at one 15-minute point in time, combining all its sectors.\n"
            "- **Energy used**: the radio unit energy of all sectors plus the site's baseband energy, in the units of the dataset.\n"
            "- **Radio unit / baseband**: the radio unit sends the signal (one per sector). The baseband processes the "
            "traffic (one per site) and uses almost the same energy all the time.\n"
            "- **Busyness (load)**: the share of the radio resources in use (RB utilization), averaged over 4G and 5G. "
            "Higher means busier.\n"
            "- **Traffic**: data downloaded plus uploaded in the reading, in the units of the dataset.\n"
            "- **Users**: number of phones connected to the site (RRC users)."
        )

    kpis({"Base stations": f"{df['BS'].nunique():,}", "Readings": f"{len(df):,}",
          "Average energy per reading": f"{df['Energy'].mean():.1f}", "Average busyness": f"{df['load'].mean():.2f}",
          "Share from radio units": f"{df['Radio'].sum() / df['Energy'].sum():.0%}"})

    # Average energy for each hour of the day, used in the summary sentence below.
    by_hour = df.groupby("hour")["Energy"].mean()
    st.info(f"On average the network uses the most energy around {by_hour.idxmax():02d}:00 and the least around "
            f"{by_hour.idxmin():02d}:00. Even at its quietest hour, a base station still uses "
            f"{by_hour.min() / by_hour.max():.0%} of the energy it uses at its busiest hour.")

    # Not every site reports at every timestamp in this dataset, so adding the sites up would
    # rise and fall with how many reported. The average per site is used instead.
    network = df.groupby("Time").agg(Energy=("Energy", "mean"), Load=("load", "mean")).reset_index()
    left, right = st.columns(2)
    show(time_chart(network, "Energy", "Average energy used per base station", "Energy used"), left)
    show(time_chart(network, "Load", "How busy the base stations were (average)", "Busyness"), right)
    st.caption("Each line shows one value over time. The lines break where the data has gaps. If the two lines "
               "barely move together, energy use is not following how busy the network is.")

    with st.expander("Preview raw data"):
        st.dataframe(df[REQUIRED + ["Radio", "Baseband"]].head(200), width="stretch")


def patterns_page(df):
    st.title("Energy Patterns")
    st.write("This page looks for patterns in when and why base stations use energy.")

    hourly = df.groupby("hour")["Energy"].mean().reset_index()
    fig = px.bar(hourly, x="hour", y="Energy", title="Average energy used at each hour of the day",
                 labels={"hour": "Hour of the day (0 = midnight)", "Energy": "Average energy used"})
    show(fig.update_xaxes(dtick=1))
    st.caption("Taller bars mean more energy used in that hour.")

    left, right = st.columns(2)
    show(band_chart(df, "load", LOAD_LEVELS, "Do busier stations use more energy?", "How busy the station was"), left)
    show(band_chart(df, "Traffic", TRAFFIC_LEVELS, "Does more data traffic use more energy?",
                    "Data traffic"), right)
    st.caption("Readings are sorted into five equal groups and the average energy is shown for each group. "
               "If the bars are nearly the same height, that factor makes little difference to energy use. "
               "If energy hardly drops when a station is quiet, there is room to save energy.")

    heat = df.pivot_table(index="dow", columns="hour", values="Energy")
    heat.index = [DAYS[i] for i in heat.index]
    show(px.imshow(heat, aspect="auto", color_continuous_scale="Blues",
                   title="Energy used by day of the week and hour of the day",
                   labels=dict(x="Hour of the day", y="Day", color="Energy used")))
    st.caption("Darker squares mean more energy. Look for patterns that repeat from day to day.")

    # Correlation with energy turned into a 0 to 100% strength. The sign is dropped because the
    # chart only shows how strong the link is, and fillna(0) covers columns that never change.
    links = df[["load", "Traffic", "Users"]].corrwith(df["Energy"]).abs().fillna(0) * 100
    links = links.rename({"load": "How busy the station is", "Traffic": "Data traffic",
                          "Users": "Connected users"}).sort_values()
    show(px.bar(x=links.values, y=links.index, orientation="h", range_x=[0, 100],
                title="What is most closely linked to energy use?",
                labels={"x": "Strength of link (%)", "y": ""}))
    st.caption("A longer bar means that factor moves more closely with energy use. "
               "A strong link does not always mean it is the cause.")


def predictions_page(df):
    st.title("Energy Consumption Predictions")
    st.write("A computer model learns from the first 80% of the data, then predicts energy use for the "
             "remaining 20%, which it has not seen. Comparing its predictions with what really happened "
             "shows how far the predictions can be trusted.")
    res = train_model(df)
    test, model, baseline = res["test"], res["model"], res["baseline"]
    st.caption(f"Trained on {res['n_train']:,} readings and tested on {len(test):,} readings "
               f"from {pd.Timestamp(res['split_time']):%d %b %H:%M} onward.")

    # Show the error as a share of a typical reading so it makes sense without knowing the units.
    st.info(f"On average, a prediction is off by {model['MAE']:.1f} energy units, "
            f"which is {model['MAE'] / test['Energy'].mean():.1%} of a typical reading.")

    # Deltas compare against the simple baseline. Lower is better for the error metrics, so
    # their colour is inverted. The R2 difference is shown in percentage points.
    a, b, c = st.columns(3)
    a.metric("Average miss", f"{model['MAE']:.2f}", f"{model['MAE'] - baseline['MAE']:+.2f} vs simple guess",
             delta_color="inverse", help="How far off the prediction is on average. Lower is better.")
    b.metric("Typical big miss", f"{model['RMSE']:.2f}", f"{model['RMSE'] - baseline['RMSE']:+.2f} vs simple guess",
             delta_color="inverse", help="Like the average miss, but it counts large mistakes more heavily. Lower is better.")
    c.metric("Accuracy score", f"{model['R2']:.0%}", f"{(model['R2'] - baseline['R2']) * 100:+.0f} points vs simple guess",
             help="How much of the ups and downs in energy use the model explains. 100% is perfect, 0% is no better than guessing the average.")
    st.caption("The simple guess always predicts the average energy use. A useful model should beat it clearly.")

    network = test.groupby("Time")[["Energy", "Predicted"]].mean().reset_index()
    show(actual_vs_predicted(network, "Average energy per base station: real vs predicted"))
    st.caption("The closer the dashed line follows the solid line, the better the predictions.")

    station = st.selectbox("Choose a base station", sorted_stations(test["BS"]))
    show(actual_vs_predicted(test[test["BS"] == station], f"{station}: real vs predicted energy used"))

    # Percentage error for each reading. Zero values become NaN to avoid dividing by zero.
    pct_error = (test["Predicted"] - test["Energy"]).abs() / test["Energy"].abs().replace(0, np.nan)
    within = pd.Series({f"Within {p}%": (pct_error <= p / 100).mean() * 100 for p in (5, 10, 20)})
    # Average error per station, to show where the model struggles most.
    worst = ((test["Predicted"] - test["Energy"]).abs().groupby(test["BS"]).mean()
             .sort_values(ascending=False).head(10).round(2).rename("Average miss"))

    left, right = st.columns(2)
    show(px.bar(x=within.index, y=within.values, range_y=[0, 100],
                title="How close were the predictions?",
                labels={"x": "", "y": "Share of predictions (%)"}), left)
    left.caption("For example, the 'Within 10%' bar is the share of predictions that were no more than "
                 "10% away from the real value.")
    right.write("Base stations with the largest average miss")
    right.dataframe(worst.rename_axis("Base station"), width="stretch")


def saving_page(df):
    st.title("Energy-Saving Opportunities")
    st.write("Base stations use a lot of energy even when few people are using the network. This page finds "
             "quiet moments where a station could be switched to a power-saving mode, and estimates how much "
             "energy that might save.")
    st.caption("A saving opportunity is a quiet reading. This dataset does not record whether a power-saving "
               "mode was already on, so every quiet reading counts. The saving percentage is an assumption "
               "you can adjust, not a measured value.")

    left, right = st.columns(2)
    percentile = left.slider("What counts as quiet? (the quietest % of readings)", 5, 50, 25)
    saving_pct = right.slider("Energy saved if a quiet station uses power-saving mode (%)", 5, 50, 20)

    # 'Quiet' is defined as a percentile of load, so the threshold adapts to whatever data is loaded.
    threshold = df["load"].quantile(percentile / 100)
    low = df["load"] <= threshold
    # An opportunity is a quiet reading. The dataset has no power-saving mode column, so
    # readings that already saved energy cannot be left out.
    candidates = df[low]
    # The saving is an assumption: the chosen percentage of the energy used in those readings.
    estimated = candidates["Energy"].sum() * saving_pct / 100

    kpis({"Quiet means busyness below": f"{threshold:.3f}", "Readings counted as quiet": f"{low.mean():.1%}",
          "Saving opportunities": f"{len(candidates):,}",
          "Estimated energy saved": f"{estimated:,.0f} ({estimated / df['Energy'].sum():.1%} of total)"})

    # Compare quiet readings with the rest to show how little energy drops when stations are quiet.
    quiet, other = df[low]["Energy"].mean(), df[~low]["Energy"].mean()
    # Guard against dividing by zero (or an empty comparison group).
    if other > 0:
        st.info(f"In quiet periods a base station still uses {quiet / other:.0%} of the energy it uses "
                f"at other times, even though it is carrying much less traffic.")

    # Reindex so hours with no opportunities still appear as empty bars.
    by_hour = candidates.groupby("hour").size().reindex(range(24), fill_value=0)
    left, right = st.columns(2)
    show(px.bar(x=by_hour.index, y=by_hour.values, title="When do the saving opportunities happen?",
                labels={"x": "Hour of the day (0 = midnight)", "y": "Number of opportunities"}), left)
    show(px.bar(x=["Quiet periods", "Other periods"], y=[quiet, other],
                title="Average energy used: quiet vs other periods",
                labels={"x": "", "y": "Average energy used"}), right)
    st.caption("The left chart shows the times of day when stations are quiet enough to save energy. "
               "The right chart shows how much energy is still used when quiet.")

    # One row per station, ranked by estimated saving. Only the top 20 are shown here; the
    # CSV download below contains every opportunity.
    top = (candidates.groupby("BS")
           .agg(**{"Saving opportunities": ("Energy", "size"), "Average energy": ("Energy", "mean"),
                   "Average busyness": ("load", "mean"), "Energy in these readings": ("Energy", "sum")})
           .assign(**{"Estimated saving": lambda t: t["Energy in these readings"] * saving_pct / 100})
           .sort_values("Estimated saving", ascending=False).head(20).round(2)
           .rename_axis("Base station"))
    st.subheader("Top 20 base stations by estimated saving")
    st.dataframe(top, width="stretch")
    st.download_button("Download full list of saving opportunities (CSV)", candidates[REQUIRED].to_csv(index=False),
                       "saving_candidates.csv", "text/csv")


def explorer_page(df):
    st.title("Base Station Explorer")
    st.write("Pick one base station to see how much energy it uses and how busy it is over time.")
    station = st.selectbox("Choose a base station", sorted_stations(df["BS"]))
    one = df[df["BS"] == station]
    kpis({"Average energy": f"{one['Energy'].mean():.1f}", "Average busyness": f"{one['load'].mean():.2f}",
          "Average data traffic": f"{one['Traffic'].mean():,.0f}",
          "Readings with no traffic": f"{(one['Traffic'] == 0).sum():,}"})

    left, right = st.columns(2)
    show(time_chart(one, "Energy", f"{station}: energy used", "Energy used"), left)
    show(time_chart(one, "load", f"{station}: how busy it was", "Busyness"), right)

    st.subheader("Is this base station urban or rural?")
    st.write("The dataset does not say where each base station is, but how busy it is, and when, gives a clue. "
             "The daily comparison uses "
             f"{DAY_HOURS[0]:02d}:00 to {DAY_HOURS[-1] + 1:02d}:00 as the day and "
             f"{EVENING_HOURS[0]:02d}:00 to {EVENING_HOURS[-1] + 1:02d}:00 as the evening.")
    with st.expander("Why would urban and rural stations look different?"):
        st.markdown(
            "- **Urban-like**: busier overall than most stations, because many people live, work and shop in "
            "the area. Use is highest during working hours, for example around 11:00.\n"
            "- **Rural-like**: quieter overall because fewer people are nearby. Use is low at 11:00 because "
            "many residents have travelled to a town or city for work, and it rises a little in the evening "
            "when they are home. It stays below the urban level.\n"
            "- **Unclear**: the signs disagree (for example busy overall but busier in the evening) or the "
            "station is close to a typical one.\n\n"
            "Each station gets one vote from each of two signs: how busy it is overall, compared with the "
            "typical station in the dataset, and whether it is busier by day or in the evening. A label needs "
            "a lead of at least one vote. This is an educated guess from usage patterns only, and the real "
            "location of each base station would be needed to confirm it.")

    margin = st.slider("How different from normal must a sign be to count? (%)", 5, 50, 15,
                       help="A station counts as busy or quiet overall if it is this much above or below the "
                            "typical station, and as busier by day or in the evening if the two periods differ "
                            "by this much. A higher value means fewer guesses and more Unclear stations.") / 100
    hourly = hourly_load(df)
    types = classify_stations(hourly, margin)
    # Average daytime and evening busyness of each type, used by both bar charts below
    by_type = types.groupby("Type")[["Daytime load", "Evening load"]].mean().reindex(LOCATION_TYPES).dropna(how="all")

    st.info(location_message(station, types.loc[station]))
    typical = by_type.loc[[kind for kind in ["Urban-like", "Rural-like"] if kind in by_type.index]]
    rows = pd.concat([types.loc[[station], ["Daytime load", "Evening load"]],
                      typical.rename(index=lambda kind: f"Average {kind.lower()} station")])
    show(day_evening_bars(rows, f"{station}: busier by day or in the evening?"))
    st.caption("Urban-like stations are usually busy overall and busier by day. Rural-like stations are "
               "usually quieter overall and busier in the evening. Compare this base station with the "
               "typical pattern of each type.")

    st.subheader("Urban and rural across all base stations")
    counts = types["Type"].value_counts()
    kpis({label: f"{counts.get(label, 0):,} ({counts.get(label, 0) / len(types):.0%})" for label in LOCATION_TYPES})

    # A concrete example of the difference, using 11:00
    at_11 = hourly[11].groupby(types["Type"]).mean()
    if "Urban-like" in at_11.index and "Rural-like" in at_11.index:
        st.info(f"At 11:00 the average urban-like station has a busyness of {at_11['Urban-like']:.2f}, "
                f"compared with {at_11['Rural-like']:.2f} for the average rural-like station.")

    left, right = st.columns(2)
    show(typical_day_chart(hourly, types, "When is each type of station busiest?"), left)
    show(day_evening_bars(by_type, "Average busyness by day and in the evening"), right)
    st.caption("Left: the average busyness of each type through the day. Right: the average busyness in the "
               "daytime and in the evening. Urban-like stations should sit higher overall, while rural-like "
               "stations are quieter and are busiest in the evening.")
    st.caption(f"A sign only counts if it is at least {margin:.0%} away from normal. Stations with no clear lead "
               f"are labelled Unclear.")

    show_type = st.radio("Show base stations that are", ["All"] + LOCATION_TYPES, horizontal=True)
    table = types if show_type == "All" else types[types["Type"] == show_type]
    table = table.loc[sorted_stations(pd.Series(table.index))]
    st.dataframe(table[["Type", "Overall load", "Daytime load", "Evening load", "Overall vs typical",
                        "Daytime vs evening", "Why"]].round(2).rename_axis("Base station"), width="stretch")

    ranking = df.groupby("BS")["Energy"].mean().sort_values(ascending=False)
    st.subheader("How does this compare with other base stations?")
    left, right = st.columns(2)
    show(px.bar(ranking.head(15), title="Base stations that use the most energy",
                labels={"value": "Average energy used", "BS": "Base station"}), left)
    show(px.bar(ranking.tail(15), title="Base stations that use the least energy",
                labels={"value": "Average energy used", "BS": "Base station"}), right)


# App
# Maps sidebar names to page functions, so adding a page only needs one new entry here.
PAGES = {
    "Overview": overview_page,
    "Energy patterns": patterns_page,
    "Predictions": predictions_page,
    "Saving opportunities": saving_page,
    "Base station explorer": explorer_page,
}


def main():
    st.sidebar.title("Energy Dashboard")
    files = st.sidebar.file_uploader("Load a dataset (CSV)", type="csv",
                                     accept_multiple_files=True,
                                     help="The Dataset_01 band files (LTE 2100 and NR 1800). Both together give the full picture; one alone also works")
    # Show a readable message if the file has the wrong columns or format, instead of a traceback.
    try:
        df, source = load_data(tuple((f.name, f.getvalue()) for f in files) or None)
    except Exception as err:
        st.error(f"Could not load data: {err}")
        st.stop()

    st.sidebar.success(f"Source: {source}")

    page = st.sidebar.radio("Page", list(PAGES))
    st.sidebar.caption(f"{len(df):,} readings, {df['BS'].nunique():,} base stations")
    st.sidebar.caption(f"{df['Time'].min():%d %b %Y %H:%M} to {df['Time'].max():%d %b %Y %H:%M}")
    PAGES[page](df)


main()