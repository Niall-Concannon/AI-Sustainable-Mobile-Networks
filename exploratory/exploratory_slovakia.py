"""
Mobile network energy dashboard.

Main dataset: Dataset_01. It has one CSV per radio band (NR 1800 = 5G and LTE 2100 = 4G).
Each row is one sector of one base station at one 15-minute reading. The 5G (NR) file is
loaded by default. The 4G file can be uploaded in the sidebar to add 4G to the picture.

The data is used at two levels:
  df  = one row per base station per reading (all its sectors added together)
  sec = one row per sector per reading

How the columns are built:
  Energy   = radio unit energy (added up over the sectors) + baseband energy (counted once per station)
  load     = share of the radio capacity in use (RB utilization, in %), averaged over the bands loaded
  Traffic  = downlink + uplink data volume
  Users    = connected users (RRC users)
"""
from io import BytesIO, StringIO
from functools import reduce
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

st.set_page_config(page_title="Mobile Network Energy Dashboard", layout="wide")

# Where to look for the dataset when nothing is uploaded: a "data" folder next to this file,
# this folder itself, or a "data" folder one level up. The NR (5G) file is the default.
HERE = Path(__file__).parent
DATA_DIRS = [HERE / "data", HERE, HERE.parent / "data"]
DEFAULT_BAND_TAG = "nr"

# Columns the app needs after the files have been combined.
REQUIRED = ["Time", "BS", "Energy", "load", "Traffic", "Users"]

# Column names in the raw Dataset_01 files. The radio measurements carry a "4G " or "5G " prefix.
KEYS = ["Base station", "Sector", "Timestamp"]
RADIO, BASEBAND = "Radio unit energy consumption", "Baseband energy consumption"
BANDS = ["4G", "5G"]
TIME_FORMAT = "%Y-%m-%d %H:%M:%S"
# A gap longer than this breaks a 15-minute line chart instead of joining across missing time.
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
RADIO_COLOR, BASEBAND_COLOR = "#1f77b4", "#ff7f0e"
ENERGY_NOTE = "Energy is in the units of the dataset (the file does not say which)."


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
    """Join the band files. Returns (one row per station and reading, one row per sector and reading)."""
    # The energy columns are identical in both band files (the radio unit and baseband are
    # shared by the bands), so they are taken once. Adding the bands would double count energy.
    energy = (pd.concat([f[KEYS + [RADIO, BASEBAND]] for f in frames])
              .groupby(KEYS, as_index=False).first())
    bands = [f.drop(columns=[RADIO, BASEBAND]) for f in frames]
    sectors = reduce(lambda a, b: a.merge(b, on=KEYS, how="outer"), bands)
    sectors = energy.merge(sectors, on=KEYS, how="left")

    # Per sector: load is the average of the bands loaded, traffic and users are added up.
    sectors["load"] = sectors[[c for c in sectors if c.startswith("rb_")]].mean(axis=1)
    sectors["Traffic"] = sectors[[c for c in sectors if c.startswith("traffic_")]].sum(axis=1, min_count=1)
    sectors["Users"] = sectors[[c for c in sectors if c.startswith("users_")]].sum(axis=1, min_count=1)
    sectors = sectors.rename(columns={"Base station": "BS", "Timestamp": "Time", RADIO: "Radio", BASEBAND: "Baseband"})
    # A few readings have no energy values at all, so they cannot be used.
    sectors = sectors.dropna(subset=["Radio", "Baseband"])
    sectors = sectors[["BS", "Sector", "Time", "Radio", "Baseband", "load", "Traffic", "Users"]]

    # Per station: radio energy is added up over the sectors, but the baseband belongs to the
    # whole station and is repeated on every sector row, so it is only counted once.
    site = (sectors.groupby(["BS", "Time"])
            .agg(Radio=("Radio", "sum"), Baseband=("Baseband", "mean"), load=("load", "mean"),
                 Traffic=("Traffic", "sum"), Users=("Users", "sum"), n_sectors=("Sector", "nunique"))
            .reset_index())
    # Drop readings where a sector is missing, because the station total would look too low.
    site = site[site["n_sectors"] == site.groupby("BS")["n_sectors"].transform("max")]
    site["Energy"] = site["Radio"] + site["Baseband"]
    return site.drop(columns="n_sectors"), sectors


def add_time_features(df):
    """Add hour, day of week and cyclic time features, and sort by time."""
    df = df.sort_values("Time").reset_index(drop=True)
    df["hour"] = df["Time"].dt.hour
    df["dow"] = df["Time"].dt.dayofweek
    # Readings are every 15 minutes, so the time of day is in hours with a fraction.
    df["tod"] = df["hour"] + df["Time"].dt.minute / 60
    # Time of day and day of week repeat in a cycle (23:45 is right next to 00:00). Sine and
    # cosine encoding lets the model see that, which plain numbers would not.
    for name, period in [("tod", 24), ("dow", 7)]:
        df[f"{name}_sin"] = np.sin(2 * np.pi * df[name] / period)
        df[f"{name}_cos"] = np.cos(2 * np.pi * df[name] / period)
    return df


def clean(site, sectors):
    """Drop incomplete rows, add time features and keep both tables in step."""
    site = site.dropna(subset=REQUIRED)
    sectors = sectors.dropna(subset=["Time", "BS", "Sector", "Radio", "load"])
    # Keep only sector rows that belong to a complete station reading.
    sectors = sectors.merge(site[["BS", "Time"]], on=["BS", "Time"])
    return add_time_features(site), add_time_features(sectors)


def complete_days(site, sectors):
    """Keep only the days that are (nearly) as full as the fullest day.

    In Dataset_01 some days have only a few base stations reporting, and the first and last
    days are partial. Comparing those days with full days would be misleading, because the
    average would depend on which stations happened to report.
    """
    per_day = site.groupby(site["Time"].dt.normalize()).size()
    keep = per_day[per_day >= 0.9 * per_day.max()].index
    if len(keep) == 0:
        return site, sectors
    return (site[site["Time"].dt.normalize().isin(keep)].reset_index(drop=True),
            sectors[sectors["Time"].dt.normalize().isin(keep)].reset_index(drop=True))


def default_files():
    """Find the dataset in the data folder, preferring the NR (5G) file."""
    for folder in DATA_DIRS:
        if not folder.exists():
            continue
        found = sorted(folder.rglob("*.csv")) if folder.name == "data" else sorted(folder.glob("*.csv"))
        found = [p for p in found if not looks_like_weather(p)]
        nr = [p for p in found if DEFAULT_BAND_TAG in p.stem.lower().split("_")]
        chosen = nr or found
        if chosen:
            return [(p.name, p.read_bytes()) for p in chosen]
    return []


@st.cache_data(show_spinner="Loading data...")
def load_data(uploaded, only_complete_days):
    # Priority: uploaded files, then the data folder. The bytes are passed in (not file
    # objects) so Streamlit can cache the result.
    files, source = (uploaded, "uploaded files") if uploaded else (default_files(), "data folder")
    frames = []
    for name, content in files:
        raw = pd.read_csv(BytesIO(content))
        frames.append(tidy_band(raw, band_of(raw, name)))
    if not frames:
        raise ValueError("No dataset found. Put Dataset_01_NR_1800.csv in a 'data' folder next to app.py, "
                         "or upload the CSV in the sidebar.")
    bands = sorted(c[3:] for c in pd.concat(frames).filter(like="rb_").columns)
    site, sectors = clean(*combine(frames))
    if only_complete_days:
        site, sectors = complete_days(site, sectors)
    return site, sectors, f"{source}, {' and '.join(bands)}"


# Helpers
def sorted_stations(series):
    # Sort by name length first so Site 2 comes before Site 10 (alphabetical order would put Site 10 first).
    return sorted(series.unique(), key=lambda s: (len(s), s))


def kpis(items):
    """Show a row of metrics from a {label: value} dict."""
    for col, (label, value) in zip(st.columns(len(items)), items.items()):
        col.metric(label, value)


def show(fig, where=st):
    where.plotly_chart(fig, width="stretch")


def daily(data, **aggs):
    """Average (or total) values for each calendar day."""
    return data.groupby(data["Time"].dt.normalize()).agg(**aggs).reset_index()


def day_bars(data, column, title, ylabel, color=None):
    """One bar per day. Bars start at zero so the size of day-to-day changes is not exaggerated."""
    fig = px.bar(data, x="Time", y=column, title=title, labels={column: ylabel, "Time": ""},
                 color_discrete_sequence=[color] if color else None)
    fig.update_layout(height=320)
    return fig


def hour_bars(data, column, title, ylabel, color=None):
    """One bar per hour of the day, starting at zero."""
    fig = px.bar(data, x="hour", y=column, title=title,
                 labels={"hour": "Hour of the day (0 = midnight)", column: ylabel},
                 color_discrete_sequence=[color] if color else None)
    fig.update_xaxes(dtick=2)
    fig.update_layout(height=320)
    return fig


def load_bands(df, labels=LOAD_LEVELS):
    """Sort readings into equal-sized groups from least to most busy."""
    # Rank first so repeated values (many readings share the same load) cannot make
    # the groups uneven or break the bin edges.
    return pd.qcut(df["load"].rank(method="first"), len(labels), labels=labels)


def band_chart(df, column, labels, title, xlabel):
    """Group readings into equal-sized bands and show the average energy used in each band."""
    bands = pd.qcut(df[column].rank(method="first"), len(labels), labels=labels)
    avg = df.groupby(bands, observed=True)["Energy"].mean()
    fig = px.bar(x=avg.index.astype(str), y=avg.values, title=title, text_auto=".0f",
                 labels={"x": xlabel, "y": "Average energy used"})
    return fig


def components_chart(df):
    """Average radio and baseband energy for the five groups from quietest to busiest."""
    avg = df.groupby(load_bands(df), observed=True)[["Radio", "Baseband"]].mean()
    data = (avg.rename(columns={"Radio": "Radio units (send the signal)", "Baseband": "Baseband (processes the traffic)"})
            .rename_axis("Group").reset_index().melt(id_vars="Group", var_name="Part", value_name="Energy"))
    data["Group"] = data["Group"].astype(str)
    fig = px.bar(data, x="Group", y="Energy", color="Part", barmode="stack", text_auto=".0f",
                 title="Where the energy goes as the station gets busier",
                 labels={"Group": "How busy the base station was", "Energy": "Average energy used"},
                 color_discrete_map={"Radio units (send the signal)": RADIO_COLOR,
                                     "Baseband (processes the traffic)": BASEBAND_COLOR})
    fig.update_layout(legend=dict(orientation="h", y=-0.25, title=""))
    return fig


def break_gaps(data):
    """Insert an empty point after every long gap so a 15-minute line does not join across missing time."""
    data = data.sort_values("Time")
    jump = data["Time"].diff() > GAP
    if not jump.any():
        return data
    breaks = data.loc[jump, ["Time"]].assign(Time=lambda d: d["Time"] - pd.Timedelta("1min"))
    return pd.concat([data, breaks]).sort_values("Time")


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


def actual_vs_predicted(data, title, x_title=""):
    data = break_gaps(data.rename(columns={"Energy": "Actual"}))
    fig = px.line(data, x="Time", y=["Actual", "Predicted"], title=title,
                  labels={"value": "Energy used", "Time": x_title})
    fig.update_traces(line_dash="dash", selector=dict(name="Predicted"))
    fig.update_yaxes(rangemode="tozero")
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
    total = level_vote + timing_vote
    result["Type"] = np.select([total > 0, total < 0], ["Urban-like", "Rural-like"], default="Unclear")
    result["Level vote"], result["Timing vote"] = level_vote, timing_vote
    result["Why"] = [reason(lv, tv, missing) for lv, tv, missing in zip(level_vote, timing_vote, timing.isna())]
    return result


def location_message(station, row):
    """Explain in plain English why one station got its label."""
    facts = []
    if row["Level vote"] > 0:
        facts.append(f"it is busier overall than most stations (on average {row['Overall load']:.1f}% of its radio capacity is in use)")
    elif row["Level vote"] < 0:
        facts.append(f"it is quieter overall than most stations (on average {row['Overall load']:.1f}% of its radio capacity is in use)")
    day, evening = row["Daytime load"], row["Evening load"]
    if row["Timing vote"] > 0:
        facts.append(f"it is busier during working hours ({day:.1f}%) than in the evening ({evening:.1f}%)")
    elif row["Timing vote"] < 0:
        facts.append(f"it is quieter during working hours ({day:.1f}%) than in the evening ({evening:.1f}%)")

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
                  labels={"hour": "Hour of the day (0 = midnight)", "value": "% of radio capacity in use",
                          "variable": ""})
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
    fig = px.bar(data, x="Group", y="Busyness", color="Period", barmode="group", text_auto=".1f",
                 title=title, labels={"Group": "", "Busyness": "% of radio capacity in use"})
    fig.update_layout(height=380, legend=dict(orientation="h", y=-0.2, title=""))
    return fig


# Pages
def overview_page(df, sec):
    st.title("Mobile Network Energy Overview")
    st.write("This dashboard looks at how much electricity the base stations in a mobile network use, "
             "when they use it, and where energy could be saved without affecting customers.")

    with st.expander("What do the terms mean?"):
        st.markdown(
            "- **Base station**: a mobile mast that connects phones to the network. Each one has several "
            "**sectors**, which are antennas facing different directions.\n"
            "- **Reading**: one measurement of one base station, taken every 15 minutes.\n"
            "- **Energy used**: the electricity a base station used in a reading (all its sectors together). "
            "The file does not say which unit, so only the relative size of the numbers matters.\n"
            "- **Radio units**: the equipment that sends and receives the signal. There is one for each sector, "
            "and its energy changes with how much it is used.\n"
            "- **Baseband**: the equipment that processes the traffic. There is one for each base station, and "
            "it uses almost the same energy all the time.\n"
            "- **Busyness**: the share of the radio capacity in use at that moment, in %. Higher means busier.\n"
            "- **Traffic**: the amount of data sent and received. **Users**: the phones connected to the station."
        )

    first, last = df["Time"].min(), df["Time"].max()
    n_days = df["Time"].dt.normalize().nunique()
    kpis({"Base stations": f"{df['BS'].nunique():,}", "Sectors": f"{sec.groupby(['BS', 'Sector']).ngroups:,}",
          "Days of data": f"{n_days:,}", "Readings": f"{len(df):,}",
          "Average energy per reading": f"{df['Energy'].mean():.0f}"})
    st.caption(f"Readings run from {first:%d %b %Y} to {last:%d %b %Y}. Each reading is one base station at "
               f"one 15-minute point in time. {ENERGY_NOTE}")

    by_hour = df.groupby("hour")["Energy"].mean()
    st.info(f"On average a base station uses the most energy around {by_hour.idxmax():02d}:00 and the least "
            f"around {by_hour.idxmin():02d}:00. Even at its quietest hour it still uses "
            f"{by_hour.min() / by_hour.max():.0%} of the energy it uses at its busiest hour.")

    days = daily(df, Energy=("Energy", "mean"), Busyness=("load", "mean"))
    left, right = st.columns(2)
    show(day_bars(days, "Energy", "Average energy used per base station, by day", "Average energy used"), left)
    show(day_bars(days, "Busyness", "How busy the base stations were, by day", "% of radio capacity in use",
                  color="#2ca02c"), right)
    st.caption("Each bar is one day. Bars start at zero, so a small change from day to day is a small change in energy.")

    st.subheader("Where does the energy go?")
    left, right = st.columns([1, 2])
    parts = pd.Series({"Radio units": df["Radio"].sum(), "Baseband": df["Baseband"].sum()})
    fig = px.pie(names=parts.index, values=parts.values, hole=0.5, title="Share of all energy used",
                 color=parts.index, color_discrete_map={"Radio units": RADIO_COLOR, "Baseband": BASEBAND_COLOR})
    show(fig, left)
    # Compare the quietest and busiest fifth of readings to show which part changes with traffic.
    bands = load_bands(df)
    quiet, busy = df[bands == LOAD_LEVELS[0]], df[bands == LOAD_LEVELS[-1]]
    radio_up = busy["Radio"].mean() / quiet["Radio"].mean() - 1
    base_up = busy["Baseband"].mean() / quiet["Baseband"].mean() - 1
    right.markdown(
        f"**Radio units** are the larger part ({parts['Radio units'] / parts.sum():.0%} of the energy). "
        f"Between the quietest fifth and the busiest fifth of readings, their energy goes from "
        f"{quiet['Radio'].mean():.0f} to {busy['Radio'].mean():.0f} ({radio_up:+.0%}).")
    right.markdown(
        f"**Baseband** is the rest ({parts['Baseband'] / parts.sum():.0%}). It goes from "
        f"{quiet['Baseband'].mean():.0f} to {busy['Baseband'].mean():.0f} ({base_up:+.0%}), "
        f"so it is almost fixed whatever the traffic.")
    right.info("A large fixed part is the reason energy can be saved in quiet times: the stations keep "
               "using most of their energy even when few people are using them.")

    with st.expander("Preview raw data"):
        st.dataframe(df[REQUIRED + ["Radio", "Baseband"]].head(200), width="stretch")


def patterns_page(df, sec):
    st.title("Energy Patterns")
    st.write("This page looks for patterns in when and why base stations use energy. "
             "All values are averages over every base station.")

    by_hour = df.groupby("hour").agg(Energy=("Energy", "mean"), Busyness=("load", "mean")).reset_index()
    left, right = st.columns(2)
    show(hour_bars(by_hour, "Energy", "Average energy used at each hour of the day", "Average energy used"), left)
    show(hour_bars(by_hour, "Busyness", "How busy the base stations are at each hour of the day",
                   "% of radio capacity in use", color="#2ca02c"), right)
    st.caption("Left: energy used. Right: how busy the stations are. If the right-hand chart changes a lot "
               "but the left-hand chart barely moves, energy use does not follow the traffic closely.")

    left, right = st.columns(2)
    show(components_chart(df), left)
    show(band_chart(df, "Traffic", TRAFFIC_LEVELS, "Does more data traffic use more energy?",
                    "Amount of data sent and received"), right)
    st.caption("Readings are sorted into five equal groups, from the quietest to the busiest. "
               "Left: the blue part (radio units) grows with use, while the orange part (baseband) stays the same. "
               "Right: the average energy for each level of data traffic.")

    heat = df.pivot_table(index="dow", columns="hour", values="Energy")
    heat.index = [DAYS[i] for i in heat.index]
    show(px.imshow(heat, aspect="auto", color_continuous_scale="Blues",
                   title="Average energy used by day of the week and hour of the day",
                   labels=dict(x="Hour of the day", y="Day", color="Energy used")))
    st.caption("Darker squares mean more energy. Look for rows or columns that are darker than the rest.")

    # Correlation with energy turned into a 0 to 100% strength. The sign is dropped because the
    # chart only shows how strong the link is, and fillna(0) covers columns that never change.
    links = df[["load", "Traffic", "Users"]].corrwith(df["Energy"]).abs().fillna(0) * 100
    links = links.rename({"load": "How busy the station is", "Traffic": "Data traffic",
                          "Users": "Connected users"}).sort_values()
    show(px.bar(x=links.values, y=links.index, orientation="h", range_x=[0, 100], text_auto=".0f",
                title="What moves most closely with energy use?",
                labels={"x": "Strength of link (0 = none, 100 = perfect)", "y": ""}))
    st.caption("A longer bar means that factor rises and falls more closely with energy use. "
               "A strong link does not always mean it is the cause.")


def predictions_page(df, sec):
    st.title("Energy Consumption Predictions")
    st.write("A computer model learns from the first 80% of the readings, then predicts energy use for the "
             "remaining 20%, which it has not seen. Comparing its predictions with what really happened "
             "shows how far the predictions can be trusted.")
    res = train_model(df)
    test, model, baseline = res["test"], res["model"], res["baseline"]
    st.caption(f"Trained on {res['n_train']:,} readings and tested on {len(test):,} readings "
               f"from {pd.Timestamp(res['split_time']):%d %b %H:%M} to {test['Time'].max():%d %b %H:%M}. "
               f"The model uses how busy the station is, its traffic and users, the time of day, the day of "
               f"the week and which station it is.")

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

    # Daily averages are easy to read. The scatter shows every kind of reading, not just averages.
    by_day = daily(test, Actual=("Energy", "mean"), Predicted=("Predicted", "mean"))
    left, right = st.columns(2)
    fig = px.line(by_day, x="Time", y=["Actual", "Predicted"], markers=True,
                  title="Average energy per base station, by day: real vs predicted",
                  labels={"value": "Average energy used", "Time": ""})
    fig.update_yaxes(rangemode="tozero")
    fig.update_layout(height=380, legend=dict(orientation="h", y=-0.2, title=""))
    show(fig, left)
    sample = test.sample(min(3000, len(test)), random_state=0)
    low, high = float(sample["Energy"].min()), float(sample["Energy"].max())
    fig = px.scatter(sample, x="Energy", y="Predicted", opacity=0.35,
                     title="Every reading: real vs predicted energy",
                     labels={"Energy": "Real energy used", "Predicted": "Predicted energy used"})
    fig.add_shape(type="line", x0=low, y0=low, x1=high, y1=high, line=dict(color="red", dash="dash"))
    fig.update_layout(height=380)
    show(fig, right)
    st.caption("Left: the closer the two lines, the better. Right: each dot is one reading (a sample of up to "
               "3,000). Dots close to the red line are good predictions.")

    station = st.selectbox("Choose a base station", sorted_stations(test["BS"]))
    recent = test[(test["BS"] == station) & (test["Time"] >= test["Time"].max() - pd.Timedelta("3D"))]
    show(actual_vs_predicted(recent, f"{station}: real vs predicted energy used (last 3 days of the test)"))

    # Percentage error for each reading. Zero values become NaN to avoid dividing by zero.
    pct_error = (test["Predicted"] - test["Energy"]).abs() / test["Energy"].abs().replace(0, np.nan)
    within = pd.Series({f"Within {p}%": (pct_error <= p / 100).mean() * 100 for p in (5, 10, 20)})
    # Average error per station, to show where the model struggles most.
    worst = ((test["Predicted"] - test["Energy"]).abs().groupby(test["BS"]).mean()
             .sort_values(ascending=False).head(10).round(2).rename("Average miss"))

    left, right = st.columns(2)
    show(px.bar(x=within.index, y=within.values, range_y=[0, 100], text_auto=".0f",
                title="How close were the predictions?",
                labels={"x": "", "y": "Share of predictions (%)"}), left)
    left.caption("For example, the 'Within 10%' bar is the share of predictions that were no more than "
                 "10% away from the real value.")
    right.write("Base stations with the largest average miss")
    right.dataframe(worst.rename_axis("Base station"), width="stretch")


def saving_page(df, sec):
    st.title("Energy-Saving Opportunities")
    st.write("A sector's radio unit keeps using energy even when almost nobody is using it. This page finds the "
             "quiet moments of each sector, where its radio unit could be switched to a power-saving mode, and "
             "estimates how much energy that might save.")
    st.caption("A saving opportunity is a quiet reading of one sector. This dataset does not record whether a "
               "power-saving mode was already on, so every quiet reading counts. Only radio unit energy is "
               "counted as saved, because the baseband is shared by the whole station. The saving percentage "
               "is an assumption you can adjust, not a measured value.")

    left, right = st.columns(2)
    percentile = left.slider("What counts as quiet? (the quietest % of sector readings)", 5, 50, 25)
    saving_pct = right.slider("Radio energy saved when a quiet sector uses power-saving mode (%)", 5, 50, 20)

    # 'Quiet' is defined as a percentile of load, so the threshold adapts to whatever data is loaded.
    threshold = sec["load"].quantile(percentile / 100)
    low = sec["load"] <= threshold
    candidates = sec[low]
    # The saving is an assumption: the chosen percentage of the radio energy used in those readings.
    estimated = candidates["Radio"].sum() * saving_pct / 100

    kpis({"Quiet means radio capacity in use below": f"{threshold:.1f}%",
          "Quiet sector readings": f"{len(candidates):,}",
          "Estimated energy saved": f"{estimated:,.0f}",
          "Share of all energy used": f"{estimated / df['Energy'].sum():.1%}"})

    # Compare quiet readings with the rest to show how little radio energy drops when sectors are quiet.
    quiet, other = sec[low]["Radio"].mean(), sec[~low]["Radio"].mean()
    # Guard against dividing by zero (or an empty comparison group).
    if other > 0:
        st.info(f"When a sector is quiet its radio unit still uses {quiet / other:.0%} of the energy it uses "
                f"at other times, even though it is carrying much less traffic.")

    # Share of readings that are quiet in each hour, so hours with fewer readings are not under-counted.
    by_hour = low.groupby(sec["hour"]).mean().reindex(range(24), fill_value=0) * 100
    left, right = st.columns(2)
    fig = px.bar(x=by_hour.index, y=by_hour.values, title="When are sectors quiet?",
                 labels={"x": "Hour of the day (0 = midnight)", "y": "Share of readings that are quiet (%)"})
    fig.update_xaxes(dtick=2)
    show(fig, left)
    show(px.bar(x=["Quiet periods", "Other periods"], y=[quiet, other], text_auto=".0f",
                title="Average radio unit energy: quiet vs other periods",
                labels={"x": "", "y": "Average radio unit energy"}), right)
    st.caption("Left: the times of day when sectors are most often quiet, which is when power-saving would help "
               "most. Right: the radio energy that is still used when quiet. Bars start at zero.")

    # One row per sector, ranked by estimated saving.
    top = (candidates.groupby(["BS", "Sector"])["Radio"].sum().mul(saving_pct / 100)
           .sort_values(ascending=False).head(10).iloc[::-1].reset_index())
    top["Label"] = top["BS"] + ", sector " + top["Sector"].astype(int).astype(str)
    show(px.bar(top, x="Radio", y="Label", orientation="h", text_auto=".0f",
                title="The 10 sectors with the largest estimated saving",
                labels={"Radio": "Estimated energy saved", "Label": ""}))
    st.download_button("Download full list of quiet sector readings (CSV)",
                       candidates[["Time", "BS", "Sector", "Radio", "load", "Traffic", "Users"]].to_csv(index=False),
                       "saving_candidates.csv", "text/csv")


def explorer_page(df, sec):
    st.title("Base Station Explorer")
    st.write("Pick one base station to see how much energy it uses, how busy it is, and how that compares "
             "with the other base stations.")
    station = st.selectbox("Choose a base station", sorted_stations(df["BS"]))
    one, one_sec = df[df["BS"] == station], sec[sec["BS"] == station]
    kpis({"Average energy per reading": f"{one['Energy'].mean():.0f}",
          "Average busyness": f"{one['load'].mean():.1f}%",
          "Sectors": f"{one_sec['Sector'].nunique():,}",
          "Share from radio units": f"{one['Radio'].sum() / one['Energy'].sum():.0%}"})

    days = daily(one, Energy=("Energy", "mean"), Busyness=("load", "mean"))
    left, right = st.columns(2)
    show(day_bars(days, "Energy", f"{station}: average energy used, by day", "Average energy used"), left)
    show(day_bars(days, "Busyness", f"{station}: how busy it was, by day", "% of radio capacity in use",
                  color="#2ca02c"), right)

    # A typical day for this station next to the average of all stations.
    mine = one.groupby("hour")["Energy"].mean()
    everyone = df.groupby("hour")["Energy"].mean()
    fig = px.line(pd.DataFrame({station: mine, "Average of all base stations": everyone}).rename_axis("hour"),
                  title=f"A typical day: {station} compared with the average base station",
                  labels={"hour": "Hour of the day (0 = midnight)", "value": "Average energy used", "variable": ""})
    fig.update_yaxes(rangemode="tozero")
    fig.update_layout(height=360, legend=dict(orientation="h", y=-0.25))
    show(fig)

    st.subheader("Sectors of this base station")
    by_sector = one_sec.groupby("Sector").agg(Radio=("Radio", "mean"), Busyness=("load", "mean")).reset_index()
    by_sector["Sector"] = "Sector " + by_sector["Sector"].astype(int).astype(str)
    left, right = st.columns(2)
    show(px.bar(by_sector, x="Sector", y="Radio", text_auto=".0f", title="Average radio unit energy of each sector",
                labels={"Radio": "Average radio unit energy", "Sector": ""}), left)
    show(px.bar(by_sector, x="Sector", y="Busyness", text_auto=".1f", title="How busy each sector is",
                labels={"Busyness": "% of radio capacity in use", "Sector": ""},
                color_discrete_sequence=["#2ca02c"]), right)
    st.caption("A station has one radio unit for each sector. Sectors that face busy areas use more energy "
               "and carry more traffic. The baseband is shared by the whole station and is not shown here.")

    st.subheader("How does this compare with other base stations?")
    ranking = df.groupby("BS")["Energy"].mean().sort_values(ascending=False).reset_index()
    ranking["Group"] = np.where(ranking["BS"] == station, "Selected base station", "Other base stations")
    fig = px.bar(ranking, x="BS", y="Energy", color="Group", title="Average energy used by every base station",
                 category_orders={"BS": list(ranking["BS"])},
                 color_discrete_map={"Selected base station": "#d62728", "Other base stations": "#9ecae1"},
                 labels={"BS": "", "Energy": "Average energy used"})
    fig.update_layout(legend=dict(orientation="h", y=-0.3, title=""))
    show(fig)
    st.caption("Base stations are sorted from the highest to the lowest energy use. The red bar is the one you chose.")


def site_type_page(df, sec):
    st.title("Urban or Rural Guess")
    station = st.selectbox("Choose a base station", sorted_stations(df["BS"]))
    st.write("The dataset does not say where each base station is, but how busy it is, and when, gives a clue. "
             f"The daily comparison uses {DAY_HOURS[0]:02d}:00 to {DAY_HOURS[-1] + 1:02d}:00 as the day and "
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

    left, right = st.columns(2)
    show(typical_day_chart(hourly, types, "When is each type of station busiest?"), left)
    show(day_evening_bars(by_type, "Average busyness by day and in the evening"), right)
    st.caption("Left: the average busyness of each type through the day. Right: the average busyness in the "
               "daytime and in the evening. Stations with no clear lead are labelled Unclear, and a sign only "
               f"counts if it is at least {margin:.0%} away from normal.")

    show_type = st.radio("Show base stations that are", ["All"] + LOCATION_TYPES, horizontal=True)
    table = types if show_type == "All" else types[types["Type"] == show_type]
    table = table.loc[sorted_stations(pd.Series(table.index))]
    table = table.rename(columns={"Overall load": "Overall busyness (%)", "Daytime load": "Daytime busyness (%)",
                                  "Evening load": "Evening busyness (%)"})
    st.dataframe(table[["Type", "Overall busyness (%)", "Daytime busyness (%)", "Evening busyness (%)",
                        "Overall vs typical", "Daytime vs evening", "Why"]].round(2).rename_axis("Base station"),
                 width="stretch")


# Weather
# Names used in the Open-Meteo file and the shorter names used in the app.
WEATHER_COLUMNS = {"temperature_2m (°C)": "Temperature (°C)", "precipitation (mm)": "Rain (mm)",
                   "cloud_cover (%)": "Cloud cover (%)", "wind_speed_10m (km/h)": "Wind speed (km/h)",
                   "relative_humidity_2m (%)": "Humidity (%)"}
FACTORS = list(WEATHER_COLUMNS.values())
RAIN, CLOUD = "Rain (mm)", "Cloud cover (%)"
# The kinds of usage that can be compared with the weather, and the column behind each.
USAGE_MEASURES = {"Busyness (% of radio capacity in use)": "load", "Data traffic": "Traffic",
                  "Connected users": "Users", "Energy used": "Energy"}
STRENGTH_WORDS = [(0.1, "negligible"), (0.3, "weak"), (0.5, "moderate"), (1.01, "strong")]
ALL_PERIODS = "All periods together"
# Weather files state their own time zone. They are all converted to the local time of the
# weather location, which is the clock the usage data follows (see the notes on the page).
LOCAL_TZ = "Europe/Bratislava"
# An hour is only used if at least this share of its expected readings is present.
MIN_COVERAGE = 0.75
MIN_HOURS_PER_DAY = 12


def parse_weather(content):
    """Read an Open-Meteo CSV and return hourly weather in local time.

    The file starts with a few lines about the location (including its UTC offset), then the
    hourly table. Files can use different time zones (for example one in GMT and another in
    GMT+1), so every file is converted to UTC using its own offset and then to local time.
    """
    lines = content.decode("utf-8-sig").splitlines()
    start = next((i for i, line in enumerate(lines) if line.lower().startswith("time")), None)
    if start is None:
        raise ValueError("no 'time' column found, so this does not look like an Open-Meteo weather file")
    offset = 0
    if start >= 2 and "utc_offset_seconds" in lines[0]:
        offset = int(pd.read_csv(StringIO("\n".join(lines[:2])))["utc_offset_seconds"].iloc[0])
    weather = pd.read_csv(StringIO("\n".join(lines[start:]))).rename(columns={"time": "Time", **WEATHER_COLUMNS})
    missing = [name for name in FACTORS if name not in weather.columns]
    if missing:
        raise ValueError(f"missing weather columns: {', '.join(missing)}")
    weather["Time"] = pd.to_datetime(weather["Time"], errors="coerce")
    for name in FACTORS:
        weather[name] = pd.to_numeric(weather[name], errors="coerce")
    weather = weather[["Time"] + FACTORS].dropna()
    utc = (weather["Time"] - pd.Timedelta(seconds=offset)).dt.tz_localize("UTC")
    weather["Time"] = utc.dt.tz_convert(LOCAL_TZ).dt.tz_localize(None)
    return weather


def looks_like_weather(path):
    """True for Open-Meteo files, recognised by their name or by the first lines of the file."""
    if "open-meteo" in path.name.lower() or "weather" in path.name.lower():
        return True
    try:
        head = path.read_bytes()[:400].decode("utf-8-sig", errors="ignore")
    except OSError:
        return False
    return "utc_offset_seconds" in head or "temperature_2m" in head


def default_weather_files():
    """Every weather file in the data folder (one file per period, for example March.csv)."""
    for folder in DATA_DIRS:
        if folder.exists():
            found = sorted(p for p in folder.glob("*.csv") if looks_like_weather(p))
            if found:
                return [(p.name, p.read_bytes()) for p in found]
    return []


@st.cache_data(show_spinner="Loading weather...")
def load_weather(uploaded):
    files = uploaded or default_weather_files()
    if not files:
        raise ValueError("No weather files found. Put the Open-Meteo CSV files in the 'data' folder next to "
                         "app.py, or upload them on this page.")
    parts = []
    for name, content in files:
        try:
            parts.append(parse_weather(content))
        except ValueError as err:
            raise ValueError(f"{name}: {err}")
    # If two files overlap, keep one row per hour.
    return pd.concat(parts).drop_duplicates("Time").sort_values("Time").reset_index(drop=True)


def common_stations(df, weather):
    """Base stations that have usage data in every period covered by the weather files."""
    rows = df[df["Time"].dt.floor("h").isin(weather["Time"])]
    per_period = list(rows.groupby(rows["Time"].dt.to_period("M"))["BS"].agg(set))
    return sorted(set.intersection(*per_period), key=lambda s: (len(s), s)) if per_period else []


def hourly_usage(df, weather, stations=None):
    """One row per hour: the average of each usage measure over the base stations, with that hour's weather."""
    rows = df if stations is None else df[df["BS"].isin(stations)]
    rows = rows.assign(Time=rows["Time"].dt.floor("h"))
    hourly = (rows.groupby("Time").agg(load=("load", "mean"), Traffic=("Traffic", "mean"), Users=("Users", "mean"),
                                       Energy=("Energy", "mean"), readings=("BS", "size")).reset_index())
    both = hourly.merge(weather, on="Time")   # only hours that exist in both datasets are compared
    # Every base station is read four times an hour. Hours with many missing readings are left out,
    # because their average would be less reliable.
    both["Period"] = both["Time"].dt.strftime("%B %Y")
    stations_per_period = rows.groupby(rows["Time"].dt.strftime("%B %Y"))["BS"].nunique()
    expected = both["Period"].map(stations_per_period) * 4
    both = both[both["readings"] >= MIN_COVERAGE * expected].copy()
    both["hour"] = both["Time"].dt.hour
    both["weekend"] = both["Time"].dt.dayofweek >= 5
    both["day"] = both["Time"].dt.normalize()
    # The test compares hours within the same day, so a day needs enough hours to say anything.
    both = both[both.groupby("day")["Time"].transform("size") >= MIN_HOURS_PER_DAY]
    return both.reset_index(drop=True)


def residuals(values, design):
    """What is left of `values` after the part explained by the columns of `design` is removed."""
    beta = np.linalg.lstsq(design, np.asarray(values, dtype=float), rcond=None)[0]
    return np.asarray(values, dtype=float) - design @ beta


def remove_daily_rhythm(both, measure):
    """Usage and weather with each day's own level and the normal time-of-day pattern taken out.

    Usage swings with the time of day (and weekday or weekend), and so does the weather
    (afternoons are warmer than nights). Slower things also move both: the season, usage growing
    over the weeks, holidays, and which base stations report. Comparing raw numbers would mostly
    show these, not the weather. So the test only uses differences *within each day*:
      usage   = % above or below what is normal for that hour, after removing the day's own level
                and the shared weekday/weekend hour-by-hour pattern
      weather = how much warmer, wetter and so on than the day's own level and the usual hourly pattern
    Anything that is the same for a whole day, or changes slowly over days, cannot be mistaken for weather.
    """
    both = both[both[measure] > 0].reset_index(drop=True)
    day = pd.get_dummies(both["day"]).astype(float).to_numpy()
    hour_week = pd.get_dummies(both["hour"].astype(str) + both["weekend"].astype(str), drop_first=True).astype(float).to_numpy()
    hour_only = pd.get_dummies(both["hour"], drop_first=True).astype(float).to_numpy()

    out = both[["Time", "day", "hour", "Period"]].copy()
    # Usage is multiplicative (a busy hour is busy by a percentage), so the pattern is removed on a log scale.
    out["Usage vs normal (%)"] = (np.exp(residuals(np.log(both[measure]), np.hstack([day, hour_week]))) - 1) * 100
    for name in FACTORS:
        out[name] = residuals(both[name], np.hstack([day, hour_only]))
        out[f"raw {name}"] = both[name]
    out[f"raw {measure}"] = both[measure]
    return out


def safe_corr(a, b):
    """Correlation that returns 0 instead of an error when one side never changes."""
    if np.std(a) == 0 or np.std(b) == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def corr_with_range(x, y, days, n_resamples=2000, seed=0):
    """Correlation of x and y, plus a 99% range found by resampling whole days.

    Hours next to each other are alike (a rainy hour is usually followed by another), so the
    hours are not independent. Resampling whole days with replacement respects that and gives a
    more honest range than the usual formula. If the range includes 0, the link could be chance.
    The range is 99% (stricter than the usual 95%) because five weather factors are tested at once,
    which makes a lucky result more likely.
    """
    r = safe_corr(x, y)
    rng = np.random.default_rng(seed)
    groups = [np.where(days == d)[0] for d in np.unique(days)]
    draws = []
    for _ in range(n_resamples):
        pick = rng.integers(0, len(groups), len(groups))
        idx = np.concatenate([groups[i] for i in pick])
        draws.append(safe_corr(x[idx], y[idx]))
    low, high = np.percentile(draws, [0.5, 99.5])
    return r, float(low), float(high)


def strength(r):
    return next(word for limit, word in STRENGTH_WORDS if abs(r) < limit)


def swing_text(size, factor):
    """A typical swing with its unit, for example '4.2 °C' or '13.1%'."""
    unit = factor.split("(")[-1].rstrip(")")
    return f"{size:.1f}{unit}" if unit == "%" else f"{size:.1f} {unit}"


@st.cache_data(show_spinner="Testing the weather effect...")
def weather_analysis(both, measure):
    """Link between each weather factor and usage, for all periods together and for each period alone.

    Returns the results table and the adjusted hourly data. The adjustment is done once on all
    the data, and the periods are then looked at separately, so they are all measured the same way.
    """
    adjusted = remove_daily_rhythm(both, measure)
    raw_usage = adjusted[f"raw {measure}"].to_numpy()
    scopes = {ALL_PERIODS: np.ones(len(adjusted), dtype=bool)}
    for period in adjusted["Period"].unique():
        scopes[period] = (adjusted["Period"] == period).to_numpy()
    rows = []
    for scope, mask in scopes.items():
        part = adjusted[mask]
        days = part["day"].to_numpy()
        for name in FACTORS:
            raw = corr_with_range(part[f"raw {name}"].to_numpy(), raw_usage[mask], days)
            adj = corr_with_range(part[name].to_numpy(), part["Usage vs normal (%)"].to_numpy(), days)
            # A link counts as clear only if the range excludes 0 and it is not negligible.
            clear = (adj[1] > 0 or adj[2] < 0) and abs(adj[0]) >= 0.1
            # Effect size in plain terms: how much usage changes (in %) when the weather factor is
            # one typical step (one standard deviation) away from its normal.
            swing = float(part[name].std())
            slope = float(np.polyfit(part[name], part["Usage vs normal (%)"], 1)[0]) if swing > 0 else 0.0
            rows.append({"Scope": scope, "Factor": name, "Raw r": raw[0], "Raw low": raw[1], "Raw high": raw[2],
                         "r": adj[0], "Low": adj[1], "High": adj[2], "Clear": clear,
                         "Swing": swing, "Effect": slope * swing, "Hours": int(mask.sum()),
                         "Days": int(part["day"].nunique())})
    return pd.DataFrame(rows), adjusted


def weather_groups(adjusted, factor):
    """Sort hours into easy-to-read weather groups. Returns (labels, order from low to high, axis title)."""
    if factor == RAIN:
        values = adjusted[f"raw {factor}"]
        labels = pd.Series("Dry (no rain)", index=values.index)
        wet = values > 0
        order = ["Dry (no rain)"]
        if wet.sum() >= 20:
            middle = values[wet].median()
            light, heavy = f"Light rain (up to {middle:.1f} mm)", f"Heavier rain (over {middle:.1f} mm)"
            labels[wet & (values <= middle)], labels[wet & (values > middle)] = light, heavy
            order += [light, heavy]
        else:
            labels[wet] = "Rain"
            order += ["Rain"]
        return labels, order, "Rain in that hour"
    if factor == CLOUD:
        # Cloud cover sits at 100% for many hours, so equal-sized groups would not work here.
        order = ["Clear (under 25%)", "Partly cloudy (25 to 75%)", "Overcast (over 75%)"]
        values = adjusted[f"raw {factor}"]
        return pd.cut(values, [-1, 25, 75, 101], labels=order).astype(str), order, "Cloud cover in that hour"
    # Five equal-sized groups of how much the weather differed from usual for that period and hour.
    unit = factor.split("(")[-1].rstrip(")")
    values = adjusted[factor]
    group = pd.qcut(values.rank(method="first"), 5, labels=False)
    ranges = values.groupby(group).agg(["min", "max"])
    names = {k: f"{row['min']:+.0f} to {row['max']:+.0f}" for k, row in ranges.iterrows()}
    return group.map(names), [names[k] for k in sorted(names)], f"{factor.split(' (')[0]}: difference from usual for that period and hour ({unit})"


def weather_page(df, sec):
    st.title("Weather Effects")
    st.write("Does the weather change how much people use the mobile network? This page compares the "
             "hourly weather with the hourly usage of the base stations, using the three periods that have "
             "weather data: March, September and October 2023.")
    with st.expander("How is this tested?"):
        st.markdown(
            "- **The problem**: usage rises and falls with the clock (quiet at night, busy in the day), and "
            "temperature does too. The three periods also differ in season and in how many base stations "
            "report (March and September have 5, October has 24). Comparing raw numbers would mostly show "
            "the time of day and the season, not the weather.\n"
            "- **The fix**: for every hour, usage is expressed as how far it is above or below normal for "
            "that hour of the day (weekdays and weekends separately), after taking out each period's own "
            "level. Each weather factor is expressed the same way, as warmer or wetter than usual *for that "
            "period and hour*. By default only base stations that have data in all three periods are used, "
            "so every period is measured on the same stations.\n"
            "- **The test**: the link between the two is measured with a correlation (**r**), where 0 means no "
            "link, +1 means they rise together and -1 means one rises when the other falls. The range shown "
            "around it is found by repeating the test on random re-draws of the days. It is a 99% range, "
            "stricter than usual because five factors are tested at once and one could look clear by luck. If the "
            "range includes 0, the link cannot be told apart from chance.\n"
            "- **Checking it holds up**: the same test is also run on each period separately. A real effect "
            "should point the same way in most of them.")

    uploaded = st.file_uploader("Use different weather files (optional)", type="csv", accept_multiple_files=True,
                                help="Open-Meteo hourly CSV files with temperature, precipitation, cloud cover, wind "
                                     "speed and relative humidity. By default the files in the data folder are used.")
    try:
        weather = load_weather(tuple((f.name, f.getvalue()) for f in uploaded or []) or None)
    except Exception as err:
        st.error(f"Could not load the weather data: {err}")
        return

    # This page always uses every day that has weather data, whatever the sidebar setting says,
    # because the weather files cover days that the "complete days" filter removes.
    full, _, _ = load_data(st.session_state.get("network_files"), False)
    common = common_stations(full, weather)
    left, right = st.columns(2)
    choices = [f"Same {len(common)} base stations in every period (fairest)", "All base stations available"]
    stations_choice = left.radio("Which base stations?", choices if common else choices[1:], horizontal=True,
                                 help="March and September only have 5 base stations, October has 24. Using the "
                                      "same stations in every period makes the periods directly comparable.")
    measure_name = right.selectbox("Which kind of usage should be compared with the weather?", list(USAGE_MEASURES))
    measure = USAGE_MEASURES[measure_name]

    both = hourly_usage(full, weather, common if stations_choice == choices[0] else None)
    if both["day"].nunique() < 7:
        st.warning("Fewer than 7 days overlap between the usage data and the weather data, which is too little "
                   "to test reliably. Check that the weather files cover the same dates as the usage data.")
        return
    table, adjusted = weather_analysis(both, measure)
    combined = table[table["Scope"] == ALL_PERIODS].set_index("Factor").loc[FACTORS].reset_index()
    periods = [p for p in table["Scope"].unique() if p != ALL_PERIODS]
    kpis({"Hours compared": f"{len(adjusted):,}", "Days": f"{adjusted['day'].nunique():,}",
          "Periods": f"{len(periods)}", "Hours with rain": f"{(adjusted['raw ' + RAIN] > 0).sum():,}",
          "Temperature range": f"{adjusted['raw Temperature (°C)'].min():.0f} to {adjusted['raw Temperature (°C)'].max():.0f} °C"})
    st.caption(f"Periods: {', '.join(periods)}. Weather times are converted to local time to match the usage data. "
               "The weather is for one location.")

    # Headline answer
    label = measure_name.split(" (")[0].lower()
    normal_variation = adjusted["Usage vs normal (%)"].std()
    clear = combined[combined["Clear"]]
    if clear.empty:
        st.success(f"**Answer: no clear weather effect on {label}.** Once the time of day and the season are taken "
                   f"out, none of the five weather factors moves it by an amount that can be told apart from chance.")
    else:
        parts = [f"{row['Factor'].split(' (')[0].lower()} ({strength(row['r'])}, "
                 f"{'higher' if row['r'] > 0 else 'lower'} when it is higher)" for _, row in clear.iterrows()]
        top = clear.loc[clear["r"].abs().idxmax()]
        by_period = table[(table["Factor"] == top["Factor"]) & (table["Scope"] != ALL_PERIODS)]
        agree = int((np.sign(by_period["r"]) == np.sign(top["r"])).sum())
        kind = "a possible weak" if strength(top["r"]) == "weak" else f"a {strength(top['r'])}"
        st.warning(f"**Answer: {kind} weather effect on {label}.** It goes beyond chance for: "
                   f"{', '.join(parts)}. For {top['Factor'].split(' (')[0].lower()}, a typical swing "
                   f"({swing_text(top['Swing'], top['Factor'])}) changes {label} by about {top['Effect']:+.1f}%. "
                   f"For comparison, {label} varies by about {normal_variation:.0f}% from hour to hour anyway. "
                   f"The direction is the same in {agree} of {len(by_period)} periods. Many comparisons are made here "
                   f"(five factors, four kinds of usage, two station choices), so treat a single result as a hint "
                   f"unless it also appears for the other kinds of usage.")

    # Raw vs adjusted
    combined = combined.sort_values("r", key=abs)
    order = list(combined["Factor"])

    def dot_plot(data, low, high, r, title, **kwargs):
        plot = pd.DataFrame({"Factor": data["Factor"], "r": data[r], "plus": data[high] - data[r],
                             "minus": data[r] - data[low]})
        for column in kwargs.pop("extra", []):
            plot[column] = data[column].to_numpy()
        fig = px.scatter(plot, x="r", y="Factor", error_x="plus", error_x_minus="minus", title=title,
                         category_orders={"Factor": order, **kwargs.pop("category_orders", {})}, range_x=[-1, 1],
                         labels={"r": "Link with usage (-1 to +1)", "Factor": ""}, **kwargs)
        fig.update_traces(marker_size=11)
        fig.add_vline(x=0, line_dash="dash", line_color="grey")
        fig.update_layout(height=360)
        return fig

    left, right = st.columns(2)
    show(dot_plot(combined, "Raw low", "Raw high", "Raw r", "Before taking out time of day and season"), left)
    show(dot_plot(combined, "Low", "High", "r", "After taking them out (the fair test)"), right)
    st.caption("Each dot is how closely a weather factor moves with usage, using all periods together. Dots right "
               "of the dashed line mean usage is higher when that factor is higher, and dots left of it mean "
               "lower. The lines are the 99% range: if a line crosses the dashed line, the link could be chance. "
               "The left chart is misleading because the time of day and the season drive both sides, so only the "
               "right chart is the fair test.")

    st.subheader("Does the same thing happen in each period?")
    each = table.copy()
    scope_order = [ALL_PERIODS] + periods
    each["Scope"] = pd.Categorical(each["Scope"], scope_order, ordered=True)
    each = each.sort_values("Scope")
    fig = dot_plot(each, "Low", "High", "r", "Link with usage in each period (fair test)", extra=["Scope"],
                   facet_col="Scope", category_orders={"Scope": scope_order})
    fig.update_layout(height=380)
    fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
    show(fig)
    st.caption("The same fair test run on all the data (left) and on each period alone. A real effect should "
               "point the same way in most periods. A period with fewer days has longer lines, because less "
               "data means less certainty.")

    summary = pd.DataFrame({
        "Weather factor": combined["Factor"],
        "A typical swing": [swing_text(sw, f) for sw, f in zip(combined["Swing"], combined["Factor"])],
        "Link": [strength(r) for r in combined["r"]],
        "Direction (compared with normal)": ["-" if abs(r) < 0.1 else ("higher when it is higher" if r > 0 else "lower when it is higher")
                                             for r in combined["r"]],
        "Clear (beyond chance)": ["Yes" if c else "No" for c in combined["Clear"]],
        f"Change in {label} for a typical swing (%)": combined["Effect"].round(1)}).iloc[::-1]
    st.dataframe(summary.set_index("Weather factor"), width="stretch")
    st.caption("A typical swing is how far the weather usually moves away from normal for that period and time "
               "of day (one standard deviation). The last column shows how much the chosen usage measure changes "
               "for such a swing.")

    # One factor in detail
    st.subheader("Look at one weather factor in detail")
    factor = st.selectbox("Weather factor", FACTORS, index=FACTORS.index(RAIN))
    name = factor.split(" (")[0].lower()
    labels, group_order, group_title = weather_groups(adjusted, factor)
    by_group = (adjusted.assign(Group=labels)
                .groupby("Group")["Usage vs normal (%)"].agg(["mean", "size"]).reindex(group_order).dropna())
    plot = pd.DataFrame({"Group": [f"{g}<br>({int(n):,} hours)" for g, n in zip(by_group.index, by_group["size"])],
                         "Usage vs normal (%)": by_group["mean"].values})
    fig = px.bar(plot, x="Group", y="Usage vs normal (%)", text_auto="+.1f",
                 title=f"Usage compared with normal, by {name}",
                 labels={"Group": group_title, "Usage vs normal (%)": "Usage compared with normal for that hour (%)"})
    fig.add_hline(y=0, line_color="grey")
    fig.update_layout(height=380)
    show(fig)
    row = combined[combined["Factor"] == factor].iloc[0]
    st.caption(f"A bar at 0 means usage was exactly normal for that period and time of day. For {name} the link is "
               f"{strength(row['r'])} (r = {row['r']:+.2f}, 99% range {row['Low']:+.2f} to {row['High']:+.2f}), "
               f"so the effect is {'clear' if row['Clear'] else 'not clear'}.")

    # Day by day, so the pattern can be checked by eye
    key = f"raw {factor}"
    daily_weather = adjusted.groupby("day")[key].sum() if factor == RAIN else adjusted.groupby("day")[key].mean()
    daily_usage = adjusted.groupby("day")["Usage vs normal (%)"].mean()
    days = pd.DataFrame({"Time": daily_usage.index, "Usage": daily_usage.values, "Weather": daily_weather.values})
    day_label = "Total rain per day (mm)" if factor == RAIN else f"Average {factor}"
    left, right = st.columns(2)
    show(day_bars(days, "Usage", "Usage compared with normal, by day", "Usage compared with normal (%)",
                  color="#2ca02c"), left)
    show(day_bars(days, "Weather", f"{name.capitalize()}, by day", day_label), right)
    st.caption("Compare the two charts day by day. Gaps are days without data. If the weather really mattered, "
               "the days with the most rain (or the most extreme value) would stand out in the usage chart too.")

    with st.expander("Things to keep in mind"):
        st.markdown(
            "- Only a few weeks of data are available (about 4 days in March, 11 in September and 18 in "
            "October), and rain is light and patchy, so small effects could be missed.\n"
            "- The weather comes from **one location**, while the base stations are spread out and their "
            "positions are not in the dataset.\n"
            "- **Time zones**: the weather files use different clocks (March and September are in GMT, October "
            "is in GMT+1). Each is converted using the time zone in its own header to local time. The usage "
            "data does not state its time zone, but its daily pattern does not shift between March and "
            "September, which means it follows local clock time including daylight saving.\n"
            "- Five weather factors are tested, so one of them could look clear by chance. A finding is more "
            "believable if it shows up for several kinds of usage (try the selector above) and in most periods.\n"
            "- A link between two things does not prove one causes the other, and no link here does not prove "
            "that weather can never matter (for example during a storm).\n"
            "- Weekdays and weekends are treated as two kinds of day. Holidays or events on particular days "
            "are not known and could affect usage as well.")


# App
# Maps sidebar names to page functions, so adding a page only needs one new entry here.
PAGES = {
    "Overview": overview_page,
    "Energy patterns": patterns_page,
    "Predictions": predictions_page,
    "Saving opportunities": saving_page,
    "Base station explorer": explorer_page,
    "Urban or rural guess": site_type_page,
    "Weather effects": weather_page,
}


def main():
    st.sidebar.title("Energy Dashboard")
    files = st.sidebar.file_uploader("Load a different dataset (optional)", type="csv", accept_multiple_files=True,
                                     help="By default the 5G file (Dataset_01_NR_1800.csv) is loaded from the data "
                                          "folder. Upload one or both band files (4G and 5G) to use them instead.")
    only_complete = st.sidebar.checkbox("Only use complete days", value=True,
                                        help="Some days in Dataset_01 have only a few base stations reporting, and the "
                                             "first and last days are partial. Averages over those days would "
                                             "depend on which stations happened to report, so they are left out.")
    # Show a readable message if the file has the wrong columns or format, instead of a traceback.
    network_files = tuple((f.name, f.getvalue()) for f in files) or None
    # The weather page needs the data for all days, so it loads it again with these same files.
    st.session_state["network_files"] = network_files
    try:
        df, sec, source = load_data(network_files, only_complete)
    except Exception as err:
        st.error(f"Could not load data: {err}")
        st.stop()

    st.sidebar.success(f"Source: {source}")
    page = st.sidebar.radio("Page", list(PAGES))
    st.sidebar.caption(f"{len(df):,} readings, {df['BS'].nunique():,} base stations, "
                       f"{df['Time'].dt.normalize().nunique():,} days")
    st.sidebar.caption(f"{df['Time'].min():%d %b %Y %H:%M} to {df['Time'].max():%d %b %Y %H:%M}")
    PAGES[page](df, sec)


main()