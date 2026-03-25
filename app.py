
import io
import re
from pathlib import Path
from typing import Dict, List
import datetime as dt

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="AOP Planner Dashboard", layout="wide")

DEFAULT_AOP_FILE = Path(__file__).parent / "DAAOP.csv"
DEFAULT_TEAM_FILE = Path(__file__).parent / "Team_DPAOP.csv"
MONTH_FORMAT = "%b-%Y"


@st.cache_data(show_spinner=False)
def load_aop_data(file_bytes: bytes | None = None, filename: str | None = None) -> Dict[str, pd.DataFrame]:
    source_name = filename or DEFAULT_AOP_FILE.name
    suffix = Path(source_name).suffix.lower()

    if file_bytes is not None:
        if suffix == ".csv":
            raw = pd.read_csv(io.BytesIO(file_bytes))
        else:
            raw = pd.read_excel(io.BytesIO(file_bytes), sheet_name=0)
    else:
        raw = pd.read_csv(DEFAULT_AOP_FILE)

    raw.columns = [str(c).strip() for c in raw.columns]
    raw = raw[raw["Program Name"].notna()].copy()
    raw = raw[raw["Program Name"].astype(str).str.strip().ne("")].copy()

    id_cols = [
        "Sr. No.","Institute","Sales Vertical","Vertical Abv","Category","Cluster Code","Type",
        "Program Name","SFDC Code","SSD (T)","SED (T)","AO (T)","Fees","Inside sales Target",
        "#","Inside Sales SM","Inside Sales TL",
    ]
    summary_cols = [
        "TT Target","AOP Target","AOP GSV","A2E %","TT App Target","AOP Apps","Total GSV Till March 27",
    ]

    def is_month_col(col: str) -> bool:
        base = re.sub(r"\.(1|2)$", "", str(col))
        dt_val = pd.to_datetime(base, errors="coerce")
        return not pd.isna(dt_val)

    keep_cols = [c for c in raw.columns if c in id_cols + summary_cols or is_month_col(c)]
    raw = raw[keep_cols].copy()

    def classify_month_col(col: str) -> tuple[str, str]:
        col = str(col)
        if col.endswith(".1"):
            return col[:-2], "apps"
        if col.endswith(".2"):
            return col[:-2], "gsv"
        return col, "enrol"

    date_cols_enrol, date_cols_apps, date_cols_gsv = [], [], []
    for c in raw.columns:
        if is_month_col(c):
            _, block = classify_month_col(c)
            if block == "enrol":
                date_cols_enrol.append(c)
            elif block == "apps":
                date_cols_apps.append(c)
            else:
                date_cols_gsv.append(c)

    numeric_cols = [
        "Fees","Inside sales Target","TT Target","AOP Target","AOP GSV","A2E %",
        "TT App Target","AOP Apps","Total GSV Till March 27",
    ] + date_cols_enrol + date_cols_apps + date_cols_gsv

    for c in numeric_cols:
        if c in raw.columns:
            raw[c] = pd.to_numeric(raw[c], errors="coerce")

    for c in ["SSD (T)", "SED (T)", "AO (T)"]:
        if c in raw.columns:
            raw[c] = pd.to_datetime(raw[c], errors="coerce")

    def derive_base_program(row: pd.Series) -> str:
        code = str(row.get("SFDC Code", "")).strip()
        program = str(row.get("Program Name", "")).strip()
        if code and code.lower() != "nan":
            base = re.sub(r"([_-])\d{1,3}$", "", code)
            return base if base != code else code
        if program and program.lower() != "nan":
            tokens = program.split()
            if tokens and re.fullmatch(r"\d{1,3}(st|nd|rd|th)?", tokens[-1].lower()):
                return " ".join(tokens[:-1]).strip()
            return program
        return "Unknown"

    def derive_batch_number(row: pd.Series) -> str:
        code = str(row.get("SFDC Code", "")).strip()
        program = str(row.get("Program Name", "")).strip()
        m = re.search(r"([_-])(\d{1,3})$", code)
        if m:
            return m.group(2)
        tokens = program.split()
        if tokens:
            m2 = re.fullmatch(r"(\d{1,3})(st|nd|rd|th)?", tokens[-1].lower())
            if m2:
                return m2.group(1)
        return ""

    raw["Base Program"] = raw.apply(derive_base_program, axis=1)
    raw["Batch No"] = raw.apply(derive_batch_number, axis=1)

    batch_counts = raw.groupby("Base Program", as_index=False).agg(
        No_of_Batches=("SFDC Code", lambda s: pd.Series(s.astype(str).str.strip()).replace("nan", np.nan).nunique())
    )
    raw = raw.merge(batch_counts, on="Base Program", how="left")

    raw["Sales Window Days"] = (raw["SED (T)"] - raw["SSD (T)"]).dt.days + 1
    raw["Sales Window Days"] = raw["Sales Window Days"].where(raw["Sales Window Days"] > 0)
    raw["SSD to AO Gap"] = (raw["AO (T)"] - raw["SSD (T)"]).dt.days
    raw["SED to AO Gap"] = (raw["AO (T)"] - raw["SED (T)"]).dt.days
    raw["Likely Enrollments per Day"] = np.where(raw["Sales Window Days"] > 0, raw["AOP Target"] / raw["Sales Window Days"], np.nan)
    raw["Likely Applications per Day"] = np.where(raw["Sales Window Days"] > 0, raw["AOP Apps"] / raw["Sales Window Days"], np.nan)
    raw["Likely GSV per Day"] = np.where(raw["Sales Window Days"] > 0, raw["AOP GSV"] / raw["Sales Window Days"], np.nan)
    raw["Target Intensity"] = np.select(
        [
            raw["Likely Enrollments per Day"] >= 2,
            raw["Likely Enrollments per Day"] >= 1,
            raw["Likely Enrollments per Day"] >= 0.5,
        ],
        ["Very High", "High", "Medium"],
        default="Low",
    )
    raw["SSD Month"] = raw["SSD (T)"].dt.to_period("M").astype(str)
    raw["SED Month"] = raw["SED (T)"].dt.to_period("M").astype(str)

    def fee_band(x):
        if pd.isna(x):
            return "Unknown"
        if x < 50000:
            return "<50K"
        if x < 100000:
            return "50K-1L"
        if x < 200000:
            return "1L-2L"
        if x < 300000:
            return "2L-3L"
        if x < 500000:
            return "3L-5L"
        return "5L+"

    raw["Fee Band"] = raw["Fees"].apply(fee_band)
    raw["Implied Fee from AOP"] = np.where(raw["AOP Target"] > 0, (raw["AOP GSV"] * 10000000) / raw["AOP Target"], np.nan)

    def melt_block(cols: List[str], value_name: str) -> pd.DataFrame:
        idv = [c for c in id_cols + summary_cols + ["Base Program", "Batch No", "No_of_Batches"] if c in raw.columns]
        df2 = raw[idv + cols].copy()
        long_df = df2.melt(id_vars=idv, value_vars=cols, var_name="MonthRaw", value_name=value_name)
        long_df["MonthBase"] = long_df["MonthRaw"].astype(str).str.replace(r"\.(1|2)$", "", regex=True)
        long_df["Month"] = pd.to_datetime(long_df["MonthBase"], errors="coerce")
        long_df[value_name] = pd.to_numeric(long_df[value_name], errors="coerce").fillna(0)
        return long_df.drop(columns=["MonthRaw", "MonthBase"])

    enrol_long = melt_block(date_cols_enrol, "Enrollments")
    apps_long = melt_block(date_cols_apps, "Applications")
    gsv_long = melt_block(date_cols_gsv, "GSV_Cr")

    join_keys = ["Program Name", "SFDC Code", "Base Program", "Batch No", "No_of_Batches", "Month"]
    combined = enrol_long.merge(apps_long[join_keys + ["Applications"]], on=join_keys, how="left").merge(
        gsv_long[join_keys + ["GSV_Cr"]], on=join_keys, how="left"
    )
    combined["Applications"] = combined["Applications"].fillna(0)
    combined["GSV_Cr"] = combined["GSV_Cr"].fillna(0)
    combined = combined[combined["Month"].notna()].copy()
    combined["MonthLabel"] = combined["Month"].dt.strftime(MONTH_FORMAT)

    return {"raw": raw, "combined": combined, "source_name": source_name}


@st.cache_data(show_spinner=False)
def load_team_data(file_bytes: bytes | None = None, filename: str | None = None) -> Dict[str, pd.DataFrame]:
    source_name = filename or DEFAULT_TEAM_FILE.name
    suffix = Path(source_name).suffix.lower()

    if file_bytes is not None:
        if suffix == ".csv":
            raw = pd.read_csv(io.BytesIO(file_bytes))
        else:
            raw_sheet = pd.read_excel(io.BytesIO(file_bytes), header=None)
            headers = raw_sheet.iloc[1, 1:].tolist()
            raw = raw_sheet.iloc[2:, 1:].copy()
            raw.columns = headers
    else:
        raw = pd.read_csv(DEFAULT_TEAM_FILE)

    raw.columns = [c if isinstance(c, (pd.Timestamp, dt.datetime)) else str(c).strip() for c in raw.columns]
    raw = raw[raw["Advisor"].notna()].copy()
    raw["SM"] = raw["SM"].astype(str).str.strip()
    raw["Advisor"] = raw["Advisor"].astype(str).str.strip()
    raw["DOJ"] = pd.to_datetime(raw["DOJ"], errors="coerce")

    month_cols = [c for c in raw.columns if isinstance(c, (pd.Timestamp, dt.datetime))]
    for c in month_cols:
        raw[c] = pd.to_numeric(raw[c], errors="coerce")

    advisor_long = raw.melt(
        id_vars=["SR. No", "SM", "Advisor", "DOJ"],
        value_vars=month_cols,
        var_name="Month",
        value_name="Advisor Plan"
    )
    advisor_long["Month"] = pd.to_datetime(advisor_long["Month"], errors="coerce")
    advisor_long["Advisor Plan"] = pd.to_numeric(advisor_long["Advisor Plan"], errors="coerce").fillna(0)
    advisor_long["MonthLabel"] = advisor_long["Month"].dt.strftime(MONTH_FORMAT)
    advisor_long["DOJ Month"] = advisor_long["DOJ"].dt.to_period("M").astype(str)
    advisor_long["Is Active by Month"] = np.where(
        advisor_long["DOJ"].notna() & advisor_long["Month"].notna() & (advisor_long["DOJ"] <= advisor_long["Month"] + pd.offsets.MonthEnd(0)),
        "Active",
        "Pre-Join / Unknown"
    )
    advisor_long["Advisor Load Band"] = pd.cut(
        advisor_long["Advisor Plan"],
        bins=[-np.inf, 2, 4, 6, 8, np.inf],
        labels=["Very Light", "Light", "Moderate", "High", "Very High"]
    ).astype(str).replace("nan", "Unknown")

    return {"raw": raw, "long": advisor_long, "source_name": source_name}


def apply_aop_filters(df: pd.DataFrame) -> pd.DataFrame:
    st.sidebar.header("Filters / Drawer")
    institute = st.sidebar.multiselect("Institute", sorted(df["Institute"].dropna().astype(str).unique().tolist()))
    category = st.sidebar.multiselect("Category", sorted(df["Category"].dropna().astype(str).unique().tolist()))
    vertical = st.sidebar.multiselect("Sales Vertical", sorted(df["Sales Vertical"].dropna().astype(str).unique().tolist()))
    sm = st.sidebar.multiselect("Inside Sales SM", sorted(df["Inside Sales SM"].dropna().astype(str).unique().tolist()))
    tl = st.sidebar.multiselect("Inside Sales TL", sorted(df["Inside Sales TL"].dropna().astype(str).unique().tolist()))
    base_program = st.sidebar.multiselect("Base Program", sorted(df["Base Program"].dropna().astype(str).unique().tolist()))

    min_month = df["Month"].min()
    max_month = df["Month"].max()
    month_range = st.sidebar.slider(
        "AOP Month Range",
        min_value=min_month.to_pydatetime(),
        max_value=max_month.to_pydatetime(),
        value=(min_month.to_pydatetime(), max_month.to_pydatetime()),
        format="MMM YYYY",
    )

    filtered = df.copy()
    if institute:
        filtered = filtered[filtered["Institute"].isin(institute)]
    if category:
        filtered = filtered[filtered["Category"].isin(category)]
    if vertical:
        filtered = filtered[filtered["Sales Vertical"].isin(vertical)]
    if sm:
        filtered = filtered[filtered["Inside Sales SM"].isin(sm)]
    if tl:
        filtered = filtered[filtered["Inside Sales TL"].isin(tl)]
    if base_program:
        filtered = filtered[filtered["Base Program"].isin(base_program)]

    start_month, end_month = pd.to_datetime(month_range[0]), pd.to_datetime(month_range[1])
    filtered = filtered[(filtered["Month"] >= start_month) & (filtered["Month"] <= end_month)]

    st.sidebar.caption(f"AOP rows: {len(filtered):,}")
    st.sidebar.caption(f"Base programs: {filtered['Base Program'].astype(str).nunique():,}")
    st.sidebar.caption(f"Batches: {filtered['SFDC Code'].astype(str).nunique():,}")
    return filtered


def format_int(x):
    return f"{x:,.0f}"

def format_cr(x):
    return f"₹ {x:,.2f} Cr"

def format_inr(x):
    return f"₹ {x:,.0f}"

def safe_first(series: pd.Series):
    s = series.dropna()
    return s.iloc[0] if not s.empty else np.nan

def safe_scatter(df: pd.DataFrame, x: str, y: str, size: str | None = None, color: str | None = None, hover_name: str | None = None, title: str = ""):
    plot_df = df.copy()
    if plot_df.empty:
        return None
    plot_df = plot_df.loc[:, ~plot_df.columns.duplicated()].copy()
    cols = [c for c in [x, y, size, color, hover_name] if c and c in plot_df.columns]
    plot_df = plot_df[cols].copy()
    for c in [x, y, size]:
        if c and c in plot_df.columns:
            plot_df[c] = pd.to_numeric(plot_df[c], errors="coerce")
    if color and color in plot_df.columns:
        plot_df[color] = plot_df[color].astype(str)
    if hover_name and hover_name in plot_df.columns:
        plot_df[hover_name] = plot_df[hover_name].astype(str)
    needed = [x, y] + ([size] if size else [])
    for c in needed:
        if c in plot_df.columns:
            plot_df = plot_df[plot_df[c].notna()]
    if plot_df.empty:
        return None
    return px.scatter(plot_df, x=x, y=y, size=size, color=color, hover_name=hover_name, title=title)

def safe_timeline(df: pd.DataFrame, start_col: str, end_col: str, y_col: str, color_col: str, title: str, hover_cols=None):
    plot_df = df.copy()
    if plot_df.empty:
        return None
    plot_df = plot_df.loc[:, ~plot_df.columns.duplicated()].copy()
    needed = [start_col, end_col, y_col, color_col]
    if hover_cols:
        needed.extend([c for c in hover_cols if c in plot_df.columns])
    needed = [c for c in needed if c in plot_df.columns]
    plot_df = plot_df[needed].copy()
    plot_df[start_col] = pd.to_datetime(plot_df[start_col], errors="coerce")
    plot_df[end_col] = pd.to_datetime(plot_df[end_col], errors="coerce")
    plot_df = plot_df[plot_df[start_col].notna() & plot_df[end_col].notna()].copy()
    plot_df = plot_df[plot_df[end_col] >= plot_df[start_col]].copy()
    if plot_df.empty:
        return None
    plot_df[y_col] = plot_df[y_col].astype(str)

    colors = {
        "Very High": "#d62728",
        "High": "#ff7f0e",
        "Medium": "#1f77b4",
        "Low": "#2ca02c",
        "New Start": "#1f77b4",
        "Already Running": "#2ca02c",
    }

    fig = go.Figure()
    shown = set()
    for _, row in plot_df.iterrows():
        val = str(row[color_col])
        row_color = colors.get(val, "#636efa")
        hover_text = ""
        for c in (hover_cols or []):
            if c in plot_df.columns:
                hover_text += f"{c}: {row[c]}<br>"
        fig.add_trace(
            go.Scatter(
                x=[row[start_col], row[end_col]],
                y=[row[y_col], row[y_col]],
                mode="lines",
                line=dict(width=14, color=row_color),
                hovertemplate=hover_text + "<extra></extra>",
                name=val,
                showlegend=val not in shown,
            )
        )
        shown.add(val)
    fig.update_layout(title=title, xaxis_title="Date", yaxis_title="", height=max(450, min(1200, 28 * len(plot_df))))
    fig.update_yaxes(autorange="reversed")
    return fig

def build_month_status_table(df: pd.DataFrame, month_start: pd.Timestamp) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    month_start = pd.Timestamp(month_start).normalize().replace(day=1)
    month_end = month_start + pd.offsets.MonthEnd(1)
    scope = df.copy()
    scope["SSD (T)"] = pd.to_datetime(scope["SSD (T)"], errors="coerce")
    scope["SED (T)"] = pd.to_datetime(scope["SED (T)"], errors="coerce")
    scope = scope[scope["SSD (T)"].notna() & scope["SED (T)"].notna()].copy()
    if scope.empty:
        return pd.DataFrame()

    scope["Status in Selected Month"] = np.select(
        [
            scope["SSD (T)"].between(month_start, month_end),
            (scope["SSD (T)"] < month_start) & (scope["SED (T)"] >= month_start),
        ],
        ["New Start", "Already Running"],
        default="Outside Selected Month",
    )
    scope = scope[scope["Status in Selected Month"] != "Outside Selected Month"].copy()
    return scope

def build_summary(filtered: pd.DataFrame, raw: pd.DataFrame, view_mode: str, family_choice=None):
    if view_mode == "Overall":
        summary = filtered.groupby(
            ["Institute","Program Name","SFDC Code","Base Program","Batch No","No_of_Batches","Category","Sales Vertical","Inside Sales SM","Inside Sales TL"],
            as_index=False,
        )[["Enrollments","Applications","GSV_Cr"]].sum()
        meta = raw[[
            "Program Name","SFDC Code","Base Program","Batch No","No_of_Batches","Fees","Inside sales Target","TT Target","AOP Target",
            "AOP GSV","A2E %","TT App Target","AOP Apps","Total GSV Till March 27","SSD (T)","SED (T)","AO (T)",
        ]].drop_duplicates(subset=["Program Name","SFDC Code"])
        summary = summary.merge(meta, on=["Program Name","SFDC Code","Base Program","Batch No","No_of_Batches"], how="left")
        label = "Program Summary"
    elif view_mode == "Unique Program":
        summary = filtered.groupby(
            ["Base Program","No_of_Batches","Institute","Category","Sales Vertical","Inside Sales SM","Inside Sales TL"],
            as_index=False,
        )[["Enrollments","Applications","GSV_Cr"]].sum()
        meta = raw.groupby(["Base Program","No_of_Batches"], as_index=False).agg(
            Fees=("Fees", "mean"),
            **{
                "Inside sales Target": ("Inside sales Target", "sum"),
                "TT Target": ("TT Target", "sum"),
                "AOP Target": ("AOP Target", "sum"),
                "AOP GSV": ("AOP GSV", "sum"),
                "TT App Target": ("TT App Target", "sum"),
                "AOP Apps": ("AOP Apps", "sum"),
                "Total GSV Till March 27": ("Total GSV Till March 27", "sum"),
                "SSD (T)": ("SSD (T)", "min"),
                "SED (T)": ("SED (T)", "max"),
                "AO (T)": ("AO (T)", "max"),
                "Program Name": ("Program Name", safe_first),
            },
        )
        summary = summary.merge(meta, on=["Base Program","No_of_Batches"], how="left")
        summary["A2E %"] = np.where(summary["Applications"] > 0, summary["Enrollments"] / summary["Applications"], np.nan)
        label = "Unique Program Summary"
    else:
        family_options = sorted(filtered["Base Program"].dropna().astype(str).unique().tolist())
        chosen_family = family_choice or (family_options[0] if family_options else None)
        family_filtered = filtered[filtered["Base Program"].astype(str) == str(chosen_family)].copy()
        summary = family_filtered.groupby(
            ["Institute","Program Name","SFDC Code","Base Program","Batch No","No_of_Batches","Category","Sales Vertical","Inside Sales SM","Inside Sales TL"],
            as_index=False,
        )[["Enrollments","Applications","GSV_Cr"]].sum()
        meta = raw[[
            "Program Name","SFDC Code","Base Program","Batch No","No_of_Batches","Fees","Inside sales Target","TT Target","AOP Target",
            "AOP GSV","A2E %","TT App Target","AOP Apps","Total GSV Till March 27","SSD (T)","SED (T)","AO (T)",
        ]].drop_duplicates(subset=["Program Name","SFDC Code"])
        summary = summary.merge(meta, on=["Program Name","SFDC Code","Base Program","Batch No","No_of_Batches"], how="left")
        label = f"Program Family Summary: {chosen_family}"
    return summary.sort_values(["GSV_Cr","Enrollments"], ascending=[False, False]), label


# ---------------- App ----------------
st.title("AOP Planner Dashboard")

col_u1, col_u2 = st.columns(2)
with col_u1:
    uploaded_aop = st.file_uploader("Upload AOP file", type=["csv", "xlsx"], key="aop_upload")
with col_u2:
    uploaded_team = st.file_uploader("Upload Advisor / Team file", type=["csv", "xlsx"], key="team_upload")

aop_book = load_aop_data(uploaded_aop.getvalue(), uploaded_aop.name) if uploaded_aop is not None else load_aop_data()
team_book = load_team_data(uploaded_team.getvalue(), uploaded_team.name) if uploaded_team is not None else load_team_data()

combined = aop_book["combined"].copy()
raw = aop_book["raw"].copy()
source_name = aop_book["source_name"]
team_raw = team_book["raw"].copy()
advisor_long = team_book["long"].copy()
team_source_name = team_book["source_name"]

filtered = apply_aop_filters(combined)
filtered_raw = raw[raw["SFDC Code"].isin(filtered["SFDC Code"].dropna().unique())].copy()

st.caption(f"AOP Source: {source_name} | Advisor Source: {team_source_name}")

tab1, tab2, tab3, tab4, tab5 = st.tabs(["Summary", "Inside Sales SM", "Prog. Dates Analysis", "Program Fee", "Advisor"])

with tab1:
    st.subheader("Summary")
    view_mode = st.radio("Program View", ["Overall", "Unique Program", "Program Family"], horizontal=True)
    family_choice = None
    if view_mode == "Program Family":
        family_options = sorted(filtered["Base Program"].dropna().astype(str).unique().tolist())
        if family_options:
            family_choice = st.selectbox("Choose Base Program Family", family_options)
        else:
            st.warning("No program family available under selected filters.")

    display_scope = filtered.copy()
    if view_mode == "Program Family" and family_choice:
        display_scope = display_scope[display_scope["Base Program"].astype(str) == family_choice].copy()

    program_count = display_scope["SFDC Code"].astype(str).nunique() if view_mode != "Unique Program" else display_scope["Base Program"].astype(str).nunique()
    unique_count = display_scope["Base Program"].astype(str).nunique()
    batch_count = display_scope["SFDC Code"].astype(str).nunique()
    total_batch_families = display_scope[["Base Program","No_of_Batches"]].drop_duplicates()["No_of_Batches"].sum()

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Programs", format_int(program_count))
    k2.metric("Base Programs", format_int(unique_count))
    k3.metric("Batches", format_int(batch_count))
    k4.metric("Enrollments", format_int(display_scope["Enrollments"].sum()))
    k5.metric("Applications", format_int(display_scope["Applications"].sum()))
    conv = (display_scope["Enrollments"].sum() / display_scope["Applications"].sum()) if display_scope["Applications"].sum() else np.nan
    k6.metric("Actual A2E", "-" if pd.isna(conv) else f"{conv:.1%}")

    g1, g2, g3 = st.columns(3)
    with g1:
        st.metric("GSV", format_cr(display_scope["GSV_Cr"].sum()))
    with g2:
        avg_fee = raw[raw["SFDC Code"].isin(display_scope["SFDC Code"].dropna().unique())]["Fees"].mean()
        st.metric("Avg Fees", "-" if pd.isna(avg_fee) else f"₹ {avg_fee:,.0f}")
    with g3:
        st.metric("Total Batch Count", format_int(total_batch_families))

    monthly = display_scope.groupby("Month", as_index=False)[["Enrollments","Applications","GSV_Cr"]].sum().sort_values("Month")
    monthly["MonthLabel"] = monthly["Month"].dt.strftime(MONTH_FORMAT)
    st.plotly_chart(px.bar(monthly, x="MonthLabel", y="Enrollments", title="Monthly Enrollment Target"), use_container_width=True)
    st.plotly_chart(px.line(monthly, x="MonthLabel", y="Applications", markers=True, title="Monthly Application Requirement"), use_container_width=True)
    st.plotly_chart(px.area(monthly, x="MonthLabel", y="GSV_Cr", title="Monthly GSV (Cr)"), use_container_width=True)

    summary, summary_label = build_summary(filtered, raw, view_mode, family_choice)
    st.subheader(summary_label)
    st.dataframe(summary, use_container_width=True, hide_index=True)

with tab2:
    st.subheader("Inside Sales SM")
    sm_summary = filtered.groupby("Inside Sales SM", as_index=False).agg(
        Programs=("Base Program", "nunique"),
        Batches=("SFDC Code", "nunique"),
        Enrollments=("Enrollments", "sum"),
        Applications=("Applications", "sum"),
        GSV_Cr=("GSV_Cr", "sum"),
    ).sort_values("GSV_Cr", ascending=False)
    st.dataframe(sm_summary, use_container_width=True, hide_index=True)

with tab3:
    st.subheader("Prog. Dates Analysis")
    st.markdown("**Color coding used in timeline**")
    cc1, cc2, cc3, cc4 = st.columns(4)
    cc1.markdown(":green[Low] = less than 0.5 likely enrollments/day")
    cc2.markdown(":blue[Medium] = 0.5 to below 1 likely enrollments/day")
    cc3.markdown(":orange[High] = 1 to below 2 likely enrollments/day")
    cc4.markdown(":red[Very High] = 2 or more likely enrollments/day")

    prog_dates = filtered_raw.copy()
    prog_dates = prog_dates[prog_dates["SSD (T)"].notna() | prog_dates["SED (T)"].notna() | prog_dates["AO (T)"].notna()].copy()

    a1, a2, a3, a4 = st.columns(4)
    a1.metric("Programs in Scope", format_int(prog_dates["Base Program"].nunique()))
    a2.metric("Batches in Scope", format_int(prog_dates["SFDC Code"].nunique()))
    a3.metric("Avg Sales Window", "-" if prog_dates["Sales Window Days"].dropna().empty else f"{prog_dates['Sales Window Days'].mean():.1f} days")
    a4.metric("Avg Enroll / Day", "-" if prog_dates["Likely Enrollments per Day"].dropna().empty else f"{prog_dates['Likely Enrollments per Day'].mean():.2f}")

    timeline_choice = st.radio("Timeline grouping", ["Program", "Institute", "Inside Sales SM"], horizontal=True)
    gantt_view = prog_dates[prog_dates["SSD (T)"].notna() & prog_dates["SED (T)"].notna()].copy()
    if timeline_choice == "Program":
        gantt_view["Timeline Label"] = gantt_view["SFDC Code"].astype(str)
    elif timeline_choice == "Institute":
        gantt_view["Timeline Label"] = gantt_view["Institute"].astype(str) + " | " + gantt_view["SFDC Code"].astype(str)
    else:
        gantt_view["Timeline Label"] = gantt_view["Inside Sales SM"].astype(str) + " | " + gantt_view["SFDC Code"].astype(str)

    fig = safe_timeline(
        gantt_view, "SSD (T)", "SED (T)", "Timeline Label", "Target Intensity",
        "Sales Window Timeline (SSD to SED)",
        hover_cols=["Institute","Base Program","Inside Sales SM","Inside Sales TL","AOP Target","AOP Apps","Sales Window Days","Likely Enrollments per Day"]
    )
    if fig is not None:
        st.plotly_chart(fig, use_container_width=True)

    month_source = prog_dates[prog_dates["SSD (T)"].notna() & prog_dates["SED (T)"].notna()].copy()
    available_months = []
    if not month_source.empty:
        month_min = month_source["SSD (T)"].min().to_period("M")
        month_max = month_source["SED (T)"].max().to_period("M")
        available_months = [str(p) for p in pd.period_range(month_min, month_max, freq="M")]

    selected_month = st.selectbox("Select month to check starting vs running batches", available_months)
    month_status_scope = pd.DataFrame()
    if selected_month:
        selected_month_start = pd.Period(selected_month, freq="M").to_timestamp()
        month_status_scope = build_month_status_table(month_source, selected_month_start)

    if not month_status_scope.empty:
        m1, m2, m3, m4 = st.columns(4)
        new_cnt = month_status_scope[month_status_scope["Status in Selected Month"] == "New Start"]["SFDC Code"].nunique()
        running_cnt = month_status_scope[month_status_scope["Status in Selected Month"] == "Already Running"]["SFDC Code"].nunique()
        m1.metric("New batch starts", format_int(new_cnt))
        m2.metric("Already running", format_int(running_cnt))
        m3.metric("Total active in month", format_int(month_status_scope["SFDC Code"].nunique()))
        m4.metric("AOP target in active month scope", format_int(month_status_scope["AOP Target"].sum()))

with tab4:
    st.subheader("Program Fee")
    fee_scope = filtered_raw.copy()
    fee_scope = fee_scope[fee_scope["Fees"].notna()].copy()

    f1, f2, f3, f4, f5 = st.columns(5)
    f1.metric("Batches with fee", format_int(fee_scope["SFDC Code"].nunique()))
    f2.metric("Base programs", format_int(fee_scope["Base Program"].nunique()))
    f3.metric("Average fee", "-" if fee_scope["Fees"].dropna().empty else format_inr(fee_scope["Fees"].mean()))
    f4.metric("Median fee", "-" if fee_scope["Fees"].dropna().empty else format_inr(fee_scope["Fees"].median()))
    f5.metric("Highest fee", "-" if fee_scope["Fees"].dropna().empty else format_inr(fee_scope["Fees"].max()))

    band_summary = fee_scope.groupby("Fee Band", as_index=False).agg(
        Batches=("SFDC Code","nunique"),
        AOP_Target=("AOP Target","sum"),
        AOP_GSV=("AOP GSV","sum")
    )
    st.dataframe(band_summary, use_container_width=True, hide_index=True)

with tab5:
    st.subheader("Advisor")

    advisor_filter_col1, advisor_filter_col2, advisor_filter_col3 = st.columns(3)
    with advisor_filter_col1:
        sm_pick = st.multiselect("Advisor SM", sorted(advisor_long["SM"].dropna().astype(str).unique().tolist()))
    with advisor_filter_col2:
        advisor_pick = st.multiselect("Advisor Name", sorted(advisor_long["Advisor"].dropna().astype(str).unique().tolist()))
    with advisor_filter_col3:
        advisor_month_pick = st.multiselect("Advisor Month", sorted(advisor_long["MonthLabel"].dropna().astype(str).unique().tolist()))

    advisor_scope = advisor_long.copy()
    if sm_pick:
        advisor_scope = advisor_scope[advisor_scope["SM"].isin(sm_pick)]
    if advisor_pick:
        advisor_scope = advisor_scope[advisor_scope["Advisor"].isin(advisor_pick)]
    if advisor_month_pick:
        advisor_scope = advisor_scope[advisor_scope["MonthLabel"].isin(advisor_month_pick)]

    if advisor_scope.empty:
        st.info("No advisor records available for selected filters.")
    else:
        monthly_aop = filtered.groupby("MonthLabel", as_index=False).agg(
            AOP_Enrollments=("Enrollments", "sum"),
            AOP_Applications=("Applications", "sum"),
            AOP_GSV=("GSV_Cr", "sum")
        )
        monthly_advisor = advisor_scope.groupby("MonthLabel", as_index=False).agg(
            Advisor_Count=("Advisor", "nunique"),
            Advisor_Plan=("Advisor Plan", "sum")
        )
        coverage = monthly_advisor.merge(monthly_aop, on="MonthLabel", how="left")
        coverage["Advisor Plan vs AOP Enrollments"] = np.where(
            coverage["AOP_Enrollments"] > 0, coverage["Advisor_Plan"] / coverage["AOP_Enrollments"], np.nan
        )

        k1, k2, k3, k4, k5, k6 = st.columns(6)
        k1.metric("Advisors", format_int(advisor_scope["Advisor"].nunique()))
        k2.metric("SMs", format_int(advisor_scope["SM"].nunique()))
        k3.metric("Advisor Plan", format_int(advisor_scope["Advisor Plan"].sum()))
        k4.metric("Avg Plan / Advisor-Month", f"{advisor_scope['Advisor Plan'].mean():.2f}")
        k5.metric("Months Covered", format_int(advisor_scope["MonthLabel"].nunique()))
        k6.metric("Active Records", format_int(len(advisor_scope)))

        st.markdown("### Monthly advisor plan vs AOP enrollment target")
        c1, c2 = st.columns(2)
        with c1:
            fig = px.bar(coverage, x="MonthLabel", y="Advisor_Plan", title="Advisor Plan by Month")
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            fig = px.line(coverage, x="MonthLabel", y="Advisor Plan vs AOP Enrollments", markers=True, title="Advisor Plan vs AOP Enrollment Ratio")
            st.plotly_chart(fig, use_container_width=True)

        st.markdown("### Advisor summary")
        advisor_summary = advisor_scope.groupby(["SM", "Advisor"], as_index=False).agg(
            DOJ=("DOJ", "min"),
            Months_Covered=("MonthLabel", "nunique"),
            Total_Advisor_Plan=("Advisor Plan", "sum"),
            Avg_Monthly_Plan=("Advisor Plan", "mean"),
            Max_Monthly_Plan=("Advisor Plan", "max"),
            Current_Load_Band=("Advisor Load Band", safe_first),
        ).sort_values(["Total_Advisor_Plan", "Avg_Monthly_Plan"], ascending=[False, False])

        s1, s2 = st.columns(2)
        with s1:
            fig = px.bar(advisor_summary.head(20), x="Advisor", y="Total_Advisor_Plan", color="SM", title="Top Advisors by Total Plan")
            st.plotly_chart(fig, use_container_width=True)
        with s2:
            fig = px.bar(advisor_summary.groupby("SM", as_index=False)["Total_Advisor_Plan"].sum().sort_values("Total_Advisor_Plan", ascending=False),
                         x="SM", y="Total_Advisor_Plan", title="Total Advisor Plan by SM")
            st.plotly_chart(fig, use_container_width=True)

        st.dataframe(advisor_summary, use_container_width=True, hide_index=True)

        st.markdown("### SM wise advisor analysis")
        sm_summary = advisor_scope.groupby("SM", as_index=False).agg(
            Advisors=("Advisor", "nunique"),
            Total_Advisor_Plan=("Advisor Plan", "sum"),
            Avg_Monthly_Plan=("Advisor Plan", "mean"),
            Max_Monthly_Plan=("Advisor Plan", "max"),
        ).sort_values(["Total_Advisor_Plan", "Advisors"], ascending=[False, False])
        st.dataframe(sm_summary, use_container_width=True, hide_index=True)

        st.markdown("### DOJ and ramp view")
        doj_summary = advisor_scope.groupby("DOJ Month", as_index=False).agg(
            Advisors=("Advisor", "nunique"),
            Total_Advisor_Plan=("Advisor Plan", "sum"),
            Avg_Monthly_Plan=("Advisor Plan", "mean"),
        ).sort_values("DOJ Month")
        c3, c4 = st.columns(2)
        with c3:
            fig = px.bar(doj_summary, x="DOJ Month", y="Advisors", title="Advisor joining month distribution")
            st.plotly_chart(fig, use_container_width=True)
        with c4:
            fig = px.line(doj_summary, x="DOJ Month", y="Avg_Monthly_Plan", markers=True, title="Average monthly plan by DOJ cohort")
            st.plotly_chart(fig, use_container_width=True)

        st.markdown("### Detailed monthly advisor table")
        advisor_detail = advisor_scope[["SM", "Advisor", "DOJ", "Month", "MonthLabel", "Advisor Plan", "Advisor Load Band", "Is Active by Month"]].copy()
        advisor_detail = advisor_detail.sort_values(["Month", "SM", "Advisor"])
        st.dataframe(advisor_detail, use_container_width=True, hide_index=True)

        st.markdown("### Deep dive")
        deep_view = st.selectbox("Advisor deep dive by", ["Advisor", "SM"])
        deep_col = deep_view
        deep_options = sorted(advisor_scope[deep_col].dropna().astype(str).unique().tolist())
        deep_pick = st.selectbox(f"Choose {deep_view}", deep_options)
        deep_scope = advisor_scope[advisor_scope[deep_col].astype(str) == deep_pick].copy()

        d1, d2, d3, d4 = st.columns(4)
        d1.metric("Months Covered", format_int(deep_scope["MonthLabel"].nunique()))
        d2.metric("Total Plan", format_int(deep_scope["Advisor Plan"].sum()))
        d3.metric("Avg Monthly Plan", f"{deep_scope['Advisor Plan'].mean():.2f}")
        d4.metric("Max Monthly Plan", f"{deep_scope['Advisor Plan'].max():.2f}")

        x1, x2 = st.columns(2)
        with x1:
            fig = px.line(deep_scope.sort_values("Month"), x="MonthLabel", y="Advisor Plan", markers=True, title=f"Monthly advisor plan - {deep_pick}")
            st.plotly_chart(fig, use_container_width=True)
        with x2:
            fig = px.bar(deep_scope.sort_values("Month"), x="MonthLabel", y="Advisor Plan", color="Advisor Load Band", title=f"Advisor load band trend - {deep_pick}")
            st.plotly_chart(fig, use_container_width=True)

        st.download_button(
            "Download Advisor analysis",
            data=advisor_detail.to_csv(index=False).encode("utf-8"),
            file_name="advisor_analysis.csv",
            mime="text/csv"
        )

st.markdown("---")
st.markdown("Updated: both files are now used — AOP file for program planning and Team_DPAOP file for the new Advisor tab.")
