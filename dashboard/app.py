from datetime import date, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from components import apply_theme, render_hero, render_metric, render_notice, style_figure


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "tomtom.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "traffic_model.pkl"
REQUIRED_COLUMNS = {
    "City",
    "Datetime",
    "TrafficIndexLive",
    "JamsCount",
    "JamsDelay",
    "JamsLength",
    "TrafficIndexWeekAgo",
}
NUMERIC_COLUMNS = [
    "TrafficIndexLive",
    "JamsCount",
    "JamsDelay",
    "JamsLength",
    "TrafficIndexWeekAgo",
]

COPY = {
    "en": {
        "language": "Language / اللغة",
        "navigation": "NAVIGATION",
        "overview": "Overview",
        "prediction": "Traffic Prediction",
        "analytics": "Traffic Analytics",
        "comparison": "City Comparison",
        "performance": "Model Performance",
        "about": "About the Project",
        "title": "Dubai Traffic Prediction & Smart Analytics",
        "arabic_title": "نظام التنبؤ بحركة المرور في دبي",
        "subtitle": "A calm, data-led view of historical urban mobility patterns.",
        "history": "HISTORICAL DATA · NOT LIVE",
        "period": "Historical period",
        "metric_records": "Dubai observations",
        "metric_records_context": "Records in the source dataset",
        "metric_mean": "Mean traffic index",
        "metric_mean_context": "Index points · not a volume count",
        "metric_latest": "Latest recorded index",
        "metric_latest_context": "Historical observation",
        "metric_jams": "Mean reported jams",
        "metric_jams_context": "Recorded per observation",
        "overview_chart": "Dubai index over time",
        "hourly_chart": "Average index by hour",
        "overview_note_title": "Historical context",
        "overview_note": "These are archived observations from Dec 2022–Jan 2023. No live traffic feed is connected.",
        "select_metric": "Measure",
        "traffic_index": "Traffic index",
        "jam_count": "Reported jam count",
        "jam_delay": "Reported jam delay",
        "jam_length": "Reported jam length",
        "weekly_chart": "Average by weekday",
        "monthly_chart": "Monthly trend",
        "heatmap": "Weekday × hour pattern",
        "peak_hour": "Observed peak hour",
        "peak_value": "Mean index at the observed peak hour",
        "date_filter": "Historical date range",
        "no_data": "No observations match the selected date range.",
        "prediction_title": "Historical model prediction",
        "prediction_missing_title": "Model not trained yet",
        "prediction_missing": "A real trained model is required for predictions. No model artifact is present, so this page will not display simulated results.",
        "date_label": "Date to evaluate",
        "hour_label": "Hour of day",
        "week_ago_label": "Known index from the previous week",
        "week_ago_help": "Enter a real historical value for the same city and time. The prefilled value is the observed Dubai median.",
        "predict_button": "Calculate model estimate",
        "prediction_result": "Predicted traffic index",
        "prediction_context": "Model output for the selected future/past timestamp; not a live reading.",
        "city_comparison_title": "City-level source comparison",
        "city_comparison_note": "The dataset identifies cities, not individual Dubai roads. Comparisons below are city aggregates and must not be interpreted as road-level traffic.",
        "cities": "Cities to compare",
        "mean_index": "Mean traffic index",
        "mean_delay": "Mean reported jam delay",
        "performance_missing_title": "Model performance is not available",
        "performance_missing": "Train a model and save its artifact to models/traffic_model.pkl to show measured test metrics. No scores are invented here.",
        "actual_predicted": "Actual vs predicted · chronological holdout",
        "feature_importance": "Feature importance",
        "model": "Selected model",
        "dataset_heading": "Dataset and attribution",
        "dataset_details": "Historical TomTom traffic-index export shared by Majed Al Hulayel on Kaggle. The listing describes hourly observations for Dubai and four other cities, collected Dec 16, 2022–Jan 4, 2023.",
        "license_details": "Kaggle listing: CC BY-NC 4.0. Credit the dataset creator and source; non-commercial use only.",
        "limitations_heading": "Important limitations",
        "limitations": "City-level sample only; about 20 days; irregular intervals. It has no road names, coordinates, vehicle speeds, weather, road capacity, or live API. TrafficIndexLive is an index proxy, not traffic volume or a congestion percentage.",
        "method_heading": "Methodology",
        "method": "The companion notebook builds time features, uses the observed previous-week index where available, and compares Linear Regression, Random Forest, and XGBoost with a chronological holdout.",
        "data_source": "Source data",
        "dataset_status": "Historical sample",
        "model_status": "Model artifact",
        "available": "Available",
        "not_available": "Not trained",
        "all_cities": "All listed cities",
        "loading_error": "Unable to load the traffic dataset",
        "bad_model": "The saved model artifact does not contain the expected model bundle.",
        "missing_features": "The saved model requires unsupported input features:",
        "data_stamp": "SOURCE SNAPSHOT · 2022–2023",
        "observations": "observations",
        "recorded_index": "Recorded index",
        "hour_axis": "Hour of day",
        "index_axis": "Traffic index",
        "weekday_axis": "Weekday",
        "day_axis": "Date",
        "city_axis": "City",
        "metric_axis": "Mean value",
        "footer": "Dubai Smart Mobility · Historical analytics",
    },
    "ar": {
        "language": "اللغة / Language",
        "navigation": "التنقل",
        "overview": "الرئيسية",
        "prediction": "التنبؤ بحركة المرور",
        "analytics": "تحليلات المرور",
        "comparison": "مقارنة المدن",
        "performance": "أداء النموذج",
        "about": "عن المشروع",
        "title": "نظام التنبؤ بحركة المرور في دبي",
        "arabic_title": "نظام التنبؤ بحركة المرور في دبي",
        "subtitle": "رؤية هادئة قائمة على البيانات لأنماط التنقل التاريخية.",
        "history": "بيانات تاريخية · ليست مباشرة",
        "period": "الفترة التاريخية",
        "metric_records": "مشاهدات دبي",
        "metric_records_context": "السجلات المتاحة في مجموعة البيانات",
        "metric_mean": "متوسط مؤشر المرور",
        "metric_mean_context": "نقاط مؤشر · وليس عدد المركبات",
        "metric_latest": "أحدث مؤشر مسجل",
        "metric_latest_context": "قراءة تاريخية",
        "metric_jams": "متوسط الاختناقات المسجلة",
        "metric_jams_context": "لكل مشاهدة مسجلة",
        "overview_chart": "مؤشر دبي عبر الزمن",
        "hourly_chart": "متوسط المؤشر حسب الساعة",
        "overview_note_title": "السياق التاريخي",
        "overview_note": "هذه مشاهدات مؤرشفة من ديسمبر 2022 إلى يناير 2023. لا يوجد اتصال ببيانات مرور مباشرة.",
        "select_metric": "المقياس",
        "traffic_index": "مؤشر المرور",
        "jam_count": "عدد الاختناقات المسجل",
        "jam_delay": "تأخير الاختناقات المسجل",
        "jam_length": "طول الاختناقات المسجل",
        "weekly_chart": "المتوسط حسب يوم الأسبوع",
        "monthly_chart": "الاتجاه الشهري",
        "heatmap": "نمط يوم الأسبوع × الساعة",
        "peak_hour": "ساعة الذروة المرصودة",
        "peak_value": "متوسط المؤشر في ساعة الذروة المرصودة",
        "date_filter": "النطاق الزمني التاريخي",
        "no_data": "لا توجد مشاهدات ضمن النطاق الزمني المحدد.",
        "prediction_title": "تنبؤ النموذج بالبيانات التاريخية",
        "prediction_missing_title": "لم يتم تدريب النموذج بعد",
        "prediction_missing": "يلزم نموذج مدرّب فعلي لإجراء التنبؤ. لا يوجد ملف نموذج حالياً، لذلك لن نعرض نتائج محاكاة.",
        "date_label": "التاريخ المراد تقييمه",
        "hour_label": "ساعة اليوم",
        "week_ago_label": "المؤشر المعروف من الأسبوع السابق",
        "week_ago_help": "أدخل قيمة تاريخية حقيقية للمدينة والوقت نفسيهما. القيمة الافتراضية هي وسيط مشاهدات دبي.",
        "predict_button": "حساب تقدير النموذج",
        "prediction_result": "مؤشر المرور المتوقع",
        "prediction_context": "ناتج النموذج للتوقيت المحدد؛ وليس قراءة مباشرة.",
        "city_comparison_title": "مقارنة المدن في المصدر",
        "city_comparison_note": "تحدد البيانات المدن ولا تحدد طرق دبي الفردية. المقارنات التالية على مستوى المدينة ولا تمثل حركة المرور على الطرق.",
        "cities": "المدن للمقارنة",
        "mean_index": "متوسط مؤشر المرور",
        "mean_delay": "متوسط تأخير الاختناقات المسجل",
        "performance_missing_title": "أداء النموذج غير متاح",
        "performance_missing": "درّب نموذجاً واحفظه في models/traffic_model.pkl لعرض مقاييس الاختبار الفعلية. لن يتم اختلاق أي نتائج.",
        "actual_predicted": "الفعلي مقابل المتوقع · اختبار زمني",
        "feature_importance": "أهمية الخصائص",
        "model": "النموذج المختار",
        "dataset_heading": "البيانات والإسناد",
        "dataset_details": "نسخة تاريخية من مؤشر TomTom المروري نشرها Majed Al Hulayel على Kaggle. يصف المصدر بيانات ساعية لدبي وأربع مدن أخرى، من 16 ديسمبر 2022 إلى 4 يناير 2023.",
        "license_details": "الترخيص الظاهر على Kaggle هو CC BY-NC 4.0. يجب ذكر منشئ مجموعة البيانات والمصدر؛ الاستخدام غير التجاري فقط.",
        "limitations_heading": "قيود مهمة",
        "limitations": "عينة على مستوى المدينة فقط ولمدة تقارب 20 يوماً وبفواصل غير منتظمة. لا تتضمن أسماء طرق أو إحداثيات أو سرعات أو طقساً أو سعة الطرق أو واجهة مباشرة. TrafficIndexLive مؤشر تقريبي وليس حجم المرور أو نسبة الازدحام.",
        "method_heading": "المنهجية",
        "method": "يُنشئ الدفتر المصاحب خصائص زمنية، ويستخدم مؤشر الأسبوع السابق عند توفره، ويقارن الانحدار الخطي والغابة العشوائية وXGBoost مع تقسيم زمني للاختبار.",
        "data_source": "مصدر البيانات",
        "dataset_status": "عينة تاريخية",
        "model_status": "ملف النموذج",
        "available": "متاح",
        "not_available": "غير مدرّب",
        "all_cities": "كل المدن المدرجة",
        "loading_error": "تعذر تحميل بيانات المرور",
        "bad_model": "لا يحتوي ملف النموذج المحفوظ على الحزمة المتوقعة.",
        "missing_features": "يتطلب النموذج المحفوظ خصائص إدخال غير مدعومة:",
        "data_stamp": "لقطة المصدر · 2022–2023",
        "observations": "مشاهدة",
        "recorded_index": "المؤشر المسجل",
        "hour_axis": "ساعة اليوم",
        "index_axis": "مؤشر المرور",
        "weekday_axis": "يوم الأسبوع",
        "day_axis": "التاريخ",
        "city_axis": "المدينة",
        "metric_axis": "متوسط القيمة",
        "footer": "دبي للتنقل الذكي · تحليلات تاريخية",
    },
}


@st.cache_data(show_spinner=False)
def load_traffic_data(path_string: str) -> pd.DataFrame:
    path = Path(path_string)
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing historical dataset: {path}. Add the verified CSV to data/raw/tomtom.csv."
        )

    frame = pd.read_csv(path)
    missing_columns = REQUIRED_COLUMNS.difference(frame.columns)
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing_columns)}")

    frame = frame.copy()
    frame["City"] = frame["City"].astype("string").str.strip()
    frame["Datetime"] = pd.to_datetime(frame["Datetime"], errors="coerce")
    for column in NUMERIC_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.dropna(subset=["City", "Datetime", "TrafficIndexLive"])
    frame = frame.drop_duplicates(subset=["City", "Datetime"])
    if frame.empty:
        raise ValueError("The dataset contains no usable timestamped traffic observations.")

    frame["hour"] = frame["Datetime"].dt.hour
    frame["weekday_name"] = frame["Datetime"].dt.day_name()
    frame["date"] = frame["Datetime"].dt.date
    frame["month"] = frame["Datetime"].dt.to_period("M").astype(str)
    return frame.sort_values(["Datetime", "City"]).reset_index(drop=True)


def localize_weekday(day_name: str, language: str) -> str:
    if language == "en":
        return day_name
    translations = {
        "Monday": "الاثنين",
        "Tuesday": "الثلاثاء",
        "Wednesday": "الأربعاء",
        "Thursday": "الخميس",
        "Friday": "الجمعة",
        "Saturday": "السبت",
        "Sunday": "الأحد",
    }
    return translations.get(day_name, day_name)


def add_cyclical_features(frame: pd.DataFrame) -> pd.DataFrame:
    featured = frame.copy()
    featured["hour_sin"] = np.sin(2 * np.pi * featured["Datetime"].dt.hour / 24)
    featured["hour_cos"] = np.cos(2 * np.pi * featured["Datetime"].dt.hour / 24)
    featured["weekday_sin"] = np.sin(2 * np.pi * featured["Datetime"].dt.day_of_week / 7)
    featured["weekday_cos"] = np.cos(2 * np.pi * featured["Datetime"].dt.day_of_week / 7)
    month = featured["Datetime"].dt.month
    featured["month_sin"] = np.sin(2 * np.pi * (month - 1) / 12)
    featured["month_cos"] = np.cos(2 * np.pi * (month - 1) / 12)
    return featured


def page_overview(data: pd.DataFrame, t: dict[str, str], rtl: bool) -> None:
    dubai = data.loc[data["City"].str.casefold().eq("dubai")].copy()
    if dubai.empty:
        render_notice(t["loading_error"], t["no_data"], "warning")
        return

    date_range = st.sidebar.date_input(
        t["date_filter"],
        value=(dubai["date"].min(), dubai["date"].max()),
        min_value=dubai["date"].min(),
        max_value=dubai["date"].max(),
    )
    if isinstance(date_range, tuple) and len(date_range) == 2:
        start_date, end_date = date_range
    else:
        start_date = end_date = date_range
    filtered = dubai.loc[dubai["date"].between(start_date, end_date)].copy()
    if filtered.empty:
        render_notice(t["overview_note_title"], t["no_data"], "warning")
        return

    latest = filtered.sort_values("Datetime").iloc[-1]
    latest_index = latest["TrafficIndexLive"]
    mean_jams = filtered["JamsCount"].mean()
    period = f"{filtered['date'].min()} — {filtered['date'].max()}"
    st.caption(f"{t['period']}: {period} · {len(filtered):,} {t['observations']}")

    columns = st.columns(4)
    metrics = [
        (t["metric_records"], f"{len(filtered):,}", t["metric_records_context"], "gold"),
        (t["metric_mean"], f"{filtered['TrafficIndexLive'].mean():.1f}", t["metric_mean_context"], "turquoise"),
        (t["metric_latest"], f"{latest_index:.1f}", f"{t['recorded_index']} · {latest['Datetime']:%Y-%m-%d %H:%M}", "gold"),
        (t["metric_jams"], f"{mean_jams:.1f}", t["metric_jams_context"], "turquoise"),
    ]
    for column, metric in zip(columns, metrics):
        with column:
            render_metric(*metric)

    chart_columns = st.columns([1.55, 1])
    with chart_columns[0]:
        daily = filtered.groupby("date", as_index=False)["TrafficIndexLive"].mean()
        fig = px.area(
            daily,
            x="date",
            y="TrafficIndexLive",
            title=t["overview_chart"],
            labels={"date": t["day_axis"], "TrafficIndexLive": t["index_axis"]},
        )
        fig.update_traces(line={"color": "#d4af37", "width": 2}, fillcolor="rgba(212,175,55,.12)")
        st.plotly_chart(style_figure(fig, rtl), use_container_width=True)
    with chart_columns[1]:
        hourly = filtered.groupby("hour", as_index=False)["TrafficIndexLive"].mean()
        fig = px.bar(
            hourly,
            x="hour",
            y="TrafficIndexLive",
            title=t["hourly_chart"],
            labels={"hour": t["hour_axis"], "TrafficIndexLive": t["index_axis"]},
        )
        fig.update_traces(marker_color="#20c6b7")
        st.plotly_chart(style_figure(fig, rtl), use_container_width=True)
    render_notice(t["overview_note_title"], t["overview_note"])


def page_analytics(data: pd.DataFrame, t: dict[str, str], language: str, rtl: bool) -> None:
    dubai = data.loc[data["City"].str.casefold().eq("dubai")].copy()
    measure_labels = {
        t["traffic_index"]: "TrafficIndexLive",
        t["jam_count"]: "JamsCount",
        t["jam_delay"]: "JamsDelay",
        t["jam_length"]: "JamsLength",
    }
    measure = st.selectbox(t["select_metric"], list(measure_labels))
    column = measure_labels[measure]
    if column not in dubai:
        render_notice(t["loading_error"], t["no_data"], "warning")
        return

    hourly = dubai.groupby("hour", as_index=False)[column].mean()
    daily = dubai.groupby("date", as_index=False)[column].mean()
    weekday = dubai.groupby("weekday_name", as_index=False)[column].mean()
    weekday_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    weekday["weekday_name"] = pd.Categorical(
        weekday["weekday_name"], categories=weekday_order, ordered=True
    )
    weekday = weekday.sort_values("weekday_name")
    weekday["weekday_label"] = weekday["weekday_name"].astype(str).map(
        lambda value: localize_weekday(value, language)
    )
    monthly = dubai.groupby("month", as_index=False)[column].mean().sort_values("month")

    first, second = st.columns(2)
    with first:
        fig = px.line(
            hourly, x="hour", y=column, markers=True,
            title=t["hourly_chart"],
            labels={"hour": t["hour_axis"], column: t["metric_axis"]},
        )
        fig.update_traces(line_color="#20c6b7")
        st.plotly_chart(style_figure(fig, rtl), use_container_width=True)
    with second:
        fig = px.bar(
            weekday, x="weekday_label", y=column,
            title=t["weekly_chart"],
            labels={"weekday_label": t["weekday_axis"], column: t["metric_axis"]},
        )
        fig.update_traces(marker_color="#d4af37")
        st.plotly_chart(style_figure(fig, rtl), use_container_width=True)

    first, second = st.columns(2)
    with first:
        fig = px.line(
            daily, x="date", y=column, markers=True,
            title=t["overview_chart"],
            labels={"date": t["day_axis"], column: t["metric_axis"]},
        )
        fig.update_traces(line_color="#d4af37")
        st.plotly_chart(style_figure(fig, rtl), use_container_width=True)
    with second:
        fig = px.bar(
            monthly, x="month", y=column,
            title=t["monthly_chart"],
            labels={"month": t["period"], column: t["metric_axis"]},
        )
        fig.update_traces(marker_color="#20c6b7")
        st.plotly_chart(style_figure(fig, rtl), use_container_width=True)

    heatmap = dubai.pivot_table(
        index="weekday_name", columns="hour", values=column, aggfunc="mean"
    ).reindex(weekday_order)
    heatmap.index = [localize_weekday(day, language) for day in heatmap.index]
    fig = px.imshow(
        heatmap,
        aspect="auto",
        color_continuous_scale=["#10243a", "#20c6b7", "#d4af37"],
        title=t["heatmap"],
        labels={"x": t["hour_axis"], "y": t["weekday_axis"], "color": t["metric_axis"]},
    )
    st.plotly_chart(style_figure(fig, rtl), use_container_width=True)

    peak = hourly.loc[hourly[column].idxmax()]
    col1, col2 = st.columns(2)
    with col1:
        render_metric(t["peak_hour"], f"{int(peak['hour']):02d}:00", t["data_stamp"], "gold")
    with col2:
        render_metric(t["peak_value"], f"{peak[column]:.1f}", measure, "turquoise")


def page_prediction(data: pd.DataFrame, t: dict[str, str]) -> None:
    st.subheader(t["prediction_title"])
    if not MODEL_PATH.is_file():
        render_notice(t["prediction_missing_title"], t["prediction_missing"], "warning")
        return

    bundle = joblib.load(MODEL_PATH)
    if not isinstance(bundle, dict) or "model" not in bundle or "feature_columns" not in bundle:
        render_notice(t["loading_error"], t["bad_model"], "warning")
        return

    dubai = data.loc[data["City"].str.casefold().eq("dubai")]
    median_history = float(dubai["TrafficIndexWeekAgo"].median())
    prediction_date = st.date_input(t["date_label"], value=date.today())
    prediction_hour = st.slider(t["hour_label"], min_value=0, max_value=23, value=8)
    history_value = st.number_input(
        t["week_ago_label"],
        min_value=0.0,
        value=median_history,
        help=t["week_ago_help"],
    )
    if st.button(t["predict_button"], type="primary"):
        timestamp = pd.Timestamp(datetime.combine(prediction_date, datetime.min.time()))
        timestamp += pd.Timedelta(hours=prediction_hour)
        input_frame = add_cyclical_features(pd.DataFrame({"Datetime": [timestamp]}))
        input_frame["TrafficIndexWeekAgo"] = history_value
        feature_columns = list(bundle["feature_columns"])
        missing = [feature for feature in feature_columns if feature not in input_frame]
        if missing:
            render_notice(
                t["loading_error"],
                f"{t['missing_features']} {', '.join(missing)}",
                "warning",
            )
            return
        prediction = float(bundle["model"].predict(input_frame[feature_columns])[0])
        render_metric(t["prediction_result"], f"{prediction:.1f}", t["prediction_context"], "gold")


def page_comparison(data: pd.DataFrame, t: dict[str, str], rtl: bool) -> None:
    render_notice(t["city_comparison_title"], t["city_comparison_note"])
    available_cities = sorted(data["City"].dropna().unique().tolist())
    selected_cities = st.multiselect(
        t["cities"], available_cities, default=available_cities
    )
    if not selected_cities:
        render_notice(t["city_comparison_title"], t["no_data"], "warning")
        return

    comparison = (
        data.loc[data["City"].isin(selected_cities)]
        .groupby("City", as_index=False)
        .agg(
            TrafficIndexLive=("TrafficIndexLive", "mean"),
            JamsDelay=("JamsDelay", "mean"),
        )
    )
    first, second = st.columns(2)
    with first:
        fig = px.bar(
            comparison,
            x="City",
            y="TrafficIndexLive",
            title=t["mean_index"],
            labels={"City": t["city_axis"], "TrafficIndexLive": t["metric_axis"]},
        )
        fig.update_traces(marker_color="#d4af37")
        st.plotly_chart(style_figure(fig, rtl), use_container_width=True)
    with second:
        fig = px.bar(
            comparison,
            x="City",
            y="JamsDelay",
            title=t["mean_delay"],
            labels={"City": t["city_axis"], "JamsDelay": t["metric_axis"]},
        )
        fig.update_traces(marker_color="#20c6b7")
        st.plotly_chart(style_figure(fig, rtl), use_container_width=True)


def page_performance(data: pd.DataFrame, t: dict[str, str], rtl: bool) -> None:
    if not MODEL_PATH.is_file():
        render_notice(t["performance_missing_title"], t["performance_missing"], "warning")
        return

    bundle = joblib.load(MODEL_PATH)
    if not isinstance(bundle, dict) or "model" not in bundle:
        render_notice(t["loading_error"], t["bad_model"], "warning")
        return

    st.subheader(f"{t['model']}: {bundle.get('model_name', '—')}")
    metrics = bundle.get("metrics", {})
    metric_fields = [("MAE", "MAE"), ("RMSE", "RMSE"), ("R2", "R²")]
    metric_columns = st.columns(3)
    for column, (key, label) in zip(metric_columns, metric_fields):
        with column:
            value = metrics.get(key)
            shown = f"{float(value):.3f}" if isinstance(value, (int, float)) else "—"
            render_metric(label, shown, t["model"], "gold" if key != "R2" else "turquoise")

    trained_through = bundle.get("trained_through")
    feature_columns = bundle.get("feature_columns", [])
    if not trained_through or not feature_columns:
        return

    dubai = data.loc[data["City"].str.casefold().eq("dubai")].copy()
    dubai = add_cyclical_features(dubai)
    if any(feature not in dubai.columns for feature in feature_columns):
        return
    test_data = dubai.loc[dubai["Datetime"] > pd.Timestamp(trained_through)].dropna(
        subset=feature_columns + ["TrafficIndexLive"]
    )
    if test_data.empty:
        return

    actual = test_data["TrafficIndexLive"].to_numpy()
    predicted = bundle["model"].predict(test_data[feature_columns])
    actual_predicted = pd.DataFrame({
        "Datetime": test_data["Datetime"].to_numpy(),
        "Actual": actual,
        "Predicted": predicted,
    })
    fig = px.line(
        actual_predicted,
        x="Datetime",
        y=["Actual", "Predicted"],
        title=t["actual_predicted"],
        labels={"value": t["index_axis"], "Datetime": t["day_axis"], "variable": t["model"]},
    )
    st.plotly_chart(style_figure(fig, rtl), use_container_width=True)

    fitted_estimator = getattr(bundle["model"], "named_steps", {}).get("model")
    if fitted_estimator is not None and hasattr(fitted_estimator, "feature_importances_"):
        importance = pd.DataFrame({
            "feature": feature_columns,
            "importance": fitted_estimator.feature_importances_,
        }).sort_values("importance", ascending=True)
        fig = px.bar(
            importance,
            x="importance",
            y="feature",
            orientation="h",
            title=t["feature_importance"],
            labels={"importance": t["metric_axis"], "feature": t["feature_importance"]},
        )
        st.plotly_chart(style_figure(fig, rtl), use_container_width=True)


def page_about(data: pd.DataFrame, t: dict[str, str]) -> None:
    st.subheader(t["dataset_heading"])
    st.write(t["dataset_details"])
    st.markdown(
        '[Kaggle — TomTom Traffic Report Dataset](https://www.kaggle.com/datasets/majedalhulayel/tomtom)'
    )
    st.write(t["license_details"])

    st.subheader(t["method_heading"])
    st.write(t["method"])

    st.subheader(t["limitations_heading"])
    render_notice(t["limitations_heading"], t["limitations"], "warning")
    render_notice(
        t["data_source"],
        f"{t['dataset_status']} · {len(data):,} {t['observations']}",
    )


def main() -> None:
    st.set_page_config(
        page_title="Dubai Traffic · Smart Analytics",
        page_icon="🌆",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    language_choice = st.sidebar.radio(
        "اللغة / Language",
        options=["العربية", "English"],
        index=0,
        horizontal=True,
    )
    language = "ar" if language_choice == "العربية" else "en"
    rtl = language == "ar"
    t = COPY[language]
    apply_theme(rtl)

    try:
        data = load_traffic_data(str(DATA_PATH))
    except (FileNotFoundError, ValueError) as exc:
        st.error(f"{t['loading_error']}: {exc}")
        st.stop()

    st.sidebar.markdown(
        '<div class="sidebar-brand"><span class="brand-mark">D</span>'
        '<div><strong>DUBAI</strong><small>SMART MOBILITY</small></div></div>',
        unsafe_allow_html=True,
    )
    st.sidebar.markdown(f'<div class="sidebar-kicker">{t["navigation"]}</div>', unsafe_allow_html=True)
    page_keys = ["overview", "prediction", "analytics", "comparison", "performance", "about"]
    page_labels = [t[key] for key in page_keys]
    selected_label = st.sidebar.radio(
        t["navigation"],
        page_labels,
        label_visibility="collapsed",
    )
    selected_page = page_keys[page_labels.index(selected_label)]
    st.sidebar.markdown(
        f'<div class="sidebar-source"><span>{t["dataset_status"]}</span>'
        f'<strong>{t["data_stamp"]}</strong></div>',
        unsafe_allow_html=True,
    )

    render_hero(t["title"], t["subtitle"], t["history"], rtl)
    if selected_page == "overview":
        page_overview(data, t, rtl)
    elif selected_page == "prediction":
        page_prediction(data, t)
    elif selected_page == "analytics":
        page_analytics(data, t, language, rtl)
    elif selected_page == "comparison":
        page_comparison(data, t, rtl)
    elif selected_page == "performance":
        page_performance(data, t, rtl)
    else:
        page_about(data, t)

    st.markdown(f'<div class="page-footer">{t["footer"]}</div>', unsafe_allow_html=True)


if __name__ == "__main__":
    main()
