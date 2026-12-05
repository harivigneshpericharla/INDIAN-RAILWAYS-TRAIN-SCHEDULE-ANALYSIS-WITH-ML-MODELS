import streamlit as st
import os
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

# ==========================================
# 1. PAGE CONFIG (NATIVE THEME)
# ==========================================
st.set_page_config(page_title="Indian Railways Explorer", page_icon="🚆", layout="wide")

# ==========================================
# 2. DATA LOADING & CLEANING (CACHED)
# ==========================================
@st.cache_data
def load_and_clean_data():
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    df = pd.read_csv(os.path.join(BASE_DIR, "train.csv"), dtype=str)
    
    # Fix broken rows
    broken = df[df["Train No"] == "K"].index
    fix_cols = ["Arrival time", "Departure Time", "Distance", "Source Station", 
                "Source Station Name", "Destination Station", "Destination Station Name"]
    shifted = ["Train Name", "SEQ", "Station Code", "Station Name", 
               "Arrival time", "Departure Time", "Distance"]
    for i in broken:
        df.loc[i - 1, fix_cols] = df.loc[i, shifted].values
    df = df.drop(index=broken)
    
    # Cleaning
    df["SEQ"] = df["SEQ"].astype(int)
    df["Distance"] = df["Distance"].astype(int)
    for col in ["Train Name", "Station Name", "Source Station Name", "Destination Station Name"]:
        df[col] = df[col].str.strip().str.title()
        
    def to_minutes(time_series):
        parts = time_series.str.split(":", expand=True).astype(int)
        return parts[0] * 60 + parts[1]

    df["arr_min"] = to_minutes(df["Arrival time"])
    df["dep_min"] = to_minutes(df["Departure Time"])
    df = df.drop_duplicates().sort_values(["Train No", "SEQ"]).reset_index(drop=True)
    
    # Aggregate to train level
    records = []
    for train_no, stops in df.groupby("Train No"):
        events = []
        last_idx = len(stops) - 1
        for k, (arr, dep) in enumerate(zip(stops["arr_min"], stops["dep_min"])):
            if k > 0: events.append(arr)
            if k < last_idx: events.append(dep)
        events = np.array(events)
        
        day_jumps = np.cumsum(np.r_[0, (np.diff(events) < 0).astype(int)])
        events = events + (day_jumps * 1440)
        run_time_mins = events[-1] - events[0]
        halts = [events[2*k] - events[2*k-1] for k in range(1, last_idx)]
        
        records.append({
            "train_no": train_no,
            "train_name": stops["Train Name"].iloc[0],
            "source": stops["Source Station Name"].iloc[0],
            "destination": stops["Destination Station Name"].iloc[0],
            "num_stops": len(stops),
            "distance_km": stops["Distance"].max(),
            "run_hours": run_time_mins / 60,
            "avg_halt_min": np.mean(halts) if halts else 0,
            "start_hour": stops["dep_min"].iloc[0] // 60,
        })
        
    trains = pd.DataFrame(records)
    trains["avg_speed"] = trains["distance_km"] / (trains["run_hours"] + 0.001)
    trains["stops_per_100km"] = (trains["num_stops"] / (trains["distance_km"] + 1)) * 100
    
    def get_category(number):
        if len(number) < 5: return "Special"
        if number.startswith("12"): return "Superfast"
        return "Mail/Express"
    trains["category"] = trains["train_no"].apply(get_category)
    
    return df, trains

df_stops, trains = load_and_clean_data()

# ==========================================
# 3. MACHINE LEARNING MODEL (CACHED)
# ==========================================
@st.cache_resource
def train_model(trains_df):
    features = ["num_stops", "distance_km", "run_hours", "avg_halt_min", "avg_speed", "stops_per_100km", "start_hour"]
    X = trains_df[features]
    y = trains_df["category"]
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    rf = RandomForestClassifier(random_state=42, class_weight="balanced")
    rf.fit(X_scaled, y)
    return rf, scaler, features

rf_model, scaler, feature_names = train_model(trains)

# ==========================================
# 4. APP LAYOUT & SIDEBAR NAVIGATION
# ==========================================
st.sidebar.title("🚆 Navigation")
menu = st.sidebar.radio("Go to:", ["Network Overview", "Interactive EDA", "Route Classifier ML"])

st.sidebar.markdown("---")
st.sidebar.info("This application analyzes December 2017 Indian Railways scheduling data to uncover network bottlenecks and classify route efficiency.")

# --- PAGE 1: OVERVIEW ---
if menu == "Network Overview":
    st.title("Indian Railways: Network Schedule Analysis")
    st.markdown("Explore the scale and efficiency of one of the world's largest railway networks.")
    
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Trains Analyzed", len(trains))
    col2.metric("Total Unique Stations", df_stops["Station Name"].nunique())
    col3.metric("Max Route Distance", f"{trains['distance_km'].max():.0f} km")
    col4.metric("Avg Fleet Speed", f"{trains['avg_speed'].mean():.1f} km/h")
    
    st.markdown("---")
    st.subheader("Top 10 Busiest Stations (By Train Traffic)")
    busiest = df_stops.groupby("Station Name")["Train No"].nunique().sort_values(ascending=False).head(10).reset_index()
    busiest.columns = ["Station Name", "Number of Trains"]
    
    fig_busiest = px.bar(busiest, x="Number of Trains", y="Station Name", orientation='h', 
                         color="Number of Trains", color_continuous_scale="Blues")
    fig_busiest.update_layout(yaxis={'categoryorder':'total ascending'})
    
    # Adding theme="streamlit" fixes the black background issue
    st.plotly_chart(fig_busiest, use_container_width=True, theme="streamlit")
    
    st.success("**Insight:** Central Indian hubs (Itarsi, Bhusaval) and Mumbai outskirts (Kalyan) handle immense volume, acting as critical bottlenecks for the entire network.")

# --- PAGE 2: INTERACTIVE EDA ---
elif menu == "Interactive EDA":
    st.title("Interactive Route Analysis")
    
    category_filter = st.selectbox("Filter by Train Category:", ["All", "Superfast", "Mail/Express", "Special"])
    filtered_trains = trains if category_filter == "All" else trains[trains["category"] == category_filter]
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Distance vs. Number of Stops")
        fig_scatter = px.scatter(filtered_trains, x="distance_km", y="num_stops", color="category",
                                 hover_data=["train_name", "source", "destination"])
        st.plotly_chart(fig_scatter, use_container_width=True, theme="streamlit")

    with col2:
        st.subheader("Average Speed Distribution")
        fig_hist = px.histogram(filtered_trains, x="avg_speed", color="category", marginal="box")
        st.plotly_chart(fig_hist, use_container_width=True, theme="streamlit")

    st.markdown("---")
    st.subheader("Search Specific Routes")
    search_term = st.text_input("Search by Source or Destination Station (e.g., 'New Delhi', 'Howrah'):")
    if search_term:
        mask = filtered_trains['source'].str.contains(search_term, case=False) | filtered_trains['destination'].str.contains(search_term, case=False)
        st.dataframe(filtered_trains[mask][["train_no", "train_name", "source", "destination", "distance_km", "category"]], use_container_width=True)

# --- PAGE 3: ML PREDICTOR ---
elif menu == "Route Classifier ML":
    st.title("Train Category Predictor (Random Forest)")
    st.markdown("Adjust the operational parameters below. The ML model will predict the train classification.")
    
    st.markdown("---")
    col_input, col_result = st.columns([1, 1])
    
    with col_input:
        st.subheader("Route Parameters")
        dist = st.slider("Total Distance (km)", 50, 4300, 1500)
        run_h = st.slider("Run Time (Hours)", 1.0, 90.0, 24.0)
        stops = st.slider("Number of Stops", 2, 120, 25)
        avg_halt = st.slider("Average Halt Time (mins)", 1.0, 30.0, 3.0)
        start_h = st.slider("Departure Hour (0-23)", 0, 23, 18)
        
        sim_speed = dist / run_h
        sim_stops_100 = (stops / dist) * 100
        
    with col_result:
        st.subheader("Live Prediction")
        
        input_data = pd.DataFrame([[stops, dist, run_h, avg_halt, sim_speed, sim_stops_100, start_h]], columns=feature_names)
        input_scaled = scaler.transform(input_data)
        
        prediction = rf_model.predict(input_scaled)[0]
        probabilities = rf_model.predict_proba(input_scaled)[0]
        
        if prediction == "Superfast":
            st.error(f"### Predicted Category: {prediction} 🚄")
        elif prediction == "Mail/Express":
            st.info(f"### Predicted Category: {prediction} 🚆")
        else:
            st.success(f"### Predicted Category: {prediction} 🛤️")
            
        st.write(f"**Calculated Average Speed:** {sim_speed:.1f} km/h")
        st.write(f"**Stops per 100km:** {sim_stops_100:.2f}")
        
        st.markdown("#### Model Confidence")
        prob_df = pd.DataFrame({"Category": rf_model.classes_, "Probability (%)": probabilities * 100})
        fig_prob = px.bar(prob_df, x="Probability (%)", y="Category", orientation='h', color="Category")
        fig_prob.update_layout(height=250, showlegend=False)
        st.plotly_chart(fig_prob, use_container_width=True, theme="streamlit")
