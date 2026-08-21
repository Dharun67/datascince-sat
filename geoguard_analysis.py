import pandas as pd

# ============================================================
# ROUND III - GEOGUARD TELECOM NETWORK ANALYSIS
# ============================================================

# Step 1: Load the cleaned dataset
df = pd.read_csv("claud_cleaned.csv")

# Display dataset information
print("========== GEOGUARD ROUND III ==========")

print("\nDataset shape:")
print(df.shape)

print("\nFirst 5 records:")
print(df.head())

print("\nColumn names:")
print(df.columns.tolist())

print("\nMissing values:")

# ============================================================
# STEP 3: LOCATION-WISE NETWORK PERFORMANCE
# ============================================================

location_stats = df.groupby("location").agg(
    total_calls=("call_id", "count"),
    dropped_calls=("dropped_flag", "sum"),
    average_signal=("signal_strength_dbm", "mean"),
    average_data_usage=("data_usage_mb", "mean")
)

# Calculate dropped-call rate
location_stats["drop_rate_pct"] = (
    location_stats["dropped_calls"]
    / location_stats["total_calls"]
    * 100
)

# Round values
location_stats["drop_rate_pct"] = (
    location_stats["drop_rate_pct"].round(2)
)

location_stats["average_signal"] = (
    location_stats["average_signal"].round(2)
)

location_stats["average_data_usage"] = (
    location_stats["average_data_usage"].round(2)
)

# Sort worst-performing zone first
location_stats = location_stats.sort_values(
    "drop_rate_pct",
    ascending=False
)

print("\n========== LOCATION STATISTICS ==========")
print(location_stats)

# ============================================================
# STEP 4: NETWORK-TYPE PERFORMANCE
# ============================================================

network_stats = df.groupby("network_type").agg(
    total_calls=("call_id", "count"),
    dropped_calls=("dropped_flag", "sum"),
    average_signal=("signal_strength_dbm", "mean"),
    average_data_usage=("data_usage_mb", "mean")
)

# Calculate dropped-call rate
network_stats["drop_rate_pct"] = (
    network_stats["dropped_calls"]
    / network_stats["total_calls"]
    * 100
)

# Round values
network_stats["drop_rate_pct"] = (
    network_stats["drop_rate_pct"].round(2)
)

network_stats["average_signal"] = (
    network_stats["average_signal"].round(2)
)

network_stats["average_data_usage"] = (
    network_stats["average_data_usage"].round(2)
)

# Sort by network type
network_stats = network_stats.sort_values(
    "network_type"
)

print("\n========== NETWORK TYPE STATISTICS ==========")
print(network_stats)

# ============================================================
# STEP 4: BAR CHART - DROP RATE BY LOCATION
# ============================================================

import matplotlib.pyplot as plt

plt.figure(figsize=(10, 6))

plt.bar(
    location_stats.index,
    location_stats["drop_rate_pct"]
)

plt.xlabel("Location")
plt.ylabel("Dropped Call Rate (%)")
plt.title("Dropped Call Rate by Location")
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig("drop_rate_by_location.png")

# ============================================================
# STEP 5: BOX PLOT - SIGNAL STRENGTH BY LOCATION
# ============================================================

plt.figure(figsize=(12, 6))

df.boxplot(
    column="signal_strength_dbm",
    by="location",
    grid=False
)

plt.xlabel("Location")
plt.ylabel("Signal Strength (dBm)")
plt.title("Signal Strength Distribution by Location")
plt.suptitle("")
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig("signal_strength_by_location.png")

# ============================================================
# STEP 6: IDENTIFY POOR-SERVICE LOCATIONS
# ============================================================

# Define thresholds
HIGH_DROP_RATE = 10
WEAK_SIGNAL = -90

poor_locations = location_stats[
    (location_stats["drop_rate_pct"] > HIGH_DROP_RATE) |
    (location_stats["average_signal"] < WEAK_SIGNAL)
]

print("\n========== POOR-SERVICE LOCATIONS ==========")

if poor_locations.empty:
    print("No locations were identified as poor-performing.")
else:
    print(poor_locations)

# ============================================================
# STEP 7: CALL RELIABILITY INDICATOR
# ============================================================

location_stats["reliability_pct"] = (
    100 - location_stats["drop_rate_pct"]
).round(2)

print("\n========== CALL RELIABILITY ==========")

print(
    location_stats[
        [
            "total_calls",
            "dropped_calls",
            "drop_rate_pct",
            "reliability_pct"
        ]
    ]
)# ============================================================
# STEP 8: SIGNAL QUALITY CATEGORIES
# ============================================================

print("\n========== SIGNAL QUALITY DISTRIBUTION ==========")

print(df["signal_quality"].value_counts())

# ============================================================
# STEP 9: SIGNAL QUALITY VS DROPPED CALLS
# ============================================================

signal_analysis = df.groupby("signal_quality").agg(
    total_calls=("call_id", "count"),
    dropped_calls=("dropped_flag", "sum")
)

signal_analysis["drop_rate_pct"] = (
    signal_analysis["dropped_calls"]
    / signal_analysis["total_calls"]
    * 100
).round(2)

print("\n========== SIGNAL QUALITY VS DROP RATE ==========")
print(signal_analysis)

# ============================================================
# STEP 10: FINAL NETWORK IMPROVEMENT REPORT
# ============================================================

print("\n========== GEOGUARD ROUND III FINAL REPORT ==========")

print("\n1. Worst-performing location: Zone_D (Highest drop rate at 19.23%)")
print("2. Second-worst location: Zone_C (Drop rate at 8.70%)")
print("3. Best-performing locations: Zone_B and Zone_E (0.00% drop rate)")
print("4. Network type comparison: 4G and 5G both have a drop rate of 6.67%, meaning network type is not the primary factor.")
print("5. Signal-strength problems: Zone_D has the highest drop rate, but overall, signal quality strongly correlates with dropped calls.")
print("6. Relationship between poor signal and dropped calls: 'Poor' signal quality results in a 25.0% drop rate, compared to 3.57% for 'Fair'.")

print("\n7. Recommended network improvements:")
print("- Immediate Action: Deploy additional cell towers or small cells in Zone_D to improve signal strength.")
print("- Secondary Action: Monitor Zone_C for further degradation, as its drop rate is approaching 10%.")
print("- General Optimization: Since network type (4G/5G) isn't the main issue, focus purely on geographic coverage in weak zones.")

print("\n===========================================================")