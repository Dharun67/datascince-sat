import pandas as pd

# ============================================================
# ROUND II - EXPLORATORY DATA ANALYSIS
# GeoGuard - Telecom Network Performance Analysis
# ============================================================

# STEP 1: Load the dataset
df = pd.read_csv("claud_cleaned.csv")

print("========== ORIGINAL DATASET ==========")
print("Rows and columns:", df.shape)

print("\nFirst 5 records:")
print(df.head())


# STEP 2: Check missing values
print("\n========== INITIAL MISSING VALUES ==========")
print(df.isnull().sum())


# STEP 3: Correct missing / unknown locations
df["location"] = df["location"].replace(
    ["Unknown", "unknown", ""],
    pd.NA
)

df["location"] = df["location"].fillna(
    df["location"].mode()[0]
)


# STEP 4: Correct missing signal measurements
df["signal_strength_dbm"] = df.groupby(
    "network_type"
)["signal_strength_dbm"].transform(
    lambda x: x.fillna(x.median())
)


# STEP 5: Check missing values after correction
print("\n========== AFTER MISSING VALUE CORRECTION ==========")
print(df.isnull().sum())


# STEP 6: Check duplicate calls
print("\n========== DUPLICATE CALLS ==========")

duplicates = df[df["call_id"].duplicated(keep=False)]

if len(duplicates) > 0:
    print(duplicates)
else:
    print("No duplicate calls found.")


# STEP 7: Remove duplicate calls
df = df.drop_duplicates(
    subset="call_id",
    keep="first"
)

print("\nRows after removing duplicates:", len(df))


# STEP 8: Check invalid call durations
print("\n========== INVALID CALL DURATIONS ==========")

invalid_duration = df[df["call_duration_min"] <= 0]

if len(invalid_duration) > 0:
    print(invalid_duration)
else:
    print("No invalid call durations found.")


# STEP 9: Correct invalid call durations
median_duration = df["call_duration_min"].median()

df.loc[
    df["call_duration_min"] <= 0,
    "call_duration_min"
] = median_duration


# STEP 10: Create call reliability indicator
df["call_reliability"] = df["dropped_call"].map({
    "No": "Reliable",
    "Yes": "Unreliable"
})


# STEP 11: Create dropped-call flag
df["dropped_flag"] = (
    df["dropped_call"] == "Yes"
).astype(int)


# STEP 12: Create signal-quality categories
def signal_category(signal):

    if signal >= -70:
        return "Excellent"

    elif signal >= -85:
        return "Good"

    elif signal >= -100:
        return "Fair"

    else:
        return "Poor"


df["signal_quality"] = df[
    "signal_strength_dbm"
].apply(signal_category)


# STEP 13: Dropped-call rate by location
location_stats = df.groupby("location").agg(
    total_calls=("call_id", "count"),
    dropped_calls=("dropped_flag", "sum"),
    average_signal=("signal_strength_dbm", "mean")
)

location_stats["dropped_call_rate"] = (
    location_stats["dropped_calls"]
    / location_stats["total_calls"]
    * 100
)

location_stats["dropped_call_rate"] = (
    location_stats["dropped_call_rate"].round(2)
)

location_stats["average_signal"] = (
    location_stats["average_signal"].round(2)
)

location_stats = location_stats.sort_values(
    "dropped_call_rate",
    ascending=False
)

print("\n========== DROPPED-CALL RATE BY LOCATION ==========")
print(location_stats)


# STEP 14: Dropped-call rate by network type
network_stats = df.groupby("network_type").agg(
    total_calls=("call_id", "count"),
    dropped_calls=("dropped_flag", "sum"),
    average_signal=("signal_strength_dbm", "mean")
)

network_stats["dropped_call_rate"] = (
    network_stats["dropped_calls"]
    / network_stats["total_calls"]
    * 100
)

network_stats["dropped_call_rate"] = (
    network_stats["dropped_call_rate"].round(2)
)

network_stats["average_signal"] = (
    network_stats["average_signal"].round(2)
)

print("\n========== DROPPED-CALL RATE BY NETWORK TYPE ==========")
print(network_stats)


# STEP 15: Signal-quality distribution
print("\n========== SIGNAL QUALITY DISTRIBUTION ==========")

signal_distribution = df["signal_quality"].value_counts()

print(signal_distribution)


# STEP 16: Dropped-call rate by signal quality
signal_stats = df.groupby("signal_quality").agg(
    total_calls=("call_id", "count"),
    dropped_calls=("dropped_flag", "sum")
)

signal_stats["dropped_call_rate"] = (
    signal_stats["dropped_calls"]
    / signal_stats["total_calls"]
    * 100
)

signal_stats["dropped_call_rate"] = (
    signal_stats["dropped_call_rate"].round(2)
)

print("\n========== DROPPED-CALL RATE BY SIGNAL QUALITY ==========")
print(signal_stats)


# STEP 17: Final missing-value check
print("\n========== FINAL MISSING VALUES ==========")
print(df.isnull().sum())


# STEP 18: Final location check
print("\n========== FINAL LOCATIONS ==========")
print(df["location"].value_counts())


# STEP 19: Save cleaned dataset
df.to_csv(
    "claud_cleaned.csv",
    index=False
)


# STEP 20: Save statistics
location_stats.to_csv(
    "location_stats.csv"
)

network_stats.to_csv(
    "network_stats.csv"
)

signal_stats.to_csv(
    "signal_quality_stats.csv"
)


# FINAL RESULT
print("\n==========================================")
print("ROUND II COMPLETED SUCCESSFULLY")
print("==========================================")

print("Cleaned dataset: claud_cleaned.csv")
print("Location stats: location_stats.csv")
print("Network stats: network_stats.csv")
print("Signal stats: signal_quality_stats.csv")

print("\nTotal cleaned records:", len(df))

print("\nFiles created successfully.")
print("==========================================")