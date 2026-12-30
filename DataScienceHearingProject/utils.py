import pandas as pd 
import numpy as np
from statistics import stdev
from scipy.stats import ttest_ind
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler


def read_data_csv(input_file_name):
    df = pd.read_csv(input_file_name, sep=";", index_col = "startdate")
    df.drop(columns=["type", "sourcename", "sourceversion", "unit"], inplace=True)
    return df

def count_volumes(df):
    total_volume_ear = []
    total_volume_speaker = []
    for item in df.itertuples(): # used online pandas documentation to find this function
        if " name:EarPod" in item.device or " name:AirPods Pro" in item.device:
            total_volume_ear.append(item.value)
        else:
            total_volume_speaker.append(item.value)
    return total_volume_ear, total_volume_speaker

def perform_t_test(earbud_vol, speaker_vol):
    average_volume_ear = np.mean(earbud_vol)
    average_volume_speaker = np.mean(speaker_vol)
    std_dev_ear = stdev(earbud_vol)
    std_dev_speaker = stdev(speaker_vol)
    volume_ear_entries = len(earbud_vol)
    volume_speaker_entries = len(speaker_vol)
    print(f"earbud entries: {volume_ear_entries} \nspeaker entries: {volume_speaker_entries}")
    print(f"earbud mean: {average_volume_ear:.2f} \nspeaker mean: {average_volume_speaker:.2f}")
    t_comp, p_val = ttest_ind(earbud_vol, speaker_vol, equal_var=False)
    print(f"earbud stddev: {std_dev_ear:.2f} \nspeaker stddev: {std_dev_speaker:.2f}")
    print(f"t computed: {t_comp:.2f} \np value: {p_val}")

def count_volume_values(df):
    volume_list = []
    for item in df["value"]:
        volume_list.append(item//1)
    count = []
    for i in range(len(volume_list)):
        count.append(volume_list.count(i))
    volume_ser = pd.Series(volume_list)
    return volume_ser, count

def count_devices(df):
    total_airpods = []
    total_wired = [1]
    total_other = []
    total_CR4= []
    for item in df.itertuples(): # used online pandas documentation to find this function
        if "Wired Headphones" in item.device:
            total_wired.append(item.value)
        elif "F4:4E:FD:67:6B:69-tacl" in item.device:
            total_CR4.append(item.value)
        elif ":40:B3:FA:74:0C:95-tacl" in item.device:
            total_airpods.append(item.value)
        else:
            total_other.append(item.value)
        pie_array = [len(total_airpods), len(total_wired), len(total_CR4), len(total_other)]
    return pie_array

def create_daily_average(df):
    avg_df = df.reset_index()
    avg_df["startdate"] = pd.to_datetime(avg_df["startdate"])
    avg_df = avg_df[~avg_df["startdate"].dt.month.isin([5, 6, 7])]  # used chat GPT to help build and debug datetime functionality
    avg_df["date"] = avg_df["startdate"].dt.floor("D")
    avg_df = avg_df.groupby("date")["value"].mean().reset_index() 
    return avg_df

def create_daily_sum(df):
    avg_df = df.reset_index()
    avg_df["startdate"] = pd.to_datetime(avg_df["startdate"])
    avg_df = avg_df[~avg_df["startdate"].dt.month.isin([5, 6, 7])] # used chat GPT to help build and debug datetime functionality
    avg_df["date"] = avg_df["startdate"].dt.floor("D")
    avg_df = avg_df.groupby("date")["value"].sum().reset_index() 
    return avg_df


def split_data(df):
    df = df[~df["device"].str.contains(" name:EarPod")] # used Chat GPT to generate this filter
    df.loc[~df["device"].str.contains("name:AirPods Pro"), "device"] = "speaker" # used Chat GPT to generate this filter
    df.loc[df["device"].str.contains("name:AirPods Pro"), "device"] = "Air Pods"

    df.index = pd.to_datetime(df.index)
 
    # used AI and online videos heavily to learn the following approach
    df["hour"] = df.index.hour
    df["dayofweek"] = df.index.dayofweek
    df["hour_sin"] = np.sin(2*np.pi*df["hour"]/24)
    df["hour_cos"] = np.cos(2*np.pi*df["hour"]/24)

    x = df[["hour_sin", "hour_cos","value"]]
    y = df["device"]

    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, stratify=y)
    scaler = MinMaxScaler()
    x_train = scaler.fit_transform(x_train)
    x_test = scaler.transform(x_test)

    return x_train, x_test, y_train, y_test, x
