from predictive_maintenance.data import download_ai4i


if __name__ == "__main__":
    path = download_ai4i("data/raw/ai4i2020.csv")
    print(f"Dataset saved to: {path}")
