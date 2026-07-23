from predictive_maintenance.train import train


if __name__ == "__main__":
    metadata = train("config/default.yaml", demo_data=True)
    print(metadata)
