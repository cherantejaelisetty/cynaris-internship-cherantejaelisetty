from pathlib import Path
import json
import pandas as pd

data_dir = Path("data")

shipments = pd.read_csv(data_dir / "aiml_shipments.csv")
routes = pd.read_csv(data_dir / "aiml_route_efficiency.csv")
with open(data_dir / "aiml_logistics_tests.json", "r", encoding="utf-8") as f:
    tests = json.load(f)

print("=== aiml_shipments.csv ===")
print(f"Shape: {shipments.shape}")
print(shipments.dtypes)
print("\nMissing values:\n", shipments.isnull().sum())
print("\nFirst 3 rows:\n", shipments.head(3))

print("\n=== aiml_route_efficiency.csv ===")
print(f"Shape: {routes.shape}")
print(routes.dtypes)
print("\nFirst 3 rows:\n", routes.head(3))

print("\n=== aiml_logistics_tests.json ===")
print(f"Type: {type(tests)}, Length: {len(tests)}")
print("Sample entry:", tests[0] if isinstance(tests, list) else list(tests.items())[:2])
