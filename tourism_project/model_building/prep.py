
import pandas as pd
from sklearn.model_selection import train_test_split

data_path = "tourism_project/data/tourism.csv"
target = "ProdTaken"


feature = [
    "Age", "TypeofContact", "CityTier", "Occupation", "Gender",
    "NumberOfPersonVisiting", "PreferredPropertyStar", "MaritalStatus",
    "NumberOfTrips", "Passport", "OwnCar", "NumberOfChildrenVisiting",
    "Designation", "MonthlyIncome",
]

# read the data
df = pd.read_csv(data_path)
df.columns = df.columns.str.strip()

# clean text columns and fix known label issues
for col in df.select_dtypes(include="object").columns:
    df[col] = df[col].str.strip()
df["Gender"] = df["Gender"].replace({"Fe Male": "Female"})
df["MaritalStatus"] = df["MaritalStatus"].replace({"Single": "Unmarried"})

# features & target
X = df[feature]
y = df[target]

# stratify keeps the imbalanced class ratio consistent across splits
Xtrain, Xtest, ytrain, ytest = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

Xtrain.to_csv("Xtrain.csv", index=False)
Xtest.to_csv("Xtest.csv", index=False)
ytrain.to_csv("ytrain.csv", index=False)
ytest.to_csv("ytest.csv", index=False)

print("Data prepared: train/test splits written.")
print("Train shape:", Xtrain.shape, " & Test shape:", Xtest.shape)
