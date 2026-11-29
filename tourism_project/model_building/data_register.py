
import pandas as pd 

# data address
my_data = f"tourism_project/model_building/tourism_project/data/tourism.csv"
# loading data 
df = pd.read_csv(my_data)

# validate the expected columns are present before registering it
excepted_columns = [
       'ProdTaken', 'Age', 'TypeofContact',
       'CityTier', 'Occupation', 'Gender',
       'NumberOfPersonVisiting', 
       'PreferredPropertyStar', 'MaritalStatus', 'NumberOfTrips', 'Passport',
       'OwnCar', 'NumberOfChildrenVisiting',
       'Designation', 'MonthlyIncome']

missing_col = [c for c in excepted_columns if c not in df.columns]
if missing_col :
  raise ValueError(f"Dataset is missing expected columns : {missing_col}")


print("Data registered successfully.")
print(f"Rows : {df.shape[0]}, Columns : {df.shape[1]}")
print("Columns :", list(df.columns))
