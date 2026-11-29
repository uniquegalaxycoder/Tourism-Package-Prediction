
import pandas as pd
from sklearn.model_selection import train_test_split

# reading the data from folder
df = pd.read_csv("tourism_project/model_building/tourism_project/data/tourism.csv")
# will drop CusotmerID column
df.drop(['CustomerID'], inpalce = True)

# splitting data for train test split ( Features & Target column )
X = df.drop(["ProdTaken"])
y = df["ProdTaken"]

# splititng data for trian & test
Xtrain, Xtest, ytrain, ytest = train_test_split(
    X,
    y,
    test_size = 0.2,
    random_state= 42,
    stratify = y # this stratify will help us to keep the imbalanced ratio consistent accross splits
)

Xtrain.to_csv("Xtrain.csv", index = False)
Xtest.to_csv("Xtest.csv", index = False)
ytrain.to_csv("ytrain.csv", index = False)
ytest.to_csv("ytest.csv", index = False)


print("data prepared : train/test splits written.")
