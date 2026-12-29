import pandas as pd

class Preprocessor:
    def __init__(self):
        self.means_          = None
        self.medians_        = None
        self.modes_          = None
        self.standard_devs_  = None
        self.text_classes_   = None
        self.duplicate_cols_ = None

    def is_numeric(self, col: pd.Series):
        return True if pd.api.types.is_integer_dtype(col) or pd.api.types.is_float_dtype(col) else False

    def fit(self,X : pd.DataFrame) -> "Preprocessor":
        self.means_ = {}
        self.medians_ = {}
        self.modes_ = {}
        self.standard_devs_ = {}
        self.text_classes_ = {}
        self.duplicate_cols_ = []

        # create temporary data set for calculations
        temp_X = X.copy()

        # 1. Imputing.
        for col_name, col_data in temp_X.items():
            # check if column is numeric
            if self.is_numeric(col_data):
                # compute medians. 
                median = col_data.median()
                self.medians_[col_name] = median

                # fill missing values with medians
                temp_X[col_name].fillna(median)

                # find means and standard deviations
                mean = col_data.mean()
                standard_devs  = col_data.std()

                self.means_[col_name] = mean
                self.standard_devs_[col_name] = standard_devs

            else:
                # text class, find modal value
                mode = col_data.dropna().mode()[0] # .mode() will return a Series if there are ties. Take the first value. .dropna will remove any missing values
                self.modes_[col_name] = mode 
                self.text_classes_[col_name] = col_data.dropna().unique()

                # fill missing values with modal value
                temp_X[col_name].fillna(mode)

        # 2. Duplicate Check
        self.duplicate_cols_ = temp_X.T.duplicated().to_list()
        
        return self

    def transform(self,X):
        # 1. impute. fill in missing values using stored mean/median/mode
        # 2. Encode. One-hot encode text classes
        # 3. scale. Standardise via Z-score
        # 4. check which columns where duplicates in training, drop the corresponding ones
        pass

    def fit_transform(self,X):
        pass


df = pd.DataFrame({
    'A': [1, 2, 3],
    'B': [4, 5, 6],
    'C': [1, 2, 3]  # Same values as 'A'
})

df.T.duplicated()
# A    False
# B    False
# C     True

duplicates = df.columns[df.T.duplicated()]
print(duplicates.to_list())
