import pandas as pd

class Preprocessor:
    def __init__(self):
        self.means_          = None
        self.medians_        = None
        self.modes_          = None
        self.standard_devs_  = None
        self.text_classes_   = None
        self.duplicate_cols_ = None


    def fit(self,X : pd.DataFrame) -> pd.DataFrame:
        self.means_ = {}
        self.medians_ = {}
        self.modes_ = {}
        self.standard_devs_ = {}
        self.text_classes_ = {}
        self.duplicate_cols_ = []

        # 1. For Imputing -  calculate medians and modes.
        for col_name, col_data in X.items():
            # check if column is numeric
            if pd.api.types.is_integer_dtype(col_data) or pd.api.types.is_float_dtype(col_data):
                # compute medians and modes
                self.medians_[col_name] = col_data.median()
                self.modes_[col_name] = col_data.mode()
            else:
                # text class
                self.text_classes_[col_name] = pd.unique(col_data)

        # 2. For Encoding -  identify text classes and store
        # 3. For Scaling -  calculate means and standard deviations. To find means, we need to make a temporary, filled in table (skip text classes)
        # 4. For duplicates - record columns that are the same in EVERY row

        
        return X

    def transform(self,X):
        # 1. impute. fill in missing values using stored mean/median/mode
        # 2. Encode. One-hot encode text classes
        # 3. scale. Standardise via Z-score
        # 4. check which columns where duplicates in training, drop the corresponding ones
        pass

    def fit_transform(self,X):
        pass
        