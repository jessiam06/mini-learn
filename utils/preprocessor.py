import pandas as pd

class Preprocessor:
    def __init__(self):
        self.means_         = None
        self.medians_       = None
        self.modes_         = None
        self.standard_devs_ = None
        self.text_classes_  = None


    def fit(self,X):
        # 1. For Imputing -  calculate means, medians, modes.
        # 2. For Encoding -  identify text classes and store
        # 3. For Scaling -  calculate standard deviations. (skip text classes)
        # 4. For duplicates - record columns that are the same in EVERY row

        self.means_ = {}
        self.medians_ = {}
        self.modes_ = {}
        self.standard_devs_ = {}
        self.text_classes_ = {}
        pass

    def transform(self,X):
        # 1. Encode. One-hot encode text classes
        # 2. impute. fill in missing values using stored mean/median/mode
        # 3. scale. Standardise via Z-score
        # 4. check which columns where duplicates in training, drop the corresponding ones
        pass

    def fit_transform(self,X):
        pass
        