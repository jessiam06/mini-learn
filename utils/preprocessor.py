import pandas as pd

class Preprocessor:
    def __init__(self):
        self.means = {}
        self.medians = {}
        self.modes = {}
        self.text_classes = []


    def fit(self,X):
        # 1. Encode. identify text classes and one-hot
        # 2. impute. fill in missing values
        # 3. scale. Standardise via Z-score
        # 4. drop duplicate columns 
        pass

    def transform(self,X):
        pass

    def fit_transform(self,X):
        pass
        