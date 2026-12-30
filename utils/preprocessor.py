import pandas as pd
import warnings
import numpy as np

class Preprocessor:
    def __init__(self):
        self.means_          = None
        self.medians_        = None
        self.modes_          = None
        self.standard_devs_  = None
        self.text_classes_   = None
        self.redundant_cols_ = None

        # encoding changes the columns (colour goes in, colour_red and colour_blue come out), so we need two lists
        self.kept_cols_         = None   # columns going in: the names from fit() that aren't redundant, in fit()'s order
        self.feature_names_out_ = None   # columns coming out: feature_names_out_[i] is the name of column i in transform()'s array

    def is_numeric(self, col: pd.Series):
        return pd.api.types.is_integer_dtype(col) or pd.api.types.is_float_dtype(col)


    def fit(self,X : pd.DataFrame) -> "Preprocessor":
        self.means_ = {}
        self.medians_ = {}
        self.modes_ = {}
        self.standard_devs_ = {}
        self.text_classes_ = {}
        self.redundant_cols_ = []

        # create temporary data set for calculations
        temp_X = X.copy()

        # 1. Imputing.
        for col_name, col_data in temp_X.items():
            # check for every row empty
            if col_data.nunique() == 0:
                # every value is None, NaN etc.
                self.redundant_cols_.append(col_name)
                continue

                 
            # check if column is numeric
            if self.is_numeric(col_data):
                # compute medians. 
                median = col_data.median()
                self.medians_[col_name] = median

                # fill missing values with medians
                temp_X[col_name] = temp_X[col_name].fillna(median)

                # find means and standard deviations
                mean = temp_X[col_name].mean()
                standard_devs  = temp_X[col_name].std()

                self.means_[col_name] = mean
                self.standard_devs_[col_name] = standard_devs

            else:
                # text class, find modal value
                mode = col_data.dropna().mode()[0] # .mode() will return a Series if there are ties. Take the first value. .dropna will remove any missing values
                self.modes_[col_name] = mode 
                self.text_classes_[col_name] = col_data.dropna().unique()

                # fill missing values with modal value
                temp_X[col_name] = temp_X[col_name].fillna(mode)

            # 2. redundancy check. check if every value is the same. check for duplicate columns
            if len(temp_X[col_name].unique()) == 1:
                # every value is the same

                if col_name not in self.redundant_cols_:
                    # check if we've already recorded this column in another check
                    self.redundant_cols_.append(col_name)

        # duplicate columns check 
        duplicates = temp_X.columns[temp_X.T.duplicated()].to_list()

        for duplicate in duplicates:
            if duplicate not in self.redundant_cols_:
                # check if we've already recoreded this comlumn in another check
                self.redundant_cols_.append(duplicate)


        # clean redundant data from existing stats
        learned = [self.means_, self.medians_, self.modes_, self.standard_devs_, self.text_classes_]

        for stats in learned:
            for col_name in self.redundant_cols_:
                stats.pop(col_name, None)

        # remember which columns to keep, and their order, so transform() can always rebuild the same layout.
        # this must come after all the redundancy checks, so that redundant_cols_ is complete
        self.kept_cols_ = [name for name in X.columns if name not in self.redundant_cols_]
        
        return self

    def transform(self,X : pd.DataFrame) -> np.ndarray:
        # check data has been fitted
        if self.means_ is None:
            raise RuntimeError("Model has not yet been fitted. Call fit() first")

        # select only the columns we kept in fit(). this one line:
        #   - drops redundant columns, and ignores extra columns fit() never saw, since neither are in kept_cols_
        #   - puts the columns in fit()'s order, since pandas returns them in the order we list them
        #   - raises a KeyError if a column we need is missing from X
        # .copy() means the edits below happen on our own table, so the caller's X is left unchanged
        temp_X = X[self.kept_cols_].copy()

        # fill missing values
        for col_name in self.medians_.keys():
            # numeric column, so fill in with median
            temp_X[col_name] = temp_X[col_name].fillna(self.medians_[col_name])

        for col_name in self.modes_.keys():
            # text field
            temp_X[col_name] = temp_X[col_name].fillna(self.modes_[col_name])

        # encode
        for category, labels in self.text_classes_.items():
            unseen = temp_X[category][~temp_X[category].isin(labels)].unique()
            if len(unseen) > 0:
                warnings.warn(f"{category} contains values that were not seen during fit(): {unseen}. These will become zero")
                
            for label in labels:
                name = f"{category}_{label}"
                temp_X[name] = temp_X[category] == label   
                temp_X[name] = temp_X[name].astype(int)
            temp_X = temp_X.drop(columns=category)


        # TODO fix dummy variable thingy. all the created one hot fields for a single feature will add to 1. in the linear regression, we add a col of ones for the bias term
        # thus, we have a redundant column, which breaks things. 

        # scale
        for feature, mean in self.means_.items():
            temp_X[feature] = (temp_X[feature] - mean) / self.standard_devs_[feature]

        # a NumPy array has no column names, so save them before converting.
        self.feature_names_out_ = temp_X.columns.to_list()

        return temp_X.to_numpy(dtype=float)

    def fit_transform(self,X :pd.DataFrame) -> np.ndarray:
        return self.fit(X).transform(X)