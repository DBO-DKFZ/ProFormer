import torch
import pandas as pd
import numpy as np
from torch.utils.data import Dataset
import random
from sklearn.preprocessing import RobustScaler
import os
from src.logger_config import logger


class DataSetRaw(Dataset):
    """
    creates preprocessed MS data for DL model
    """

    def __init__(self, status, dataframe, root, norm, augmentation=None, features=None):
        self.status = status
        self.df = dataframe
        self.patient = self.df["runs"].tolist()
        self.labels = torch.as_tensor(self.df["label"].astype(int).values)
        self.root = root
        self.norm = norm
        self.aug = augmentation
        self.features = features
        self.mean_dict = None
        self.std_dict = None
        self.table_size = None
        self._initialize_variables()

    def _initialize_variables(self):
        """
        Determine and setup all needed information of the data and its distribution.
        """
        logger.info(f'Starting {self.status} data setup!')
        combined_min = {}
        combined_max = {}
        combined_sum = {}
        combined_sum_sq = {}
        total_samples = 0
        max_table_size = 0

        for frame in self.df['runs'].values:
            sample_path = os.path.join(self.root, frame)
            sample = pd.read_csv(sample_path)
            max_table_size = max(max_table_size, len(sample))
            sample = sample[self.features]

            # Update min, max, sum, and sum of squares for mean and std calculation
            for feature in self.features:
                combined_min[feature] = min(combined_min.get(feature, float('inf')), sample[feature].min())
                combined_max[feature] = max(combined_max.get(feature, float('-inf')), sample[feature].max())
                combined_sum[feature] = combined_sum.get(feature, 0) + sample[feature].sum()
                combined_sum_sq[feature] = combined_sum_sq.get(feature, 0) + (sample[feature] ** 2).sum()

            total_samples += len(sample)

        # Calculate mean and std
        self.boundaries_dict = {'lower': combined_min, 'upper': combined_max}
        self.mean_dict = {feature: combined_sum[feature] / total_samples for feature in self.features}
        self.std_dict = {feature: np.sqrt(combined_sum_sq[feature] / total_samples - self.mean_dict[feature] ** 2) for
                         feature in self.features}
        self.table_size = max_table_size

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        """
        returns wanted patient frame
        :param index: index of wanted frame
        :return: patient frame with corresponding label
        """
        patient = pd.read_csv(os.path.join(self.root, str(self.patient[index])))

        # augmentations:
        if self.status == "train":
            patient = self.apply_augmentation(patient)

        if not all(feature in patient.columns for feature in self.features):
            missing_features = [feature for feature in self.features if feature not in patient.columns]
            raise ValueError(f'Patient DataFrame is missing required features: {missing_features}')

        patient = patient[self.features]
        patient = self.apply_normalization(patient)
        label = self.labels[index]

        # adapt table size
        fill_zero = pd.DataFrame(data=0, index=np.arange(self.table_size - patient.__len__()), columns=patient.columns)
        patient = pd.concat([patient, fill_zero])

        patient = self.prepare_dataframe(patient)

        return patient, label

    def prepare_dataframe(self, frame: pd.DataFrame) -> torch.Tensor:
        """
        prepare data frame for DL model
        :param frame: wanted frame
        :return: data which can be handled from DL methods
        """
        return torch.as_tensor(np.float32(frame.replace(np.nan, value=0).values))

    def apply_normalization(self, patient: pd.DataFrame) -> pd.DataFrame:
        """
        Normalizes ms data
        :param patient: mass spectra of one sample
        :return: normalized mass spectra
        """
        if self.norm is None:
            return patient

        if self.norm.startswith("log"):
            # Log normalization
            feature = self.norm.split("__", 1)[1]
            if feature not in self.features:
                raise ValueError(f'Feature {feature} is not in given features: {self.features}')
            # Efficient log computation with numpy
            patient[feature] = np.where(patient[feature].values != 0, np.log2(patient[feature].values), 0)

        elif self.norm == "min_max":
            # Min-max normalization
            min_vals = patient.min()
            max_vals = patient.max()
            patient = (patient - min_vals) / (max_vals - min_vals)

        elif self.norm == "robust":
            # Robust normalization
            scaler = RobustScaler()
            patient[self.features] = scaler.fit_transform(patient[self.features].values)

        elif self.norm == "z-norm":
            # Z-normalization
            mean_values = np.array([self.mean_dict[feature] for feature in self.features])
            std_values = np.array([self.std_dict[feature] for feature in self.features])
            patient[self.features] = (patient[self.features].values - mean_values) / std_values

        else:
            raise ValueError(
                f'Unknown normalization technique: {self.norm}. Possible normalizations are: log__feature, '
                f'min_max, robust, and z-norm')

        return patient

    def apply_augmentation(self, patient: pd.DataFrame) -> pd.DataFrame:
        """
        Augmentation of ms data.
        :param patient: mass spectra of one sample
        :return: modified mass spectra for augmentation
        """
        if self.aug is None:
            return patient

        # Split augmentation attributes and validate
        augmentation_attributes = self.aug.split("__")
        method = augmentation_attributes[0]

        if method == "cut":  # Expected format: cut__feature__0.2__0.3
            if len(augmentation_attributes) != 4:
                raise ValueError(
                    f'Expected 4 arguments for "cut" augmentation, got {len(augmentation_attributes)}.')

            # Extract and validate feature
            feature = augmentation_attributes[1]
            if feature not in self.features:
                raise ValueError(f'Feature "{feature}" is not in given features: {self.features}')

            # Extract and validate percentages
            try:
                percent_to_cut = float(augmentation_attributes[2])
                how_often_to_cut = float(augmentation_attributes[3])
            except ValueError:
                raise ValueError('Invalid percentage values. Must be float numbers.')

            if not (0 <= percent_to_cut <= 1):
                raise ValueError('percent_to_cut must be between 0 and 1.')
            if not (0 <= how_often_to_cut <= 1):
                raise ValueError('how_often_to_cut must be between 0 and 1.')

            # Apply the cut augmentation if the random condition is met
            if random.random() < how_often_to_cut:
                num_rows_to_cut = int(len(patient) * percent_to_cut)
                patient = patient.sort_values(by=feature).iloc[num_rows_to_cut:]

        elif method == "drop":  # Expected format: drop__0.2
            if len(augmentation_attributes) != 2:
                raise ValueError(
                    f'Expected 2 arguments for "drop" augmentation, got {len(augmentation_attributes)}.')

            # Extract and validate percentage
            try:
                percent = float(augmentation_attributes[1])
            except ValueError:
                raise ValueError('Invalid drop percentage value. Must be a float number.')

            if not (0 <= percent <= 1):
                raise ValueError('drop percentage must be between 0 and 1.')

            # Randomly drop the specified percentage of rows
            drop_count = int(len(patient) * percent)
            if drop_count > 0:  # Only drop if there's something to drop
                drop_indices = np.random.choice(patient.index, drop_count, replace=False)
                patient.drop(index=drop_indices, inplace=True)

        else:
            raise ValueError(f'Unknown augmentation technique: {method}. '
                             f'Example augmentations are: cut__feature__0.2__0.3 or drop__0.2')

        return patient
