import pytorch_lightning as pl
from torch.utils.data import DataLoader, WeightedRandomSampler
from src.dataPrep.dataSet.rawMS import DataSetRaw
from src.dataPrep.dataSet.imageMS import DataSetImage
import pandas as pd
import timm
import torch


class DataModule(pl.LightningDataModule):
    """
    Handles data and its loader for different approaches 
    (raw MS and image - pipeline)
    """

    def __init__(
            self,
            approach="proformer", train=None, val=None, test=None, batch_size=1,
            root="", root_val=None, root_test=None, features=None,
            norm="z_score", resolution=240, ag_method="mean", augmentation=None, w_sample=False, boundaries_dict=None):
        super().__init__()
        if features is None:
            features = ["mz", "RT", "IM", "Ms1.Translated"]
        self.approach = approach
        self.train_ds, self.valid_ds, self.test_ds = None, None, None
        self.train_df = pd.read_pickle(train)
        self.test_df = pd.read_pickle(test)
        self.val_df = pd.read_pickle(val)
        self.bs = batch_size
        self.root = root
        self.root_val = root_val
        self.root_test = root_test
        self.features = features
        self.norm = norm
        self.resolution = resolution
        self.ag_method = ag_method
        self.aug = augmentation
        self.w_sample = bool(w_sample)
        self.boundaries_dict = boundaries_dict
        if approach != "proformer":
            model = timm.create_model(model_name=approach, pretrained=False)
            self.transform_dict = {
                "mean": model.default_cfg["mean"],
                "std": model.default_cfg["std"],
                "resize": model.pretrained_cfg["input_size"][1:3],
            }

    def prepare_data(self):
        pass

    def setup(self, stage: str):
        """
        Initialize wanted dataset
        :param stage: stage of training process
        """
        if stage == "fit":
            if self.approach == "proformer":
                self.train_ds = DataSetRaw(status="train", dataframe=self.train_df, root=self.root, norm=self.norm,
                                           augmentation=self.aug, features=self.features)
                self.valid_ds = DataSetRaw(status="valid", dataframe=self.val_df, root=self.root_val, norm=self.norm,
                                           augmentation=self.aug, features=self.features)
            else:
                self.train_ds = DataSetImage(
                    status="train",
                    dataframe=self.train_df,
                    root=self.root,
                    norm=self.norm,
                    augmentation=self.aug,
                    transform_dict=self.transform_dict,
                    resolution=self.resolution,
                    ag_method=self.ag_method,
                    boundaries_dict=self.boundaries_dict,
                    features=self.features,
                )
                self.valid_ds = DataSetImage(
                    status="valid",
                    dataframe=self.val_df,
                    root=self.root_val,
                    norm=self.norm,
                    augmentation=self.aug,
                    transform_dict=self.transform_dict,
                    resolution=self.resolution,
                    ag_method=self.ag_method,
                    boundaries_dict=self.boundaries_dict,
                    features=self.features,
                )
        if stage == "test":
            if self.approach == "proformer":
                self.test_ds = DataSetRaw(
                    status="test", dataframe=self.test_df, root=self.root_test, norm=self.norm,
                    augmentation=self.aug, features=self.features
                )
            else:
                self.test_ds = DataSetImage(
                    status="test",
                    dataframe=self.test_df,
                    root=self.root_test,
                    norm=self.norm,
                    augmentation=self.aug,
                    transform_dict=self.transform_dict,
                    resolution=self.resolution,
                    ag_method=self.ag_method,
                    boundaries_dict=self.boundaries_dict,
                    features=self.features,
                )

    def train_dataloader(self) -> DataLoader:
        """
        :return: data loader for train process
        """
        class_count = self.train_df['label'].value_counts().values
        class_weights = 1. / class_count
        # Create a weight for each sample
        sample_weights = torch.tensor([class_weights[label] for label in self.train_df['label'].values],
                                      dtype=torch.double)
        sampler = WeightedRandomSampler(weights=sample_weights,
                                        num_samples=self.train_df.__len__(), replacement=True)

        return DataLoader(
            self.train_ds,
            shuffle=False if self.w_sample else True,
            batch_size=self.bs,
            sampler=sampler if self.w_sample else None,
            batch_sampler=None,
            num_workers=6,
            drop_last=True,
            persistent_workers=True,
        )

    def val_dataloader(self) -> DataLoader:
        """
        :return: data loader for validation process
        """
        return DataLoader(
            self.valid_ds,
            shuffle=False,
            batch_size=1,
            batch_sampler=None,
            num_workers=6,
            drop_last=False,
            persistent_workers=True

        )

    def test_dataloader(self) -> DataLoader:
        """
        :return: data loader for test process
        """
        return DataLoader(
            self.test_ds,
            shuffle=False,
            batch_size=1,
            batch_sampler=None,
            num_workers=6,
            drop_last=False,
            persistent_workers=True,
        )
