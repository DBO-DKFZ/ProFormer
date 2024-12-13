from src.dataPrep.dataSet.rawMS import DataSetRaw
from PIL import Image
import torch
from torchvision import transforms
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


class DataSetImage(DataSetRaw):
    """
    creates preprocessed MS data for DL model in image format
    """
    def __init__(self, status, dataframe, root, norm, augmentation, features, transform_dict, resolution, ag_method,
                 boundaries_dict):
        self.df = dataframe
        self.features = features
        self.patient = self.df["runs"].tolist()
        self.labels = torch.as_tensor(self.df["label"].astype(int).values)
        self.tfms = transforms.Compose(
            [
                transforms.Resize(size=transform_dict["resize"]),
                transforms.ToTensor(),
                transforms.Normalize(transform_dict["mean"], transform_dict["std"]),
            ]
        )
        self.aug = augmentation
        self.norm = norm
        self.root = root
        self.resolution = resolution
        self.ag_method = ag_method
        self.boundaries_dict = boundaries_dict
        self.status = status
        self._initialize_variables()

    @staticmethod
    def generate_bin_numbers(start: float, stop: float, num: int) -> list:
        """
        generates numbers for an accurate binning
        :param start: The lowest number for first bin
        :param stop: The highest number for last bin
        :param num: number of bins
        :return: list of accurate bins
        """
        interval = (stop - start) / (num + 1)
        return [start + i * interval for i in range(1, num + 1)]

    def create_matrix(self, patient: pd.DataFrame, matrix_dict: dict) -> torch.Tensor:
        """
        creates matrix given dataframe with three parameter for x_axis, y-axis and pixel values
        :param patient: frame to convert in matrix
        :param matrix_dict: dictionary with needed parameters
        :return: matrix based on frame
        """
        x_param = matrix_dict["x"]["param"]
        y_param = matrix_dict["y"]["param"]
        pixel_param = matrix_dict["pixel"]["param"]

        bins_x = self.generate_bin_numbers(
            matrix_dict["x"]["lower"], matrix_dict["x"]["upper"], matrix_dict["x"]["res"]
        )
        bins_y = self.generate_bin_numbers(
            matrix_dict["y"]["lower"], matrix_dict["y"]["upper"], matrix_dict["y"]["res"]
        )

        patient["x_bin"], x_bins = pd.cut(patient[x_param], bins=bins_x, retbins=True)
        patient["y_bin"], y_bins = pd.cut(patient[y_param], bins=bins_y, retbins=True)
        x_bins = np.append(x_bins, np.inf)
        y_bins = np.append(y_bins, np.inf)

        patient["groups_x"] = np.select(
            [patient[x_param].between(i, j, inclusive="both") for i, j in zip(x_bins, x_bins[1:])],
            range(1, x_bins.__len__()),
        )
        patient["groups_y"] = np.select(
            [patient[y_param].between(i, j, inclusive="both") for i, j in zip(y_bins, y_bins[1:])],
            range(1, y_bins.__len__()),
        )

        patient_bin = patient[["groups_x", "groups_y", pixel_param]]

        if self.ag_method == "count":
            frame = patient_bin.groupby(["groups_x", "groups_y"]).count().reset_index()
        elif self.ag_method == "sum":
            frame = patient_bin.groupby(["groups_x", "groups_y"]).sum().reset_index()
        elif self.ag_method == "median":
            frame = patient_bin.groupby(["groups_x", "groups_y"]).median().reset_index()
        elif self.ag_method == "mean":
            frame = patient_bin.groupby(["groups_x", "groups_y"]).mean().reset_index()
        else:
            raise ValueError(f'Unknown aggregation method {self.ag_method}.')

        frame["new_id"] = frame["groups_x"].astype(str) + ";" + frame["groups_y"].astype(str)
        frame = frame.set_index("new_id")

        fill_index = range(0, self.resolution)
        fill_index = np.array(np.meshgrid(fill_index, fill_index)).T.reshape(-1, 2)
        fill_index = [str(i[0]) + ";" + str(i[1]) for i in fill_index]
        frame = frame.reindex(index=fill_index, fill_value=0)
        vec = torch.Tensor(frame[pixel_param].values)
        matrix = vec.reshape((self.resolution, self.resolution))
        return matrix

    def prepare_dataframe(self, patient: pd.DataFrame) -> torch.Tensor:
        """
        prepare data frame into a image for DL model
        :param patient: wanted frame
        :return: Transformed data in image format
        """
        matrix_dict = {
            "x": {
                "param": self.features[0],
                "upper": self.boundaries_dict["upper"][self.features[0]],
                "lower": self.boundaries_dict["lower"][self.features[0]],
                "res": self.resolution,
            },
            "y": {
                "param": self.features[1],
                "upper": self.boundaries_dict["upper"][self.features[1]],
                "lower": self.boundaries_dict["lower"][self.features[1]],
                "res": self.resolution,
            },
            "pixel": {"param": self.features[2]},
        }

        img = self.create_matrix(patient=patient, matrix_dict=matrix_dict)
        # norm of matrix
        img = (img - img.min()) / (img.max() - img.min())

        # determine rgb channels
        colormap = plt.get_cmap("viridis")
        heatmap = colormap(img)
        heatmap = heatmap * 255
        img = Image.fromarray((heatmap[..., :3]).astype(np.uint8), mode="RGB")
        return self.tfms(img)
