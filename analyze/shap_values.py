import shap
import pandas as pd
from src.model.Proformer import TransformerEncoder
from src.dataPrep.dataSet.rawMS import DataSetRaw
import numpy as np
import torch

checkpoint_path = "path_to_checkpoint/checkpoint.ckpt"
hparams_path = "path_to_hyperparameter/hparams.yaml"

features = ["Mass", "Charge", "Retention time", "Intensity_norm"]

test_features_ds = pd.read_pickle("path_to_train_pkl/test.pkl")
train_features_ds = pd.read_pickle("path_to_train_pkl/train.pkl")

index_wanted_pep = 4
root = "path_to_train_data/"
root_test = " path_to_train_data/"
first_frame = True

for index_wanted_pep in range(test_features_ds.__len__()):

    print(test_features_ds["runs"].values[index_wanted_pep])
    frame = pd.read_csv(root_test+test_features_ds["runs"].values[index_wanted_pep])
    print(f"frame size: {frame.__len__()}")

    model = TransformerEncoder.load_from_checkpoint(
            checkpoint_path=checkpoint_path, 
            hparams_file=hparams_path, 
            map_location=None).to('cuda')

    datamod_test = DataSetRaw(status="test", dataframe=test_features_ds, root=root_test, norm="robust",
                              augmentation=None, features=features)
    input_test = datamod_test.__getitem__(index_wanted_pep)

    datamod_train = DataSetRaw(status="train", dataframe=train_features_ds, root=root, norm="robust",
                               augmentation=None, features=features)
    input_train = datamod_train.__getitem__(0)

    def get_train_data(index_list, input_train):
        for i in index_list:
            one_data = datamod_train.__getitem__(i)
            one_data = one_data[0].to('cuda').unsqueeze(dim=0)
            input_train = torch.cat((input_train, one_data), dim=0)
        print(f'input train size: {input_train.shape}')
        return input_train

    print(f"true label: {input_test[1]}")
    if input_test[1] == 1:
        continue
    input_test = input_test[0].to('cuda').unsqueeze(dim=0)
    input_test = input_test[0].unsqueeze(0)
    input_train = input_train[0].to('cuda').unsqueeze(dim=0)
    input_train = input_train[0].unsqueeze(0)
    print(f"pred label: {model(input_test).detach().sigmoid().cpu()}")
    row_sums = torch.sum(input_test[0], dim=1)
    input_print = input_test[0][row_sums != float('-inf')]

    print(f"input: {input_print}")
    print(f"input size: {input_print.shape}")

    ex_grad = shap.GradientExplainer(model, get_train_data(range(0), input_train))
    shap_values = ex_grad.shap_values(input_test, rseed=np.random.seed(42))
    print(f"input :{input_test}")

    shap_values = torch.tensor(shap_values.squeeze())
    print(shap_values[0:frame.__len__()])
