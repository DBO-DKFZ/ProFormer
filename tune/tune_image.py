from src.model.Proformer import TransformerEncoder
from src.dataPrep.proteomicModule import DataModule
from pytorch_lightning.cli import LightningCLI
import optuna
from src.model.CNN import ImageModel
import numpy as np
import pandas as pd
import yaml
import joblib
from pytorch_lightning.callbacks import EarlyStopping


class MyLightningCLI(LightningCLI):
    @staticmethod
    def add_arguments_to_parser(parser):
        """
        Here external configs can be included
        """
        parser.add_argument("--exp_name", default="")


def objective(trial: optuna.trial.Trial) -> float:
    epoch = 25 
    acc_grad_batch = 1 
    
    batch_size = trial.suggest_int("batch_size", 1, 8)
    lr = trial.suggest_float("lr", 0.0001, 0.005) 
    dropout = trial.suggest_categorical("dropout", [0.0, 0.25, 0.5])
    pretrained = trial.suggest_categorical("pretrained", ["True", "False"])

    auc_value = 0
    folds = [0, 1, 2, 3, 4]

    # evaluate for every fold
    for fold in folds:
        trainer_dict = {"accelerator": "gpu", "devices": [0], "max_epochs": epoch,
                        "accumulate_grad_batches": acc_grad_batch}
        cli = MyLightningCLI(
            ImageModel,
            DataModule,
            seed_everything_default=42,
            run=False,
            trainer_defaults=trainer_dict,
            args=[
                "--data.train=path_to_train_pkl/train_fold_"+str(fold)+".pkl",
                "--data.val=path_to_train_pkl/val_fold_"+str(fold)+".pkl",
                "--data.test=path_to_train_pkl/test_file.pkl",
                "--data.root=path_to_train_data/",
                "--data.root_val=path_to_validation_data/",
                "--data.root_test=path_to_test_data/",
                
                "--data.approach=resnetv2_50",
                "--model.model=resnetv2_50",
                "--model.lr=" + str(lr),
                "--model.drop=" + str(dropout),
                "--model.pretrained="+pretrained,
                "--data.norm=log__Ms1.Translated_norm",
                "--data.ag_method=mean",
                "--data.batch_size="+str(batch_size), 
                "--data.resolution=224",
                "--data.features=[mz, iIM, Ms1.Translated_norm]",
            ],
        )
        trainer = cli.trainer
        trainer.fit(model=cli.model, datamodule=cli.datamodule)
        auc_value = auc_value + trainer.callback_metrics["val/auroc"].item()
    return auc_value / folds.__len__()


if __name__ == "__main__":
    pruner = optuna.pruners.NopPruner()
    name = "image_bulk_noRT_iIM"

    study = optuna.create_study(direction="maximize", pruner=pruner)
    # study = joblib.load("study_"+name+".pkl")
    study.optimize(objective, n_trials=2, timeout=None)
    joblib.dump(study, "study_"+name+".pkl")

    print("Number of finished trials: {}".format(len(study.trials)))

    trials_df = study.trials_dataframe()
    trials_df.to_csv("trials_"+name+".csv")
    print(trials_df)

    print("Best trial:")
    trial = study.best_trial
    print("  Value: {}".format(trial.value))

    print("  Params: ")
    for key, value in trial.params.items():
        print("    {}: {}".format(key, value))
