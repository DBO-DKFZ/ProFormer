from typing import Tuple, Any
import matplotlib.pyplot as plt
from src.model.Proformer import TransformerEncoder
from src.dataPrep.proteomicModule import DataModule
from pytorch_lightning.cli import LightningCLI
import optuna
import joblib
from pytorch_lightning.callbacks import EarlyStopping


class MyLightningCLI(LightningCLI):
    @staticmethod
    def add_arguments_to_parser(parser):
        """
        Here external configs can be included
        """
        parser.add_argument("--exp_name", default="")


def objective(trial: optuna.trial.Trial) -> tuple[float | Any, float | Any, float | Any]:
    input_dim = 3
    num_layers = trial.suggest_int("num_layers", 2, 15)
    lr = trial.suggest_float("lr", 0.0001, 0.005)
    dim_feedforward = trial.suggest_categorical("dim_feedforward", [4, 8, 16, 32, 64])
    dropout = trial.suggest_categorical("dropout", [0.0, 0.25, 0.5])
    merger_dim = trial.suggest_categorical("merger_dim", [16, 32, 64, 128])
    num_heads = trial.suggest_categorical("num_heads", [1, input_dim])
    epoch = 25
    acc_grad_batch = 1
    batch_size = trial.suggest_int("batch_size", 1, 8)
    wheight_0 = trial.suggest_int("wheight_0", 5, 15)
    wheight_1 = trial.suggest_int("wheight_1", 5, 15)

    acc_value = 0
    auc_value = 0
    recall_value = 0
    loss_value = 0
    folds = [0, 1, 2, 3, 4]

    # evaluate for every fold
    for fold in folds:
        trainer_dict = {"accelerator": "gpu", "devices": [0], "max_epochs": epoch,
                        "accumulate_grad_batches": acc_grad_batch,
                        }
        cli = MyLightningCLI(
            TransformerEncoder,
            DataModule,
            seed_everything_default=42,
            run=False,
            trainer_defaults=trainer_dict,
            args=[
                "--data.train=path_to_train_pkl/train_fold_" + str(fold) + ".pkl",
                "--data.val=path_to_train_pkl/val_fold_" + str(fold) + ".pkl",
                "--data.test=path_to_train_pkl/test_file.pkl",
                "--data.root=path_to_train_data/",
                "--data.root_val=path_to_validation_data/",
                "--data.root_test=path_to_test_data/",

                "--model.num_layers=" + str(num_layers),
                "--model.lr=" + str(lr),
                "--model.dim_feedforward=" + str(dim_feedforward),
                "--model.dropout=" + str(dropout),
                "--model.merger_dim=" + str(merger_dim),
                "--model.num_heads=" + str(num_heads),
                "--data.approach=proformer",
                "--data.w_sample=True",
                "--data.norm=robust",
                "--data.batch_size=" + str(batch_size),
                "--model.input_dim=" + str(input_dim),
                "--model.weights=" + str([wheight_0 / 10, wheight_1 / 10]),
                "--data.features=[mz, iIM, Ms1.Translated_norm]",
            ],
        )
        trainer = cli.trainer
        trainer.fit(model=cli.model, datamodule=cli.datamodule)
        auc_value = auc_value + trainer.callback_metrics["val/auroc"].item()
        acc_value = acc_value + trainer.callback_metrics["val/acc"].item()
        loss_value = loss_value + trainer.callback_metrics["val/loss"].item()
        recall_value = recall_value + trainer.callback_metrics["val/recall"].item()
    return recall_value / folds.__len__(), auc_value / folds.__len__(), loss_value / folds.__len__()


if __name__ == "__main__":
    pruner = optuna.pruners.NopPruner()
    study_name = "bulk_3d_noRT"

    study = optuna.create_study(directions=["maximize", "maximize", "minimize"], pruner=pruner)
    # study = joblib.load("study_"+study_name+".pkl")
    study.optimize(objective, n_trials=40, timeout=None)
    joblib.dump(study, "study_" + study_name + ".pkl")

    print("Number of finished trials: {}".format(len(study.trials)))

    trials_df = study.trials_dataframe()
    trials_df.to_csv("trials_" + study_name + ".csv")
    print(trials_df)

    best = study.best_trials
    recall = [t.values[0] for t in best]
    auroc = [t.values[1] for t in best]
    loss = [t.values[2] for t in best]

    fig = plt.figure()
    ax = fig.add_subplot(projection='3d')

    ax.scatter(recall, auroc, loss)

    ax.set_xlabel("recall")
    ax.set_ylabel("auroc")
    ax.set_zlabel("loss")
    plt.show()

    print(best)
    exit()

    print("Best trial:")
    trial = study.best_trial
    print("  Value: {}".format(trial.value))

    print("  Params: ")
    for key, value in trial.params.items():
        print("    {}: {}".format(key, value))
