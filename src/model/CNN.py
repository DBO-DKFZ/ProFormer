import torch
import timm
import pytorch_lightning as pl
from torch import nn
from torchmetrics import Accuracy, AUROC
from src.logger_config import logger


class ImageModel(pl.LightningModule):
    """
    Model for image-pipeline
    """
    def __init__(self, model="resnet50", dim=1000, lr=1e-3, wd=0, drop=0.5, pretrained=False): 
        super().__init__()
        self.criterion = nn.CrossEntropyLoss()

        # Metrics
        self.train_acc = Accuracy("binary")
        self.valid_acc = Accuracy("binary")
        self.valid_auc = AUROC("binary")
        self.test_acc = Accuracy("binary")

        self.training_step_outputs = []
        self.validation_step_outputs = []
        self.test_step_outputs = []
        self.acc_max = 0
        self.model_name = model
        self.dim = dim  
        self.lr = lr
        self.wd = wd
        self.drop = drop
        self.pretrained = pretrained

        # load model
        self.model = timm.create_model(model_name=self.model_name, pretrained=self.pretrained)
        self.model.reset_classifier(1)
     
    def forward(self, images: torch.tensor, label: torch.tensor) -> tuple[torch.tensor, torch.tensor]:
        """
        Forward pass of image model
        :param images: input
        :param label: label
        :return:
        """
        x = self.model(images)
        y_prob = x 
        return y_prob, label

    def training_step(self, batch: list, batch_idx) -> dict:
        """
        One train step
        :param batch: batch
        :param batch_idx: index
        :return: loss dictionary
        """
        tiles, y = batch
        logits, y = self(tiles, y)
        logits = logits.squeeze(1).float()
        loss = self.criterion(logits, y.float())
        loss_dic = {"loss": loss, "logits": logits.detach().sigmoid().cpu(), "y": y.detach().cpu()}
        self.training_step_outputs.append(loss_dic)
        return loss_dic

    def on_train_epoch_end(self):
        """
        End of training process of current epoch
        """
        preds = torch.vstack([x["logits"] for x in self.training_step_outputs])
        labels = torch.vstack([x["y"] for x in self.training_step_outputs])
        self.log(name="train/acc", value=self.train_acc(preds, labels), on_step=False, on_epoch=True, logger=True)
        self.log(
            name="train/loss",
            value=torch.mean(torch.stack([x["loss"] for x in self.training_step_outputs])),
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            logger=True,
        )
        self.training_step_outputs.clear()

    def validation_step(self, batch: list, batch_idx) -> dict:
        """
        One validation step
        :param batch: batch
        :param batch_idx: index
        :return: loss dictionary
        """
        tiles, y = batch
        logits, y = self(tiles, y)
        logits = logits.squeeze(1).float()

        loss = self.criterion(logits, y.float())
        loss_dic = {"loss": loss, "logits": logits.detach().sigmoid().cpu(), "y": y.detach().cpu()}
        self.validation_step_outputs.append(loss_dic)
        return loss_dic

    def on_validation_epoch_end(self):
        """
        End of validation process of current epoch
        """
        preds = torch.vstack([x["logits"] for x in self.validation_step_outputs])
        labels = torch.vstack([x["y"] for x in self.validation_step_outputs])
        self.log(name="val/acc", value=self.valid_acc(preds, labels), on_step=False, on_epoch=True, logger=True)
        self.log(name="val/auroc", value=self.valid_auc(preds, labels), on_step=False, on_epoch=True, logger=True)
        self.log(
            name="val/loss",
            value=torch.mean(torch.stack([x["loss"] for x in self.validation_step_outputs])),
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            logger=True,
        )
        logger.info(f"current auroc value is: {self.valid_auc(preds, labels)}")
        self.validation_step_outputs.clear()

    def test_step(self, batch: list, batch_idx) -> dict:
        """
        One test step
        :param batch: batch
        :param batch_idx: index
        :return: loss dictionary
        """
        return self.validation_step(batch, batch_idx)

    def on_test_epoch_end(self):
        """
        End of test process of current epoch
        """
        return self.on_validation_epoch_end()

    def configure_optimizers(self):
        """
        Optimizer
        """
        opt = torch.optim.Adamax(self.parameters(), lr=self.lr)
        scheduler = torch.optim.lr_scheduler.ConstantLR(optimizer=opt)
        return [opt], [scheduler]
