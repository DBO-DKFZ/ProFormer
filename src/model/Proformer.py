import torch
import math
from torch import nn
import pytorch_lightning as pl
import torch.nn.functional as F
from einops import rearrange
from torchmetrics import Accuracy, AUROC, Recall
from src.logger_config import logger


class PatchMerger(nn.Module):
    """
    Patch merger to reduce dimension by aggregating information of different non-overlapping patches. It is necessary
    since RAM only takes a maximum of 89.500 measurements at once
    """
    def __init__(self, dim, num_out_tokens, feat_drop=0.0, dim_proj=None, eps=1e-8):
        super().__init__()

        k = dim ** -0.5
        self.norm = nn.LayerNorm(dim)
        self.W = nn.Parameter(torch.empty(dim, num_out_tokens).uniform_(-k, k))
        self.W_scale = nn.Parameter(torch.ones(num_out_tokens))
        self.bias = nn.Parameter(torch.zeros(num_out_tokens))

        dim_proj = dim_proj or dim
        self.scale = dim_proj ** -0.5
        self.register_buffer(name="eps", tensor=torch.tensor(eps))

        self.feat_drop = nn.Dropout(feat_drop)
        self.proj = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim_proj))

    @staticmethod
    def random_masking(x: torch.tensor, mask_ratio: float) -> torch.tensor:
        """
        Perform per-sample random masking by per-sample shuffling.
        Per-sample shuffling is done by argsort random noise.
        Stolen from MAE.
        :param x: [N, L, D], sequence
        :param mask_ratio: ratio of how much noise is added
        :return: masked input
        """
        batch_size, length, dim = x.shape
        len_keep = int(length * (1 - mask_ratio))

        noise = torch.rand(batch_size, length, device=x.device)  # noise in [0, 1]

        # sort noise for each sample
        ids_shuffle = torch.argsort(noise, dim=1)

        # keep the first subset
        ids_keep = ids_shuffle[:, :len_keep]
        x_masked = torch.gather(x, dim=1, index=ids_keep.unsqueeze(-1).repeat(1, 1, dim))

        return x_masked

    def forward(self, x: torch.tensor) -> torch.tensor:
        """
        Forward pass of the learnable patch merger
        :param x: input to reduce
        :return: forward passed tensor
        """
        x = x.type(torch.float32)
        x = self.norm(x)
        x = self.feat_drop(x)

        w = self.W_scale * self.W / (self.W.norm(dim=0) + self.eps)
        a = self.scale * (torch.matmul(x, w) + self.bias)
        a = rearrange(a, pattern="B N M -> B M N")
        a = a.softmax(dim=1)
        x = torch.matmul(a, x)

        x = self.proj(x)
        return x


def scaled_dot_product(q: torch.tensor, k: torch.tensor, v: torch.tensor, mask=None) -> (torch.tensor, torch.tensor):
    """
    Helper function for self-attention mechanism 
    to calculate soft sequence-wise nearest neighbor search
    :param q: query
    :param k: key
    :param v: value
    :param mask: mask
    """
    d_k = q.size()[-1]
    attn_logits = torch.matmul(q, k.transpose(-2, -1))
    attn_logits = attn_logits / math.sqrt(d_k)
    if mask is not None:
        attn_logits = attn_logits.masked_fill(mask == 0, -9e15)
    attention = F.softmax(attn_logits, dim=-1)
    values = torch.matmul(attention, v)
    return values, attention


class MultiheadAttention(nn.Module):
    """
    Self-attention mechanism for multiple heads
    """
    def __init__(self, input_dim=4, embed_dim=4, num_heads=16):
        super().__init__()
        assert embed_dim % num_heads == 0, "Embedding dimension must be 0 modulo number of heads."

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        # Stack all weight matrices 1...h together for efficiency
        # Note that in many implementations you see "bias=False" which is optional
        self.qkv_proj = nn.Linear(input_dim, 3 * embed_dim)
        self.o_proj = nn.Linear(embed_dim, embed_dim)

        self._reset_parameters()

    def _reset_parameters(self):
        # Original Transformer initialization, see PyTorch documentation
        nn.init.xavier_uniform_(self.qkv_proj.weight)
        self.qkv_proj.bias.data.fill_(0)
        nn.init.xavier_uniform_(self.o_proj.weight)
        self.o_proj.bias.data.fill_(0)

    def forward(self, x, mask=None, return_attention=False):
        """
        Forward pass of the multi-head attention mechanisms
        :param x: input to reduce
        :param mask: mask
        :param return_attention: return_attention
        """
        batch_size, seq_length, _ = x.size()
        qkv = self.qkv_proj(x)

        # Separate Q, K, V from linear output
        qkv = qkv.reshape(batch_size, seq_length, self.num_heads, 3 * self.head_dim)
        qkv = qkv.permute(0, 2, 1, 3)  # [Batch, Head, SeqLen, Dims]
        q, k, v = qkv.chunk(3, dim=-1)

        # Determine value outputs
        values, attention = scaled_dot_product(q, k, v, mask=mask)
        values = values.permute(0, 2, 1, 3)  # [Batch, SeqLen, Head, Dims]
        values = values.reshape(batch_size, seq_length, self.embed_dim)
        o = self.o_proj(values)

        if return_attention:
            return o, attention
        else:
            return o


class EncoderBlock(nn.Module):
    def __init__(self, input_dim=4, num_heads=1, dim_feedforward=1, dropout=0):
        """
        Encoder block of the Transformer
        """
        super().__init__()

        # Attention layer
        self.self_attn = MultiheadAttention(input_dim, input_dim, num_heads)

        # Two-layer MLP
        self.linear_net = nn.Sequential(
            nn.Linear(input_dim, dim_feedforward),
            nn.Dropout(dropout),
            nn.ReLU(inplace=True),
            nn.Linear(dim_feedforward, input_dim),
        )

        # Layers to apply in between the main layers
        self.norm1 = nn.LayerNorm(input_dim)
        self.norm2 = nn.LayerNorm(input_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.tensor, mask=None) -> torch.tensor:
        """
        Forward pass of the encoder block
        :param x: input
        :param mask: mask
        :return: forward passed tensor
        """
        # Attention part
        attn_out = self.self_attn(x, mask=mask)
        x = x + self.dropout(attn_out)
        x = self.norm1(x)

        # MLP part
        linear_out = self.linear_net(x)
        x = x + self.dropout(linear_out)
        x = self.norm2(x)

        return x


class TransformerEncoder(pl.LightningModule):
    """
    Transformer
    """
    def __init__(self, num_layers=2, merger_dim=16, lr=1e-3, wd=0, input_dim=4, weights=None, **block_args):
        super().__init__()
        if weights is None:
            weights = [1., 1.]
        self.save_hyperparameters()
        class_weights = torch.tensor(weights)
        self.criterion = nn.BCEWithLogitsLoss(
            pos_weight=class_weights[0] / class_weights[1])
        self.input_dim = input_dim
        self.merge = PatchMerger(dim=self.input_dim, num_out_tokens=merger_dim)
        self.cls_token = nn.Parameter(torch.randn(1, 1, self.input_dim))
        self.lr = lr
        self.wd = wd
        self.layers = nn.ModuleList([EncoderBlock(input_dim=self.input_dim, **block_args) for _ in range(num_layers)])
        self.classifier = nn.Linear(self.input_dim, out_features=1)

        self.train_acc = Accuracy("binary")
        self.valid_acc = Accuracy("binary")
        self.valid_auc = AUROC("binary")
        self.valid_recall = Recall("binary")
        self.test_acc = Accuracy("binary")
        self.test_auc = AUROC("binary")

        # to overcome memory leak:
        self.training_step_outputs = []
        self.validation_step_outputs = []
        self.test_step_outputs = []
        self.acc_max = 0

    def forward(self, variables: torch.tensor) -> torch.tensor:
        """
        Forward pass of the Transformer
        :param variables: input
        :return: forward passed tensor
        """
        merged = []
        cls_tok = []
        if len(variables.shape) == 2:
            variables = variables.unsqueeze(0)
        for x in variables:
            row_sums = torch.sum(x, dim=1)
            x = x[row_sums != 0]
            x = self.merge(x.type(torch.float32).unsqueeze(0))
            merged.append(x)
            cls_tok.append(self.cls_token)
        x = torch.cat(merged)

        cls_tok = torch.cat(cls_tok)
        x = torch.cat(tensors=[cls_tok, x], dim=1)  # [1,N, 4] N=number of measurements per sample + class token
        for layer in self.layers:
            x = layer(x)
        cls = x[:, 0, :]
        y_prob = self.classifier(cls)
        return y_prob

    def training_step(self, batch: list, batch_idx) -> dict:
        """
        One train step
        :param batch: batch
        :param batch_idx: index
        :return: loss dictionary
        """
        variables, y = batch
        logits = self(variables)
        logits = logits.squeeze(1).float()
        loss = self.criterion(logits, y.float())
        loss_dic = {"loss": loss, "logits": logits.detach().sigmoid().cpu(), "label": y.detach().cpu()}
        self.training_step_outputs.append(loss_dic)
        return loss_dic

    def on_train_epoch_end(self):
        """
        End of training process of current epoch
        """
        preds = torch.vstack([x["logits"] for x in self.training_step_outputs])
        labels = torch.vstack([x["label"] for x in self.training_step_outputs])
        self.log(name="train/acc", value=self.train_acc(preds, labels), on_step=False, on_epoch=True, logger=True)
        self.log(
            name="train/loss",
            value=torch.mean(torch.stack([x["loss"] for x in self.training_step_outputs])),
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            logger=True,
        )
        self.training_step_outputs.clear()  # free memory

    def validation_step(self, batch: list, batch_idx) -> dict:
        """
        One validation step
        :param batch: batch
        :param batch_idx: index
        :return: loss dictionary
        """
        variables, y = batch
        logits = self(variables)
        logits = logits.squeeze(1).float()
        loss = self.criterion(logits, y.float())
        loss_dic = {"loss": loss, "logits": logits.detach().sigmoid().cpu(), "label": y.detach().cpu()}
        self.validation_step_outputs.append(loss_dic)
        return loss_dic

    def on_validation_epoch_end(self):
        """
        End of validation process of current epoch
        """
        preds = torch.vstack([x["logits"] for x in self.validation_step_outputs])
        labels = torch.vstack([x["label"] for x in self.validation_step_outputs])
        current_acc = self.valid_acc(preds, labels)
        self.log(name="val/acc", value=current_acc, on_step=False, on_epoch=True, logger=True)
        self.log(name="val/auroc", value=self.valid_auc(preds, labels), on_step=False, on_epoch=True, logger=True)
        self.log(name="val/recall", value=self.valid_recall(preds, labels), on_step=False, on_epoch=True, logger=True)
        self.log(
            name="val/loss",
            value=torch.mean(torch.stack([x["loss"] for x in self.validation_step_outputs])),
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            logger=True,
        )
        logger.info(f"current auc:{self.valid_auc(preds, labels)}")
        logger.info(f"current recall:{self.valid_recall(preds, labels)}")
        self.validation_step_outputs.clear()  # free memory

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
        self.on_validation_epoch_end()

    def configure_optimizers(self):
        """
        Optimizer
        """
        opt = torch.optim.Adamax(self.parameters(), lr=self.lr, weight_decay=self.wd)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=5)
        return [opt], [scheduler]
