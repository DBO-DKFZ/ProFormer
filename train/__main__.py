from src.model.Proformer import TransformerEncoder
from src.model.CNN import ImageModel
from src.dataPrep.proteomicModule import DataModule
from pytorch_lightning.cli import LightningCLI
import yaml
from src.logger_config import logger


class MyLightningCLI(LightningCLI):
    """
    Custom CLI class to add further configs
    """

    def add_arguments_to_parser(self, parser):
        """
        Here external configs can be included
        """
        parser.add_argument("--exp_name", default="", help="Experiment name")


def load_config(config_path):
    """
    Load the YAML configuration file.

    :param config_path: Path to the YAML configuration file.
    :return: Parsed configuration dictionary.
    """
    try:
        with open(config_path, 'r') as file:
            config = yaml.safe_load(file)
        return config
    except FileNotFoundError:
        logger.error(f"Config file {config_path} not found.")
        raise
    except yaml.YAMLError as e:
        logger.error(f"Error parsing the YAML config file: {e}")
        raise


def select_model(config):
    """
    Select the model based on the configuration.

    :param config: Configuration dictionary.
    :return: The selected model class.
    """
    approach = config.get('data', {}).get('approach')
    if approach == "proformer":
        logger.info("ProFormer pipeline will be used")
        return TransformerEncoder
    elif approach == "image":
        logger.info("Image pipeline will be used")
        return ImageModel
    else:
        logger.error(f"Unknown approach specified: {approach}")
        raise ValueError(f"Unknown approach specified in the config: {approach}")


# Load configuration
config_path = 'config/wanted_conf.yaml'
config = load_config(config_path)

# Select model based on configuration
model = select_model(config)

cli = MyLightningCLI(
    model,
    DataModule,
    run=False,
    args=config
)
trainer = cli.trainer
trainer.fit(model=cli.model, datamodule=cli.datamodule)
trainer.test(model=cli.model, datamodule=cli.datamodule)
