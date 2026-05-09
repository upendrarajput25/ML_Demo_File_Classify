import yaml
import torch
import dataclasses
from dataclasses import dataclass, field
from typing import List, Dict


@dataclass
class DatasetConfig:
    name: str = "FileTypeDataset"
    root_dir: str = "dataset"
    block_sizes: List[int] = field(default_factory=lambda: [512, 1024, 2048, 4096])
    default_block_size: int = 4096
    kernel_size: int = 512
    overlap: bool = True


@dataclass
class ClassConfig:
    num_classes: int = 75
    names: Dict[int, str] = field(default_factory=dict)
    include_unknown: bool = True
    unknown_class_index: int = 75

    def get_total_classes(self) -> int:
        return self.num_classes + (1 if self.include_unknown else 0)

    def get_class_name(self, idx: int) -> str:
        if self.include_unknown and idx == self.unknown_class_index:
            return "unknown"
        return self.names.get(idx, f"class_{idx}")


@dataclass
class ModelConfig:
    name: str = "ByteSCANv2"
    backbone: str = "resnet18"
    backbone_type: str = "euclidean_without_avgpool"
    embed_dim: int = 256
    backbone_channels: List[int] = field(default_factory=lambda: [64, 128, 256, 512])
    backbone_depths: List[int] = field(default_factory=lambda: [2, 2, 2, 2])
    num_heads: int = 8
    num_layers: int = 2
    dropout: float = 0.1
    pos_encoder_type: str = 'none'  # 'sinusoidal', 'learnable', 'none'
    max_patches: int = 32


@dataclass
class AugmentationConfig:
    enabled: bool = True
    byte_corruption_rate: float = 0.05
    add_noise: bool = True
    truncate_fragments: bool = True
    truncate_min_ratio: float = 0.5
    random_position: bool = True  # Enable random position cropping
    position_context: float = 0.5  # Portion of file for random start


@dataclass
class TrainingConfig:
    epochs: int = 100
    batch_size: int = 128
    learning_rate: float = 0.001
    optimizer: str = "adam"
    weight_decay: float = 0.0001
    scheduler: str = "reduce_on_plateau"
    scheduler_patience: int = 4
    scheduler_factor: float = 0.1
    early_stop_patience: int = 11
    augmentation: AugmentationConfig = field(default_factory=AugmentationConfig)


@dataclass
class PathsConfig:
    checkpoint_dir: str = "ckpt"
    backbone_dir: str = "ckpt/backbone"
    model_dir: str = "ckpt/models"
    log_dir: str = "logs"


@dataclass
class Config:
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    classes: ClassConfig = field(default_factory=ClassConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)
    device: str = "cuda:0"


def load_config(config_path: str, strict: bool = False) -> Config:
    """Load configuration from YAML file.

    Args:
        config_path: Path to YAML config file
        strict: If True, warn on unknown keys; if False, silently ignore
    """
    with open(config_path, 'r') as f:
        yaml_config = yaml.safe_load(f)

    if yaml_config is None:
        raise ValueError(f"Empty config file: {config_path}")

    config = Config()

    valid_dataset_keys = {f.name for f in dataclasses.fields(DatasetConfig)}
    valid_model_keys = {f.name for f in dataclasses.fields(ModelConfig)}
    valid_training_keys = {f.name for f in dataclasses.fields(TrainingConfig)} | {'augmentation'}
    valid_paths_keys = {f.name for f in dataclasses.fields(PathsConfig)}

    def check_unknown(section: str, provided_keys: set, valid_keys: set, parent_key: str = None):
        unknown = provided_keys - valid_keys
        if unknown:
            msg = f"Unknown keys in {section}: {unknown}"
            if strict:
                raise ValueError(msg)
            else:
                import warnings
                warnings.warn(msg)

    # Dataset config
    if 'dataset' in yaml_config:
        check_unknown('dataset', set(yaml_config['dataset'].keys()), valid_dataset_keys)
        for key, value in yaml_config['dataset'].items():
            if hasattr(config.dataset, key):
                setattr(config.dataset, key, value)

    # Classes config
    if 'classes' in yaml_config:
        config.classes.num_classes = yaml_config['classes'].get('num_classes', 75)
        config.classes.names = yaml_config['classes'].get('names', {})
        config.classes.include_unknown = yaml_config['classes'].get('include_unknown', True)
        config.classes.unknown_class_index = yaml_config['classes'].get('unknown_class_index', 75)

    # Model config
    if 'model' in yaml_config:
        check_unknown('model', set(yaml_config['model'].keys()), valid_model_keys)
        for key, value in yaml_config['model'].items():
            if hasattr(config.model, key):
                setattr(config.model, key, value)

    # Training config
    if 'training' in yaml_config:
        check_unknown('training', set(yaml_config['training'].keys()), valid_training_keys)
        for key, value in yaml_config['training'].items():
            if key == 'augmentation':
                aug = yaml_config['training']['augmentation']
                config.training.augmentation = AugmentationConfig(
                    enabled=aug.get('enabled', True),
                    byte_corruption_rate=aug.get('byte_corruption_rate', 0.05),
                    add_noise=aug.get('add_noise', True),
                    truncate_fragments=aug.get('truncate_fragments', True),
                    truncate_min_ratio=aug.get('truncate_min_ratio', 0.5),
                    random_position=aug.get('random_position', True),
                    position_context=aug.get('position_context', 0.5)
                )
            elif hasattr(config.training, key):
                setattr(config.training, key, value)

    # Paths config
    if 'paths' in yaml_config:
        check_unknown('paths', set(yaml_config['paths'].keys()), valid_paths_keys)
        for key, value in yaml_config['paths'].items():
            if hasattr(config.paths, key):
                setattr(config.paths, key, value)

    # Device
    device_str = yaml_config.get('device', 'cuda:0')
    if device_str.startswith('cuda') and not torch.cuda.is_available():
        device_str = 'cpu'
    config.device = device_str

    return config


def save_config(config: Config, config_path: str):
    """Save configuration to YAML file."""
    yaml_dict = {
        'dataset': {
            'name': config.dataset.name,
            'root_dir': config.dataset.root_dir,
            'block_sizes': config.dataset.block_sizes,
            'default_block_size': config.dataset.default_block_size,
            'kernel_size': config.dataset.kernel_size,
            'overlap': config.dataset.overlap,
        },
        'classes': {
            'num_classes': config.classes.num_classes,
            'names': config.classes.names,
            'include_unknown': config.classes.include_unknown,
            'unknown_class_index': config.classes.unknown_class_index,
        },
        'model': {
            'name': config.model.name,
            'backbone': config.model.backbone,
            'backbone_type': config.model.backbone_type,
            'embed_dim': config.model.embed_dim,
            'backbone_channels': config.model.backbone_channels,
            'backbone_depths': config.model.backbone_depths,
            'num_heads': config.model.num_heads,
            'num_layers': config.model.num_layers,
            'dropout': config.model.dropout,
            'pos_encoder_type': config.model.pos_encoder_type,
            'max_patches': config.model.max_patches,
        },
        'training': {
            'epochs': config.training.epochs,
            'batch_size': config.training.batch_size,
            'learning_rate': config.training.learning_rate,
            'optimizer': config.training.optimizer,
            'weight_decay': config.training.weight_decay,
            'scheduler': config.training.scheduler,
            'scheduler_patience': config.training.scheduler_patience,
            'scheduler_factor': config.training.scheduler_factor,
            'early_stop_patience': config.training.early_stop_patience,
            'augmentation': {
                'enabled': config.training.augmentation.enabled,
                'byte_corruption_rate': config.training.augmentation.byte_corruption_rate,
                'add_noise': config.training.augmentation.add_noise,
                'truncate_fragments': config.training.augmentation.truncate_fragments,
                'truncate_min_ratio': config.training.augmentation.truncate_min_ratio,
                'random_position': config.training.augmentation.random_position,
                'position_context': config.training.augmentation.position_context,
            }
        },
        'paths': {
            'checkpoint_dir': config.paths.checkpoint_dir,
            'backbone_dir': config.paths.backbone_dir,
            'model_dir': config.paths.model_dir,
            'log_dir': config.paths.log_dir,
        },
        'device': config.device,
    }

    with open(config_path, 'w') as f:
        yaml.dump(yaml_dict, f, default_flow_style=False, sort_keys=False)


if __name__ == "__main__":
    config = load_config("config.yaml")
    print(f"Loaded config with {config.classes.get_total_classes()} classes")
    print(f"Block sizes: {config.dataset.block_sizes}")
    print(f"Augmentation enabled: {config.training.augmentation.enabled}")