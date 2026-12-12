from dataclasses import dataclass, field
from typing import Dict, Any
import os
import yaml
from dotenv import load_dotenv


@dataclass
class Config:
    """Configuration class holding all settings for the recommendation system."""
    row_limit: int = 100000
    event_weights: Dict[str, int] = field(default_factory=lambda: {"view": 1, "addtocart": 3, "transaction": 5})
    paths: Dict[str, str] = field(default_factory=lambda: {
        "events": "data/events_100k.csv",
        "item_properties": "data/item_properties_100k.csv",
        "category_tree": "data/category_tree.csv",
        "output_dir": "output",
        "saved_models": "saved_models",
        "db_path": "data/recommendations.db"
    })
    split: Dict[str, float] = field(default_factory=lambda: {"train": 0.7, "val": 0.15, "test": 0.15})
    model_hyperparameters: Dict[str, Any] = field(default_factory=lambda: {
        "mf": {"emb_dim": 64, "lr": 0.001, "epochs": 50, "patience": 5},
        "ncf": {"emb_dim": 32, "lr": 0.001, "epochs": 50, "patience": 5, "dropout": 0.2}
    })
    trending_weights: Dict[str, int] = field(default_factory=lambda: {"view": 1, "addtocart": 3, "transaction": 5})
    trending_window_days: int = 7
    admin_key: str = "change-me-immediately"
    seed: int = 42

    @property
    def db_path(self):
        p = self.paths
        return p["db_path"] if isinstance(p, dict) else p.db_path


def load_config(config_path: str = "config.yaml") -> Config:
    """Load configuration from config.yaml and .env file.
    
    Args:
        config_path: Path to the config.yaml file
        
    Returns:
        Config instance with merged settings from yaml and .env
    """
    # Load environment variables from .env file if it exists
    env_path = ".env"
    if os.path.exists(env_path):
        load_dotenv(env_path)
    
    # Load YAML configuration
    config_dict = {}
    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            config_dict = yaml.safe_load(f) or {}
    
    # Create Config instance with defaults
    config = Config()
    
    # Override with values from YAML
    if "row_limit" in config_dict:
        config.row_limit = config_dict["row_limit"]
    
    if "event_weights" in config_dict:
        config.event_weights = config_dict["event_weights"]
    
    if "paths" in config_dict:
        config.paths = {**config.paths, **config_dict["paths"]}
    
    if "split" in config_dict:
        config.split = {**config.split, **config_dict["split"]}
    
    if "model_hyperparameters" in config_dict:
        config.model_hyperparameters = config_dict["model_hyperparameters"]
    
    if "trending_weights" in config_dict:
        config.trending_weights = config_dict["trending_weights"]
    
    if "trending_window_days" in config_dict:
        config.trending_window_days = config_dict["trending_window_days"]

    if "seed" in config_dict:
        config.seed = config_dict["seed"]
    
    # Override with environment variables (highest priority)
    admin_key = os.getenv("ADMIN_KEY")
    if admin_key:
        config.admin_key = admin_key
    
    return config
