import yaml
import math

def get_lr(it: int) -> float:
    with open("./config/training.yaml", 'r') as f:
        config = yaml.safe_load(f)
        config_lr = config["learning_rate"]
        config_training = config["training_params"]
    if it < config_lr["warmup_iters"]:
        return config_lr["max_lr"] * (it + 1) / config_lr["warmup_iters"]
    if it > config_training["max_iters"]:
        return config_lr["min_lr"]
    decay_ratio = (it - config_lr["warmup_iters"]) / (config_training["max_iters"] - config_lr["warmup_iters"])
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return config_lr["min_lr"] + coeff * (config_lr["max_lr"] - config_lr["min_lr"])