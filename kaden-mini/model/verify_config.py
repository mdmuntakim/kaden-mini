import yaml
from .config import ModelConfig


def main():
    with open("configs/model.yaml", encoding="utf-8") as f:
        raw = yaml.safe_load(f)["model"]
    cfg_v1 = ModelConfig.from_dict(raw)
    print(f"[v1 exact] layers={cfg_v1.num_layers} parameters={cfg_v1.expected_parameter_count():,}")
    assert cfg_v1.expected_parameter_count() == 4_026_762_240

    cfg_v2 = ModelConfig.v2_4b()
    print(f"[v2 upgraded] layers={cfg_v2.num_layers} qk_norm={cfg_v2.qk_norm} "
          f"max_seq_len={cfg_v2.max_seq_len} parameters={cfg_v2.expected_parameter_count():,}")

    cfg_100k = ModelConfig.tiny_100k(upgraded=True)
    print(f"[tiny 100K] layers={cfg_100k.num_layers} hidden={cfg_100k.hidden_size} "
          f"parameters={cfg_100k.expected_parameter_count():,}")

    cfg_1m = ModelConfig.tiny_1m(upgraded=True)
    print(f"[tiny 1M] layers={cfg_1m.num_layers} hidden={cfg_1m.hidden_size} "
          f"parameters={cfg_1m.expected_parameter_count():,}")


if __name__ == "__main__":
    main()
