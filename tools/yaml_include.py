import yaml
import os

def merge_dicts(base, override):
    """
    递归合并两个字典，override 中的值覆盖 base 中的值
    """
    result = base.copy()  # 复制 base，避免修改原始数据
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            # 如果键存在且值是字典，递归合并
            result[key] = merge_dicts(result[key], value)
        else:
            # 否则直接覆盖
            result[key] = value
    return result

def load_config(base_path, override_path=None):
    """
    加载 base.yaml 和 override.yaml（可选），合并配置
    如果 override_path 为空或文件不存在，返回 base 配置
    使用 yaml.load 和 SafeLoader 确保科学计数法解析为浮点数
    """
    # 读取 base.yaml
    if not os.path.exists(base_path):
        raise FileNotFoundError(f"Base config file {base_path} does not exist")
    
    with open(base_path, 'r') as f:
        base_config = yaml.load(f, Loader=yaml.SafeLoader) or {}

    # 如果 override_path 未提供或文件不存在，直接返回 base_config
    if not override_path or not os.path.exists(override_path):
        return base_config

    # 读取 override.yaml
    with open(override_path, 'r') as f:
        override_config = yaml.load(f, Loader=yaml.SafeLoader) or {}

    # 如果 override_config 为空，返回 base_config
    if not override_config:
        return base_config

    # 合并配置
    return merge_dicts(base_config, override_config)

# 示例用法
if __name__ == "__main__":
    try:
        # 测试正常情况
        config = load_config("base.yaml", "override.yaml")
        print("合并后的配置:")
        print(yaml.dump(config, allow_unicode=True))

        # 测试 override 为空的情况
        config_empty = load_config("base.yaml")
        print("\n仅使用 base.yaml 的配置:")
        print(yaml.dump(config_empty, allow_unicode=True))
    except Exception as e:
        print(f"错误: {e}")