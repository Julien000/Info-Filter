from torch import nn

def build_mlp(input_dim, output_dim):
    return nn.Sequential(
        nn.Linear(input_dim, input_dim * 2),
        nn.LayerNorm(input_dim * 2),
        nn.GELU(),
        nn.Linear(input_dim* 2, input_dim * 2),
        nn.LayerNorm(input_dim * 2),
        nn.GELU(),
        nn.Linear(input_dim * 2, output_dim),
        nn.GELU()
    )

def build_LGX3(input_dim, output_dim):
    return nn.Sequential(
        nn.Linear(input_dim, input_dim * 2),
        nn.GELU(),
        nn.Linear(input_dim* 2, input_dim * 2),
        nn.GELU(),
        nn.Linear(input_dim * 2, output_dim),
    )

def build_LLR(input_dim, output_dim):
    return nn.Sequential(
        nn.Linear(input_dim, input_dim * 2),
        nn.LayerNorm(input_dim * 2),
        nn.ReLU(),
        nn.Linear(input_dim* 2, input_dim * 2),
        nn.LayerNorm(input_dim * 2),
        nn.ReLU(),
        nn.Linear(input_dim * 2, output_dim)
    )
def build_LLRX4(input_dim, output_dim):
    return nn.Sequential(
        nn.Linear(input_dim, input_dim * 2),
        nn.LayerNorm(input_dim * 2),
        nn.ReLU(),
        nn.Linear(input_dim* 2, input_dim * 2),
        nn.LayerNorm(input_dim * 2),
        nn.Linear(input_dim* 2, input_dim * 2),
        nn.LayerNorm(input_dim * 2),
        nn.ReLU(),
        nn.Linear(input_dim * 2, output_dim)
    )

def build_LRX3(input_dim, output_dim):
    return nn.Sequential(
        nn.Linear(input_dim, input_dim * 2),
        nn.ReLU(),
        nn.Linear(input_dim* 2, input_dim * 2),
        nn.ReLU(),
        nn.Linear(input_dim * 2, output_dim)
    )

def build_LRX3v2(input_dim, output_dim):
    return nn.Sequential(
        nn.Linear(input_dim, input_dim * 2),
        nn.ReLU(),
        nn.Linear(input_dim* 2, input_dim * 2),
        nn.ReLU(),
        nn.Linear(input_dim * 2, output_dim),
        nn.ReLU(),
    )

def build_LX1(input_dim, output_dim):
    return nn.Sequential(
        nn.Linear(input_dim, output_dim)
    )

def build_LGLX1(input_dim, output_dim):
    return nn.Sequential(
        nn.Linear(input_dim, input_dim*2),
        nn.GELU(),
        nn.Linear(input_dim*2, output_dim)
    )
def build_LRLX1(input_dim, output_dim):
    return nn.Sequential(
        nn.Linear(input_dim, input_dim*2),
        nn.ReLU(),
        nn.Linear(input_dim*2, output_dim)
    )

def MLP_factory(mlp_type, input_dim, output_dim):
    mlp_map = {
        'LLGX3': build_mlp,
        "LLRX3": build_LLR,
        "LRX3": build_LRX3,
        "LRX3v2": build_LRX3v2,
        "LGX3": build_LGX3,
        "LX1": build_LX1,
        "LRLX1": build_LRLX1,
        "LGLX1": build_LGLX1,
    }
    if mlp_type not in mlp_map:
        raise ValueError(f"Unknown model name: {mlp_type }")
    MLP = mlp_map[mlp_type]
    return MLP(input_dim, output_dim)
