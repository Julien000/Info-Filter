# from models.CLIPV2 import CLIP_HAMMERBLC
# from compare_methods.Reproduction_of_MCAN.MCAN_reproduction import NetShareFusion
from models.VLM.Models import  VLMS_MFND

def VLM_model_factory(args, config):
    model_map = {
        'VLMS_MFND': VLMS_MFND,
    }
    if args.model_name not in model_map:
        raise ValueError(f"Unknown model name: {args.model_name}")
    
    model_class = model_map[args.model_name]
    return model_class(args, config, init_deit=True)