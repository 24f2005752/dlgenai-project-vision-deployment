import torch
import torch.nn as nn
import segmentation_models_pytorch as smp

def build_model():
    
    return smp.Unet(
        encoder_name="resnext50_32x4d", 
        encoder_weights=None,  
        in_channels=3,         
        classes=4,
        decoder_attention_type="scse",
        aux_params=dict(classes=4, dropout=0.25)
    )