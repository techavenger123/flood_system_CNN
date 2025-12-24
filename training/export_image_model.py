import torch
from model import FloodCNN

model = FloodCNN().eval()

dummy = torch.randn(1, 1, 256, 256)

torch.onnx.export(
    model,
    dummy,
    "../models/flood_model/1/model.onnx",
    input_names=["input"],
    output_names=["output"],
    dynamic_axes={
        "input": {0: "batch"},
        "output": {0: "batch"}
    },
    opset_version=11
)

print("✅ Image model exported to ONNX")
