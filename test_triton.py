import numpy as np
import tritonclient.http as httpclient

client = httpclient.InferenceServerClient(url="localhost:8000")

# dummy input (batch=1, features=256)
x = np.random.rand(1, 256).astype(np.float32)

inputs = [
    httpclient.InferInput("input", x.shape, "FP32")
]
inputs[0].set_data_from_numpy(x)

outputs = [
    httpclient.InferRequestedOutput("output")
]

result = client.infer("flood_model", inputs=inputs, outputs=outputs)

print("Inference output:", result.as_numpy("output"))
