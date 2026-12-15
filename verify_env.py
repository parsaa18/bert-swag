import sys
import torch
import transformers
import datasets
import tokenizers
import sklearn
import numpy

print("Python:", sys.version)
print("PyTorch:", torch.__version__)
print("Transformers:", transformers.__version__)
print("Datasets:", datasets.__version__)
print("Tokenizers:", tokenizers.__version__)

print("\n--- Hardware ---")
print("PyTorch version:", torch.__version__)
print("Compiled CUDA version:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())
print("CUDA devices:", torch.cuda.device_count())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

    properties = torch.cuda.get_device_properties(0)
    print("VRAM:", round(properties.total_memory / 1024**3, 2), "GB")

    x = torch.randn(1000, 1000, device="cuda")
    y = x @ x

    print("CUDA tensor operation:", y.shape)
else:
    print("WARNING: CUDA is unavailable.")

print("\nEnvironment verification completed.")
