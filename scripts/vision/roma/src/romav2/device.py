import os
import torch

if os.environ.get("MANGA_LAYOUT_FORCE_CPU") == "1":
    device = torch.device("cpu")
elif torch.cuda.is_available():
    device = torch.device("cuda")
elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")
