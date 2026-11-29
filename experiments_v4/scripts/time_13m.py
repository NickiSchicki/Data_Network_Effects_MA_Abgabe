import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the experiments_v4 folder
from llm import settings, train
from llm.model import GPT, GPTConfig
device = train.pick_device()
sync = torch.cuda.synchronize if device.type == "cuda" else (lambda: None)
architecture = {k: v for k, v in settings.TRANSFORMER_13M.items() if k != "max_steps"}
torch.manual_seed(101)
model = GPT(GPTConfig(**architecture)).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=settings.TRAINING["lr"])
batch = torch.randint(0, 256, (settings.TRAINING["batch_size"], architecture["block_size"] + 1))
with train.deterministic(device):
    for step in range(220):
        if step == 20:
            sync(); start = time.time()
        _, loss = model(batch[:, :-1].to(device), batch[:, 1:].to(device))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), settings.TRAINING["grad_clip"])
        optimizer.step()
    sync()
name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
print(f"13M: {(time.time() - start) / 200 * 1000:.1f} ms per step on {name} (L40S in v3: 59 ms FP32, about 38 ms TF32; RTX PRO 6000 in v2: 33 ms)")
