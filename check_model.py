"""CPU-only structural check; no training, patient data, or metric evaluation."""
import json
from pathlib import Path
import torch
from holter_twoscalelite_full_20261121.core import Reconstructor, model_costs

torch.set_num_threads(2)
torch.manual_seed(0)
model = Reconstructor('full').eval()
mask = torch.zeros(2, 12)
mask[0, [0]] = 1
mask[1, [1, 6, 10]] = 1
observed = torch.randn(2, 12, 1280) * mask[..., None]
with torch.inference_mode():
    prediction = model(observed, mask)
    completed = model.complete(prediction, observed, mask)
assert completed.shape == observed.shape
assert torch.isfinite(completed).all()
assert torch.equal(completed[mask.bool()], observed[mask.bool()])
cost = model_costs(model, 1280)
assert cost['parameters'] == 386785, cost
report = dict(state='PASSED', input_shape=list(observed.shape), output_shape=list(completed.shape),
              observed_samples_exactly_preserved=True, random_input_only=True, costs=cost)
(Path(__file__).resolve().parent / 'structural_check.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
print(json.dumps(report))
