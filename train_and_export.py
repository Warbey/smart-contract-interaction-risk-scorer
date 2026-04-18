import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
import onnxruntime as ort

# Generate dummy data
def generate_dummy_risk_data(n_samples=800):
    np.random.seed(42)
    data = {
        'recent_calls_24h': np.random.randint(0, 250, n_samples),
        'permission_changes_last_week': np.random.randint(0, 15, n_samples),
        'contract_age_days': np.random.randint(1, 730, n_samples),
        'total_value_locked_usd': np.random.uniform(1000, 50000000, n_samples),
        'known_vuln_score': np.random.uniform(0.0, 1.0, n_samples),
        'upgradeable_proxy': np.random.uniform(0.0, 1.0, n_samples),
        'holder_count': np.random.randint(10, 120000, n_samples),
        'suspicious_tx_ratio': np.random.uniform(0.0, 0.45, n_samples),
    }
    risk = (data['known_vuln_score'] * 45 + data['suspicious_tx_ratio'] * 35 +
            data['permission_changes_last_week'] * 4 + data['upgradeable_proxy'] * 18 -
            data['contract_age_days'] * 0.04 - np.log1p(data['holder_count']) * 1.8)
    data['risk_score'] = np.clip(risk + np.random.normal(0, 8, n_samples), 5, 95)
    return pd.DataFrame(data)

df = generate_dummy_risk_data()
features = ['recent_calls_24h', 'permission_changes_last_week', 'contract_age_days',
            'total_value_locked_usd', 'known_vuln_score', 'upgradeable_proxy',
            'holder_count', 'suspicious_tx_ratio']

X = torch.tensor(df[features].values, dtype=torch.float32)
y = torch.tensor(df['risk_score'].values, dtype=torch.float32).unsqueeze(1)

# Simple neural network (clean ONNX export)
class RiskScorer(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(8, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1)
        )
    
    def forward(self, x):
        return self.net(x)

model = RiskScorer()
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

print("Training simple neural net...")
for epoch in range(300):
    optimizer.zero_grad()
    outputs = model(X)
    loss = criterion(outputs, y)
    loss.backward()
    optimizer.step()
    if epoch % 100 == 0:
        print(f"Epoch {epoch}, Loss: {loss.item():.4f}")

# Export to ONNX
dummy_input = torch.randn(1, 8, dtype=torch.float32)
torch.onnx.export(
    model,
    dummy_input,
    "smart_contract_interaction_risk_scorer.onnx",
    export_params=True,
    opset_version=17,
    do_constant_folding=True,
    input_names=['float_input'],
    output_names=['risk_score'],
    dynamic_axes={'float_input': {0: 'batch_size'}, 'risk_score': {0: 'batch_size'}}
)

print("\n✅ PyTorch model exported to clean ONNX!")
print("File: smart_contract_interaction_risk_scorer.onnx")

# Local test
session = ort.InferenceSession("smart_contract_interaction_risk_scorer.onnx", providers=['CPUExecutionProvider'])
print("✅ ONNX file loads successfully locally!")

# Test inference
test_input = np.array([[45, 3, 120, 2500000, 0.25, 0.8, 8500, 0.12]], dtype=np.float32)
output = session.run(None, {'float_input': test_input})
print("Example risk score:", output[0][0][0])