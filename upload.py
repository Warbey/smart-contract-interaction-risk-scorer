import opengradient as og

EMAIL = "ernestamachree4@gmail.com"
PASSWORD = "your_model_hub_password_here"

model_name = "Stunnerr101/smart-contract-interaction-risk-scorer"

hub = og.ModelHub(email=EMAIL, password=PASSWORD)

try:
    hub.create_model(model_name, model_desc="Smart contract interaction risk scorer for safe DeFi actions")
    print("✅ Repository created (or already exists).")
except Exception as e:
    print("Repository note:", str(e))

hub.upload(model_path="smart_contract_interaction_risk_scorer.onnx", 
           model_name=model_name, 
           version="1.0.0")

print("🎉 Smart contract risk scorer uploaded!")
print("Check https://hub.opengradient.ai/")
