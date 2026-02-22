from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
from ortools.linear_solver import pywraplp
import joblib
import os

app = FastAPI()

# ===== Paths =====
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")

model = joblib.load(os.path.join(MODEL_DIR, "circular_ai_model.pkl"))
encoder = joblib.load(os.path.join(MODEL_DIR, "ordinal_encoder.pkl"))
target_le = joblib.load(os.path.join(MODEL_DIR, "target_encoder.pkl"))

categorical_cols = ["Material", "Market_Demand"]

centers = ['Reuse_Center', 'Repair_Center', 'Recycle_Center', 'Recycle_Center_2']
cost_map = {
    ('Reuse', 'Reuse_Center'): 10,
    ('Repair', 'Repair_Center'): 15,
    ('Recycle', 'Recycle_Center_2'): 10,
    ('Recycle', 'Recycle_Center'): 5
}

def compute_waste_reduction(action, repair_cost, recycle_cost, condition_score):
    # حماية من القسمة على صفر
    repair_cost = float(repair_cost) if repair_cost is not None else 0.0
    recycle_cost = float(recycle_cost) if recycle_cost is not None else 0.0
    condition_score = int(condition_score) if condition_score is not None else 0

    if action == "Recycle":
        if repair_cost <= 0:
            return "+0%"
        reduction = max(0.0, repair_cost - recycle_cost)
        return f"+{int(100 * reduction / repair_cost)}%"
    elif action == "Reuse":
        return f"+{max(0, 5 + condition_score * 2)}%"
    elif action == "Repair":
        return f"+{max(0, 5 + (10 - condition_score))}%"
    else:
        return "+0%"

class ProductInput(BaseModel):
    Material: str
    Age_months: int
    Condition_Score: int
    Repair_Cost: float
    Recycle_Cost: float
    Market_Demand: str

@app.post("/predict/")
def predict(products: list[ProductInput]):
    new_data = pd.DataFrame([p.dict() for p in products])

    # encoding
    new_data[categorical_cols] = encoder.transform(new_data[categorical_cols])

    # predict
    pred = model.predict(new_data)
    new_data["Recommended_Action"] = target_le.inverse_transform(pred)

    # optimization
    preds_df = new_data.copy()
    solver = pywraplp.Solver.CreateSolver("SCIP")

    n = len(preds_df)
    x = {}
    objective_terms = []

    for i in range(n):
        for c in centers:
            x[(i, c)] = solver.BoolVar(f"x_{i}_{c}")

    for i, row in preds_df.iterrows():
        action = row["Recommended_Action"]
        for c in centers:
            cost = cost_map.get((action, c), 9999)
            objective_terms.append(cost * x[(i, c)])

    solver.Minimize(solver.Sum(objective_terms))

    for i in range(n):
        solver.Add(sum(x[(i, c)] for c in centers) == 1)

    status = solver.Solve()

    results = []
    if status == pywraplp.Solver.OPTIMAL:
        for i in range(n):
            for c in centers:
                if x[(i, c)].solution_value() > 0.5:
                    action = preds_df.iloc[i]["Recommended_Action"]
                    cost = cost_map.get((action, c), 0)

                    waste_gain = compute_waste_reduction(
                        action,
                        preds_df.iloc[i]["Repair_Cost"],
                        preds_df.iloc[i]["Recycle_Cost"],
                        preds_df.iloc[i]["Condition_Score"],
                    )

                    results.append({
                        "Product": i + 1,
                        "Recommended_Action": action,
                        "Assigned_Center": c,
                        "Estimated_Cost": f"${cost}",
                        "Waste_Reduction_Gain": waste_gain
                    })

    return {"Recommendations": results}

    # uvicorn main:app --host 0.0.0.0 --port $PORT