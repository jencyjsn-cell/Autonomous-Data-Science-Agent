from graph import build_workflow

graph = build_workflow()

state = {
    "message": "i want to make predictions",
    "document": "Test_Loan_Home.csv"
}

result = graph.invoke(state)

mode = result.get("mode")

if mode == "prediction":
    print("📊 Prediction Results")
    print("---------------------")

    print("Best model:", result["best_model_name"])
    print("R2 Score:", result["evaluation"]["r2_score"])
    print("MAE:", result["evaluation"]["mae"])
    print("RMSE:", result["evaluation"]["rmse"])

    print("\n📄 Model Report")
    print("---------------------")
    print(result["training_summary"])

elif mode == "visualization":
    print("📈 Visualization Results")
    print("------------------------")
    print(result)

else:
    print("⚠️ Unknown mode")