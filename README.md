# 🧠 Autonomous Data Science Agent

An AI-powered **Autonomous Data Science System** that can analyze datasets, generate visualizations, train machine learning models, and produce human-readable insights automatically using AI agents.

This project simulates the workflow of a **data scientist** using **LLMs + Machine Learning + Agent-based architecture**.

---

# 🚀 Features

## 📊 Automatic Dataset Analysis
- Automatically analyzes uploaded datasets
- Detects column types
- Identifies missing values
- Generates dataset summaries
- Cleans the dataset for machine learning

---

## 📈 Visualization Agent

The system automatically generates visualizations from the dataset.

Supported charts:

- Histogram
- Scatter plot
- Bar chart
- Correlation heatmap
- Feature distribution plots

Workflow:

1. LLM generates visualization code
2. Code executes in a safe environment
3. Chart image is generated

---

## 🤖 Machine Learning Training

The system automatically performs machine learning training.

Steps:

1. Detect target column
2. Determine ML task (classification / regression)
3. Preprocess dataset
4. Train multiple models
5. Evaluate models
6. Select the best model
7. Generate a training report

Models used:

- RandomForest
- GradientBoosting
- ExtraTrees

The system also builds a **Voting Ensemble model**.

⚠️ Note:
The system **trains models and generates a report but does not save the trained model.**

---

# 🧩 System Architecture

```
User Query
    ↓
Planning Agent
    ↓
Data Analysis Agent
    ↓
Visualization Agent
    ↓
Training Agent
```

Each agent updates a shared **AgentState** object.

---

# 🧠 Agents

## 1️⃣ Planning Agent

Responsible for understanding the user request.

Tasks:

- Detect user intent
- Validate dataset
- Route workflow

Outputs:

- dataset_info
- intent
- reason

---

## 2️⃣ Data Analysis Agent

Performs Exploratory Data Analysis (EDA).

Capabilities:

- Detect missing values
- Analyze feature distributions
- Clean dataset
- Generate statistics

Outputs:

- cleaned_df
- analysis_summary
- analysis_json

---

## 3️⃣ Visualization Agent

Generates charts automatically from the dataset.

Process:

1. Generate visualization code
2. Execute code safely
3. Save chart image

Outputs:

- viz_image_path
- viz_code
- viz_history

---

## 4️⃣ Training Agent

Core machine learning component.

Steps:

1. Detect target column automatically
2. Determine ML task
3. Encode categorical features
4. Scale numerical features
5. Train models
6. Evaluate performance
7. Select best model
8. Generate training report

Outputs:

- task_type
- target_column
- feature_names
- evaluation
- voting_evaluation
- all_model_scores
- best_model_name
- training_summary

---

# 📊 Example Output

Example training results:

```
RandomForest → Accuracy: 0.50
GradientBoosting → Accuracy: 0.50
ExtraTrees → Accuracy: 0.50
```

Feature importance:

```
salary → 46%
age → 39%
department → 15%
```

---

# 🛠 Tech Stack

| Component | Technology |
|-----------|-----------|
| Language | Python |
| LLM | Groq / Claude |
| Agent Framework | LangGraph |
| Data Processing | Pandas |
| Machine Learning | Scikit-learn |
| Visualization | Matplotlib / Seaborn |
| Sandbox Execution | Docker |

---

# 📂 Project Structure

```
data-science-agent
│
├── agents
│   ├── planning_agent.py
│   ├── analysis_agent.py
│   ├── visualization_agent.py
│   ├── training_agent.py
│   └── prediction_agent.py
│
├── state
│   └── agent_state.py
│
├── utils
│
└── README.md
```

---



Install dependencies

```
pip install -r requirements.txt
```

---

# ▶️ Running the Project

Run the system:

```
python main.py
```

Example output:

```
TrainingAgent: Dataset loaded
TrainingAgent: Target column detected
TrainingAgent: Training models
TrainingAgent: Best model selected
TrainingAgent: Report generated
```

---



# 🎯 Goal

The goal of this project is to build a system that behaves like a **virtual data scientist**:

```
Dataset
   ↓
Automatic Analysis
   ↓
Visualization
   ↓
Machine Learning
   ↓
Insights
```

---
