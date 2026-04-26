# ANPR System Execution Guide

This guide provides step-by-step instructions for setting up the environment, training the model, and running the dashboard for the CV+CNN+Transformer ANPR system on Windows using PowerShell.

## Step 1: Activate the Virtual Environment
To ensure all dependencies are isolated, you must activate the project's virtual environment before running any commands.

Open a PowerShell terminal in VS Code and run:
```powershell
.\.venv\Scripts\Activate.ps1
```

> **Note:** If you see an error saying *Execution of scripts is disabled on this system*, run this command first to temporarily bypass the security policy, then try activating again:
> ```powershell
> Set-ExecutionPolicy -ExecutionPolicy Bypass -Scope Process
> ```

You should see `(.venv)` at the beginning of your command prompt.

## Step 2: Install Dependencies
With the virtual environment activated, install the required packages:
```powershell
pip install -r requirements.txt
```

## Step 3: Prepare the Dataset
The data pipeline supports the current folder-based dataset layout and generates the train/val/test splits. You must set the `PYTHONPATH` so Python can locate the `anpr` module.

Expected folders under `Dataset/`:
- `in/in` (real plate images)
- `Indian Plates/positive` (real plate images)
- `Indian Number Plate/Indian Number Plate` (white-background synthetic plate text images)

When XML annotations are not available, the pipeline automatically switches to folder-based verification and labeling.

```powershell
$env:PYTHONPATH="src"
python scripts/prepare_dataset.py
```

## Step 4: Train the Model
This will train the new model architecture (ResNet18 pre-trained backbone + Transformer sequence decoder) using the Cosine Annealing Learning Rate Scheduler and gradient clipping to prevent mode collapse.

```powershell
$env:PYTHONPATH="src"
python scripts/train.py --epochs 15 --lr 5e-4
```
*Wait for this to finish. It will save the `best_model.pt` file into the `artifacts/checkpoints/` folder.*

## Step 5: Start the API Server
Once the model is trained, you can start the FastAPI backend server. This server handles inference requests from the dashboard.

```powershell
$env:PYTHONPATH="src"
uvicorn anpr.api.main:app --reload
```
*Leave this terminal running. The API will be available at `http://localhost:8000`.*

## Step 6: Launch the Dashboard
Open a **new, second terminal window** in VS Code, activate the virtual environment again, and run the Streamlit dashboard:

```powershell
# 1. Activate the environment in the new terminal
.\.venv\Scripts\Activate.ps1

# 2. Set the python path
$env:PYTHONPATH="src"

# 3. Launch Streamlit
streamlit run dashboard/app.py
```

This will automatically open the dashboard in your web browser where you can test live images, monitor live parking occupancy, and view the training metrics.
