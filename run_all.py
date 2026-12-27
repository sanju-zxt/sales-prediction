"""Run the full pipeline: data -> preprocess -> train -> evaluate -> visualize."""
import subprocess
import sys

steps = ["generate_data.py", "preprocess.py", "train_models.py",
         "evaluate.py", "visualize.py"]
for step in steps:
    print(f"\n{'='*50}\nRunning {step} ...\n{'='*50}")
    subprocess.run([sys.executable, step], check=True)
print("\nPipeline complete. Launch dashboard with: streamlit run app.py")
