import sys
import subprocess

def install_package(package):
    subprocess.check_call([sys.executable, "-m", "pip", "install", package])

required_packages = [
    "pandas",
    "numpy",
    "scikit-learn",
    "torch",
    "xgboost",
    "matplotlib",
    "seaborn"
]

for package in required_packages:
    try:
        install_package(package)
    except subprocess.CalledProcessError:
        print(f"Failed to install {package}")
