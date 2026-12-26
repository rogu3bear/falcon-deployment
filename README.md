# Falcon 7B Deployment and Troubleshooter

## Overview
This project provides a robust framework for deploying the **Falcon 7B** language model, complete with a Flask API, a Streamlit interface, and an advanced troubleshooting script to identify and fix potential issues during deployment. The tools are designed to ensure smooth setup, deployment, and debugging for optimal performance.

## Features
- **Falcon 7B Deployment:**
  - Flask API to handle model interactions.
  - Streamlit-based interactive interface for generating responses.
  - Automated setup of dependencies and environment.

- **Troubleshooter Script:**
  - Automatically detects and resolves issues in dependencies, configurations, or environment setup.
  - Scans logs and the virtual environment for potential errors.
  - Logs all troubleshooting actions and suggests or applies fixes.
  - Allows retrying the deployment after resolving issues.

---

## Requirements
- **Python** 3.11 or higher (what current PyTorch releases require)
- At least **16 GB RAM** (6 GB available RAM recommended)
- Dependencies:
  - `torch`
  - `transformers`
  - `accelerate`
  - `flask`
  - `streamlit`
  - `psutil`
  - `waitress`
  - `rich`
  - `requests`

---

## Installation

### 1. Clone the Repository
```bash
git clone https://github.com/rogu3bear/falcon-deployment.git
cd falcon-deployment
```

### 2. Create a Virtual Environment
```bash
python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

### 3. Install Dependencies
Run the following to install the required Python packages:
```bash
pip install -r requirements.txt
```

If pip reports `No matching distribution found for torch`, see the next section.

### Installing PyTorch

`pip install torch` is enough on Apple silicon Macs (macOS 14 or later), Linux
(x86_64 and ARM64) and 64-bit Windows, with Python 3.11 to 3.15. When it is not:

1. **Check Python first.** `python3 --version` inside the virtual environment
   should be in that range, and `python3 -c "import platform; print(platform.machine())"`
   should print `arm64` on an Apple silicon Mac. `x86_64` there means an Intel
   build of Python; recreate the environment with a native one.
2. **To choose a CUDA, ROCm or CPU-only build**, use the command given by the
   [PyTorch install selector](https://pytorch.org/get-started/locally/).
3. **Intel Macs:** the last prebuilt release is PyTorch 2.2.2, for Python 3.8 to
   3.12. Current `transformers` releases need a newer PyTorch, so build from source.
4. **Build from source** when no prebuilt package fits. You need a C++20 compiler
   (on macOS, `xcode-select --install`), about 10 GB of free disk space and
   30 to 60 minutes. With the virtual environment active:

   ```bash
   git clone --recursive https://github.com/pytorch/pytorch
   cd pytorch
   pip install --group dev
   python3 -m pip install --no-build-isolation -v -e .
   ```

   GPU builds and Linux or Windows need more; follow
   [PyTorch's source instructions](https://github.com/pytorch/pytorch#from-source).
   Then return to this project and run `pip install -r requirements.txt` again.

Check the result:

```bash
python3 -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

---

## Usage

### Deploy the Model
To deploy the Falcon 7B model:
```bash
python3 deploy.py
```
Follow the prompts to configure and start the deployment.

### Troubleshoot Issues
If you encounter issues during deployment, run the troubleshooting script:
```bash
python3 troubleshooter.py
```
The troubleshooter will:
1. Scan log files and environment for errors.
2. Suggest or apply fixes.
3. Prompt you to retry deployment.

---

## Logs
The project generates detailed logs for troubleshooting and monitoring:
- **Deployment Logs:** `deployment_setup.log`
- **Troubleshooter Logs:** `troubleshooter.log`

Use these logs to track issues and progress.

---

## Adding the Troubleshooter to GitHub

### Step 1: Create a New Branch
```bash
git checkout -b add-troubleshooter
```

### Step 2: Stage the Changes
```bash
git add troubleshooter.py README.md
```

### Step 3: Commit the Changes
```bash
git commit -m "Add troubleshooter script and README updates"
```

### Step 4: Push the Branch
```bash
git push -u origin add-troubleshooter
```

### Step 5: Create a Pull Request
Go to your repository on GitHub, and open a pull request from the `add-troubleshooter` branch to `main`.

---

## Notes
- **Quantization:** Answer `y` during setup to reduce memory use. The method follows the hardware:
  - NVIDIA GPU with `bitsandbytes` installed (Linux or Windows): 4-bit.
  - No NVIDIA GPU (including every Mac): 8-bit dynamic quantization on the CPU.

  The log line `Quantization:` shows which one was used.

For any issues, refer to the troubleshooting script or logs, or open an issue on GitHub.

---

## License
This project is licensed under the MIT License. See `LICENSE` for details.

---

## Contributing
Contributions are welcome! Please follow these steps:
1. Fork the repository.
2. Create a new branch.
3. Submit a pull request.

---

