.PHONY: init fresh test-gpu
python_bin ?= python
init:
	$(info **************** Installing Dependencies ****************)

	$(python_bin) -m pip install --upgrade pip
	$(python_bin) -m pip install -r requirements.txt
	$(python_bin) -m pip install -r human_3d/ROMP/src/requirements.txt
	$(python_bin) -m pip install torch==1.9.0+cu111 torchvision==0.10.0+cu111 torchaudio==0.9.0 -f https://download.pytorch.org/whl/torch_stable.html
fresh:
	$(info **************** Creating Virutal Environment ****************)
	-rm -rf venv
	$(python_bin) -m venv venv
ifeq ($(OS),Windows_NT)
	@echo Windows Detected
	python_bin="venv\Scripts\python.exe" make # Windows
else
	@echo Linux Detected
	python_bin="venv/bin/python" make # Linux
endif


test-gpu:
	$(info **************** Running GPU Test ****************)
	$(python_bin) tests/tensorflow-gpu.py