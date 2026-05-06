from setuptools import setup, find_packages

setup(
    name="graspzero",
    version="0.1.0",
    description="Zero-shot robotic grasping — no demos, no training",
    author="Jignesh",
    packages=find_packages(),
    install_requires=[
        "torch>=2.0.0",
        "torchvision>=0.15.0",
        "transformers>=4.35.0",
        "huggingface_hub>=0.19.0",
        "Pillow>=9.0.0",
        "numpy>=1.24.0",
    ],
    python_requires=">=3.9",
)