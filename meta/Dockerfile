# Use a lightweight Python base image
FROM python:3.10-slim

# Set the working directory
WORKDIR /app

# Copy the requirements and install them
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy your environment and training code
COPY env.py .
COPY train.py .
COPY test_env.py . 

# Run the PyTorch training script by default
CMD ["python", "train.py"]