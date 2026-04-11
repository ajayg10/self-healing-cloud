FROM python:3.10-slim

WORKDIR /detector

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy detector code
COPY . .

# ML model.py is copied via docker-compose volume/build context
# The model weights are mounted at /models/saved_model via volume

CMD ["python", "detector.py"]
