FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg curl ca-certificates && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir numpy onnxruntime kaldi-native-fbank
WORKDIR /app
RUN curl -L -o /app/spk.onnx https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/wespeaker_en_voxceleb_resnet34.onnx
COPY app.py /app/app.py
CMD ["python", "/app/app.py"]
