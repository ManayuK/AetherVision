FROM python:3.11-slim

WORKDIR /app
RUN pip install --no-cache-dir streamlit==1.68.0 requests==2.34.2 pillow==13.0.0
COPY app.py .

EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501"]
