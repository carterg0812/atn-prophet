FROM public.ecr.aws/lambda/python:3.12

# Build tools needed by cmdstan (C++ compiler) and psycopg2
RUN dnf install -y gcc gcc-c++ make && dnf clean all

# Install Python dependencies
# Exclude gunicorn/Flask — not needed for Lambda
COPY requirements.txt .
RUN pip install --no-cache-dir \
    prophet==1.1.6 \
    cmdstanpy==1.2.5 \
    numpy==2.2.3 \
    pandas==2.2.3 \
    requests==2.32.3 \
    psycopg2-binary==2.9.10 \
    python-dotenv==1.0.1 \
    holidays==0.67

# Pre-install CmdStan so it's baked into the image (avoids runtime download)
RUN python3 -c "import cmdstanpy; cmdstanpy.install_cmdstan()" && \
    python3 -c "import cmdstanpy; print('CmdStan path:', cmdstanpy.cmdstan_path())"

# Copy application source
COPY src/ ${LAMBDA_TASK_ROOT}/

CMD ["lambda_handler.lambda_handler"]
