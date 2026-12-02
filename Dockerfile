FROM python:3.13-slim
WORKDIR /app
RUN pip install --no-cache-dir uv
COPY pyproject.toml uv.lock ./
COPY metric_toolkit/ metric_toolkit/
COPY extract.py ./
COPY configs/ configs/
ARG TOOLKIT_EXTRAS="--extra native-pdf --extra lexical"
RUN uv sync --locked --no-dev $TOOLKIT_EXTRAS
ENTRYPOINT ["uv", "run", "--no-sync", "python", "extract.py"]
