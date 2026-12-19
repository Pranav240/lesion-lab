# Airflow plus the retraining steps, each in its own Python environment so their versions cannot clash.
FROM python:3.12-slim AS build
RUN apt-get update \
 && apt-get install -y --no-install-recommends gcc libc6-dev pkg-config libmariadb-dev
RUN pip wheel --no-cache-dir --no-deps --wheel-dir /out mysqlclient==2.3.2
RUN pip install --no-cache-dir uv
WORKDIR /src
# The locked versions with their hashes, without PyTorch: the steps read saved features instead.
COPY pyproject.toml uv.lock ./
RUN uv export --locked --quiet --extra store --no-dev --no-emit-project \
      --prune torch --prune torchvision > /out/steps.txt
COPY . .
RUN uv build --wheel --out-dir /out

FROM apache/airflow:slim-3.4.1-python3.12
COPY --from=build /out/steps.txt /out/mysqlclient-*.whl /wheels/
RUN pip install --no-cache-dir --no-deps /wheels/mysqlclient-*.whl aiomysql==0.3.2 PyMySQL==1.2.4 \
 && python -m venv /home/airflow/steps \
 && /home/airflow/steps/bin/pip install --no-cache-dir --require-hashes -r /wheels/steps.txt
COPY --from=build /out/lesionlab-*.whl /wheels/
RUN /home/airflow/steps/bin/pip install --no-cache-dir --no-deps /wheels/lesionlab-*.whl
