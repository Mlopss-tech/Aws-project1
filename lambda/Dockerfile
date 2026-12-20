FROM public.ecr.aws/lambda/python:3.12

WORKDIR /asset

COPY lambda/requirements.txt /tmp/requirements.txt

RUN python -m pip install --no-cache-dir -r /tmp/requirements.txt -t /asset

COPY lambda/lambda_function.py /asset/lambda_function.py

COPY lambda/build_zip.py /tmp/build_zip.py

RUN python /tmp/build_zip.py