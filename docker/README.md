# AMICI & pyPESTO with Docker

## Create image

```bash
cd <path to pypesto base directory>/docker && docker build -t $USER/amici_pypesto:latest .
```

To install pyPESTO from a particular branch, e.g. main, use the following
line in the Dockerfile

```
RUN pip3 install git+https://github.com/ICB-DCM/pyPESTO.git@main#egg=pypesto
```

With Charliecloud, pass the `environment` file to the `--set-env` option of
`ch-run`. It puts the virtual environment that contains pyPESTO on `PATH`. From
charliecloud documentation:

"
The purpose of `--set-env=FILE` is to set environment variables that cannot be
inherited from the host shell, e.g. Dockerfile ENV directives or other
build-time configuration
"
