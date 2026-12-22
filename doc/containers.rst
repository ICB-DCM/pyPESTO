We provide a pyPESTO OCI image through the `GitHub container registry <https://github.com/ICB-DCM/pyPESTO/pkgs/container/pypesto>`_.

The image is built and pushed by a GitHub Actions workflow after each pyPESTO release, and when the Docker configuration changes in the ``main`` branch. It contains the latest pyPESTO release from PyPI. Images are tagged with the pyPESTO version, and the most recent one with ``latest``.

The image can be obtained by: ``docker pull ghcr.io/icb-dcm/pypesto:latest``

The Docker image can also be built locally using the Dockerfile found here: https://github.com/ICB-DCM/pyPESTO/tree/main/docker

If you require to transfer the docker image manually, build the container using the Dockerfile, then export your docker image to ``.tar`` by:
``docker save -o pypesto.tar pypesto:latest``. The ``.tar`` file can then be transfered (e.g. with scp) to a remote location.

To run the pyPESTO container and print the current pyPESTO version: ``docker run --rm ghcr.io/icb-dcm/pypesto python3 -c 'import pypesto; print(f"pyPESTO version: {pypesto.__version__}")'``.
