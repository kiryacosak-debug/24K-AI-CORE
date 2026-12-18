"""Uvicorn entrypoint.

Set CORE_DEPLOYMENT_PROVIDER=your_package.deployment:build_core_dependencies
before starting the ASGI server. The provider must return a fully configured
CoreDeploymentDependencies instance.
"""
from core24k.deployment import create_deployment_app

app = create_deployment_app()
