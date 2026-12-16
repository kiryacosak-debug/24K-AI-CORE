"""Authenticated HTTP gateway for the 24K CORE job API."""
from .app import create_app
__all__ = ["create_app"]
