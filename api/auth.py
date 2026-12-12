from fastapi import Depends, HTTPException, Security
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from typing import Optional

from src.config import load_config


def verify_admin_key(key: str) -> bool:
    """
    Verify the admin key against the configured ADMIN_KEY.
    
    Args:
        key: The admin key to verify
        
    Returns:
        bool: True if the key matches, False otherwise
    """
    config = load_config()
    return bool(config.admin_key) and key == config.admin_key


class AuthService:
    """
    FastAPI dependency that extracts and validates Bearer token from Authorization header.
    """
    
    def __init__(self):
        self.bearer_scheme = HTTPBearer()
    
    async def __call__(self, credentials: HTTPAuthorizationCredentials = Security(HTTPBearer())):
        """
        Extract Bearer token from Authorization header and validate it.
        
        Args:
            credentials: HTTPAuthorizationCredentials from FastAPI Security
            
        Returns:
            str: The validated admin key
            
        Raises:
            HTTPException: 401 if validation fails
        """
        if credentials is None:
            raise HTTPException(
                status_code=401,
                detail="Missing Authorization header"
            )
        
        token = credentials.credentials
        
        if not verify_admin_key(token):
            raise HTTPException(
                status_code=401,
                detail="Invalid admin key"
            )
        
        return token


# Create a singleton instance for use in routes
auth_service = AuthService()

__all__ = ['verify_admin_key', 'AuthService', 'auth_service']
