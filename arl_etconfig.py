"""
ARL-ET Configuration Manager with Firebase integration.
Handles environment variables, Firebase credentials, and runtime configuration.
"""
import os
import json
import logging
from typing import Dict, Any, Optional
from dataclasses import dataclass, field
from enum import Enum

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger(__name__)


class TradingMode(Enum):
    """Operational modes for the trading engine"""
    BACKTEST = "backtest"
    PAPER = "paper_trading"
    LIVE = "live_trading"
    TRAIN = "training"


@dataclass
class ARLETConfig:
    """Central configuration dataclass"""
    # Firebase Configuration
    firebase_credential_path: str = field(default_factory=lambda: os.getenv('FIREBASE_CREDENTIAL_PATH', ''))
    firestore_collection_prefix: str = field(default_factory=lambda: os.getenv('FIRESTORE_COLLECTION_PREFIX', 'arl_et'))
    
    # Trading Configuration
    trading_mode: TradingMode = TradingMode.PAPER
    max_position_size_usd: float = 10000.0
    max_daily_loss_pct: float = 5.0
    risk_free_rate: float = 0.02
    
    # RL Configuration
    learning_rate: float = 0.001
    discount_factor: float = 0.99
    exploration_decay: float = 0.995
    batch_size: int = 64
    replay_buffer_size: int = 10000
    
    # Data Configuration
    data_fetch_interval: int = 60  # seconds
    history_days: int = 30
    symbols: list = field(default_factory=lambda: ['BTC/USDT', 'ETH/USDT', 'SOL/USDT'])
    
    # Optimization Configuration
    nas_search_interval: int = 86400  # 24 hours in seconds
    hyperparameter_tuning_interval: int = 3600  # 1 hour
    
    def validate(self) -> bool:
        """Validate configuration and return success status"""
        errors = []
        
        # Firebase validation
        if not self.firebase_credential_path:
            errors.append("FIREBASE_CREDENTIAL_PATH environment variable not set")
        elif not os.path.exists(self.firebase_credential_path):
            errors.append(f"Firebase credential file not found: {self.firebase_credential_path}")
        
        # Trading validation
        if self.max_position_size_usd <= 0:
            errors.append("max_position_size_usd must be positive")
        if not 0 <= self.max_daily_loss_pct <= 100:
            errors.append("max_daily_loss_pct must be between 0 and 100")
        
        if errors:
            for error in errors:
                logger.error(f"Config validation error: {error}")
            return False
        
        logger.info("Configuration validation successful")
        return True


class ConfigManager:
    """Manages configuration with Firebase integration"""
    
    def __init__(self, config: ARLETConfig):
        self.config = config
        self.firebase_app = None
        self.firestore_client = None
        self._initialize_firebase()
    
    def _initialize_firebase(self) -> None:
        """Initialize Firebase connection with error handling"""
        try:
            import firebase_admin
            from firebase_admin import credentials, firestore
            
            if not self.config.validate():
                raise ValueError("Invalid configuration")
            
            if not firebase_admin._apps:
                cred = credentials.Certificate(self.config.firebase_credential_path)
                self.firebase_app = firebase_admin.initialize_app(cred)
                logger.info("Firebase initialized successfully")
            else:
                self.firebase_app = firebase_admin.get_app()
                logger.info("Using existing Firebase app")
            
            self.firestore_client = firestore.client()
            
        except ImportError as e:
            logger.error(f"Firebase Admin SDK not installed: {e}")
            logger.info("Run: pip install firebase-admin")
            raise
        except Exception as e:
            logger.error(f"Failed to initialize Firebase: {e}")
            raise
    
    def update_config_from_firestore(self, doc_id: str = "runtime_config") -> bool:
        """Update configuration from Firestore"""
        if not self.firestore_client:
            logger.error("Firestore client not initialized")
            return False
        
        try:
            doc_ref = self.firestore_client.collection(
                f"{self.config.firestore_collection_prefix}_config"
            ).document(doc_id)
            
            doc = doc_ref.get()
            if doc.exists:
                data = doc.to_dict()
                # Update configuration with remote values
                for key, value in data.items():
                    if hasattr(self.config, key):
                        setattr(self.config, key, value)
                logger.info(f"Updated configuration from Firestore document: {doc_id}")
                return True
            else:
                logger.warning(f"Firestore document {doc_id} not found")
                return False
                
        except Exception as e:
            logger.error(f"Failed to update config from Firestore: {e}")
            return False
    
    def save_config_to_firestore(self, doc_id: str = "runtime_config") -> bool:
        """Save current configuration to Firestore"""
        if not self.firestore_client:
            logger.error("Firestore client not initialized")
            return False
        
        try:
            doc_ref = self.firestore_client.collection(
                f"{self.config.firestore_collection_prefix}_config"
            ).document(doc_id)
            
            # Convert config to dict, handling Enums
            config_dict = {}
            for key, value in self.config.__dict__.items():
                if isinstance(value, Enum):
                    config_dict[key] = value.value
                elif isinstance(value, (int, float, str, bool, list, dict)):
                    config_dict[key] = value
            
            doc_ref.set(config_dict)
            logger.info(f"Saved configuration to Firestore document: {doc_id}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to save config to Firestore: {e}")
            return False


# Singleton instance
_config_instance: Optional[ConfigManager] = None

def get_config_manager(config: Optional[ARLETConfig] = None) -> ConfigManager:
    """Get or create singleton ConfigManager instance"""
    global _config_instance
    
    if _config_instance is None:
        if config is None:
            config = ARLETConfig()
        _config_instance = ConfigManager(config)
    
    return _config_instance